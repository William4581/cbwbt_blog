#include <math.h>
#include <stdlib.h>
#include <mujoco/mujoco.h>
#include <string.h>
#include <time.h>
#include <stdint.h>

// X2 whole-body tracking. All storage and prediction use MuJoCo joint order.
// Gains for ordinary and fast locomotion, fitted in simulation.
// 0..7 pose and rate, 8..10 foot, 11..18 balance and drift, 19..25 input, 26..30 contact,
// 31..36 running, 37..40 shear, friction, slew and saturation.
static const double fast_gain[] = {47.836, 2391.5, 172.6,   20.361,    146.04, 45.33,  .0085857, .010517, 340.52,
                                   525.99, 2.6574, 7409.5,  420.71,    .97247, 1.2838, .31197,   15.0,    0.1214,
                                   .1045,  9.8865, .079056, 1.4786,    .1799,  .15183, .33399,   1.38,    513.28,
                                   .44948, 300.0,  35.805,  .00039096, .58357, .72696, .087516,  .77928,  1.0036,
                                   .95996, .5491,  .49042,  .10529,    .12595};
static const double reference_gain[] = {
    73.81,   2287.9, 141.46, 18.993, 198.63, 57.198, .004781, .0051869, 551.16,  331.03, 2.9234,
    11993.0, 848.75, 1.1,    1.0883, .31342, 15.501, .078407, .09411,   5.2144,  .1078,  1.4069,
    .17516,  .14583, .47069, 1.38,   830.79, .58339, 364.14,  35.712,   .001268, .8,     .55,
    .05,     .75,    1.2,    .85,    .46,    .28,    .045,    .2};
static double cpu(void) {
	struct timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

#define RANGE(i, start, stop) for (int i = (start); i < (stop); i++)
#define FOR(i, n) RANGE (i, 0, n)
// Row layout: q and v tangent errors, constant B, actions starting at X.
#define V 37
#define Q 38
#define U 29
#define X (2 * V + 1)
#define B (X - 1)
#define N 104
#define H 20
#define DT .02
// Nominal drive parameters. The velocity coefficient has its actuator sign.
#define KP(j) m->actuator_gainprm[10 * (j)]
#define VBIAS(j) m->actuator_biasprm[10 * (j) + 2]
#define CAP(j) m->actuator_forcerange[2 * (j) + 1]
typedef float row[N];
typedef const double *Input;
typedef double Positions[14][3], Rotations[14][4], Rates[V];
typedef const mjModel *Plant;
typedef struct {
	double q[Q], v[V], u[31], desired[U];
	// Once the dynamics are projected, reuse their rows for feedback gains.
	_Alignas(32) row F[V];
	row feet[2][6];
	float marker[10][3][B + 1];
	double J[3][V], L[3][V];
} Node;
typedef struct {
	Input q, v, prev;
	const double (*p)[3], (*r)[4];
	double wheel, guard, low, icp[2], locked[2], drift[2], gamma, gain;
	float (*tilt)[B+1];
} Ref;
typedef struct {
	double weight[2], point[2], locked[2], gamma;
} Support;

static inline double blend(double a, double b, double weight) {
	return a + weight * (b - a);
}
static double unit(double x) {
	return fmin(1, fmax(0, x));
}

static void geometry(Plant m, mjData *d) {
	mj_kinematics(m, d);
	mj_comPos(m, d);
}
static void momentum(Plant m, mjData *d) {
	geometry(m, d);
	mj_comVel(m, d);
	mj_subtreeVel(m, d);
}

// Vertical component of a body's up vector.
static double up(Input q) {
	return 1 - 2 * (q[1] * q[1] + q[2] * q[2]);
}

static void support(const Positions *p, const Rotations *r, const Rates *vel, double air, Support *s, int len) {
	// Back up support through flight. A foot keeps its share until it moves.
	double tau = .26;
	s += len - 1;
	mju_addScl(s->point, p[len - 1][0], vel[len - 1], tau, 2);
	mju_zero(s->locked, 2);
	for (int i = len - 2; i >= 0; i--) {
		s--;
		double point[3] = {0}, step[2], sum = 0;
		FOR (k, 2) {
			int id = 3 + 3 * k;
			Input f = p[i][id], q = r[i][id];
			step[k] = mju_dist3(f, p[i + 1][id]);
			double w = exp(-fmax(f[2] - .09, 0) / .035 - step[k] / .0086);
			sum += s->weight[k] = w;
			double center[3];
			mju_rotVecQuat(center, (double[]){.03, 0, 0}, q);
			mju_addTo3(center, f);
			mju_addToScl3(point, center, w);
		}
		double alpha = .074;
		if (air) {
			// Approximate vertical support by ground proximity.
			double g = unit((.22 - fmin(p[i][3][2], p[i][6][2])) / .08);
			double b = 1 / (1 + DT * tau * (9.81 / .67) * g);
			tau = (tau + DT) * b;
			alpha += air * (.926 - b);
		}
		s->gamma = blend(.26, tau, air);
		FOR (k, 2) {
			double x = sum > .08 ? point[k] / sum : p[i][0][k];
			s->weight[k] /= fmax(.08, sum);
			s->point[k] = blend(s[1].point[k], x, alpha);
			s->locked[k] = blend(s[1].locked[k] * exp(-step[k] / .09), s->weight[k], alpha);
		}
	}
}

static double low_support(const Positions p, const Rotations r) {
	// Reduce upright balance feedback at knee and hand support.
	double z = p[0][2], height = z;
	FOR (b, 2) {
		int a = 10 + 3 * b;
		height = fmin(height, p[a][2] + .165 - .145 * fmax(0., up(r[a])));
	}
	double hands = fmin((.38 - height) / .12, (.56 - z) / .12);
	double knees = fmin(.82, (.19 - fmin(p[2][2], p[5][2])) / .11);
	return unit(fmax(fmin(hands, 1.44 - z * 1.65), knees));
}

static double clip(double x, double a) {
	return fmax(-a, fmin(x, a));
}
static void add(float *restrict a, float k, const float *restrict b) {
	FOR (i, N)
		a[i] += k * b[i];
}
static void cost(row *P, const float *j, float w, int width) {
	FOR (i, width)
		if (j[i]) {
			float z = w * j[i];
			FOR (k, width)
				P[i][k] += z * j[k];
			P[i][B] += z * j[B];
		}
}
static void error(Plant m, float *x, Input q, Input v, Input q1, Input v1) {
	double t[V];
	mj_differentiatePos(m, t, 1, q, q1);
	FOR (i, V)
		x[i] = t[i], x[V + i] = v1[i] - v[i];
}

typedef float lanes __attribute__((vector_size(32), aligned(1), may_alias));
// Tree elimination reads only lower triangles. A parent index is at most
// 35, so row updates can round up to four doubles. The final solve also propagates derivatives.
#define ANCESTOR(j, i) for (int j = m->dof_parentid[i]; j >= 0; j = m->dof_parentid[j])
static inline void solve(Plant m, Rates D[V], double *restrict rhs, double *restrict x, row *F) {
	for (int i = V; i--;) {
		D[i][i] = 1 / fmax(1e-10, D[i][i]);
		x[i] = rhs[i] * D[i][i];
		// Every branch of the X2 descends from the six floating base axes.
#define ELIMINATE(j) do { \
			double a = D[i][j] * D[i][i]; \
			FOR (k, (j | 3) + 1) D[j][k] -= a * D[i][k]; \
			rhs[j] -= a * rhs[i]; \
			if (F) add(F[j], -a, F[i]); \
		} while(0)
		for (int j = m->dof_parentid[i]; j >= 6; j = m->dof_parentid[j]) ELIMINATE(j);
#pragma GCC unroll 6
		for (int j = 6; j--;) if (j < i) ELIMINATE(j);
#undef ELIMINATE
		if (F) FOR (k, N) F[i][k] *= (float)D[i][i];
	}
	FOR (i, V) {
		lanes z[N/8];
		if (F) memcpy(z, F[i], sizeof z);
		ANCESTOR (j, i) {
			double a = D[i][j] * D[i][i];
			x[i] -= a * x[j];
			if (F)
				FOR (k, N/8) z[k] -= (float)a * ((lanes *)F[j])[k];
		}
		if (F) memcpy(F[i], z, sizeof z);
	}
}

// X2 joint speed limits in radians per second. Both sides use the same drives.
#define LEG_SPEEDS 11.936, 11.936, 11.936, 11.936, 13.087, 15.077
#define ARM_SPEEDS 13.088, 13.088, 15.077, 15.077, 15.077, 4.188, 4.188
static const double rated[31] = {LEG_SPEEDS, LEG_SPEEDS, 11.936, 13.088, 13.088,
                                 ARM_SPEEDS, ARM_SPEEDS, 6.019,  6.28};

// Residual outside the requested fraction of the joint's travel.
static inline double stop(Plant m, int j, double x, double scale, double pad) {
	Input a = m->jnt_range + 2 * (j + 1);
	double margin = (.5 - scale) * (a[1] - a[0]) + pad;
	return x - fmax(a[0] + margin, fmin(x, a[1] - margin));
}
static inline double excess(double v, int j, double fraction) {
	return v - clip(v, fraction * rated[j]);
}

// The accelerating torque tapers over the last tenth of rated speed.
void linearize(mjModel *m, mjData *d, double *a, double *b) {
	double *f = m->actuator_forcerange, full[62];
	mju_copy(full, f, 62);
	FOR (i, 31) {
		double s = d->qvel[6 + i] / rated[i];
		f[2 * i] *= unit(10 * (1 + s));
		f[2 * i + 1] *= unit(10 * (1 - s));
	}
	if (a) mjd_transitionFD(m, d, 1e-6, 0, a, b, NULL, NULL);
	mj_step(m, d);
	mju_copy(f, full, 62);
}
static int tick(mjModel *m, mjData *d) {
	// Resolve small bearing drag as a bounded applied effort. Leave
	// the support and stop constraints in the full contact solve.
	if (m->opt.disableflags & mjDSBL_FRICTIONLOSS) FOR (j, 31) {
		int i = j + 6;
		double v = d->qvel[i], bearing = m->dof_frictionloss[i];
		d->qfrc_applied[i] = -(bearing) * v / sqrt(v*v + .25);
	}
	linearize(m, d, NULL, NULL);
	FOR (i, mjNWARNING)
		if (d->warning[i].number) return 0;
	return 1;
}

// Test IEEE binary32 even with finite-math optimizations.
static uint32_t bits(float f) {
	uint32_t value;
	memcpy(&value, &f, sizeof value);
	return value;
}
static int advance(mjModel *m, mjData *d, Node *n, Input K, int exact, int wheel, double mu, int sample) {
	row *F = n->F;
	memset(F, 0, sizeof(n->F));
	if (exact) {
		// Implicitfast leaves the start-of-step geometry, inertia and bias
		// available until the next step. Reuse them for costs and derivatives.
		mju_copy(d->ctrl, n->u, 31);
		mju_zero(d->qacc_warmstart, V);
		if (!tick(m, d)) return 0;
	} else {
		geometry(m, d);
		mj_comVel(m, d);
		mj_makeM(m, d);
		mj_rne(m, d, 0, d->qfrc_bias);
	}
	double M[V][V], D[V][V], drive[V], x[V];
	mj_fullM(m, d, *M);
	// Every 100 ms, rotate and shift the pelvis momentum rows to the COM.
	if (sample) {
		double arm[3];
		mju_sub3(arm, d->xpos + 3, d->subtree_com + 3);
		mju_scl(*n->J, *M, 1 / m->body_subtreemass[1], 2 * V);
		mju_mulMatMat(*n->L, d->xmat + 9, M[3], 2, 3, V);
		FOR (k, 2)
			FOR (i, V)
				n->L[1 - k][i] += (1 - 2 * k) * (arm[2] * M[k][i] - arm[k] * M[2][i]);
	}
	mju_copy(x, n->v, V);
	mju_mulMatVec(drive, *M, x, V, V);
	FOR (i, V) {
		FOR (j, V)
			F[i][V + j] = M[i][j];
		drive[i] -= DT * d->qfrc_bias[i];
		if (i < 6) continue;
		double gap = stop(m, i - 6, n->q[i + 1] + DT * .6 * n->v[i], .5, 0);
		if (gap) {
			double k = i <= 17 ? 1.2 : .5;
			M[i][i] += k;
			drive[i] += k * (.6 * n->v[i] - gap / DT);
			F[i][i] -= k / DT;
		}
	}
	// The first two groups sample the soles. Remaining groups sample limb capsules.
	double J[64][3][V], point[64][3], force[V][2] = {0};
	int ids[64], count = 0, nfoot = 0;
	int end = n->q[2] < .61 || wheel ? m->ngeom : 1;
	for (int g = -1; g < end && count <= 62; g++) {
		int foot = g < 1, id = foot ? 14 + 7 * g : m->geom_bodyid[g];
		if (!foot && (id == 7 || id == 14 || !m->geom_contype[g])) continue;
		Input p = foot ? d->xpos + 3 * id : d->geom_xpos + 3 * g;
		Input R = foot ? d->xmat + 9 * id : d->geom_xmat + 9 * g;
		double h = foot ? 0 : m->geom_size[3 * g + 1];
		FOR (c, foot ? 4 : h ? 2 : 1) {
			double *pt = point[count];
			if (foot) {
				mju_mulMatVec3(pt, R, (double[3]){c % 2 ? .13 : -.055, c < 2 ? .044 : -.044, -.073});
				mju_addTo3(pt, p);
			} else {
				FOR (k, 3)
					pt[k] = p[k] + (c ? h : -h) * R[3 * k + 2];
				pt[2] -= m->geom_size[3 * g];
			}
			if (pt[2] > (foot ? .1 : .045)) continue;
			mj_jac(m, d, *J[count], NULL, pt, id);
			ids[count++] = id;
			nfoot += foot;
		}
	}
	double f[V], damp[V], cap[V], drag[V];
	RANGE (i, 6, V) {
		int j = i - 6;
		double kp = DT * KP(j), kd = -DT * VBIAS(j), v = n->v[i];
		drag[i] = .35 * kd + .004 * kp;
		damp[i] = .65 * kd + .004 * kp;
		f[i] = kp * (n->u[j] - n->q[i + 1]) - drag[i] * v;
		cap[i] = DT * CAP(j);
		if (f[i] * v > 0) cap[i] *= unit(10 * (1 - fabs(v) / rated[j]));
	}
	FOR (iter, 4) {
		int last = iter == 3;
		double rhs[V];
		mju_copy(rhs, drive, V);
		// The implicit contact step uses the final velocity to move the
		// joints. Refresh the moving inertia forces for that velocity.
		if (last && !exact) {
			double predicted[V];
			mju_copy(d->qvel, x, V);
			mj_comVel(m, d);
			mj_rne(m, d, 0, predicted);
			FOR (i, V) rhs[i] += 1.0 * DT * (d->qfrc_bias[i] - predicted[i]);
		}
		memcpy(D, M, sizeof(M));
		RANGE (i, 6, V) {
			double ratio = fmin(1., cap[i] / (fabs(f[i] - damp[i] * x[i]) + 1e-6));
			D[i][i] += ratio * damp[i];
			rhs[i] += ratio * f[i];
			if (last) {
				double gain = ratio * blend(1, ratio, K[40]), spring = gain * (DT * KP(i - 6));
				F[i][V + i] -= gain * drag[i];
				F[i][i] -= spring;
				if (i < U + 6) F[i][X + i - 6] = spring;
			}
		}
		// Stack all active contact rows for one matrix-vector product.
		double speeds[64][3];
		mju_mulMatVec(*speeds, **J, x, 3 * count, V);
		FOR (c, count) {
			double *vel = speeds[c], (*j)[V] = J[c];
			int id = ids[c], foot = c < nfoot;
			double cs = foot ? K[28] : fmin(1350., 220. / m->body_invweight0[2 * id]);
			double rate = foot ? K[29] : 26;
			// Smoothed unilateral normal force and slip-dependent friction.
			double y = vel[2] + rate * point[c][2];
			double e = sqrt(y * y + K[30]);
			double normal = cs * (e - y);
			if (!last && normal < .5) continue;
			double k = normal / e;
			double t = fmin(K[26], (foot ? mu : .74) * normal / sqrt(.0001 + vel[0] * vel[0] + vel[1] * vel[1]));
			double slip = t < K[26] && normal > 1 ? K[37] / e : 0;
			for (int i = id == 1 ? 5 : m->body_dofadr[id]; i >= 0; i = m->dof_parentid[i]) {
				double a = DT * t * j[0][i], h = DT * t * j[1][i], z = DT * k * j[2][i];
				rhs[i] += DT * j[2][i] * (normal + k * vel[2]);
				FOR (l, i + 1)
					D[i][l] += a * j[0][l] + h * j[1][l] + z * j[2][l];
				if (last) {
					FOR (l, 2)
						force[i][l] += DT * normal * j[l][i];
					z -= slip * (a * vel[0] + h * vel[1]);
					FOR (l, foot ? 18 : V)
						F[i][l] -= rate * z * j[2][l];
				}
			}
		}
		if (last) {
			// Combine vertical contact and gravity loads before taking their joint derivatives.
			RANGE (b, 3, V) {
				// The translational mass rows already contain the mass-weighted COM Jacobian.
				FOR (l, 2)
					force[b][l] -= 9.81 * DT * M[l][b];
				for (int a = b; a >= 3; a = m->dof_parentid[a]) {
					double k = d->cdof[6 * a] * force[b][1] - d->cdof[6 * a + 1] * force[b][0];
					F[a][b] += k;
					if (a != b) F[b][a] += k;
				}
			}
		}
		solve(m, D, rhs, x, last ? F : NULL);
	}
	if (!exact) {
		// Diverging coarse forecasts end the horizon at the last valid state.
		if (bits(mju_dot(x, x, V)) > bits(4096.f)) return 0;
		mju_copy(d->qvel, x, V);
		mj_integratePos(m, d->qpos, x, DT);
	}
	return 1;
}
// Accumulate a 104-, 80- or 40-float row, retaining fixed-width
// partial sums in registers. The coefficient expression uses j as its row index.
#define ACCUMULATE(z, source, length, coeff, width) \
	FOR (j, length) FOR (lane, width) \
		(z)[lane] += (coeff) * ((lanes *)(source)[j])[lane]
#define PROJECT(dst, source, coeff, width, seed) do { \
	lanes z[width] = {0}; \
	z[4][5] = seed; \
	ACCUMULATE(z, source, V, coeff, width); \
	memcpy(dst, z, sizeof z); \
} while(0)
// For a body-frame error, the next angle perturbation is A dq + dt J dv'.
// A is the inverse incremental rotation and J the right Jacobian. The usual
// pullback below already adds dt dv', so first apply [A, dt (J - A)].
static void transport(const Node *n, row *P) {
	double angle[3], a[9], j[9];
	mju_subQuat(angle, n[1].q + 3, n->q + 3);
	mjd_quatIntegrate(angle, 1, a, j, NULL);
	float R[9], D[9];
	FOR (k, 9) {
		R[k] = a[k];
		D[k] = DT * (j[k] - a[k]);
	}
	// Right multiply the Hessian, then left multiply it and the gradient.
	FOR (i, B) {
		float *p = P[i] + 3, x = p[0], y = p[1], z = p[2];
		FOR (k, 3) {
			p[k] = R[k]*x + R[k+3]*y + R[k+6]*z;
			p[V+k] += D[k]*x + D[k+3]*y + D[k+6]*z;
		}
	}
	FOR (i, X) {
		float x = P[3][i], y = P[4][i], z = P[5][i];
		FOR (k, 3) {
			P[3+k][i] = R[k]*x + R[k+3]*y + R[k+6]*z;
			P[V+3+k][i] += D[k]*x + D[k+3]*y + D[k+6]*z;
		}
	}
}

// One Riccati stage. P holds the value Hessian and gradient.
// Work in float for the dense updates and double for the simulated trajectory.
static int backward(Plant m, Node *n, const Node *map, Ref ref, row *P, int last, int stage, Input K) {
	int first = !stage;
	row *F = n->F;
	double low = ref.low;
	int adjacent = first && ref.guard && low < .15;
	if (last) memset(F[U], 0, sizeof(row));
	_Alignas(64) row G[V];

	if (!last) {
		// Alternate late upright stages hold the warm arm and waist targets.
		int drives = ref.guard && !low && stage > 6 && (stage & 1) ? 12 : U;
		// Retain arm commands on alternate distant stages of a cartwheel.
		if (ref.wheel && stage > 8 && (stage & 1)) drives = 12;

		transport(n, P);
		// Share one product for the position block and its transpose.
		FOR (i, V) {
			float *v = P[i+V];
			add(v, .02f, P[i]);
			FOR (j, V) v[j+V] += .02f * v[j];
			PROJECT(G[i], F, v[j+V], N/8, 0);
			FOR (j, V) {
				G[i][j] += v[j];
				v[j] = .5f*(G[i][j] + v[j]);
			}
			G[i][B] = v[V] = v[B];
		}
		if (!first) {
			FOR (i, V) PROJECT(P[i]+V, P+V, F[j][i], 5, P[i][B]);
			FOR (i, V) FOR (j, V) P[i][j] += P[i][j+V] + P[j][i+V];
		}
		FOR (i, drives) {
			int k = i + X;
			PROJECT(P[k], G, F[j][k], N/8, 0);
			FOR (j, V) P[j][k] = P[k][j];
			// Penalize distance from a damping-compensated command in motor
			// effort units. Additional diagonal curvature damps the update.
			float w = fminf(2.65, KP(i) / CAP(i)), *u = P[k];
			if (ref.prev) {
				double beta = (first ? 1.75 : 1.) * blend(low, 1, K[39]) * (22 * w * w + 1.8);
				u[k] += beta;
				double center = adjacent && i < 15 ? 1 / (.68 + .18 * low) : 1.;
				u[B] += beta * (n->u[i] - ref.prev[i]) * center;
				if (stage == 1) F[U][i] = beta;
			}
			double next = adjacent ? n[1].F[U][i] : 0;
			if (next > 0) {
				u[k] += next;
				u[B] += next * (n->u[i] - n[1].u[i] - n[1].F[i][B]);
			}
			double penalty = (K[19] * w * w + K[20]) * (1 + 1.2 * low);
			u[k] += K[21] * penalty;
			u[B] += penalty * (n->u[i] - n->desired[i]);
		}
		// Pivot the control block, then substitute its feedback into the value.
		for (int k = X + drives - 1; k >= X; k--) {
			if (bits(P[k][k]) - 0x00800000u >= 0x7f000000u) return 0;
			float inv = -1 / P[k][k];
			FOR (i, N)
				P[k][i] *= inv;
			RANGE (i, X, k)
				add(P[i], P[i][k], P[k]);
		}
		// Eliminate controls in the 37-dimensional velocity image.
		// Keep the gain in the pivot row until all uses of the transition.
		FOR (i, drives + !first * V) {
			float *a = i < drives ? P[X+i] : G[i-drives];
			lanes z[10];
			memcpy(z, a, sizeof z);
			ACCUMULATE(z, P+X, i < drives ? i : drives, a[X+j], 10);
			memcpy(a, z, sizeof z);
			if (i < drives) {
				int invalid = 0;
				FOR (j, X) invalid |= (bits(a[j]) << 1) >= 0xff000000u;
				if (invalid) return 0;
			}
		}

		if (!first) {
			// Only the position square and its gradient need a separate substitution.
			FOR (i, V) {
				lanes z[5];
				memcpy(z, P[i], sizeof z);
				FOR (j, drives) {
					FOR (k, 5) z[k] += P[i][X+j] * ((lanes *)P[X+j])[k];
					P[i][B] += P[i][X+j] * P[X+j][B];
				}
				memcpy(P[i], z, sizeof z);
			}
			FOR (i, V) {
				PROJECT(P[i+V], G, F[j][V+i], 10, 0);
				FOR (j, V) P[j][V+i] = P[V+i][j];
			}
		}
		// Feedback replaces the expired dynamics for the next warm start.
		memcpy(F, P+X, drives * sizeof(row));
		memset(F+drives, 0, (U-drives) * sizeof(row));
	} else
		memset(P, 0, B * sizeof(row));
	if (first) return 1;
	row x = {0};
	error(m, x, ref.q, ref.v, n->q, n->v);
	FOR (k, 2)
		x[k] -= ref.drift[k];
	// Position and velocity share the same six body groups.
	const double scale[] = {ref.guard ? 20 : 9, 0, 4, 1.8, 1.5, 3};
	FOR (i, B) {
		int j = i % V, g = (j >= 2) + (j >= 3) + (j >= 6) + (j >= 18) + (j >= 21);
		float w = K[g] * (1 + scale[g] * low);
		if (i >= V) w *= K[6 + (j >= 6)];
		P[i][i] += w;
		P[i][B] += x[i] * w;
	}
	if (low)
		FOR (b, 10)
			FOR (k, 3)
				cost(P, n->marker[b][k], low * (ref.guard ? 545 : 300), V);
	if (ref.tilt)
		FOR (k, 3) cost(P, ref.tilt[k], low * 185, 21);
	// Penalize predicted joint travel before it reaches the mechanical stop.
	RANGE (i, 6, U + 6) {
		// Keep the planned speed below the drive's taper.
		double v = n->v[i], dv = excess(v, i - 6, .875);
		if (dv) {
			P[V + i][V + i] += 1;
			P[V + i][B] += dv;
		}
		double lead = .024 * (1 - low);
		double gap = stop(m, i - 6, n->q[i + 1] + lead * v, .48 - .044 * low, 0);
		if (gap) {
			row r = {0};
			r[i] = 1;
			r[i + V] = lead;
			r[B] = gap;
			cost(P, r, 1400 - 1220 * low, B);
		}
	}
	FOR (b, 2)
		FOR (k, 6)
			cost(P, n->feet[b][k], k >= 3 ? K[10] : K[k == 2 ? 8 : 9] * (1 - .62 * low), 18);
	// Project the two foot errors onto the reference separation. Common drift cancels.
	if (ref.guard && low < .10) {
		double v[3];
		mju_sub3(v, ref.p[3], ref.p[6]);
		double distance = mju_normalize3(v);
		// Each sole projects a heel and toe onto the reference separation axis.
		double margin = .134;
		double moment[2][3];
		FOR (b, 2) {
			double dx[3], axis[3];
			Input rotation = ref.r[3 + 3 * b];
			int sign = 1 - 2 * b;
			mju_rotVecQuat(axis, (double[]){1, 0, 0}, rotation);
			double reach = sign * mju_dot3(axis, v);
			mju_rotVecQuat(dx, (double[]){reach > 0 ? -.046 : .12, 0, -.05}, rotation);
			margin -= sign * mju_dot3(dx, v);
			mju_cross(moment[b], dx, v);
		}
		double gap = fmin(.94 * distance, margin);
		row j = {0};
		j[B] = gap - distance;
		FOR (k, 3) {
			add(j, v[k], n->feet[1][k]);
			add(j, -v[k], n->feet[0][k]);
		}
		FOR (b, 2)
			FOR (k, 3)
				add(j, (2 * b - 1) * moment[b][k], n->feet[b][3 + k]);
		double rate = 0;
		RANGE (k, 6, 18)
			rate += j[k] * n->v[k];
		j[B] += .014 * fmax(0, rate);
		if (j[B] > 0 && gap >= .06) cost(P, j, 6800, 18);
	}
	// Approximate horizontal capture error including angular momentum
	// around the center of mass. Increase its weight at the horizon.
	FOR (k, 2) {
		Input J = map->J[k], L = map->L[1 - k];
		row j = {0};
		// Share the current tangent map between capture feedback and reference momentum.
		double base = ref.icp[k] + ref.drift[k];
		FOR (i, V) {
			double spin = (1 - 2 * k) * L[i];
			base += J[i] * x[i] - ref.gamma * (J[i] + spin / 30) * ref.v[i];
			j[i] = J[i];
			j[i + V] = K[15] * (J[i] + spin / K[16]);
			j[B] += j[i] * x[i] + j[i + V] * x[i + V];
		}
		j[B] -= ref.gain * base;
		FOR (b, 2)
			add(j, -K[13] * ref.locked[b], n->feet[b][k]);
		cost(P, j, K[last ? 11 : 12] * (1 - .73 * low), B);
	}
	return 1;
}

// Replay the estimated queue delay, including computation. The first command fills the queue.
static int replay(mjModel *m, mjData *d, Input sent, int count, int lag, double stop_at) {
	if (count)
		FOR (k, lag) {
			if (cpu() > stop_at) return -1;
			int n = count - (lag - k + 3) / 4;
			mju_copy(d->ctrl, sent + 31 * (n < 0 ? 0 : n), 31);
			if (!tick(m, d)) return 0;
		}
	return 1;
}

// Reflect a ten-channel stance or launch in MuJoCo drive order.
static void symmetric(double *u, Input a) {
	// Signed one-based indices pair the left and right drives.
	static const int pair[31] = {1, 8, 9, 2, 3, 10, 1, -8,       -9, 2, 3, -10,
	                             0, 4, 0, 5, 7, 0,  6, [22] = 5, -7, 0, 6};
	FOR (i, 31) {
		int j = pair[i];
		u[i] = j > 0 ? a[j - 1] : j ? -a[-j - 1] : 0;
	}
}

// Steer the arms and load the near palm in a head-supported inversion.
static void palms(mjModel *m, mjData *d, double *u, int count) {
	momentum(m, d);
	double a[2], b[2], *R = d->xmat + 9 * 18;
	FOR (k, 2)
		a[k] = d->subtree_com[3 + k] - d->xpos[102 + k] + .135 * d->subtree_linvel[3 + k] +
		       .012 * (1 - 2 * k) * d->subtree_angmom[4 - k];
	FOR (k, 2)
		b[k] = a[0] * R[k] + a[1] * R[k + 3];
	double x = clip(b[0] + .07, .16), y = clip(b[1], .16);
	symmetric(u, (double[10]){-.29 - 3.74 * x, .39 - 1.93 * x, .36, -.11});
	u[14] = 3.16 * y;
	FOR (i, 2) {
		int s = 1 - 2 * i, j = 15 + 7 * i, hand = j + 10;
		double e = 0, *w = d->xpos + 3 * hand;
		// Move the wrists into a symmetric wide stance before pressing up.
		if (count >= 25) {
			double *r = d->xmat + 9;
			double lateral =
			    (r[0] * (w[1] - d->qpos[1]) - r[3] * (w[0] - d->qpos[0])) / fmax(1e-6, hypot(r[0], r[3]));
			e = fmax(-.04, fmin(.12, .475 + s * lateral));
		}
		double arm[] = {-1.71 + 1.74 * s * y - 6.29 * x - e,
		                s * (1.81 - .5 * x) - 2.38 * y - 8 * s * e,
		                .74 * s - 2 * s * e,
		                -.87 + 8 * e,
		                .18 * s,
		                .32,
		                .67 * s};
		double f = .05 * fmin(250, fmax(0, -54 - 1733 * b[0] + s * 856 * b[1]));
		double tip[3], J[3][V];
		FOR (k, 3)
			tip[k] = w[k] - .151 * d->xmat[hand * 9 + 3 * k + 2];
		mj_jac(m, d, *J, NULL, tip, hand);
		FOR (k, 7) {
			double z = arm[k];
			if (k < 4) z += .35 * (z - d->qpos[j + k + 7]);
			z -= f * J[2][j + k + 6];
			u[j + k] = k < 5 ? z : count ? .5 * (d->ctrl[j + k] + z) : .35 * z;
		}
	}
}

// Keep observed and projected poses inside a margin from the joint stops.
static void bound(Plant m, double *pose, double *speed) {
	FOR (j, U) {
		double scale = j < 12 ? .48 : j < 15 ? .455 : .443;
		double x = pose[j + 7];
		pose[j + 7] -= stop(m, j, x, scale, 0);
		if (speed && stop(m, j, x, scale, 1e-12) * speed[j + 6] > 0) speed[j + 6] = 0;
	}
}

static double half_yaw(Plant m, mjData *d) {
	mj_kinematics(m, d);
	return .5 * atan2(d->xmat[12], d->xmat[9]);
}

int run(mjModel *m, mjData *d, Node *plan, double *out, Input angles, double *sent, Input q, Input v, Input p,
        Input r, Input l, int lag, int count, int len, int palms_start, int initial_len, double begin) {
	// Only the emergency return depends on the clock. Keep the last safe request.
	double stop_at = begin + .0155;
	if (!palms_start) {
		m->opt.jacobian = mjJAC_SPARSE;
		m->opt.ls_iterations = 12;
		m->opt.disableflags |= mjDSBL_FRICTIONLOSS;
	}
	// The planner can stop its approximate contact solves early.
	m->opt.iterations = 5;
	m->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_MIDPHASE;
	double target[51][Q];
	Rotations rot[51];

	// Body order: ankles 3 and 6, torso 7, wrists 10 and 13.
	// Persistent scalars use the extra node after the terminal state.
	// Inversion time, heading, valid horizon, then gait and contact flags.
	double *mem = plan[H + 1].q;
	if (cpu() > stop_at) goto late;
	// A growing queue raises uncertainty in the drive impulse. Allow
	// twelve commands for the effort reserve to reach its full value.
	int age = lag / 16 % 4;
	double weak = lag >= 64 ? .13 * unit((count - 2) / 12.) : 0;
	lag %= 16;
	double ratio = 120 * (1 - weak) / CAP(0);
	FOR (j, U) {
		KP(j) *= ratio;
		m->actuator_biasprm[10 * j + 1] = -KP(j);
		VBIAS(j) *= ratio;
		CAP(j) *= ratio;
		m->actuator_forcerange[2 * j] = -CAP(j);
	}
	if (palms_start) {
		int ok = replay(m, d, sent, count, age + lag - (count < 88 && lag), stop_at);
		if (ok < 0) goto late;
		if (!ok) return -89;
		if (count < 88)
			palms(m, d, out, count);
		else {
			// Express the measured state relative to the support heading.
			double a = -half_yaw(m, d), z[] = {cos(a), 0, 0, sin(a)};
			mju_mulQuat(d->qpos + 3, z, d->qpos + 3);
			mju_rotVecQuat(d->qvel, d->qvel, z);
			mju_zero(d->qpos, 2);
		}
		return count - 88;
	}

	// The estimator sets one coefficient for both feet.
	double mu = m->geom_friction[3 * m->body_geomadr[7]];

	lag = count < 2 || (count < 5 && lag < 3) ? (age ? 4 : 1) : lag;
	Input torso = r + 28;
	// A negative cue stores the preparation expiry. A positive cue schedules launch.
	int cue = mem[0];
	// A fast two-foot start cues a forward crouch until the inversion is visible.
	if (cue < 0 ? cue > -count : count - cue > 44) cue = mem[1] = mem[3] = mem[21] = 0;
	int seek = cue <= 0 && len >= 36;
	if (seek && mju_dot(v, v, 6) < .0144 && fmax(p[11], p[20]) < .12 && up(torso) < .94 &&
	    fmax(p[473], p[482]) > .12 && hypot(q[30 * Q] - q[0], q[30 * Q + 1] - q[1]) > .95) {
		mem[3] = 1;
		cue = -count - 23;
	}
	int front = mem[3], inversion = 0;
	// Wait one tick for a long flight once its descent enters the preview.
	if (front && !mem[21] && cue == count + 33 && len > 47 && fmin(p[42 * 47 + 11], p[42 * 47 + 20]) > .42) {
		cue++;
		mem[21] = 1;
	}
	int span = mju_min(len, 42);
	double slide = 0, peak = 0;
	int end = mju_min(13, len - 1);
	double duration = DT * mju_max(1, end), travel[2];
	FOR (k, 2)
		travel[k] = (q[end * Q + k] - q[k]) / duration;
	double horizontal = hypot(travel[0], travel[1]);
	double minimum = front ? -.42 : -.58, height = 0;
	FOR (i, len) {
		Input a = p + i * 42, w = v + i * V;
		double tilt = up(torso + i * 56), h = fmin(a[11], a[20]), chest = a[23];
		double speed = hypot(w[0], w[1]);
		// A sliding support foot calls for braking.
		if (i < span) {
			Input feet = l + i * 42;
			slide += fmin(speed, fmin(mju_norm3(feet + 9), mju_norm3(feet + 18)));
		}
		if (i >= end) {
			Input t = q + i * Q, u = t - end * Q;
			peak = fmax(peak, hypot(t[0] - u[0], t[1] - u[1]) / duration);
		}
		height = fmax(height, h);
		if (seek && i && i < len - 2) {
			double pitch = w[4];
			if (!front && h > .16 && q[i * Q + 2] > .68 && pitch < -5.3) cue = -count - 5;
			if (h > .42 && tilt < minimum && (front ? pitch > 7 : pitch < -8)) {
				inversion = i;
				minimum = tilt;
			}
		}
		// Require an upright peak with both feet high.
		if (i >= 14 && i + 1 < len && (!mem[7] || mem[7] < count - 18) && tilt > .66 && chest > 1.10 &&
		    chest >= a[23 - 42] && chest > a[23 + 42] && h > chest - .74 && speed < 2.85) {
			mem[7] = count + i;
			mem[6] = atan2(q[6], q[3]);
		}
		if (tilt < -.5 && fmin(a[32], a[41]) < .105 && fmax(a[11], a[20]) > .98) mem[19] = count + 24;
	}
	int wheel = mem[19] > count;
	// Match the launch to the rise and tilt around peak inversion.
	if (inversion > 4 && inversion < len - 3) {
		int delay = -4;
		if (front)
			delay = minimum > -.69 ? 3 : minimum > -.85 ? 1 : -1;
		else if (inversion > 19) {
			Input chest = p + 42 * inversion + 23;
			delay = chest[-16 * 42] < .69                               ? -2
			        : chest[-19 * 42] > .886                            ? -6
			        : up(torso + 56 * (inversion + 2)) - minimum > .275 ? -5
			                                                            : -4;
		}
		cue = count + inversion + delay;
	}
	// With little preview, start loading on an arms-back motion from planted feet.

	if (len == 11 && len == initial_len && cue <= 0) {
		Input a = q + 10 * Q, w = v + 10 * V;
		double h = fmax(p[11], p[20]), hip = fmax(q[7], q[13]);
		if (count < 38 && fmax(q[22], q[29]) < -.9 && fmin(w[21], w[28]) > 5.5 && hip < -.05 && a[2] > .67 &&
		    fmax(p[431], p[440]) < .1 && h < .1)
			cue = -count - 38;
		if (cue < 0 && h < .15 && w[21] + w[28] < -4 && q[22] + q[29] > .6 && hip < -.85)
			cue = count + (a[22] + a[29] < 2.2 ? 37 : 33);
	}
	if (inversion || (cue < 0 && !mem[1])) mem[1] = half_yaw(m, d);
	mem[0] = cue;
	int event = cue < 0 ? -50 : cue ? count - cue : -1000;
	int handover = front ? 13 : 6;
	int shift = (lag + 2) / 4, phase = event + shift;
	if (phase >= -31 && event < handover) {
		// Both launch profiles use the same times and symmetric joint channels.
		static const int times[] = {-31, -26, -22, -19, -16, -13, -10, -6, -2, 2, 6, 10, 14, 17};
		int i = 0;
		while (i < (front ? 12 : 10) && phase > times[i + 1])
			i++;
		double z = unit((phase - times[i]) / (double)(times[i + 1] - times[i])), command[10];
		Input knot = angles + 10 * (i + 12 * front);
		FOR (j, 10)
			command[j] = blend(knot[j], knot[j + 10], z);
		if (phase >= -9 && phase <= 7) {
			// Adjust tuck depth for the measured launch momentum.
			momentum(m, d);
			double spin = cos(2 * mem[1]) * d->subtree_angmom[4] - sin(2 * mem[1]) * d->subtree_angmom[3];
			double tuck = front ? clip(.23 * (28.15 - spin), .69) : clip(.18 * (33 + spin), .25);
			command[0] = fmax(-2.679, command[0] - tuck);
			command[8] = fmax(-1.83, command[8] - tuck);
		}
		symmetric(out, command);
		// Approximate the missing torque at arrival during the launch.
		if (weak && phase < -7)
			FOR (j, U)
				out[j] +=
				    weak * clip(out[j] - d->qpos[j + 7] + (VBIAS(j) / KP(j) - .005 * (lag + age)) * d->qvel[j + 6], .9);
		return -1;
	}
	int hold = event >= handover && event < 32 && p[23] > .64 && up(torso) >= .46;
	int settle = hold || (event >= -52 && event < handover);
	// Sprint mode: reject infeasible acceleration, lower overflying feet
	Rates vel[51];
	Positions body[51];
	// Use a separate controller calibration in flight and on fast approaches.
	// Hold the faster calibration for up to 400 ms.
	double *mode = mem + 18;
	double fast = fmax((peak - 1.65) / 0.85, (height - 0.185) / .14);
	*mode = wheel || settle ? 0 : unit(fmax(fast, *mode - .05));
	double low = unit((.565 - q[2]) / .16);
	*mode *= 1. - low;
	int guard = !wheel && event < -52;
	double standing = guard * (1 - low);
	double air = standing * unit((height - .15) / .10);
	double K[41], calm = unit((1.28 - peak) / .6);
	FOR (j, 41) {
		double a = reference_gain[j] * (j < 38 ? 1 : calm);
		K[j] = blend(a, fast_gain[j], *mode) * (j < 38 ? 1 : 1 - low);
	}
	K[39] += .036 + .075 * *mode;
	// Delayed upright feedback corrections in parts per 256.
	double scale = standing * unit((lag + age - 2) * .24);
	static const signed char correction[41] = {0,   -25, 18, -30, 19,  0,  -21, 63, -8, 0, 0,   6,  -56, 47,
	                                           -13, -26, 0,  0,   15,  21, 0,   11, 0,  0, -18, 0,  14,  0,
	                                           1,   0,   0,  -1,  -10, 17, 0,   0,  0,  0, 0,   46, 0};
	FOR (k, 41)
		K[k] *= 1 + scale * (correction[k] / 256.);
	double run = unit((horizontal - K[35]) / K[36]);
	if (settle || wheel || peak < 1.50) run = 0;
	if (!count) {
		mem[23] = horizontal > 1.4 && slide > .65 * span;
		if (guard && q[2] > .5) {
			mem[24] = hypot(v[0], v[1]) < .22 && peak < .3;
			if (len > 1) mem[4] = unit((hypot(v[0] - travel[0], v[1] - travel[1]) - .25) * 5);
		}
	}
	mem[22] = guard ? unit(fmax(mem[22] - .02, (slide / span - .35) / .34)) : 0;
	if (mem[23]) mem[22] *= unit((count - 28) / 32.);
	double brake = mem[22] * (1 - low) * (.5 + .5 * unit((.74 - mu) * 4));
	// On a near-stationary start, briefly aim for a low stance on both feet.
	if (mem[24] && guard) brake = fmax(brake, unit((28 - count) / 12.));
	// Accept the impulse that can be generated over roughly half a stance.
	double slip = standing * unit((.54 - mu) * 5) * unit((count - 10) * .1);
	int left = mem[7] - count;
	int leap = guard && mem[7] && left <= 39 && left >= -24 && p[23] > .65 && len > 1;
	Ref view[H + 1];
	float tilt[H + 1][3][B+1];

	// Convert support drift into a bounded translation and a stance regularization.
	if (!settle) {
		double load = leap ? 1 : brake, weight = fmax(slip, fmax(run, load));
		int z = len - 1;
		double pace = leap ? 0 : unit((horizontal - .45) * 1.8) * unit((count - 26) * .06);
		// Match momentum while the feet can still supply horizontal force.
		// The current horizontal speed is the COM velocity while loading, pelvis otherwise.
		int push = z && weight > .001 && !leap;
		if (push) momentum(m, d);
		Input current = push ? d->subtree_linvel + 3 : d->qvel;
		double pull[2];
		// Project the future heading through a second stance. Ignore reversals near rest.
		int second = mju_min(2 * end, z);
		double omega = 0, forward = 0;
		if (second > end + 4) {
			double h = DT * (second - end), x = (q[second * Q] - q[end * Q]) / h,
			       y = (q[second * Q + 1] - q[end * Q + 1]) / h;
			double norm = (horizontal + .05) * (hypot(x, y) + .05);
			omega = (travel[0] * y - travel[1] * x) / (.5 * (duration + h) * norm);
			forward = (travel[0] * x + travel[1] * y) / norm;
		}
		double capacity = .64 * mu * 9.81;
		double turn = horizontal * fabs(omega);
		double margin = unit((capacity - turn) / capacity) * unit(2 * forward);
		K[31] += .17 * run * pace * margin;
		FOR (k, 2)
			pull[k] = blend(K[31] * travel[k], pace * clip(.84 * travel[k], 1.35), brake) +
			          .32 * clip(1.4 * (q[k] - d->qpos[k]), 1) - current[k];
		double demand = mju_norm(pull, 2), budget = .13 * 9.81 * mu;
		slip *= unit((demand - .4 * budget) * 4);
		weight = fmax(slip, fmax(run, load));
		int edit = z && weight > .001;
		double fraction = budget / fmax(budget, demand);
		FOR (k, 2)
			travel[k] = leap ? clip(.72 * current[k], 1.2)
			                 : current[k] + blend(clip(pull[k], K[32]), fraction * pull[k], slip);
		if (initial_len <= 11 && z && guard) len = mju_max(30, len);
		FOR (i, len) {
			int j = mju_min(i, z);
			double *x = target[i];
			mju_copy(x, q + j * Q, Q);
			mju_copy(*rot[i], r + 56 * j, 56);
			mju_copy(*body[i], p + 42 * j, 42);
			if (i > z) {
				// A decaying motion drifts by at most about 65 ms of the last observed velocity.
				double f = 1 - exp((z - i) * DT / .075);
				mj_integratePos(m, x, v + z * V, .0654 * f);
				mju_addToScl(*body[i], l + z * 42, .0654 * f, 42);
				FOR (k, 2)
					x[k] = blend(q[k], q[z * Q + k], (double)i / z);
				mju_copy3(body[i][0], x);
				FOR (b, 2) {
					double *foot = body[i][3 + 3 * b];
					double h = p[z * 42 + 11 + b * 9];
					foot[2] = blend(h, .073, f);
					// Transport the swing ankle with the pelvis after the visible reference.
					double free = unit((h - .076) / .083);
					FOR (k, 2)
						foot[k] += free * ((x[k] - q[z * Q + k]) - .0654 * f * v[z * V + k]);
				}
			}
			bound(m, x, NULL);
			if (!edit) continue;
			double reach = .627, knee = .67, toe = 0, lift = 0, load_leg = .7 * brake;
			if (leap) {
				double t = DT * abs(i - left), u = t - .26, h = unit(1 - u / .125), rise = unit((u - .125) / .19);
				reach = .515 + .155 * h * h + .12 * rise;
				lift = 4.905 * fmax(0, .26 * .26 - t * t) + .05 * h;
				knee = 1.62 - 1.26 * h - .9 * rise + .35 * unit(-u / .105);
				toe = .51 * unit(1 - fabs(u) / .092);
				load_leg = 1;
				mju_zero(x + 3, 19);
				x[3] = cos(mem[6]);
				x[6] = sin(mem[6]);
				x[22] = x[29] = .65 - 1.95 * unit((.42 - t) / .178) + 1.35 * unit((.215 - t) / .17);
			}
			// Blend toward the same symmetric stance during loading and landing.
			double R[9], leg[6] = {-.47 * knee, 0, 0, knee, fmax(-.77, toe - .53 * knee)};
			FOR (k, 12)
				x[7 + k] += load_leg * (leg[k % 6] - x[7 + k]);
			double rise = reach + lift - x[2];
			x[2] += load_leg * (leap ? rise : clip(rise, .08));
			FOR (k, 2) {
				double delta = weight * ((leap ? d->qpos : q)[k] + DT * i * travel[k] - x[k]);
				x[k] += delta;
				FOR (b, 14)
					body[i][b][k] += delta;
				x[k + 4] *= 1 - .48 * brake;
			}
			mju_normalize4(x + 3);
			mju_quat2Mat(R, x + 3);
			double split[3];
			mju_sub3(split, body[i][3], body[i][6]);
			FOR (b, 2) {
				int id = 3 + 3 * b, side = 1 - 2 * b;
				double *foot = body[i][id];
				FOR (k, 2) {
					double width = (leap ? .128 : .12) * R[3 * k + 1];
					width += clip(.29 * pace * (split[k] - 2 * width), .18);
					foot[k] += load * (x[k] + side * width - leap * .022 * R[3 * k] - foot[k]);
				}
				foot[2] -= run * K[33];
				foot[2] += load * (.073 + lift + .09 * pace * unit(4 * side * split[2]) - foot[2]);
				if (leap) mju_copy4(rot[i][id], x + 3);
			}
			mju_copy3(body[i][0], x);
		}
		if (edit || len > z + 1)
			FOR (i, len) {
				// Unused rows affect neither support nor the clipped stage goals.
				if (i > H + shift && i + 1 < len) continue;
				int lo = i ? i - 1 : 0, hi = mju_min(i + 1, len - 1);
				mj_differentiatePos(m, vel[i], DT * (hi - lo), target[lo], target[hi]);
				if (i > z)
					bound(m, target[i], vel[i]);
				else if (leap) {
					mju_copy(vel[i] + 22, v + i * V + 22, 15);
					vel[i][28] = vel[i][21];
				}
			}
		else
			mju_copy(*vel, v, V * len);
	}
	int ok = replay(m, d, sent, count, age + lag, stop_at);
	if (ok < 0) goto late;
	if (!ok) return -89;

	double drift[2] = {0}, response[2] = {0};
	_Static_assert((H + 2) * sizeof(Node) <= (700u << 10), "preview storage");
	Support support_at[51];
	if (settle) {
		// Feed the ordinary planner a stationary goal centered on the measured feet.
		mj_kinematics(m, d);
		static const double stance[][13] = {
		    {.566903, .94144517, .33716611, -1.48, 1.11, -.31781, .16, .92, -.27, .185},
		    {.55115, .99362269, .11275618, -1.04, 1.23, -.416, .06, -1.09, -.27, .185}};
		Input a = stance[hold || front];
		double *pose = target[0], save[Q], center[2];
		mju_copy(save, d->qpos, Q);
		FOR (k, 2)
			center[k] = .5 * (d->xpos[21 + k] + d->xpos[42 + k]);
		pose[0] = pose[1] = 0;
		pose[2] = a[0];
		mju_mulQuat(pose + 3, (double[]){cos(mem[1]), 0, 0, sin(mem[1])}, (double[]){a[1], 0, a[2], 0});
		symmetric(pose + 7, a + 3);
		if (hold) pose[22] = pose[29] = pose[25] = pose[32] = -.64;
		mju_copy(d->qpos, pose, Q);
		mj_kinematics(m, d);
		FOR (k, 2)
			pose[k] = center[k] - .5 * (d->xpos[21 + k] + d->xpos[42 + k]);
		FOR (b, 2) {
			int f = 3 + 3 * b, id = 7 + 7 * b;
			mju_copy3(body[0][f], d->xpos + 3 * id);
			mju_addTo(body[0][f], pose, 2);
			mju_copy4(rot[0][f], d->xquat + 4 * id);
		}
		mju_copy(d->qpos, save, Q);
		len = 1;
		mju_zero(vel[0], V);
	} else
		support(body, rot, vel, air, support_at, len);
	// Build only the goals that the forward sweep actually reaches.
	double danger = 0;
	// Limit tangential force at the estimated grip with a small allowance near slip.
	double grip = blend(K[27], mu, K[38]);
	if (guard && low < .10) grip = fmin(grip, 1.075 * mu);
	int sub = 4, horizon = wheel ? 20 : front ? 10 : 16;
	if (guard && low_support(body[0], rot[0]) > .12) horizon = 19;
	int warm = count && (event < handover || event > handover + 1) ? mem[2] - 1 : 0;
	double dt = m->opt.timestep, relax = 0;
	FOR (i, horizon + 1) {
		Node *n = plan + i;
		int step = i + shift, t = mju_min(step, len - 1);
		Ref goal = {.q = target[t], .v = vel[t], .p = body[t], .r = rot[t], .guard = guard, .wheel = wheel};
		if (settle)
			goal.locked[0] = goal.locked[1] = .5;
		else if (wheel && goal.p[7][2] < .78) {
			goal.low = .5;
			mju_copy(goal.drift, drift, 2);
		} else {
			double floor = goal.low = low_support(goal.p, goal.r);
			if (floor < 1 && t < len - 1) {
				Support a = support_at[t];
				goal.gamma = a.gamma;
				goal.gain = K[14] * (1 - floor) * (1 - K[34] * run);
				FOR (k, 2) {
					goal.icp[k] = a.point[k];
					double plant = unit((.20 - goal.p[3 + 3 * k][2]) * 9);
					goal.locked[k] = blend(a.locked[k], plant, .32 * run);
				}
			}
			FOR (k, 2) {
				goal.drift[k] = drift[k] - response[k] * floor;
				// Carry the last pose forward, retaining the last support.
				if (step >= len) {
					goal.drift[k] += .5 * DT * (step - t) * (vel[t][k] + vel[len / 2][k]);
					if (t) goal.locked[k] = .65 * support_at[t - 1].weight[k];
				}
			}
		}
		if (!i) {
			// Slow support motion tolerates a coarser step.
			sub = goal.low > .35 ? 2 : 4;
			relax = .68 + .18 * goal.low;
			m->opt.timestep = DT / sub;
		}
		goal.prev = i ? n[-1].u : count ? sent + 31 * (count - 1) : NULL;
		Node *prev = i < warm ? n + 1 : NULL;
		row x = {0};
		if (prev) error(m, x, prev->q, prev->v, d->qpos, d->qvel);
		mju_copy(n->q, d->qpos, Q);
		mju_copy(n->v, d->qvel, V);
		FOR (j, U) {
			double u0 = goal.q[7 + j] - VBIAS(j) / KP(j) * goal.v[6 + j];
			n->desired[j] = u0;
			if (!prev) n->u[j] = u0;
			if (prev) {
				float z = relax * prev->F[j][B];
				FOR (k, B)
					z += x[k] * prev->F[j][k];
				double max = j < 12 ? K[25] : j == 12 ? .9 : j < 15 ? .24 : wheel ? 1.71 : .72;
				n->u[j] = u0 + clip(prev->u[j] - u0 + clip(z, K[24]), max);
			}
		}
		if (cpu() > stop_at) goto late;
		int exact = !i || (wheel && i == 1);
		if (i < horizon && !advance(m, d, n, K, exact, wheel, grip, i % 5 == 0)) {
			if (!i || exact) goto failed;
			horizon = i;
		}
		if (i == horizon) {
			geometry(m, d);
			mj_jacSubtreeCom(m, d, *n->J, 1);
			mj_angmomMat(m, d, *n->L, 1);
		}
		// The first stage already has the pelvis and momentum maps at command arrival.
		if (!i && !settle)
			FOR (k, 2) {
				double dx = n->q[k] - goal.q[k], speed = 0;
				FOR (j, V)
					speed += (n->J[k][j] + (1 - 2 * k) * n->L[1 - k][j] / K[16]) * (n->v[j] - goal.v[j]);
				double reach = clip(dx, K[17]), kick = K[18] * speed - reach;
				response[k] = kick + clip(dx, guard ? .22 : .15);
				drift[k] = dx + kick + .72 * slip * reach +
				           mem[4] * unit((24 - count) / 12.) * (reach + clip(.18 * speed, .18));
			}
		if (i) {
			// Calculate each body map once at stage entry, including both ankle maps.
			double align[4], inv[4];
			if (goal.low) {
				mju_negQuat(inv, goal.r[0]);
				mju_mulQuat(align, d->xquat + 4, inv);
			}
			if (goal.low && guard) {
				// Gravity expressed in the torso frame constrains pitch
				// and roll even as limbs slide across the ground.
				double target[9], J[3][V];
				mju_quat2Mat(target, goal.r[7]);
				mj_jacBody(m, d, NULL, *J, 18);
				goal.tilt = tilt[i];
				FOR (k, 3) {
					Input a = d->xmat + 162 + k;
					FOR (j, 21) tilt[i][k][j] = a[3] * J[0][j] - a[0] * J[1][j];
					tilt[i][k][B] = a[6] - target[k+6];
				}
			}
			const int slot[] = {3, 6, 2, 5, 8, 9, 10, 11, 12, 13};
			const int index[] = {7, 14, 5, 12, 20, 22, 25, 27, 29, 32};
			FOR (b, goal.low ? 10 : 2) {
				int id = index[b], a = slot[b];
				Input point = d->xpos + 3 * id;
				double j[6][V], e[6], ang[3];
				mj_jacBody(m, d, *j, b < 2 ? j[3] : NULL, id);
				if (b < 2) {
					mju_sub3(e, point, goal.p[a]);
					mju_subFrom(e, goal.drift, 2);
					mju_subQuat(ang, d->xquat + 4 * id, goal.r[a]);
					mju_mulMatVec3(e + 3, d->xmat + 9 * id, ang);
					FOR (k, 6) {
						FOR (axis, 18)
							n->feet[b][k][axis] = j[k][axis];
						n->feet[b][k][B] = e[k];
					}
				}
				if (goal.low) {
					mju_sub3(ang, goal.p[a], goal.p[0]);
					mju_rotVecQuat(e, ang, align);
					FOR (k, 3) {
						float *marker = n->marker[b][k];
						RANGE (axis, 6, V)
							marker[axis] = j[k][axis];
						marker[B] = point[k] - d->xpos[3 + k] - e[k];
					}
				}
			}
		}
		mju_subFrom(goal.icp, d->subtree_com + 3, 2);
		// Limit changes of motor target when the predicted torso motion
		// and recent corrections indicate loss of support.
		if (i == 5 && guard && view[0].low < .15) {
			double tilt = fabs(d->xmat[170] - up(goal.r[7])), drop = goal.p[7][2] - d->xpos[56];
			danger = unit((fmax(3.2 * tilt, 10 * drop) - .34) * 2.6) * unit((mem[25] - .075) * 16);
		}
		view[i] = goal;
		if (exact)
			FOR (k, sub - 1) {
				if (cpu() > stop_at) goto late;
				if (!tick(m, d)) goto failed;
			}
	}
	K[24] *= 1 - .58 * danger;
	K[39] += .4 * danger;
	mem[2] = horizon;
	_Alignas(64) row P[N];
	for (int i = horizon; i >= 0; i--) {
		if (cpu() > stop_at) goto late;
		int sample = (i + 2) / 5 * 5;
		if (sample > horizon || i == horizon) sample = horizon;
		if (!backward(m, plan + i, plan + sample, view[i], P, i == horizon, i, K)) goto failed;
	}
	m->opt.timestep = dt;
	FOR (j, U) {
		double u = plan->u[j] + clip(relax * plan->F[j][B], K[24]);
		if (count) {
			double old = view[0].prev[j];
			// On broad support, center the command between the adjacent targets.
			double delta = clip(old - u, .5);
			double next = plan[1].u[j] + (horizon > 1 ? clip(relax * plan[1].F[j][B], K[24]) : 0);
			double rho = (j < 12 ? K[22] : K[23]) + .10 * view[0].low + .25 * brake;
			if (guard && view[0].low < .15) rho *= 1 - *mode;
			double w = guard ? unit((view[0].low - .1) * 1.25) : 0;
			u += rho * delta + w * ((.29 - rho) * delta + .31 * clip(next - u, .5));
			if (event >= handover && event <= 44) u += .54 * clip(old - u, CAP(j) / KP(j));
		}
		// Brake before a projected joint stop at command arrival.
		double v0 = plan->v[j + 6], v1 = plan[1].v[j + 6], speed = .7 * v0 + .3 * v1;
		double z = blend(plan->q[j + 7] + .023 * v0, plan[1].q[j + 7] + .012 * v1, .36);
		u -= clip(5 * stop(m, j, z, .5, .019), .37);
		u -= .04 * clip(excess(speed, j, .85), 5);
		// Keep ankle travel for impact on a backward landing.
		if (!front && event >= 10 && event <= 12 && (j == 4 || j == 10)) u = fmin(.4, u + .52);
		out[j] = u;
	}
	double delta[U];
	mju_sub(delta, out, plan->u, U);
	mem[25] = guard ? .68 * mem[25] + .32 * mju_norm(delta, U) / sqrt(U) : 0;
	return -1;
late:
	m->opt.timestep = .005;
	mem[2] = 0;
	return -90;
failed:
	m->opt.timestep = dt;
	return -89;
}
