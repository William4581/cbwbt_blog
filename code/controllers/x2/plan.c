#include <math.h>
#include <mujoco/mujoco.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>

#include "terrain.h"

// Boxes near the robot, read from the model at every command, and whether any is within reach.
static Terrain world;
static int reach;
// Terrain constants, fitted in simulation. CBWBT_TUNE="i=value,..." overrides single entries for experiments.
// 0 position error the planner may be asked to close near a box, m
static double T[32] = {.078};
static void tune(void) {
	static int done;
	if (done++) return;
	const char *e = getenv("CBWBT_TUNE");
	while (e && *e) {
		char *end;
		long i = strtol(e, &end, 10);
		if (*end != '=' || i < 0 || i >= 32) break;
		T[i] = strtod(end + 1, &end);
		e = *end == ',' ? end + 1 : end;
	}
}
// Contact shape of a wrist, read from the model: its radius and how far its far end lies from the wrist joint.
static double hand_radius = .035, hand_reach = .145;
static double ground(const double *p) { return world.n ? terrain_height(&world, p[0], p[1], 0) : 0; }
// Height of a point above what it can rest on.
static double above(const double *p) { return world.n ? p[2] - terrain_below(&world, p[0], p[1], p[2], .06) : p[2]; }

// X2 whole-body tracking. All storage and prediction use MuJoCo joint order.
// Gains for ordinary and fast locomotion, fitted in simulation.
// 0..7 pose and rate, 8..10 foot, 11..18 balance and drift, 19..25 input, 26..30 contact,
// 31..36 running, 37..40 shear, friction, slew and saturation.
static const double fast_gain[] = {47.836, 2391.5, 172.6, 20.361, 146.04, 45.33, .0085857, .010517, 340.52, 525.99,
    2.6574, 7409.5, 420.71, .97247, 1.2838, .31197, 15.0, .121417, .1045, 9.8865, .079056, 1.4786, .1799, .15183,
    .33399, 1.38, 513.28, .44948, 300.0, 35.805, .00039096, .58357, .72696, .087516, .77928, 1.0036, .95996, .5491,
    .49042, .10529, .12595};
static const double reference_gain[] = {73.81, 2287.9, 141.46, 18.993, 198.63, 57.198, .004781, .0051869, 551.16,
    331.03, 2.9234, 11993.0, 848.75, 1.1, 1.0883, .31342, 15.501, .078407, .09411, 5.2144, .1078, 1.4069, .17516,
    .14583, .47069, 1.38, 830.79, .58339, 364.14, 35.712, .001268, .8, .55, .05, .75, 1.2, .85, .46, .28, .045,
    .2};
static double cpu(void) {
	struct timespec t;
	clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
	return t.tv_sec + t.tv_nsec * 1e-9;
}

// Row layout: q and v tangent errors, constant B, actions starting at X.
#define V 37
#define Q 38
#define U 29
#define X (2 * V + 1)
#define B (X - 1)
#define N 104
#define H 20
#define DT .02
// Flat MuJoCo state arrays. Body positions use three entries and rotations nine.
#define POSE d->qpos
#define RATE d->qvel
#define BODY_POS d->xpos
#define BODY_ROT d->xmat
#define WARM_ACCEL d->qacc_warmstart

// Nominal servo parameters. The velocity coefficient has its actuator sign.
#define KP(j) m->actuator_gainprm[10 * (j)]
#define VBIAS(j) m->actuator_biasprm[10 * (j) + 2]
#define CAP(j) m->actuator_forcerange[2 * (j) + 1]
#define RANGE(i, start, stop) for (int i = (start); i < (stop); i++)
#define DOWN(i, start, stop) for (int i = (start); i >= (stop); i--)
#define FOR(i, n) RANGE (i, 0, n)
#define XY(k) FOR (k, 2)
#define DOF(i) FOR (i, V)
#define JOINT(i) RANGE (i, 6, V)
#define CHAIN(j, start, stop) for (int j = (start); j >= (stop); j = m->dof_parentid[j])
#define ANCESTOR(j, i) CHAIN (j, m->dof_parentid[i], 0)

typedef double Tangent[V], Vec3[3], Pair[2];

typedef const double *Input;

typedef float row[N];
typedef struct {
	double q[Q], v[V], u[31], desired[U];
	_Alignas(32) row gain[U], F[V], feet[2][6];
	Tangent J[3], L[3];
} Node;
typedef struct {
	const double (*q)[Q], (*v)[V], (*p)[14][3], (*r)[14][4], (*l)[14][3];
	Input prev;
	double air, guard, low, icp[2], locked[2], drift[2], gamma, gain;
} Ref;
typedef struct {
	double weight[2], point[2], locked[2], gamma;
} Support;

static double unit(double x) { return fmin(1, fmax(0, x)); }

static void geometry(const mjModel *m, mjData *d) {
	mj_kinematics(m, d);
	mj_comPos(m, d);
}
static void momentum(const mjModel *m, mjData *d) {
	geometry(m, d);
	mj_comVel(m, d);
	mj_subtreeVel(m, d);
}

static double up(Input r) { return 1 - 2 * (r[29] * r[29] + r[30] * r[30]); }

static void support(const Ref *r, Support *s, int len) {
	// Back up support through flight. A foot keeps its share until it moves.
	int last = len - 1;
	double a = .26;
	XY (k) {
		s[last].point[k] = r->p[last][0][k] + a * r->l[last][0][k];
		s[last].locked[k] = 0;
	}
	DOWN (i, last - 1, 0) {
		double w[2], loc[2][2], sum = 0;
		FOR (b, 2) {
			int foot = 3 + 3 * b;
			Input f = r->p[i][foot], q = r->r[i][foot];
			w[b] = exp(-fmax(above(f) - .09, 0) / .035 - mju_norm3(r->l[i][foot]) / .43);
			sum += w[b];
			loc[b][0] = f[0] + .030 * (1 - 2 * (q[2] * q[2] + q[3] * q[3]));
			loc[b][1] = f[1] + .060 * (q[0] * q[3] + q[1] * q[2]);
		}
		// Estimate the reference load through the vertical pelvis acceleration.
		int d = mju_min(4, mju_min(i, len - i - 1));
		double z = r->p[i][0][2], g = 9.81;
		if (d >= 2) g += (r->p[i + d][0][2] + r->p[i - d][0][2] - 2 * z) / (.0004 * d * d);
		double h = fmin(above(r->p[i][3]), above(r->p[i][6]));
		g = fmin(36., fmax(0., g)) * unit((.22 - h) / .08);
		double b = 1 / (1 + DT * a * (g / .67));
		a = (a + DT) * b;
		s[i].gamma = .26 + r->air * (a - .26);
		double alpha = .074 + r->air * (1 - b - .074);
		XY (k) {
			int foot = 3 + 3 * k;
			double step = mju_dist3(r->p[i][foot], r->p[i + 1][foot]);
			double x = sum > .08 ? (w[0] * loc[0][k] + w[1] * loc[1][k]) / sum : r->p[i][0][k];
			s[i].weight[k] = w[k] / fmax(.08, sum);
			s[i].point[k] = alpha * x + (1 - alpha) * s[i + 1].point[k];
			s[i].locked[k] = alpha * s[i].weight[k] + (1 - alpha) * s[i + 1].locked[k] * exp(-step / .09);
		}
	}
}

static double low_support(const Ref *r, int t) {
	// Reduce upright balance feedback at knee and hand support.
	// On terrain the pelvis is measured from the highest surface that carries a hand, a knee or a foot.
	double base = above(r->p[t][0]), knee = fmin(above(r->p[t][2]), above(r->p[t][5]));
	double height = base;
	FOR (b, 2) {
		int a = 10 + 3 * b;
		Input q = r->r[t][a];
		double drop = hand_radius + hand_reach * fmax(0., 1 - 2 * (q[1] * q[1] + q[2] * q[2]));
		Vec3 palm = {r->p[t][a][0], r->p[t][a][1], r->p[t][a][2] - drop};
		double hand = above(palm);
		height = fmin(height, .20 + hand);
		if (world.n && hand < .06) base = fmin(base, r->p[t][0][2] - (palm[2] - hand));
	}
	double hands = fmin((.38 - height) / .12, (.56 - base) / .12);
	double knees = fmin(.82, (.19 - knee) / .11);
	return unit(fmax(fmin(hands, 1.44 - base * 1.65), knees));
}

static double clip(double x, double a) { return fmax(-a, fmin(x, a)); }
static void add(float *restrict a, float k, const float *restrict b) {
	FOR (i, N) a[i] += k * b[i];
}
static void cost(row *P, const float *j, float w, int width) {
	FOR (i, width)
		if (j[i]) add(P[i], w * j[i], j);
}
static void error(const mjModel *m, float *x, Input q, Input v, Input q1, Input v1) {
	Tangent t;
	mj_differentiatePos(m, t, 1, q, q1);
	DOF (i) x[i] = t[i], x[V + i] = v1[i] - v[i];
}

// Factor the joint tree from its leaves. Every contact loads only its ancestors.
// The final factors also solve the responses to changes in sliding friction.
static inline __attribute__((always_inline)) void solve(
    const mjModel *m, Tangent D[V], double *restrict rhs, double *restrict x, int factor) {
	DOWN (i, V - 1, 0) {
		if (factor) D[i][i] = 1 / fmax(1e-10, D[i][i]);
		x[i] = rhs[i] * D[i][i];
		ANCESTOR (j, i) {
			if (factor) {
				double a = D[i][j] * D[i][i];
				FOR (k, j + 1) D[j][k] -= a * D[i][k];
				D[i][j] = a;
			}
			rhs[j] -= D[i][j] * rhs[i];
		}
	}
	DOF (i)
		ANCESTOR (j, i) x[i] -= D[i][j] * x[j];
}

// X2 joint speed limits in radians per second.
static const double rated[31] = {11.936, 11.936, 11.936, 11.936, 13.087, 15.077, 11.936, 11.936, 11.936, 11.936,
    13.087, 15.077, 11.936, 13.088, 13.088, 13.088, 13.088, 15.077, 15.077, 15.077, 4.188, 4.188, 13.088, 13.088,
    15.077, 15.077, 15.077, 4.188, 4.188, 6.019, 6.28};

// The accelerating torque tapers over the last tenth of rated speed.
void linearize(mjModel *m, mjData *d, double *a, double *b) {
	double *f = m->actuator_forcerange, full[62];
	mju_copy(full, f, 62);
	FOR (i, 31) {
		double s = RATE[6 + i] / rated[i];
		f[2 * i] *= unit(10 * (1 + s));
		f[2 * i + 1] *= unit(10 * (1 - s));
	}
	if (a) mjd_transitionFD(m, d, 1e-6, 0, a, b, NULL, NULL);
	mj_step(m, d);
	mju_copy(f, full, 62);
}
static void tick(mjModel *m, mjData *d) { linearize(m, d, NULL, NULL); }

static void advance(mjModel *m, mjData *d, Node *n, Input K, int exact, int wheel, double mu) {
	row *F = n->F;
	memset(F, 0, sizeof(n->F));
	if (exact) {
		// Implicitfast leaves the start-of-step geometry, inertia and bias
		// available until the next step. Reuse them for costs and derivatives.
		mju_copy(d->ctrl, n->u, 31);
		mju_zero(WARM_ACCEL, V);
		tick(m, d);
	} else {
		geometry(m, d);
		mj_comVel(m, d);
		mj_makeM(m, d);
	}
	Tangent M[V], C, D[V], drive, x;
	mj_fullM(m, d, *M);
	// The floating-base rows map velocity to linear and angular momentum.
	// Rotate the latter to world axes and shift its origin to the center of mass.
	double arm[3];
	mju_sub3(arm, BODY_POS + 3, d->subtree_com + 3);
	mju_scl(*n->J, *M, 1 / m->body_subtreemass[1], 2 * V);
	mju_mulMatMat(*n->L, BODY_ROT + 9, M[3], 2, 3, V);
	DOF (i) {
		n->L[0][i] += arm[1] * M[2][i] - arm[2] * M[1][i];
		n->L[1][i] += arm[2] * M[0][i] - arm[0] * M[2][i];
	}
	if (exact)
		mju_copy(C, d->qfrc_bias, V);
	else
		mj_rne(m, d, 0, C);
	mju_copy(x, n->v, V);
	mju_mulMatVec(drive, *M, x, V, V);
	DOF (i) {
		DOF (j) F[i][V + j] = M[i][j];
		drive[i] -= DT * C[i];
		if (i < 6) continue;
		double *bounds = m->jnt_range + 2 * (i - 5);
		double a = n->q[i + 1] + DT * .6 * n->v[i], gap = a - fmax(bounds[0], fmin(a, bounds[1]));
		if (gap) {
			double k = i <= 17 ? 1.2 : .5;
			M[i][i] += k;
			drive[i] += k * (.6 * n->v[i] - gap / DT);
			F[i][i] -= k / DT;
		}
	}
	// Four toe/heel samples per foot, up to two samples per other capsule.
	Tangent J[64][3];
	Vec3 point[64];
	Tangent shear[64];
	Pair force[V] = {0};
	double gap[64];
	int sliding[64], ids[64], level[64], count = 0;
	// Express a contact Jacobian in its own frame: two tangents, then the normal. Level ground keeps world axes.
	void frame(int c, const double *normal) {
		level[c] = normal[2] > .999;
		if (level[c]) return;
		Vec3 a, b, up = {0, 0, 1}, x = {1, 0, 0};
		mju_cross(a, fabs(normal[2]) < .9 ? up : x, normal);
		mju_normalize3(a);
		mju_cross(b, normal, a);
		DOF (i) {
			double v[3] = {J[c][0][i], J[c][1][i], J[c][2][i]};
			J[c][0][i] = mju_dot3(a, v);
			J[c][1][i] = mju_dot3(b, v);
			J[c][2][i] = mju_dot3(normal, v);
		}
	}
	FOR (side, 2)
		FOR (c, 4) {
			int id = 7 + 7 * side;
			double *pt = point[count];
			Vec3 normal = {0, 0, 1};
			mju_mulMatVec3(pt, BODY_ROT + 9 * id, (double[3]){c % 2 ? .13 : -.055, c < 2 ? .044 : -.044, -.073});
			mju_addTo3(pt, BODY_POS + 3 * id);
			gap[count] = world.n ? terrain_sdf(&world, pt, normal) : pt[2];
			if (gap[count] > .1) continue;
			mj_jac(m, d, *J[count], NULL, pt, id);
			frame(count, normal);
			ids[count++] = id;
		}
	int nfoot = count;
	// Ground close to either cap of a limb can supply friction and a normal force.
	if (n->q[2] - ground(n->q) < .61 || wheel || reach)
		RANGE (g, 1, m->ngeom) {
			int id = m->geom_bodyid[g];
			if (!id || id == 7 || id == 14 || !m->geom_contype[g]) continue;
			Vec3 center, normal = {0, 0, 1};
			double axis[9];
			double r = m->geom_size[3 * g], h = m->geom_size[3 * g + 1];
			mj_local2Global(d, center, axis, m->geom_pos + 3 * g, m->geom_quat + 4 * g, id, 0);
			if ((world.n ? terrain_sdf(&world, center, normal) : center[2]) - r - h > .045) continue;
			FOR (a, (h > 0 ? 2 : 1)) {
				if (count == 64) break;
				double *pt = point[count];
				FOR (k, 3) pt[k] = center[k] + (a ? h : -h) * axis[3 * k + 2];
				gap[count] = (world.n ? terrain_sdf(&world, pt, normal) : pt[2]) - r;
				if (gap[count] > .045) continue;
				mju_addToScl3(pt, normal, -r);
				mj_jac(m, d, *J[count], NULL, pt, id);
				frame(count, normal);
				ids[count++] = id;
			}
		}
	Tangent f, damp, cap, ratio, spring, drag;
	JOINT (i) {
		int j = i - 6;
		double kp = spring[i] = DT * KP(j), kd = -DT * VBIAS(j);
		drag[i] = .35 * kd + .004 * kp;
		f[i] = kp * (n->u[j] - n->q[i + 1]) - drag[i] * n->v[i];
		damp[i] = .65 * kd + .004 * kp;
		cap[i] = DT * CAP(j);
		if (f[i] * n->v[i] > 0) cap[i] *= unit(10 * (1 - fabs(n->v[i]) / rated[j]));
	}
	int free_last = 0;
	RANGE (iter, n->q[2] - ground(n->q) < .33, 5) {
		int free_now = !count;
		JOINT (i) {
			ratio[i] = fmin(1., cap[i] / (fabs(f[i] - damp[i] * x[i]) + 1e-6));
			free_now &= ratio[i] == 1;
		}
		// In free flight with unchanged, unsaturated drives D and rhs repeat.
		if (free_now && free_last) break;
		free_last = free_now;
		Tangent rhs;
		mju_copy(rhs, drive, V);
		memcpy(D, M, sizeof(M));
		JOINT (i) {
			D[i][i] += ratio[i] * damp[i];
			rhs[i] += ratio[i] * f[i];
		}
		FOR (c, count) {
			Vec3 vel;
			mju_mulMatVec(vel, *J[c], x, 3, V);
			double cs = c < nfoot ? K[28] : fmin(1350., 220. / m->body_invweight0[2 * ids[c]]);
			double rate = c < nfoot ? K[29] : 26;
			// Smoothed unilateral normal force and slip-dependent friction.
			double y = vel[2] + rate * gap[c], e = sqrt(y * y + K[30]);
			double normal = cs * (e - y), k = cs * (1 - y / e);
			double t = fmin(K[26], (c < nfoot ? K[27] + K[38] * (mu - K[27]) : .74) * normal /
			                           sqrt(.0001 + vel[0] * vel[0] + vel[1] * vel[1]));
			Tangent *j = J[c];
			if (iter == 4) {
				// The slope of slipping friction follows the normal load.
				sliding[c] = t < K[26] && normal > 1;
				if (sliding[c])
					DOF (i) shear[c][i] = DT * K[37] * t * k / normal * (j[0][i] * vel[0] + j[1][i] * vel[1]);
			}
			int last = c < nfoot ? 18 : V;
			CHAIN (i, m->body_dofadr[ids[c]] + m->body_dofnum[ids[c]] - 1, 0) {
				double a = DT * t * j[0][i], h = DT * t * j[1][i], z = DT * k * j[2][i];
				rhs[i] += DT * j[2][i] * (normal + k * vel[2]);
				int width = i + 4 <= last ? 4 * (1 + i / 4) : last;
				FOR (l, width) D[i][l] += a * j[0][l] + h * j[1][l] + z * j[2][l];
				if (iter == 4) {
					if (level[c]) XY (l) force[i][l] += DT * normal * j[l][i];
					if (sliding[c]) z -= shear[c][i];
					FOR (l, last) F[i][l] -= rate * z * j[2][l];
				}
			}
		}
		solve(m, D, rhs, x, 1);
	}
	if (!exact) {
		mju_copy(RATE, x, V);
		mj_integratePos(m, POSE, x, DT);
	}

	JOINT (i) {
		int j = i - 6;
		double gain = ratio[i] * (1. - K[40] * (1. - ratio[i]));
		F[i][V + i] -= gain * drag[i];
		F[i][i] -= gain * spring[i];
		if (j < U) F[i][X + j] = gain * spring[i];
	}
	// Combine vertical contact and gravity loads before taking their joint derivatives.
	RANGE (b, 3, V) {
		// The translational mass rows already contain the mass-weighted COM Jacobian.
		XY (l) force[b][l] -= 9.81 * DT * M[l][b];
		CHAIN (a, b, 3) {
			double k = d->cdof[6 * a] * force[b][1] - d->cdof[6 * a + 1] * force[b][0];
			F[a][b] += k;
			if (a != b) F[b][a] += k;
		}
	}
	DOWN (i, V - 1, 0) {
		ANCESTOR (j, i) add(F[j], -D[i][j], F[i]);
		float s = D[i][i];
		FOR (j, N) F[i][j] *= s;
	}
	DOF (i)
		ANCESTOR (j, i) add(F[i], -D[i][j], F[j]);
	// Apply an additional rank-one inverse for each sliding contact.
	FOR (c, count)
		if (sliding[c]) {
			row vz = {0};
			Tangent y;
			DOF (i)
				if (J[c][2][i]) add(vz, J[c][2][i], F[i]);
			solve(m, D, shear[c], y, 0);
			double lambda = fmax(.5, 1. - mju_dot(y, J[c][2], V));
			DOF (i) add(F[i], y[i] / lambda, vz);
		}
}
// Accumulate a 104-float row in 13 vectors, avoiding a load and store
// of the working row for each degree of freedom of the dynamics.
typedef float lanes __attribute__((vector_size(32), aligned(1), may_alias));
static inline __attribute__((always_inline)) void product(
    row dest, const float *coeff, row *source, row *cols, int col, const float *init) {
	_Static_assert(V == 37 && B == 74 && N == 104, "packed dimensions");
	lanes x[N / 8] = {0};
	if (init) {
		FOR (k, 5) x[k] = ((const lanes *)init)[k];
		x[4][5] = x[4][6] = x[4][7] = 0;
		x[9][2] = init[B];
	} else if (col < V)
		memcpy(x, dest, sizeof(row));
	DOF (i) {
		float a = cols ? cols[i][col] : coeff[i];
		const lanes *b = __builtin_assume_aligned(source[i], 32);
		FOR (k, N / 8) x[k] += a * b[k];
	}
	memcpy(dest, x, sizeof(row));
}
// One Riccati stage. P holds the value Hessian and gradient.
// Work in float for the dense updates and double for the simulated trajectory.
static void backward(const mjModel *m, mjData *d, Node *n, Ref ref, int t, row *P, int last, int first, Input K) {
	row *F = n->F;
	double low = ref.low;
	_Alignas(64) row G[V];

	if (!last) {
		// Pull back the future quadratic under q' = q + dt v'.
		// Reuse each consumed value row for the next stage.
		FOR (i, B) {
			float cf[V];
			DOF (j) cf[j] = P[i][j + V] + DT * P[i][j];
			product(i < V ? P[i] : G[i - V], cf, F, NULL, 0, P[i]);
		}
		DOF (i) add(G[i], DT, P[i]);
		// Free horizontal translation has zero dynamic derivative.
		RANGE (i, first ? X : 2, N)
			if (i != B) product(P[i], NULL, G, F, i, NULL);
		FOR (i, U) {
			int k = i + X;
			// Penalize distance from a damping-compensated command in motor
			// effort units. Additional diagonal curvature damps the update.
			float w = KP(i) / CAP(i);
			w = fminf(2.65, w);
			if (ref.prev) {
				double beta = (first ? 1.75 : 1.) * (low + K[39] * (1. - low)) * (22 * w * w + 1.8);
				P[k][k] += beta;
				P[k][B] += beta * (n->u[i] - ref.prev[i]);
			}
			double penalty = (K[19] * w * w + K[20]) * (1 + 1.2 * low);
			P[k][k] += K[21] * penalty;
			P[k][B] += penalty * (n->u[i] - n->desired[i]);
		}
		// Pivot the control block, then substitute its feedback into the value.
		DOWN (k, N - 1, X) {
			float inv = -1 / P[k][k];
			FOR (i, N) P[k][i] *= inv;
			RANGE (i, X, k) add(P[i], P[i][k], P[k]);
		}
		FOR (i, U + (first ? 0 : B)) {
			float *a = P[i < U ? X + i : i - U];
			int end = i < U ? i : U;
			lanes z[10];
			memcpy(z, a, sizeof(z));
			FOR (j, end) {
				const lanes *b = (const lanes *)n->gain[j];
				FOR (k, 10) z[k] += a[X + j] * b[k];
			}
			memcpy(i < U ? n->gain[i] : a, z, sizeof(z));
		}
	} else
		memset(P, 0, B * sizeof(row));
	if (first) return;
	row x = {0};
	error(m, x, ref.q[t], ref.v[t], n->q, n->v);
	XY (k) x[k] -= ref.drift[k];
	FOR (i, B) {
		int j = i % V;
		float w = j < 2    ? K[0] * (1 + 9 * low)
		          : j < 3  ? K[1]
		          : j < 6  ? K[2] * (1 + 4.0 * low)
		          : j < 18 ? K[3] * (1 + 1.8 * low)
		          : j < 21 ? K[4] * (1 + 1.5 * low)
		                   : K[5] * (1 + 3 * low);
		if (i >= V) w *= j < 6 ? K[6] : K[7];
		P[i][i] += w;
		P[i][B] += x[i] * w;
	}
	if (low > 0) {
		mju_copy(POSE, n->q, Q);
		geometry(m, d);

		// Compare limb positions after aligning both pelvis frames.
		// The six floating-base derivatives cancel in that frame.
		double rot[4], inv[4];
		mju_negQuat(inv, ref.r[t][0]);
		mju_mulQuat(rot, d->xquat + 4, inv);
		const int tracked[] = {0, 0, 5, 7, 0, 12, 14, 0, 20, 22, 25, 27, 29, 32};
		FOR (b, 14)
			if (tracked[b]) {
				int id = tracked[b];
				Tangent j[3];
				Vec3 lever, goal;
				mju_sub3(lever, ref.p[t][b], ref.p[t][0]);
				mju_rotVecQuat(goal, lever, rot);
				mj_jacBody(m, d, *j, NULL, id);
				FOR (k, 3) {
					row a = {0};
					JOINT (i) a[i] = j[k][i];
					a[B] = BODY_POS[3 * id + k] - BODY_POS[3 + k] - goal[k];
					cost(P, a, low * 300, V);
				}
			}
	}
	// Penalize predicted joint travel before it reaches the mechanical stop.
	RANGE (i, 6, U + 6) {
		double *a = m->jnt_range + 2 * (i - 5);
		double lead = 0.024 * (1 - low);
		double z = n->q[i + 1] + lead * n->v[i] - .5 * (a[0] + a[1]);
		double gap = z - clip(z, (0.48 + (.436 - 0.48) * low) * (a[1] - a[0]));
		if (gap) {
			row r = {0};
			r[i] = 1;
			r[i + V] = lead;
			r[B] = gap;
			cost(P, r, 1400 + (180 - 1400) * low, B);
		}
	}
	FOR (b, 2)
		FOR (k, 6) cost(P, n->feet[b][k], k >= 3 ? K[10] : K[k == 2 ? 8 : 9] * (1 - .62 * low), 18);
	// Project the two foot errors onto the reference separation. Common drift cancels.
	if (ref.guard && low < .10) {
		Vec3 v;
		mju_sub3(v, ref.p[t][3], ref.p[t][6]);
		double distance = mju_normalize3(v), gap = fmin(.165, .9 * distance);
		row j = {0};
		j[B] = gap - distance;
		FOR (k, 3) {
			add(j, v[k], n->feet[1][k]);
			add(j, -v[k], n->feet[0][k]);
		}
		if (j[B] > 0 && gap >= .06) cost(P, j, 6800, 18);
	}
	// Approximate horizontal capture error including angular momentum
	// around the center of mass. Increase its weight at the horizon.
	Tangent *J = n->J, *L = n->L;
	XY (k) {
		row j = {0};
		// Share the current tangent map between capture feedback and reference momentum.
		double base = ref.icp[k] + ref.drift[k];
		DOF (i) {
			double spin = (1 - 2 * k) * L[1 - k][i];
			base += J[k][i] * x[i] - ref.gamma * (J[k][i] + spin / 30) * ref.v[t][i];
			j[i] = J[k][i];
			j[i + V] = K[15] * (J[k][i] + spin / K[16]);
			j[B] += j[i] * x[i] + j[i + V] * x[i + V];
		}
		j[B] -= ref.gain * base;
		FOR (b, 2) add(j, -K[13] * ref.locked[b], n->feet[b][k]);
		cost(P, j, K[last ? 11 : 12] * (1 - .73 * low), B);
	}
}

// Share the filter's calibrated body and feet without carrying its live force limits into planning.
typedef struct {
	double bias[31], mu;
} Fit;
static void replay(mjModel *m, mjData *d, Input sent, Input bias, int count, int lag) {
	if (count)
		FOR (k, lag) {
			int n = count - (lag - k + 3) / 4;
			mju_sub(d->ctrl, sent + 31 * (n < 0 ? 0 : n), bias, 31);
			tick(m, d);
		}
}

// Symmetric launch for the speed-limited motors.
static void sagittal(double *u, Input a) {
	mju_zero(u, 31);
	FOR (i, 2) {
		u[i * 6] = a[0];
		u[i * 6 + 3] = a[1];
		u[i * 6 + 4] = a[2];
		u[15 + i * 7] = a[4];
		u[16 + i * 7] = .185 * (1 - 2 * i);
		u[18 + i * 7] = a[5];
	}
	u[13] = a[3];
}
// Shared launch times. Both directions use the same ten symmetric channels.
static void jump(double *out, int t, int front, const double angles[][10]) {
	static const int phase[] = {-31, -26, -22, -19, -16, -13, -10, -6, -2, 2, 6, 10, 14, 17};
	const double (*u)[10] = angles + (front ? 12 : 0);
	int i = 0;
	while (i < (front ? 12 : 10) && t > phase[i + 1]) i++;
	double z = unit((t - phase[i]) / (double)(phase[i + 1] - phase[i])), command[10];
	FOR (j, 10) command[j] = u[i][j] + z * (u[i + 1][j] - u[i][j]);
	sagittal(out, command);
	FOR (leg, 2) {
		int side = 1 - 2 * leg;
		out[16 + 7 * leg] = side * command[6];
		out[1 + 6 * leg] = side * command[7];
		out[2 + 6 * leg] = side * command[8];
		out[5 + 6 * leg] = side * command[9];
	}
}

// Steer the arms and load the near palm in a head-supported inversion.
static void palms(mjModel *m, mjData *d, double *u, int count) {
	momentum(m, d);
	double a[2], b[2], *R = BODY_ROT + 9 * 18;
	FOR (k, 2)
		a[k] = d->subtree_com[3 + k] - BODY_POS[102 + k] + .135 * d->subtree_linvel[3 + k] +
		       .012 * (1 - 2 * k) * d->subtree_angmom[4 - k];
	FOR (k, 2) b[k] = a[0] * R[k] + a[1] * R[k + 3];
	double x = clip(b[0] + .07, .16), y = clip(b[1], .16);
	mju_zero(u, 31);
	u[13] = -.11;
	u[14] = 3.16 * y;
	FOR (i, 2) {
		int s = 1 - 2 * i, hand = 25 + 7 * i, j = 15 + 7 * i;
		u[6 * i] = -.29 - 3.74 * x;
		u[6 * i + 3] = .39 - 1.93 * x;
		u[6 * i + 4] = .36;
		double arm[] = {
		    -1.71 + 1.74 * s * y - 6.29 * x, s * (1.81 - .5 * x) - 2.38 * y, .74 * s, -.87, .18 * s, .32, .67 * s};
		// Move the wrists into a symmetric wide stance before pressing up.
		if (count >= 25) {
			double *r = BODY_ROT + 9, *w = BODY_POS + 3 * hand;
			double lateral = (r[0] * (w[1] - POSE[1]) - r[3] * (w[0] - POSE[0])) / fmax(1e-9, hypot(r[0], r[3]));
			double e = fmax(-.04, fmin(.12, .475 + s * lateral));
			arm[0] -= e;
			arm[1] -= 8 * s * e;
			arm[2] -= 2 * s * e;
			arm[3] += 8 * e;
		}
		double f = .05 * fmin(250, fmax(0, -54 - 1733 * b[0] + s * 856 * b[1]));
		double tip[3], J[3][V];
		FOR (k, 3) tip[k] = BODY_POS[hand * 3 + k] - .151 * BODY_ROT[hand * 9 + 3 * k + 2];
		mj_jac(m, d, *J, NULL, tip, hand);
		FOR (k, 7) {
			double z = arm[k];
			if (k < 4) z += .35 * (z - POSE[j + k + 7]);
			z -= f * J[2][j + k + 6];
			u[j + k] = k < 5 ? z : count ? .5 * (d->ctrl[j + k] + z) : .35 * z;
		}
	}
}

int run(mjModel *m, const mjModel *estimate, mjData *d, Node *plan, double *out, const double angles[][10],
    Input sent, Input q, Input v, Input p, Input r, Input l, int lag, int count, int len, double deadline) {
	double target[51][Q], rex[51][14][4];
	Fit fit = {0};
	// Terrain within 2.5 m of the reference. Limbs may touch a box that the reference passes within 0.8 m.
	tune();
	FOR (g, m->ngeom)
		if (m->geom_bodyid[g] == 25 && m->geom_contype[g]) {
			hand_radius = m->geom_size[3 * g];
			hand_reach = fabs(m->geom_pos[3 * g + 2]) + (m->geom_type[g] == mjGEOM_CAPSULE ? m->geom_size[3 * g + 1] : 0);
		}
	terrain_read(m, &world, q, 2.5);
	reach = 0;
	FOR (i, world.n) {
		const TBox *b = world.b + i;
		for (int t = 0; t < len; t += 5) {
			double dx = q[t * Q] - b->c[0], dy = q[t * Q + 1] - b->c[1];
			double x = fabs(b->cs * dx + b->sn * dy) - b->h[0], y = fabs(b->cs * dy - b->sn * dx) - b->h[1];
			reach |= hypot(fmax(x, 0), fmax(y, 0)) < .8;
		}
	}
	FOR (j, 12) fit.bias[j] = -estimate->actuator_biasprm[10 * j] / KP(j);
	mju_copy3(m->body_ipos + 54, estimate->body_ipos + 54);
	FOR (g, m->ngeom)
		if (m->geom_priority[g]) fit.mu = m->geom_friction[3 * g] = estimate->geom_friction[3 * g];

	// Body order: ankles 3 and 6, torso 7, wrists 10 and 13.
	// Retain the launch clock, heading, usable plan length and gait cues between commands.
	double *mem = plan[H + 1].q;
#define adapt mem[22]
#define heading mem[1]
#define inversion_at mem[0]
	if (!count) mem[20] = fmin(p[11], p[20]) > 1 && up(r) < -.8;
	if (mem[20]) {
		replay(m, d, sent, fit.bias, count, lag);
		if (count < 76)
			palms(m, d, out, count);
		else {
			tick(m, d);
			// Express the measured state relative to the support heading.
			mj_kinematics(m, d);
			double a = -.5 * atan2(BODY_ROT[12], BODY_ROT[9]), z[] = {cos(a), 0, 0, sin(a)};
			mju_mulQuat(POSE + 3, z, POSE + 3);
			mju_rotVecQuat(RATE, RATE, z);
			mju_zero(POSE, 2);
		}
		return count - 76;
	}
	// The delay estimate includes compute. Look one extra tick ahead through contact.
	lag++;
	// A fast two-foot start cues a forward crouch until the inversion is visible.
	if (inversion_at < 0 ? inversion_at > -count : count - inversion_at > 44) inversion_at = heading = mem[3] = 0;
	int seek = inversion_at <= 0 && len >= 36 && !reach;
	if (seek && mju_dot(v, v, 6) < .0144 && fmax(p[11], p[20]) < .12 && up(r) < .94 && fmax(p[473], p[482]) > .12 &&
	    hypot(q[30 * Q] - q[0], q[30 * Q + 1] - q[1]) > .95) {
		mem[3] = 1;
		inversion_at = -count - 23;
	}
	int front = mem[3], inversion = 0;
	// Wait one tick for a long flight once its descent enters the preview.
	if (front && !mem[21] && inversion_at == count + 33 && len > 47 &&
	    fmin(p[42 * 47 + 11], p[42 * 47 + 20]) > .42) {
		inversion_at++;
		mem[21] = 1;
	}
	double minimum = front ? -.42 : -.58;
	FOR (i, len) {
		Input a = p + i * 42;
		double tilt = up(r + i * 56);
		if (seek && i && i < len - 2) {
			double h = fmin(a[11], a[20]), pitch = v[i * V + 4];
			if (!front && h > .16 && q[i * Q + 2] > .68 && pitch < -5.3) inversion_at = -count - 5;
			if (h > .42 && tilt < minimum && (front ? pitch > 7 : pitch < -8)) {
				inversion = i;
				minimum = tilt;
			}
		}
		if (tilt < -.5 && fmin(a[32], a[41]) < .105 && fmax(a[11], a[20]) > .98) mem[19] = count + 24;
	}
	int wheel = mem[19] > count;
	// Match the launch to the rise and tilt around peak inversion.
	if (inversion > 4 && inversion < len - 3)
		inversion_at = count + inversion +
		               (front ? (minimum > -.69      ? 3
		                            : minimum > -.85 ? 1
		                                             : -1)
		                      : -(inversion > 19 ? (p[42 * (inversion - 16) + 23] < .69                ? 2
		                                               : p[42 * (inversion - 19) + 23] > .886          ? 6
		                                               : up(r + 56 * (inversion + 2)) - minimum > .275 ? 5
		                                                                                               : 4)
		                                         : 4));
	// With little preview, start loading on an arms-back motion from planted feet.
	if (!count) mem[5] = len;
	if (len == 11 && len == mem[5] && inversion_at <= 0) {
		Input a = q + 10 * Q, w = v + 10 * V;
		double h = fmax(p[11], p[20]);
		if (fmin(a[22], a[29]) > -.3 && fmin(a[22] - q[22], a[29] - q[29]) > 1.2 && a[2] > .62 &&
		    fmax(p[431], p[440]) < .12 && h < .12 && hypot(a[0] - q[0], a[1] - q[1]) < .15)
			inversion_at = -count - 38;
		if (inversion_at < 0 && h < .15 && w[21] + w[28] < -4 && q[22] + q[29] > 1.5 && fmax(q[7], q[13]) < -.85)
			inversion_at = count + 33;
	}
	if (inversion || (inversion_at < 0 && !heading)) {
		mj_kinematics(m, d);
		heading = .5 * atan2(BODY_ROT[12], BODY_ROT[9]);
	}
	int event = inversion_at < 0 ? -50 : inversion_at ? count - inversion_at : -1000;
	// Begin predicting the landing while the robot is still in the air.
	int handover = front ? 16 : 6;
	int flight = event + (lag + 2) / 4;
	if (flight >= -31 && event < handover) {
		jump(out, flight, front, angles);
		mju_addTo(out, fit.bias, U);
		return -1;
	}
	int hold = event >= handover && event < 32 && p[23] > .64 && up(r) >= .46;
	int settle = hold || (event >= -52 && event < handover);
	FOR (t, len) {
		mju_copy(target[t], q + t * Q, Q);
		FOR (j, U) {
			double *lim = m->jnt_range + 2 * (j + 1), mid = .5 * (lim[0] + lim[1]);
			double a = target[t][j + 7] - mid;
			double z = j >= 15 ? .443 : j >= 12 ? .455 : .48;
			target[t][j + 7] = mid + clip(a, z * (lim[1] - lim[0]));
		}
	}
	Ref ref = {.q = target, .v = (void *)v, .p = (void *)p, .r = (void *)r, .l = (void *)l};
	// Sprint mode: reject infeasible acceleration, lower overflying feet
	Tangent linear[51];
	Vec3 pos[51][14];
	int end = mju_min(13, len - 1);
	double horizontal = hypot(target[end][0] - q[0], target[end][1] - q[1]) / (DT * mju_max(1, end));

	double peak = 0;
	FOR (i, len - end)
		peak = fmax(peak,
		    hypot(target[i + end][0] - target[i][0], target[i + end][1] - target[i][1]) / (DT * mju_max(1, end)));
	// Use a separate controller calibration in flight and on fast approaches.
	double height = 0;
	FOR (i, len) height = fmax(height, fmin(above(ref.p[i][3]), above(ref.p[i][6])));
	// Hold the faster calibration for up to 400 ms.
	double *mode = mem + 18;
	double fast = fmax((peak - 1.65) / 0.85, (height - 0.185) / .14);
	*mode = wheel || settle ? 0 : unit(fmax(fast, *mode - .05));
	double low = unit((.565 - above(q)) / .16);
	*mode *= 1. - low;
	double K[41];
	FOR (j, 41) K[j] = reference_gain[j] + *mode * (fast_gain[j] - reference_gain[j]);
	ref.guard = !wheel && event < -52;
	ref.air = ref.guard ? unit((height - .15) / .10) * (1. - low) : 0;
	// Stationary, widely spaced feet give little evidence of a jump.
	double gap = 1.;
	FOR (t, len) gap = fmin(gap, mju_dist3(ref.p[t][3], ref.p[t][6]));
	// During a jump, keep momentum feedback even with the feet wide.
	double takeoff = 0;
	FOR (i, len) takeoff = fmax(takeoff, ref.v[i][2]);
	if (gap > .235 && peak < 1.3 && takeoff < 1.4) ref.air = 0;
	// At low speeds damp drive changes. Allow quick corrections during a step.
	double calm = unit((1.28 - peak) / 0.600);
	FOR (j, 3) K[38 + j] = (1. - low) * (K[38 + j] - (1. - calm) * (1. - *mode) * reference_gain[38 + j]);
	K[39] += .036 + .075 * *mode;
	double run = unit((horizontal - K[35]) / K[36]);
	if (settle || wheel || peak < 1.50) run = 0;
	// Slow down if the preview asks both feet to slide.
	int span = mju_min(len, 42);
	double slide = 0, launch = 0;
	FOR (i, span) {
		double speed = hypot(v[i * V], v[i * V + 1]);
		slide += fmin(speed, fmin(mju_norm3(ref.l[i][3]), mju_norm3(ref.l[i][6])));
		if (i < 12) launch += speed;
	}
	if (!count) mem[23] = launch > 16.8 && slide > .65 * span;
	adapt = ref.guard ? unit(fmax(adapt - .02, (slide / span - .35) / .34)) : 0;
	if (mem[23]) adapt *= unit((count - 28) / 32.);
	double brake = adapt * (1 - low) * (.5 + .5 * unit((.74 - fit.mu) * 4));
	if (len > 1 && (brake > .001 || run > .01)) {
		// Use one limited path for both the mass and the stance feet.
		momentum(m, d);
		double weight = fmax(run, brake), w = .7 * brake;
		double vel[2], *now = d->subtree_linvel + 3;
		mju_sub(vel, target[span - 1], q, 2);
		double stride = 1 / (DT * (span - 1)),
		       pace = unit((mju_norm(vel, 2) * stride - .45) * 1.8) * unit((count - 26) * .06);
		XY (k) {
			double near = K[31] * (target[end][k] - q[k]) / (DT * end);
			near += .31 * (K[31] * stride * vel[k] - near);
			double goal = near * (1 - brake) + brake * pace * clip(.84 * stride * vel[k], 1.35);
			// Close the gap gradually when the path runs ahead of us.
			goal += 0.32 * clip((q[k] - POSE[k]) * 1.4, 1.);
			vel[k] = now[k] + clip(goal - now[k], K[32]);
		}
		mju_copy(*linear, v, V * len);
		mju_copy(**pos, p, 42 * len);
		FOR (t, len) {
			double *pose = target[t], *speed = linear[t];
			XY (k) {
				double delta = weight * (q[k] + DT * t * vel[k] - pose[k]);
				speed[k] += weight * (vel[k] - speed[k]);
				pose[k] += delta;
				FOR (b, 14) pos[t][b][k] += delta;
			}
			double R[9];
			pose[4] *= 1 - .48 * brake;
			pose[5] *= 1 - .48 * brake;
			mju_normalize4(pose + 3);
			mju_quat2Mat(R, pose + 3);
			pose[2] += w * clip(.627 + ground(pose) - pose[2], .08);
			speed[2] *= 1 - w;
			// The difference of the two reference feet supplies stride phase.
			double diff[3];
			mju_sub3(diff, ref.p[t][3], ref.p[t][6]);
			FOR (b, 2) {
				int foot = 3 + 3 * b, sign = 1 - 2 * b;
				double *x = pos[t][foot];
				FOR (j, 6) {
					int k = 6 * b + j + 7;
					pose[k] += w * ((double[]){-.33, 0, 0, .67, -.34, 0}[j] - pose[k]);
					speed[k - 1] *= 1 - w;
				}
				XY (k) {
					double side = .12 * R[3 * k + 1];
					double reach = side + clip(.29 * pace * (diff[k] - 2 * side), .18);
					x[k] += brake * (pose[k] + sign * reach - x[k]);
				}
				x[2] -= K[33] * run;
				x[2] += brake * (.073 + ground(x) + .09 * pace * unit(4 * sign * diff[2]) - x[2]);
			}
		}
		ref.v = linear;
		ref.p = pos;
	}
	replay(m, d, sent, fit.bias, count, lag);
	int shift = count ? (lag + 2) / 4 : 0;

	Ref view[H + 1];
	Tangent dx;
	int start = mju_min(shift, len - 1);
	mj_differentiatePos(m, dx, 1, ref.q[start], POSE);
	Tangent L[3], J[3];
	geometry(m, d);
	mj_angmomMat(m, d, *L, 1);
	mj_jacSubtreeCom(m, d, *J, 1);
	Pair response;
	XY (k) {
		double speed = 0;
		DOF (i) speed += (J[k][i] + (1 - 2 * k) * L[1 - k][i] / K[16]) * (RATE[i] - ref.v[start][i]);
		// Limit the demand to catch up when momentum carries us away.
		ref.drift[k] = dx[k] - clip(dx[k], reach ? T[0] : K[17]) + K[18] * speed;
		response[k] = speed;
	}
	_Static_assert((H + 2) * sizeof(Node) <= (1u << 20), "preview storage");
	Support support_at[51];
	if (settle) {
		// Feed the ordinary planner a stationary goal centered on the measured feet.
		static const double stance[][9] = {{.566903, .94144517, .33716611, -1.48, 1.11, -.31781, .16, .92, -.27},
		    {.55115, .99362269, .11275618, -1.04, 1.23, -.416, .06, -1.09, -.27},
		    {.55115, .99362269, .11275618, -1.04, 1.23, -.416, .06, -.64, -.64}};
		Input a = stance[hold ? 2 : front];
		double *pose = target[0], save[Q], center[2];
		mju_copy(save, POSE, Q);
		XY (k) center[k] = .5 * (BODY_POS[21 + k] + BODY_POS[42 + k]);
		pose[0] = pose[1] = 0;
		pose[2] = a[0];
		mju_mulQuat(pose + 3, (double[]){cos(heading), 0, 0, sin(heading)}, (double[]){a[1], 0, a[2], 0});
		sagittal(pose + 7, a + 3);
		mju_copy(POSE, pose, Q);
		mj_kinematics(m, d);
		XY (k) pose[k] = center[k] - .5 * (BODY_POS[21 + k] + BODY_POS[42 + k]);
		FOR (b, 2) {
			int f = 3 + 3 * b, id = 7 + 7 * b;
			mju_copy3(pos[0][f], BODY_POS + 3 * id);
			mju_addTo(pos[0][f], pose, 2);
			mju_copy4(rex[0][f], d->xquat + 4 * id);
		}
		mju_copy(POSE, save, Q);
		len = 1;
		mju_zero(linear[0], V);
		ref = (Ref){.q = target, .v = linear, .p = pos, .r = rex};
		ref.locked[0] = ref.locked[1] = .5;
	} else
		support(&ref, support_at, len);
	FOR (i, H + 1) {
		view[i] = ref;
		if (settle) continue;
		int t = mju_min(i + shift, len - 1);
		if (wheel && ref.p[t][7][2] < .78) {
			view[i].low = .5;
			continue;
		}
		double floor = view[i].low = low_support(&ref, t);
		if (floor < 1 && t < len - 1) {
			view[i].gamma = support_at[t].gamma;
			view[i].gain = K[14] * (1 - floor) * (1 - K[34] * run);
			XY (k) {
				view[i].icp[k] = support_at[t].point[k];
				view[i].locked[k] = support_at[t].locked[k];
			}
		}
		XY (k) {
			view[i].drift[k] -= (K[18] * response[k] + clip(dx[k], .15) - clip(dx[k], K[17])) * view[i].low;

			// Carry the end pose at the mean horizontal velocity and retain the last support.
			if (i + shift >= len) {
				view[i].drift[k] += .5 * DT * (i + shift - len + 1) * (ref.v[len - 1][k] + ref.v[len / 2][k]);
				if (len > 1) view[i].locked[k] = .65 * support_at[len - 2].weight[k];
			}
		}
	}
	// Slow support motion tolerates a coarser step.
	int sub = view[0].low > .35 ? 2 : 4;
	double dt = m->opt.timestep, relax = .68 + .18 * view[0].low;
	m->opt.timestep = DT / sub;
	// Update the shifted plan in place, then back up the feedback gains.
	// Limit the forward sweep so that the same number of feedback stages can run.
	int horizon = H;
	FOR (i, horizon + 1) {
		Ref goal = view[i];
		Node *n = plan + i;
		int t = mju_min(i + shift, len - 1);
		int offset = 1 + (count == 1 ? shift : 0);
		Node *prev = plan + (int)mju_min(H, i + offset);
		int warm = count && i < mem[2] - offset && (event < handover || event > handover + 1);
		row x = {0};
		if (warm) error(m, x, prev->q, prev->v, POSE, RATE);
		mju_copy(n->q, POSE, Q);
		mju_copy(n->v, RATE, V);
		FOR (j, U) {
			double u0 = goal.q[t][7 + j] - VBIAS(j) / KP(j) * goal.v[t][6 + j];
			n->desired[j] = n->u[j] = u0;
			if (warm) {
				float z = relax * prev->gain[j][B];
				FOR (k, B) z += x[k] * prev->gain[j][k];
				double max = j < 12 ? K[25] : j == 12 ? .9 : j < 15 ? .24 : wheel ? 1.71 : .72;
				n->u[j] = u0 + clip(prev->u[j] - u0 + clip(z, K[24]), max);
			}
		}
		// Reserve 65 microseconds per simulated interval for the backward pass.
		if (i >= 4 && cpu() + .000065 * i >= deadline) horizon = i;
		if (i < horizon)
			advance(m, d, n, K, i < 2, wheel, fit.mu);
		else {
			geometry(m, d);
			mj_jacSubtreeCom(m, d, *n->J, 1);
			mj_angmomMat(m, d, *n->L, 1);
		}
		if (i)
			FOR (b, 2) {
				// Save each affine foot error once for tracking, clearance and balance.
				int id = 7 + 7 * b, a = 3 + 3 * b;
				Tangent j[6];
				double e[6];
				Vec3 ang;
				mj_jacBody(m, d, j[0], j[3], id);
				mju_sub3(e, BODY_POS + 3 * id, goal.p[t][a]);
				XY (k) e[k] -= goal.drift[k];
				mju_subQuat(ang, d->xquat + 4 * id, goal.r[t][a]);
				mju_mulMatVec3(e + 3, BODY_ROT + 9 * id, ang);
				FOR (k, 6) {
					FOR (axis, 18) n->feet[b][k][axis] = j[k][axis];
					n->feet[b][k][B] = e[k];
				}
			}
		XY (k) view[i].icp[k] -= d->subtree_com[3 + k];
		if (i < 2)
			FOR (k, sub - 1) tick(m, d);
	}
	mem[2] = horizon;
	double act_prev[31];
	if (count) {
		mju_sub(act_prev, sent + 31 * (count - 1), fit.bias, 31);
		view[0].prev = act_prev;
	}
	RANGE (i, 1, horizon) view[i].prev = plan[i - 1].u;
	_Alignas(64) row P[N];
	DOWN (i, horizon, 0) backward(m, d, plan + i, view[i], mju_min(i + shift, len - 1), P, i == horizon, !i, K);
	m->opt.timestep = dt;
	FOR (j, U) {
		double u = plan->u[j] + clip(relax * plan->gain[j][B], K[24]);
		if (count) {
			double old = act_prev[j];
			u += clip(old - u, .5) * ((j < 12 ? K[22] : K[23]) + .10 * view[0].low + .25 * brake);
		}
		if (event >= handover && event <= 44) {
			double radius = CAP(j) / KP(j);
			u += .54 * clip(act_prev[j] - u, radius);
		}
		// Brake before a projected joint stop at command arrival.
		Input stop = m->jnt_range + 2 * (j + 1);
		double speed = plan->v[j + 6], z = plan->q[j + 7] + .023 * speed;
		u -= clip(3.2 * (z - fmax(stop[0] + .02, fmin(z, stop[1] - .02))), .25);
		u -= .028 * clip(speed - clip(speed, .86 * rated[j]), 5);
		out[j] = u + fit.bias[j];
	}
	return -1;
}
