#include <math.h>
#include <stdlib.h>
#include <mujoco/mujoco.h>
#include <string.h>
#include <time.h>
#include <stdint.h>


// T2 whole-body tracking. All storage and prediction use MuJoCo joint order.
// Gains for ordinary and fast locomotion, fitted in simulation.
// 0..7 pose and rate, 8..10 foot, 11..18 balance and drift, 19..25 input, 26..30 contact,
// 31..36 running, 37..40 shear, friction, slew and saturation.
static const double race[] = {
	47.836, 2391.5, 172.6, 20.361, 146.04, 45.33, .0085857, .010517, 340.52, 525.99,
	2.6574, 7409.5, 420.71, .97247, 1.2838, .31197, 15.0, 0.1214, .1045, 9.8865,
	.079056, 1.4786, .1799, .15183, .33399, 1.38, 513.28, .44948, 300.0, 35.805,
	.00039096, .58357, .72696, .087516, .77928, 1.0036, .95996, .5491, .49042, .10529,
	.12595
};
static const double walk[] = {
	73.81, 2287.9, 141.46, 18.993, 198.63, 57.198, .004781, .0051869, 551.16, 331.03,
	2.9234, 11993.0, 848.75, 1.1, 1.0883, .31342, 15.501, .078407, .09411, 5.2144,
	.1078, 1.4069, .17516, .14583, .47069, 1.38, 830.79, .58339, 364.14, 35.712,
	.001268, .8, .55, .05, .75, 1.2, .85, .46, .28, .045,
	.2
};
double cpu(void) {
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
#define H 16
#define DT .02
// Nominal drive parameters. The velocity coefficient has its actuator sign.
#define KP(j) m->actuator_gainprm[10 * (j)]
#define VBIAS(j) m->actuator_biasprm[10 * (j) + 2]
#define CAP(j) m->actuator_forcerange[2 * (j) + 1]
typedef float row[N];
typedef const double *Input;
typedef double Points[14][3], Quats[14][4], Rates[V];
typedef const mjModel *Plant;
typedef const double (*Drives)[31];
// Leg controls first in the reduced solve. All poses, velocities and sent commands
// use native actuator order. Only the optimizer permutes the columns.
static int motor(int a) { return a < 12 ? a + 19 : a < 15 ? a + 4 : a - 13; }
static int column(int j) { return j >= 19 ? j - 19 : j >= 16 ? j - 4 : j + 13; }
typedef struct {
	int ankle[2];
	double center, half_length, width, depth;
} Sole;
static Sole sole(Plant m) {
	Sole s = {{m->jnt_bodyid[25], m->jnt_bodyid[31]}};
	int id = s.ankle[0], first = m->body_geomadr[id];
	FOR (i, m->body_geomnum[id]) {
		int g = first + i;
		if (!m->geom_priority[g]) continue;
		Input a = m->geom_pos + 3 * g, size = m->geom_size + 3 * g;
		if (size[1] > s.half_length) s.center = a[0], s.half_length = size[1];
		s.width = fmax(s.width, fabs(a[1]));
		s.depth = fmax(s.depth, size[0] - a[2]);
	}
	return s;
}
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
	double brake, gait, low, icp[2], locked[2], drift[2], gamma, gain;
	double turn, spin, pivot[2], com[3];
} Ref;
typedef struct {
	double weight[2], point[2], locked[2], gamma;
} Support;

static inline double mix(double a, double b, double weight) {
	return a + weight * (b - a);
}
static double sat(double x) {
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

static void support(const Points * p, const Quats * r, const Rates * vel, double air, Support *s, int len, Sole foot) {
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
			double w = exp(-fmax(f[2] - foot.depth - .017, 0) / .035 - step[k] / .0086);
			sum += s->weight[k] = w;
			double center[3];
			mju_rotVecQuat(center, (double[]){foot.center, 0, 0}, q);
			mju_addTo3(center, f);
			mju_addToScl3(point, center, w);
		}
		double alpha = .074;
		if (air) {
			// Approximate vertical support by ground proximity.
			double g = sat((.15 + foot.depth - fmin(p[i][3][2], p[i][6][2])) / .08);
			double b = 1 / (1 + DT * tau * (9.81 / .67) * g);
			tau = (tau + DT) * b;
			alpha += air * (.926 - b);
		}
		s->gamma = mix(.26, tau, air);
		FOR (k, 2) {
			double x = sum > .08 ? point[k] / sum : p[i][0][k];
			s->weight[k] /= fmax(.08, sum);
			s->point[k] = mix(s[1].point[k], x, alpha);
			s->locked[k] = mix(s[1].locked[k] * exp(-step[k] / .09), s->weight[k], alpha);
		}
	}
}

static double low_support(const Points p) {
	// Reduce upright balance feedback at knee and hand support.
	double z = p[0][2], height = z;
	FOR (b, 2) {
		int a = 10 + 3 * b;
		height = fmin(height, p[a][2]);
	}
	double hands = fmin((.38 - height) / .12, (.72 - z) / .12);
	double knees = fmin(.82, (.19 - fmin(p[2][2], p[5][2])) / .11);
	return sat(fmax(fmin(hands, 1.65 - z * 1.5), knees));
}

// Palm contact follows whichever end of the hand capsule is lowest.
// Unlike an ankle origin, the wrist may stay fairly high during support.
static void palm(Plant m, int k, Input p, Input q, double z[3]) {
	int g = m->body_geomadr[m->jnt_bodyid[9 + 7 * k]];
	double axis[3], a[4];
	mju_mulQuat(a, q, m->geom_quat + 4 * g);
	mju_rotVecQuat(axis, (double[]){0, 0, m->geom_size[3 * g + 1]}, a);
	mju_rotVecQuat(z, m->geom_pos + 3 * g, q);
	mju_addTo3(z, p);
	mju_addToScl3(z, axis, axis[2] > 0 ? -1 : 1);
	z[2] -= m->geom_size[3 * g];
}

// The active pivot moves from foot to first palm to second palm and back.
// Approximate the vertical load shares from the reference clearances.
static void transfer(Plant m, Ref *g, Sole sole) {
	g->turn = sat((.84 - up(g->r[0])) / .86) * sat((fmax(g->p[3][2], g->p[6][2]) - .18) / .52);
	if (!g->turn) return;
	double sum = 0;
	FOR (k, 2) {
		int a = 3 + 3 * k, h = 10 + 3 * k;
		double hand[3], foot[3];
		palm(m, k, g->p[h], g->r[h], hand);
		mju_rotVecQuat(foot, (double[]){sole.center, 0, -sole.depth}, g->r[a]);
		mju_addTo3(foot, g->p[a]);
		FOR (j, 2) {
			Input t = j ? foot : hand;
			double w = exp(-fmax(0, t[2]) / .06);
			sum += w;
			mju_addToScl(g->pivot, t, w, 2);
		}
	}
	mju_scl(g->pivot, g->pivot, 1. / sum, 2);
}

static double lim(double x, double a) {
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

// Each row stores the ancestors in order from root through pivot.
// The ankle has 15 entries, longest in the T2 model. Put the RHS in the
// last slot so one contiguous update handles the complete augmented row.
typedef float lanes __attribute__((vector_size(32), aligned(1), may_alias));
typedef double Branch[16];
typedef double block __attribute__((vector_size(32), aligned(1), may_alias));
static inline void update(double *restrict a, double c, const double *restrict b) {
	FOR (k, 4)
		((block *)a)[k] -= c * ((const block *)b)[k];
}
static inline void solve(Plant m, Branch *lhs, double *restrict x, row *F) {
	// All limbs share the six trunk columns. Keep these short rows
	// and the RHS in two vectors each while eliminating the joints.
	block roots[6][2];
	FOR (u, 6) {
		roots[u][0] = *(block *)lhs[u];
		roots[u][1] = (block){lhs[u][4], lhs[u][5], 0, lhs[u][15]};
	}
	for (int i = V - 1; i >= 6; i--) {
		int n = m->M_rownnz[i] - 1, *path = m->M_colind + m->M_rowadr[i];
		double *p = lhs[i], inv = 1 / fmax(1e-10, p[n]);
		x[i] = p[15] * inv;
		for (int u = n - 1; u >= 6; u--)
			update(lhs[path[u]], p[u] * inv, p);
		block tail = {p[4], p[5], 0, p[15]};
		FOR (u, 6) {
			roots[u][0] -= p[u] * inv * *(block *)p;
			roots[u][1] -= p[u] * inv * tail;
		}
		p[n] = inv;
	}
	FOR (u, 6) {
		*(block *)lhs[u] = roots[u][0];
		lhs[u][4] = roots[u][1][0];
		lhs[u][5] = roots[u][1][1];
		lhs[u][15] = roots[u][1][3];
	}
	for (int i = 5; i >= 0; i--) {
		double *p = lhs[i], inv = 1 / fmax(1e-10, p[i]);
		x[i] = p[15] * inv;
		for (int u = i - 1; u >= 0; u--)
			update(lhs[u], p[u] * inv, p);
		p[i] = inv;
	}
	FOR (i, V) {
		int n = m->M_rownnz[i] - 1, *path = m->M_colind + m->M_rowadr[i];
		double *p = lhs[i];
		for (int u = n - 1; u >= 0; u--)
			x[i] -= p[u] * p[n] * x[path[u]];
	}
	if (!F) return;
	// MuJoCo numbers each subtree in one contiguous block. Gather the
	// descendant terms in descending order, then walk back up each path.
	int end[V] = {0};
	for (int i = V - 1; i >= 0; i--) {
		if (!end[i]) end[i] = i + 1;
		if (i && !end[m->dof_parentid[i]]) end[m->dof_parentid[i]] = end[i];
		int n = m->M_rownnz[i] - 1;
		lanes y[N / 8];
		memcpy(y, F[i], sizeof y);
		for (int j = end[i] - 1; j > i; j--) {
			float a = lhs[j][n] * lhs[j][m->M_rownnz[j] - 1];
			FOR (k, N / 8)
				y[k] -= a * ((lanes *)F[j])[k];
		}
		memcpy(F[i], y, sizeof y);
	}
	FOR (i, V) {
		int n = m->M_rownnz[i] - 1, *path = m->M_colind + m->M_rowadr[i];
		double *p = lhs[i];
		lanes y[N / 8];
		FOR (k, N / 8)
			y[k] = (float)p[n] * ((lanes *)F[i])[k];
		for (int u = n - 1; u >= 0; u--) {
			float a = p[u] * p[n];
			FOR (k, N / 8)
				y[k] -= a * ((lanes *)F[path[u]])[k];
		}
		memcpy(F[i], y, sizeof y);
	}
}

// Residual outside the requested fraction of the joint's travel.
static inline double stop(Plant m, int j, double x, double scale, double pad) {
	Input a = m->jnt_range + 2 * (j + 1);
	double margin = (.5 - scale) * (a[1] - a[0]) + pad;
	return x - fmax(a[0] + margin, fmin(x, a[1] - margin));
}

static inline double excess(double v, int j, double fraction, Drives drives) {
	return v - lim(v, fraction * drives[1][j]);
}
static inline double limit(Drives drives, int j, double v) {
	return fmax(0, fmin(drives[0][j], drives[2][j] * (1 - fabs(v) / drives[1][j])));
}
// Solve the quadratic branch of MuJoCo's softened contact model.
// Only changing contact rows incur new outer products. A sticking interval breaks a dry-friction reversal.
static int impulse(Plant m, mjData *d, const Branch *base) {
	int n = d->nefc, f = d->nf, joint_rows = f + d->nl;
	if (!f || d->ne || n > 192 || d->nJ != n * V) return 0;

	FOR (c, d->ncon)
		if (d->contact[c].geom[0] && d->contact[c].geom[1]) return 0;
	int state[192] = {0}, end[192];
	FOR (i, n) {
		int b = V - 1;
		while (b && !d->efc_J[i * V + b]) b--;
		end[i] = b;
	}
	_Alignas(32) Branch A[V], T[V];
	double x[V];
	memcpy(A, base, sizeof A);
	FOR (i, V) A[i][15] = d->qfrc_actuator[i] - d->qfrc_bias[i];
	mju_copy(x, d->qacc_warmstart, V);
	FOR (pass, 12) {
		int changed = 0;
		FOR (i, n) {
			int b = end[i], prev = state[i];
			Input J = d->efc_J + i * V;
			double w = d->efc_D[i], a = d->efc_aref[i];
			double z = w * (a - (i < joint_rows ? J[b] * x[b] : mju_dot(J, x, b + 1)));
			double cap = i < f ? d->efc_frictionloss[i] : 0;
			int current = i < f ? (z > cap ? 2 : z < -cap ? -2 : 1) : z > 0;
			if (current * prev == -4) current = 1;
			if (current == prev) continue;
			changed = 1;
			state[i] = current;
			double h = w * ((current == 1) - (prev == 1));
			if (i < joint_rows) {
				A[b][m->M_rownnz[b] - 1] += h;
				A[b][15] += (h * a + cap * (current / 2 - prev / 2)) * J[b];
			} else {
				// The plane touches only one ancestor chain. Include the
				// reference acceleration directly in the augmented row.
				const int *path = m->M_colind + m->M_rowadr[b];
				Branch act = {0};
				FOR (k, m->M_rownnz[b]) act[k] = J[path[k]];
				act[15] = a;
				FOR (k, m->M_rownnz[b]) update(A[path[k]], -h * act[k], act);
			}
		}
		if (!changed) {
			mju_copy(d->qacc, x, V);
			return 1;
		}
		memcpy(T, A, sizeof T);
		solve(m, T, x, NULL);
	}
	return 0;
}
// Only the planner uses this private T2 model. Actuators are scalar PD
// motors with unit gear. The passive joint damping is zero.
// The only dry friction enters through the constraint solve.
static int forces(mjModel *m, mjData *d, Drives drives, double *dv) {
	mj_checkPos(m, d);
	mj_checkVel(m, d);
	geometry(m, d);
	mj_makeM(m, d);
	mj_collision(m, d);
	mj_makeConstraint(m, d);
	mj_comVel(m, d);
	mj_referenceConstraint(m, d);
	mj_rne(m, d, 0, d->qfrc_bias);

	_Alignas(32) Branch T[V] = {0};
	double rhs[V], dt = m->opt.timestep;
	FOR (i, V) mju_copy(T[i], d->M + m->M_rowadr[i], m->M_rownnz[i]);
	FOR (j, 31) {
		double v = d->qvel[6 + j], cap = limit(drives, j, v);
		double force = KP(j) * (d->ctrl[j] - d->qpos[j + 7]) + VBIAS(j) * v;
		d->qfrc_actuator[6 + j] = lim(force, cap);
	}
	int active = impulse(m, d, T);
	if (active) mj_mulM(m, d, rhs, d->qacc);
	else {
		// The native solver needs the mass factor, unused on the direct path.
		mj_factorM(m, d);
		mj_fwdAcceleration(m, d);
		mj_fwdConstraint(m, d);
		mju_add(rhs, d->qfrc_smooth, d->qfrc_constraint, V);
	}
	mj_checkAcc(m, d);
	FOR (i, V) T[i][15] = rhs[i];
	// implicitfast omits the velocity derivative at saturation.
	FOR (j, 31) if (fabs(d->qfrc_actuator[j + 6]) < limit(drives, j, d->qvel[j + 6]))
		T[j + 6][m->M_rownnz[j + 6] - 1] -= dt * VBIAS(j);
	solve(m, T, dv, NULL);
	return active;
}

static int tick(mjModel *m, mjData *d, Drives drives) {
	double dv[V], dt = m->opt.timestep;
	forces(m, d, drives, dv);
	FOR (i, mjNWARNING) if (d->warning[i].number) return 0;
	mju_addToScl(d->qvel, dv, dt, V);
	mj_integratePos(m, d->qpos, d->qvel, dt);
	d->time += dt;
	mju_copy(d->qacc_warmstart, d->qacc, V);
	return 1;
}

// Test IEEE binary32 even with finite-math optimizations.
static uint32_t bits(float f) {
	uint32_t value;
	memcpy(&value, &f, sizeof value);
	return value;
}
static int advance(mjModel *m, mjData *d, Node *n, Input K, int exact, int cartwheel, double mu, int sample_momentum, Drives drives, Sole sole) {
	row *F = n->F;
	memset(F, 0, sizeof(n->F));
	if (exact) {
		// Implicitfast leaves the start-of-step geometry, inertia and bias
		// available until the next step. Reuse them for costs and derivatives.
		mju_copy(d->ctrl, n->u, 31);
		mju_zero(d->qacc_warmstart, V);
		if (!tick(m, d, drives)) return 0;
	} else {
		geometry(m, d);
		mj_comVel(m, d);
		mj_makeM(m, d);
		mj_rne(m, d, 0, d->qfrc_bias);
	}
	double x[V];
	_Alignas(32) Branch base[V] = {0}, lhs[V];
	mju_copy(x, n->v, V);
	// Visit each inertia entry once to build M*v and its velocity derivative.
	FOR (i, V) {
		int r = m->M_rowadr[i], q = m->M_rownnz[i] - 1;
		Input t = d->M + r;
		double acc = t[q] * x[i] - DT * d->qfrc_bias[i];
		base[i][q] = t[q];
		F[i][V + i] = t[q];
		FOR (l, q) {
			int j = m->M_colind[r + l];
			base[i][l] = t[l];
			F[i][V + j] = F[j][V + i] = t[l];
			acc += t[l] * x[j];
			base[j][15] += t[l] * x[i];
		}
		base[i][15] = acc;
		if (i < 6) continue;
		double gap = stop(m, i - 6, n->q[i + 1] + DT * .6 * n->v[i], .5, 0);
		if (gap) {
			double k = i >= 22 ? 1.2 : .5;
			base[i][q] += k;
			base[i][15] += k * (.6 * n->v[i] - gap / DT);
			F[i][i] -= k / DT;
		}
	}
	// The first six columns are common to every limb. Reconstruct just
	// these rows for linear and angular momentum about the COM.
	// Every 100 ms and on rapid turns, rotate into the world frame.
	if (sample_momentum) {
		double M[6][V], arm[3];
		FOR (b, 6)
			FOR (i, V)
				M[b][i] = i < b ? base[b][i] : base[i][b];
		mju_sub3(arm, d->xpos + 3, d->subtree_com + 3);
		mju_scl(*n->J, *M, 1 / m->body_subtreemass[1], 3 * V);
		mju_mulMatMat(*n->L, d->xmat + 9, M[3], 3, 3, V);
		FOR (i, V)
			n->L[2][i] += arm[0] * M[1][i] - arm[1] * M[0][i];
		FOR (k, 2)
			FOR (i, V)
				n->L[1 - k][i] += (1 - 2 * k) * (arm[2] * M[k][i] - arm[k] * M[2][i]);
	}
	// The first two groups sample the soles. Remaining groups sample limb capsules.
	double J[64][3][V], point[64][3], force[V][2] = {0};
	_Alignas(32) Branch local[64][3];
	int ids[64], contacts = 0, nfoot = 0;
	int end = n->q[2] < .8 || cartwheel ? m->ngeom : 1;
	for (int g = -1; g < end && contacts <= 62; g++) {
		int is_foot = g < 1, id = is_foot ? sole.ankle[g + 1] : m->geom_bodyid[g];
		if (!is_foot && (m->geom_priority[g] || !m->geom_contype[g])) continue;
		Input p = is_foot ? d->xpos + 3 * id : d->geom_xpos + 3 * g;
		Input R = is_foot ? d->xmat + 9 * id : d->geom_xmat + 9 * g;
		double h = is_foot ? 0 : m->geom_size[3 * g + 1];
		FOR (c, is_foot ? 4 : h ? 2 : 1) {
			double *pt = point[contacts];
			if (is_foot) {
				mju_mulMatVec3(pt, R, (double[3]){sole.center + (c % 2 ? .95 : -.95) * sole.half_length, c < 2 ? sole.width : -sole.width, -sole.depth});
				mju_addTo3(pt, p);
			} else {
				FOR (k, 3)
					pt[k] = p[k] + (c ? h : -h) * R[3 * k + 2];
				pt[2] -= m->geom_size[3 * g];
			}
			if (pt[2] > (is_foot ? .1 : .045)) continue;
			mj_jac(m, d, *J[contacts], NULL, pt, id);
			int i = id == 1 ? 5 : m->body_dofadr[id];
			int *path = m->M_colind + m->M_rowadr[i];
			memset(local[contacts], 0, sizeof local[contacts]);
			FOR (a, 3)
				FOR (l, m->M_rownnz[i])
					local[contacts][a][l] = J[contacts][a][path[l]];
			ids[contacts++] = id;
			nfoot += is_foot;
		}
	}
	double f[V], damp[V], cap[V], drag[V];
	RANGE (i, 6, V) {
		int j = i - 6;
		double kp = DT * KP(j), kd = -DT * VBIAS(j), v = n->v[i];
		drag[i] = .35 * kd + .004 * kp;
		damp[i] = .65 * kd + .004 * kp;
		f[i] = kp * (n->u[j] - n->q[i + 1]) - drag[i] * v;
		cap[i] = DT * limit(drives, j, v);
	}
	FOR (iter, 4) {
		int last = iter == 3;
		memcpy(lhs, base, sizeof base);
		RANGE (i, 6, V) {
			double ratio = fmin(1., cap[i] / (fabs(f[i] - damp[i] * x[i]) + 1e-6));
			lhs[i][m->M_rownnz[i] - 1] += ratio * damp[i];
			lhs[i][15] += ratio * f[i];
			if (last) {
				double gain = ratio * mix(1, ratio, K[40]), spring = gain * (DT * KP(i - 6));
				F[i][V + i] -= gain * drag[i];
				F[i][i] -= spring;
				if (i >= 8) F[i][X + column(i - 6)] = spring;
			}
		}
		FOR (c, contacts) {
			double vel[3], (*j)[V] = J[c];
			mju_mulMatVec(vel, *j, x, 3, V);
			int id = ids[c], is_foot = c < nfoot;
			double cs = is_foot ? K[28] : fmin(1350., 220. / m->body_invweight0[2 * id]);
			double rate = is_foot ? K[29] : 26;
			// Smoothed unilateral normal force and slip-dependent friction.
			double y = vel[2] + rate * point[c][2];
			double e = sqrt(y * y + K[30]);
			double fn = cs * (e - y);
			double k = fn / e;
			double t = fmin(K[26], (is_foot ? mu : .74) * fn / sqrt(.0001 + vel[0] * vel[0] + vel[1] * vel[1]));
			double slip = t < K[26] && fn > 1 ? K[37] / e : 0;
			int b = id == 1 ? 5 : m->body_dofadr[id];
			int *path = m->M_colind + m->M_rowadr[b];
			Branch *r = local[c];
			// k * (e + vz) = fn + k * vz, the normal force RHS.
			r[2][15] = e + vel[2];
			FOR (u, m->M_rownnz[b]) {
				int i = path[u];
				double a = DT * t * r[0][u], h = DT * t * r[1][u], z = DT * k * r[2][u];
				// Only the lower triangle and the block with the RHS are live.
				FOR (l, 4) if (l == 3 || 4 * l <= u)
					((block *)lhs[i])[l] += a * ((block *)r[0])[l] + h * ((block *)r[1])[l] + z * ((block *)r[2])[l];
				if (last) {
					FOR (l, 2)
						force[i][l] += DT * fn * j[l][i];
					z -= slip * (a * vel[0] + h * vel[1]);
					FOR (l, V)
						F[i][l] -= rate * z * j[2][l];
				}
			}
		}
		if (last) {
			// Combine vertical contact and gravity loads before taking their joint derivatives.
			RANGE (b, 3, V) {
				// The translational mass rows already contain the mass-weighted COM Jacobian.
				FOR (l, 2)
					force[b][l] -= 9.81 * DT * base[b][l];
				for (int a = b; a >= 3; a = m->dof_parentid[a]) {
					double k = d->cdof[6 * a] * force[b][1] - d->cdof[6 * a + 1] * force[b][0];
					F[a][b] += k;
					if (a != b) F[b][a] += k;
				}
			}
		}
		solve(m, lhs, x, last ? F : NULL);
	}
	if (!exact) {
		// Diverging coarse forecasts end the horizon at the last valid state.
		if (bits(mju_dot(x, x, V)) > bits(4096.f)) return 0;
		mju_copy(d->qvel, x, V);
		mj_integratePos(m, d->qpos, x, DT);
	}
	return 1;
}
// Fold q' = q + DT v' into the velocity blocks. The product sizes are
// fixed at compile time so each accumulator fits in vector registers.
#define PROJECT(out,seed,data,len,a,width) do { \
	lanes z[width]; \
	memcpy(z, seed, sizeof z); \
	FOR (j, len) { \
		float coeff = (a); \
		FOR (k, width) z[k] += coeff * ((const lanes *)(data)[j])[k]; \
	} \
	memcpy(out, z, sizeof z); \
} while (0)

// One Riccati stage. P holds the value Hessian and gradient.
// Work in float for the dense updates and double for the simulated trajectory.
static int backward(Plant m, Node *n, const Node *map, Ref ref, row *P, int last, int stage, Input K, Drives motors) {
	int first = !stage;
	row *F = n->F;
	double low = ref.low;
	_Alignas(64) row G[V];

	if (!last) {
		// Alternate late upright stages hold the warm arm and waist targets.
		int controls = ref.gait && !low && stage > 6 && (stage & 1) ? 12 : U;

		const row zero = {0};
		FOR (i, V) {
			float *v = P[V + i];
			add(v, DT, P[i]);
			FOR (j, V) v[V + j] += (float)DT * v[j];
			PROJECT(G[i], zero, F, V, v[V + j], 13);
			FOR (j, V) {
				G[i][j] += v[j];
				v[j] = .5f * (v[j] + G[i][j]);
			}
			v[V] = G[i][B] = v[B];
		}
		if (!first) {
			// Add the midpoint and its transpose
			// to recover both position products, keeping the gradient.
			FOR (i, V) {
				float g = P[i][B];
				PROJECT(P[i] + V, zero, P + V, V, F[j][i], 5);
				P[i][B] += g;
			}
			FOR (i, V) FOR (j, V) P[i][j] += P[i][V + j] + P[j][V + i];
			RANGE (i, V, B) PROJECT(P[i], zero, G, V, F[j][i], 10);
		}
		FOR (i, controls) PROJECT(P[X + i], zero, G, V, F[j][X + i], 13);
		// Estimate the rate reached under 10 ms more of the same acceleration.
		// Penalize the larger of speed excess and overtravel expressed
		// as speed. Coupled derivatives let other motors share the load.
		if (ref.brake && stage < 4) RANGE (i, 8, V) {
			double a = n[1].v[i] - n->v[i], v = n[1].v[i] + .5 * a;
			if (a * v <= 0 || fabs(v) < .5 * motors[1][i - 6]) continue;
			double e = excess(v, i - 6, .83, motors);
			double h = stop(m, i - 6, n[1].q[i + 1] + DT * v, .5, 0) / DT;
			int hit = h * v > e * v;
			if (hit || e) {
				row r;
				FOR (j, N) r[j] = (1.5 + hit) * F[i][j];
				r[i] += hit / DT;
				r[V + i] -= .5;
				r[B] = hit ? h : e;
				RANGE (k, first ? X : 2, N)
					if (k != B) add(P[k], .35 * ref.brake * r[k], r);
			}
		}
		FOR (i, controls) {
			int k = i + X, j = motor(i);
			// Penalize distance from a damping-compensated command in motor
			// effort units. Additional diagonal curvature damps the update.
			float w = fminf(2.65, KP(j) / CAP(j)), *u = P[k];
			if (ref.prev) {
				double beta = (first ? 1.75 : 1.) * mix(low, 1, K[39]) * (22 * w * w + 1.8);
				u[k] += beta;
				u[B] += beta * (n->u[j] - ref.prev[j]);
			}
			double penalty = (K[19] * w * w + K[20]) * (1 + 1.2 * low);
			u[k] += K[21] * penalty;
			u[B] += penalty * (n->u[j] - n->desired[i]);
		}
		if (controls < U) memset(n->F + controls, 0, (U - controls) * sizeof(*n->F));
		// Store both factors of each rank-one value correction.
		// Forward substitution then yields the feedback.
		for (int k = X + controls - 1; k >= X; k--) {
			if (bits(P[k][k]) - 0x00800000u >= 0x7f000000u) return 0;
			float inv = -1 / P[k][k];
			FOR (i, N) G[k - X][i] = P[k][i] * inv;
			RANGE (i, X, k) add(P[i], P[i][k], G[k - X]);
		}
		FOR (i, controls) {
			PROJECT(F[i], G[i], F, i, G[i][X + j], 10);
			int invalid = 0;
			FOR (j, X) invalid |= (bits(F[i][j]) << 1) >= 0xff000000u;
			if (invalid) return 0;
		}
		if (!first) {
			RANGE (i, V, B) PROJECT(P[i], P[i], G, controls, P[X + j][i], 10);
			FOR (j, controls) G[j][V] = G[j][B];
			FOR (i, V) {
				P[i][V] = P[i][B];
				PROJECT(P[i], P[i], G, controls, P[X + j][i], 5);
				P[i][B] = P[i][V];
				FOR (j, V) P[i][V + j] = P[V + j][i];
			}
		}
	} else
		memset(P, 0, B * sizeof(row));
	if (first) return 1;
	row x = {0};
	error(m, x, ref.q, ref.v, n->q, n->v);
	FOR (k, 2)
		x[k] -= ref.drift[k];
	// Position and velocity share the same six body groups.
	const double scale[] = {ref.gait ? 20 : 9, 0, 4, 1.8, 1.5, 3};
	FOR (i, B) {
		int j = i % V, g = j < 6 ? (j >= 2) + (j >= 3) : j < 22 ? 5 : j < 25 ? 4 : 3;
		float w = K[g] * (1 + scale[g] * low);
		if (i >= V) w *= K[6 + (j >= 6)];
		P[i][i] += w;
		P[i][B] += x[i] * w;
	}
	if (low)
		FOR (b, 10)
			FOR (k, 3)
				cost(P, n->marker[b][k], low * (ref.gait ? 545 : 300), V);
	// Penalize predicted joint travel before it reaches the mechanical stop.
	RANGE (i, 8, V) {
		// Keep the planned speed below the drive's taper.
		double v = n->v[i], dv = excess(v, i - 6, .875, motors);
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
			cost(P, n->feet[b][k], k >= 3 ? K[10] : K[k == 2 ? 8 : 9] * (1 - .62 * low), V);
	// Project the two foot errors onto the reference separation. Common drift cancels.
	if (ref.gait && low < .10) {
		double v[3];
		mju_sub3(v, ref.p[3], ref.p[6]);
		double distance = mju_normalize3(v), gap = fmin(.165, .9 * distance);
		row j = {0};
		j[B] = gap - distance;
		FOR (k, 3) {
			add(j, v[k], n->feet[1][k]);
			add(j, -v[k], n->feet[0][k]);
		}
		if (j[B] > 0 && gap >= .06) cost(P, j, 6800, V);
	}
	// During a quick turn track vertical angular momentum about the loaded ankle.
	// Freeze the instantaneous maps, retain the moving moment arm (COM - ankle).
	if (ref.spin) {
		int b = ref.spin < 0;
		double vx = mju_dot(n->J[0], n->v, V), vy = mju_dot(n->J[1], n->v, V);
		row h = {0};
		FOR (i, V) {
			double xj = n->J[0][i], yj = n->J[1][i];
			h[i] = (xj - n->feet[b][0][i]) * vy - (yj - n->feet[b][1][i]) * vx;
			h[V + i] = n->L[2][i] / m->body_subtreemass[1] + ref.pivot[0] * yj - ref.pivot[1] * xj;
			h[B] += h[i] * x[i] + h[V + i] * x[V + i];
		}
		cost(P, h, fabs(ref.spin) * (last ? 1250 : 400), B);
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
		// During turnover, angular momentum around the contact point
		// survives its impact. Include the previously omitted vertical
		// velocity and altitude terms in its tangent approximation.
		if (ref.turn) {
			double z = ref.com[2], arm = ref.com[k] - ref.drift[k] - ref.pivot[k];
			double speed = mju_dot(n->J[k], n->v, V), vz = mju_dot(n->J[2], n->v, V);
			double mass = m->body_subtreemass[1], w = ref.turn;
			row h = {0};
			FOR (i, V) {
				double s = (1 - 2 * k) * n->L[1 - k][i] / mass;
				h[i] = (speed * n->J[2][i] - vz * n->J[k][i]) * .42;
				h[i + V] = (z * n->J[k][i] - arm * n->J[2][i] + s) * .42;
				h[B] += h[i] * x[i] + h[i + V] * x[i + V];
			}
			cost(P, h, w * (last ? 4500 : 740), B);
			cost(P, j, (1 - w) * K[last ? 11 : 12] * (1 - .73 * low), B);
		} else cost(P, j, K[last ? 11 : 12] * (1 - .73 * low), B);
	}
	return 1;
}

// Replay the estimated queue delay, including computation. The first command fills the queue.
static int replay(mjModel *m, mjData *d, Input sent, int issued, int lag, Drives drives, double deadline) {
	if (issued)
		FOR (k, lag) {
			int n = issued - (lag - k + 3) / 4;
			mju_copy(d->ctrl, sent + 31 * (n < 0 ? 0 : n), 31);
			if (cpu() >= deadline) return 0;
			if (!tick(m, d, drives)) return -1;
		}
	return 1;
}

// Keep observed and projected poses inside a margin from the joint stops.
static void bound(Plant m, double *pose, int lean) {
	RANGE (j, 2, 31) {
		double scale = j >= 19 ? lean ? .44 : .48 : j >= 16 ? .455 : .46;
		double x = pose[j + 7];
		pose[j + 7] -= stop(m, j, x, scale, 0);

	}
}

int run(mjModel *m, mjData *d, Node *plan, double *out, Drives drives, double *sent, Input q, Input v, Input p,
		Input r, Input l, int lag, int issued, int len, double deadline) {
	// One solver configuration and one horizon on every processor.
	m->opt.iterations = 5;
	m->opt.ls_iterations = 8;
	m->opt.disableflags |= mjDSBL_ISLAND | mjDSBL_MIDPHASE;
	double target[51][Q];
	Quats rot[51];

	// Body order: ankles 3 and 6, trunk 0, wrists 10 and 13.
	// Persistent scalars use the extra node after the terminal state.
	// Heading, valid horizon, then gait and contact flags.
	double *mem = plan[H + 1].q;
	double dt = m->opt.timestep;
	// Reserve the second action of the last complete plan before
	// writing any new stages. A filter stop arrives as lag = -2.
	double backup[31] = {0};
	if (issued && mem[2] > 1) {
		FOR (a, U)
			backup[motor(a)] = plan[1].u[motor(a)] + lim(.6 * plan[1].F[a][B], .27);
	} else mju_copy(backup + 2, d->qpos + 9, U);
	if (lag == -2 || cpu() >= deadline) goto timeout;
	Sole shoe = sole(m);
	// The estimator sets one coefficient for both feet.
	double mu = m->geom_friction[3 * m->body_geomadr[shoe.ankle[0]]];

	lag = issued < 2 || (issued < 5 && lag < 3) ? 1 : lag;
	int span = mju_min(len, 42), lean = 0;
	double slide = 0, peak = 0;
	int end = mju_min(13, len - 1);
	double duration = DT * mju_max(1, end), move[2];
	FOR (k, 2)
		move[k] = (q[end * Q + k] - q[k]) / duration;
	double pace0 = hypot(move[0], move[1]);
	double height = 0;
	FOR (i, len) {
		Input a = p + i * 42, w = v + i * V;
		double tilt = up(r + i * 56), h = fmin(a[11], a[20]), chest = a[2];
		double speed = hypot(w[0], w[1]);
		// A backward lean and extended leg leave little inward hip travel.
		Input t = q + i * Q;
		lean += i < 20 && chest > .42 && tilt < .84 && t[4] * t[6] - t[3] * t[5] > .125 &&
			   fmin(t[29], t[35]) < .32 && fmin(t[27] - m->jnt_range[42], m->jnt_range[55] - t[33]) < .14;
		// A sliding support foot calls for braking.
		if (i < span) {
			Input feet = l + i * 42;
			slide += fmin(speed, fmin(mju_norm3(feet + 9), mju_norm3(feet + 18)));
		}
		if (i >= end) {
			Input u = t - end * Q;
			peak = fmax(peak, hypot(t[0] - u[0], t[1] - u[1]) / duration);
		}
		height = fmax(height, h);
		// Require an upright peak with both feet high.
		if (i >= 14 && i + 1 < len && (!mem[7] || mem[7] < issued - 18) && tilt > .66 && chest > 1.19 &&
			chest >= a[2 - 42] && chest > a[2 + 42] && h > chest - .9 && speed < 2.85) {
			mem[7] = issued + i;
			mem[6] = atan2(q[6], q[3]);
		}
		if (tilt < -.5 && fmax(a[11], a[20]) > .98) {
			if (fmin(a[32], a[41]) < .105) mem[19] = issued + 24;
			if (fmin(a[32], a[41]) < .32)
				FOR (k, 2) {
					double z[3];
					palm(m, k, a + 30 + 9 * k, r + 56 * i + 40 + 12 * k, z);
					if (z[2] < .13) mem[19] = issued + 24;
				}
		}
	}
	int cartwheel = mem[19] > issued;
	if (2 * lean > mju_min(len, 20)) mem[5] = issued + 36;
	lean = !cartwheel && mem[5] > issued;
	int shift = (lag + 2) / 4;
	double delay = sat((lag - 2) * .25);
	// Sprint mode: reject infeasible acceleration, lower overflying feet
	Rates vel[51];
	Points body[51];
	// Use a separate controller calibration in flight and on fast approaches.
	// Hold the faster calibration for up to 400 ms.
	double *mode = mem + 18;
	double fast = fmax((peak - 1.65) / 0.85, (height - 0.185) / .14);
	*mode = cartwheel ? 0 : sat(fmax(fast, *mode - .05));
	double low = lean ? 0 : sat((.77 - q[2]) / .21);
	*mode *= 1. - low;
	int gait = !cartwheel;
	double standing = gait * (1 - low);
	double air = standing * sat((height - .15) / .10);
	double K[41], calm = sat((1.28 - peak) / .6);
	FOR (j, 41) {
		double a = walk[j] * (j < 38 ? 1 : calm);
		K[j] = mix(a, race[j], *mode) * (j < 38 ? 1 : 1 - low);
	}
	K[39] += .036 + .075 * *mode;

	// Reduce requested motion on slippery supports. Values are percentage
	// changes in the two gait tables from short randomized training segments.
	if (gait && low < .1) {
		double weight = sat((.76 - mu) / .32);
		const signed char change[] = {
			0, -19, 30, 38, 11, 11, 52, 52, 10, -45,
			-45, 10, -37, 17, -13, 0, 7, -19, -17, 71,
			71, 6, 4, 4, -21, 0, -10, 0, 13, 18,
			0, 5, 0, 3, 0, 0, 0, -22, 0, 14,
			0
		};
		FOR (j, 41) K[j] *= 1 + .01 * weight * change[j];
	}
	// For long queues adjust the two gait tables together.
	if (!lean && issued >= 3 && gait && low < .1) {
		const signed char tuning[] = {
			0, 5, -12, 47, 41, 41, 47, 47, -8, -46,
			-46, -11, -24, 3, 5, -5, 10, -3, -7, 39,
			39, 29, 19, 19, -6, 0, -31, 0, -24, 3,
			0, 6, 0, 12, 0, 0, 0, 12, 0, 2,
			0
		};
		double weight = .01 * delay;
		FOR (j, 41) K[j] *= 1 + weight * tuning[j];
	}
	double run = sat((pace0 - K[35]) / K[36]);
	if (cartwheel || peak < 1.50) run = 0;
	if (!issued) {
		mem[23] = pace0 > 1.4 && slide > .65 * span;
		if (gait && q[2] > .75) {
			mem[24] = hypot(v[0], v[1]) < .22 && peak < .3;
			if (len > 1) mem[4] = sat((hypot(v[0] - move[0], v[1] - move[1]) - .25) * 5);
		}
	}
	mem[22] = gait ? sat(fmax(mem[22] - .02, (slide / span - .35) / .34)) : 0;
	if (mem[23]) mem[22] *= sat((issued - 28) / 32.);
	double brake = mem[22] * (1 - low) * (.5 + .5 * sat((.74 - mu) * 4));
	// On a near-stationary start, briefly aim for a low stance on both feet.
	if (mem[24] && gait) brake = fmax(brake, sat((28 - issued) / 12.));
	// Accept the impulse that can be generated over roughly half a stance.
	double slip = standing * sat((.54 - mu) * 5) * sat((issued - 10) * .1);
	int left = mem[7] - issued;
	int leap = gait && mem[7] && left <= 39 && left >= -24 && p[2] > .75 && len > 1;
	double spanxy[3];
	if (lean) {
		geometry(m, d);
		mju_sub3(spanxy, d->xpos + 3 * shoe.ankle[0], d->xpos + 3 * shoe.ankle[1]);
	}
	double follow = lean ? sat((issued - 8) / 26.) : 0;
	if (lean) {
		// Retain the arm and waist tracking terms. Slow down leg reversals
		// and avoid chasing the first few centimeters of horizontal error.
		leap = run = slip = brake = air = 0;
		K[39] = .32;
		K[24] = .29;
		K[25] = .95;
		K[17] = .062 + .033 * follow;
		K[13] = K[14] = 1;
		K[9] *= .55;
	}
	// Save both-ankle clearance near the jump, before the peak leaves view.
	// Blend toward the new sweep for three calls around toe-off.
	if (left == 14) {
		double z = 0;
		FOR (i, len) if (abs(i - left) <= 7)
			z = fmax(z, fmin(p[42 * i + 11], p[42 * i + 20]));
		mem[8] = .70 * sat(3 * (z - .42));
	}
	Ref view[H + 1];

	// Convert support drift into a bounded translation and a stance regularization.
	{
		double load = leap ? 1 : brake, weight = fmax(slip, fmax(run, load));
		int z = len - 1;
		double pace = leap ? 0 : sat((pace0 - .45) * 1.8) * sat((issued - 26) * .06);
		// Match momentum while the feet can still supply horizontal force.
		// The current horizontal speed is the COM velocity while loading, trunk otherwise.
		int push = z && weight > .001 && !leap;
		if (push) momentum(m, d);
		Input current = push ? d->subtree_linvel + 3 : d->qvel;
		double pull[2];
		FOR (k, 2)
			pull[k] = mix(K[31] * move[k], pace * lim(.84 * move[k], 1.35), brake) +
					  .32 * lim(1.4 * (q[k] - d->qpos[k]), 1) - current[k];
		double demand = mju_norm(pull, 2), budget = .13 * 9.81 * mu;
		slip *= sat((demand - .4 * budget) * 4);
		weight = lean ? 1 : fmax(slip, fmax(run, load));
		int edit = z && weight > .001;
		double fraction = budget / fmax(budget, demand);
		FOR (k, 2)
			move[k] = lean ? lim(.76 * move[k] + follow * lim(q[k] - d->qpos[k], .3), .85)
							 : leap ? lim(.72 * current[k], 1.2)
							 : current[k] + mix(lim(pull[k], K[32]), fraction * pull[k], slip);
		FOR (i, len) {
			int j = i;
			double *x = target[i];
			mju_copy(x, q + j * Q, Q);
			mju_copy(*rot[i], r + 56 * j, 56);
			mju_copy(*body[i], p + 42 * j, 42);
			bound(m, x, lean);
			if (!edit) continue;
			double reach = .94, knee = .67, toe = 0, lift = 0, tuck = 0, load_leg = .7 * brake;
			if (leap) {
				double t = DT * abs(i - left), u = t - .26, h = sat(1 - u / .125), rise = sat((u - .125) / .19);
				reach = .791 + .18 * h * h + .15 * rise;
				lift = 4.905 * fmax(0, .26 * .26 - t * t) + .05 * h;
				knee = 1.62 - 1.26 * h - .9 * rise + .35 * sat(-u / .105);
				toe = .51 * sat(1 - fabs(u) / .092);
				// A zero-slope pulse entirely inside the 520 ms flight.
				tuck = sat(1 - 25 * t * t);
				tuck *= tuck * mem[8] * sat((14.-left) / 3);
				load_leg = 1;
				mju_zero(x + 3, 4);
				mju_zero(x + 23, 3);
				x[3] = cos(mem[6]);
				x[6] = sin(mem[6]);
				x[9] = x[16] = .65 - 1.95 * sat((.42 - t) / .178) + 1.35 * sat((.215 - t) / .17);
			}
			// Blend toward the same symmetric stance during loading and landing.
			double R[9], leg[6] = {-.47 * knee, 0, 0, knee, mju_clip(toe - .53 * knee, m->jnt_range[48] + .02, m->jnt_range[49] - .02)};
			// Approximate the T2's pitch momentum null direction during flight.
			// Keep spare ankle travel and aim behind the hip as the knees fold.
			leg[0] -= .30 * tuck;
			leg[3] += tuck;
			leg[4] -= .31 * tuck;
			FOR (k, 12)
				x[26 + k] += load_leg * (leg[k % 6] - x[26 + k]);
			double rise = reach + lift - x[2];
			x[2] += lean ? (.2 - .12 * follow) * (.82 - x[2]) : load_leg * (leap ? rise : lim(rise, .08));
			FOR (k, 2) {
				double du = weight * ((leap ? d->qpos : q)[k] + DT * i * move[k] - x[k]);
				x[k] += du;
				FOR (b, 14)
					body[i][b][k] += du;
				x[k + 4] *= lean ? .86 + .09 * follow : 1 - .48 * brake;
			}
			mju_normalize4(x + 3);
			if (lean) mju_copy4(rot[i][0], x + 3);
			mju_quat2Mat(R, x + 3);
			double split[3];
			mju_sub3(split, body[i][3], body[i][6]);
			if (lean) {
				double share = sat((.05 - mju_dot(split, spanxy, 2)) / .06);
				FOR (k, 2) {
					double center = x[k] + d->subtree_com[3 + k] - d->qpos[k] - .5 * (body[i][3][k] + body[i][6][k]);
					double side = .34 * share * lim(spanxy[k] - split[k], .32);
					body[i][3][k] += .62 * lim(center, .2) + side;
					body[i][6][k] += .62 * lim(center, .2) - side;
				}
			}
			FOR (b, 2) {
				int id = 3 + 3 * b, side = 1 - 2 * b;
				double *foot = body[i][id];
				FOR (k, 2) {
					double width = (leap ? .128 : .12) * R[3 * k + 1];
					width += lim(.29 * pace * (split[k] - 2 * width), .18);
					foot[k] += load * (x[k] + side * width + (.043 - .12 * tuck) * R[3 * k] - foot[k]);
				}
				foot[2] -= run * K[33];
				foot[2] += load * (shoe.depth + lift + .14 * tuck + .09 * pace * sat(4 * side * split[2]) - foot[2]);
				if (leap) mju_copy4(rot[i][id], x + 3);
				if (lean) {
					double *t = rot[i][id], h = shoe.depth;
					foot[2] = h + .4 * fmax(0, foot[2] - h - .03);
					t[1] *= .45;
					t[2] *= .45;
					mju_normalize4(t);
				}
			}
			mju_copy3(body[i][0], x);
		}
		if (edit)
			FOR (i, len) {
				// Unused rows affect neither support nor the clipped stage goals.
				if (i > H + shift && i + 1 < len) continue;
				int low = i ? i - 1 : 0, high = mju_min(i + 1, len - 1);
				mj_differentiatePos(m, vel[i], DT * (high - low), target[low], target[high]);
				if (lean) FOR (k, V) vel[i][k] = lim(vel[i][k], k < 3 ? .85 : k < 22 ? 3 + 2 * follow : 3);
				if (leap) {
					vel[i][15] = vel[i][8];
				}
			}
		else
			mju_copy(*vel, v, V * len);
	}
	int status = replay(m, d, sent, issued, lag, drives, deadline);
	if (!status) goto timeout;
	if (status < 0) goto failed;

	double carry[2] = {0}, drift[2] = {0}, response[2] = {0};
	_Static_assert((H + 2) * sizeof(Node) <= (700u << 10), "preview storage");
	Support support_at[51];
	support(body, rot, vel, air, support_at, len, shoe);
	// Build only the goals that the forward sweep actually reaches.
	double risk = 0;
	// Limit tangential force at the estimated grip with a small allowance near slip.
	double grip = mix(K[27], mu, K[38]);
	if (gait && low < .10) grip = fmin(grip, 1.075 * mu);
	int sub = 4, steps = H;

	int warm = issued ? mem[2] - 1 : 0;
	double relax = 0;
	// At startup, first construct a short plan from the preview. Reuse
	// its gains in the same frame for a second pass with a longer reach.
	int seed = !issued && gait && low < .1;
	int repeat = 0;
	if (seed) steps = 6;
	do {
		FOR (i, steps + 1) {
			Node *n = plan + i;
			int step = i + shift, t = mju_min(step, len - 1);
			Ref goal = {.q = target[t], .v = vel[t], .p = body[t], .r = rot[t], .gait = gait};
			if (cartwheel == 1) transfer(m, &goal, shoe);
			if (cartwheel && goal.p[0][2] < .78) {
				goal.low = .5;
				mju_copy(goal.drift, drift, 2);
			} else {
				double floor = goal.low = lean ? 0 : low_support(goal.p);
				if (floor < 1 && t < len - 1) {
					Support a = support_at[t];
					// Signed by stance side. Fade out through a support exchange.
					if (!lean && issued >= 3 && gait && !leap && low < .1 && floor < .1)
						goal.spin = (a.weight[0] - a.weight[1]) * delay * sat((mju_norm3(goal.v + 3) - .8) * .65);
					goal.gamma = a.gamma;
					goal.gain = K[14] * (1 - floor) * (1 - K[34] * run);
					FOR (k, 2) {
						goal.icp[k] = a.point[k] + carry[k];
						double plant = sat((.16 - goal.p[3 + 3 * k][2]) * 9);
						goal.locked[k] = mix(a.locked[k], plant, .32 * run);
						if (lean) {
							// Regulate capture over the two predicted ankles.
							goal.locked[k] = .5;
							goal.icp[k] = .5 * (goal.p[3][k] + goal.p[6][k]) + .12 * follow * move[k];
						}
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
			goal.prev = i ? n[-1].u : issued ? sent + 31 * (issued - 1) : NULL;
			Node *prev = i < warm ? (repeat ? n : n + 1) : NULL;
			row x = {0};
			if (prev) error(m, x, prev->q, prev->v, d->qpos, d->qvel);
			mju_copy(n->q, d->qpos, Q);
			mju_copy(n->v, d->qvel, V);
			FOR (a, U) {
				int j = motor(a);
				double u0 = goal.q[7 + j] - VBIAS(j) / KP(j) * goal.v[6 + j];
				n->desired[a] = u0;
				if (!prev) n->u[j] = u0;
				if (prev) {
					float z = relax * prev->F[a][B];
					FOR (k, B)
						z += x[k] * prev->F[a][k];
					double max = j >= 19 ? K[25] : j == 18 ? .9 : j >= 16 ? .58 : cartwheel ? 1.71 : .72;
					n->u[j] = u0 + lim(prev->u[j] - u0 + lim(z, K[24]), max);
				}
			}
			if (cpu() >= deadline) goto timeout;
			int exact = i < 2;
			if (i < steps && !advance(m, d, n, K, exact, cartwheel, grip, i % 5 == 0 || goal.turn || goal.spin, drives, shoe)) {
				if (exact) goto failed;
				steps = i;
			}
			if (i == steps) {
				geometry(m, d);
				mj_jacSubtreeCom(m, d, *n->J, 1);
				mj_angmomMat(m, d, *n->L, 1);
			}
			// The first stage already has the trunk and momentum maps at command arrival.
			if (!i)
				FOR (k, 2) {
					double dx = n->q[k] - goal.q[k], speed = 0;
					FOR (j, V)
						speed += (n->J[k][j] + (1 - 2 * k) * n->L[1 - k][j] / K[16]) * (n->v[j] - goal.v[j]);
					// Alter the support objective for sustained lag. Position
					// feedback is filtered over about one step.
					double *avg = mem + 9 + k;
					if (!lean && gait && low < .1 && !leap && !air) {
						*avg += .058 * (lim(dx, .42) - *avg);
						carry[k] = -.19 * delay * (*avg) * (1 - slip);
					} else * avg = 0;
					double reach = lim(dx, K[17]), kick = K[18] * speed - reach;
					response[k] = kick + lim(dx, gait ? .22 : .15);
					drift[k] = dx + kick + .72 * slip * reach +
							   mem[4] * sat((24 - issued) / 12.) * (reach + lim(.18 * speed, .18));
				}
			if (i) {
				// Calculate each body map once at stage entry, including both ankle maps.
				double align[4], inv[4];
				if (goal.low) {
					mju_negQuat(inv, goal.r[0]);
					mju_mulQuat(align, d->xquat + 4, inv);
				}
				const int slot[] = {3, 6, 2, 5, 8, 9, 10, 11, 12, 13};
				const int joint[] = {25, 31, 23, 29, 4, 6, 9, 11, 13, 16};
				FOR (b, goal.low ? 10 : 2) {
					int id = m->jnt_bodyid[joint[b]], a = slot[b];
					Input point = d->xpos + 3 * id;
					double j[6][V], e[6], ang[3];
					mj_jacBody(m, d, *j, b < 2 ? j[3] : NULL, id);
					if (b < 2) {
						mju_sub3(e, point, goal.p[a]);
						mju_subFrom(e, goal.drift, 2);
						mju_subQuat(ang, d->xquat + 4 * id, goal.r[a]);
						mju_mulMatVec3(e + 3, d->xmat + 9 * id, ang);
						FOR (k, 6) {
							FOR (axis, V)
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
			if (goal.turn) mju_copy3(goal.com, d->subtree_com + 3);
			if (goal.spin)
				FOR (k, 2) goal.pivot[k] = d->subtree_com[3 + k] - d->xpos[3 * shoe.ankle[goal.spin < 0] + k];
			mju_subFrom(goal.icp, d->subtree_com + 3, 2);
			// Limit changes of motor target when the predicted torso motion
			// and recent corrections indicate loss of support.
			if (i == 5 && gait && view[0].low < .15) {
				double tilt = fabs(d->xmat[17] - up(goal.r[0])), drop = goal.p[0][2] - d->xpos[5];
				risk = sat((fmax(3.2 * tilt, 10 * drop) - .34) * 2.6) * sat((mem[25] - .075) * 16);
			}
			goal.brake = !lean && gait && low < .1 ? delay : 0;
			view[i] = goal;
			if (exact)
				FOR (k, sub - 1) {
					if (cpu() >= deadline) goto timeout;
					if (!tick(m, d, drives)) goto failed;
				}
		}
		K[24] *= 1 - .58 * risk;
		K[39] += .4 * risk;
		mem[2] = steps;
		_Alignas(64) row P[N];
		for (int i = steps; i >= 0; i--) {
			int map_stage = (i + 2) / 5 * 5;
			if (map_stage > steps || i == steps) map_stage = steps;
			if (cpu() >= deadline) goto timeout;
			if (!backward(m, plan + i, plan + map_stage, view[i], P, i == steps, i, K, drives)) goto failed;
		}
		if (!seed) break;
		seed = 0;
		repeat = 1;
		warm = steps;
		steps = 12;
		mju_copy(d->qpos, plan->q, Q);
		mju_copy(d->qvel, plan->v, V);
		K[24] /= 1 - .58 * risk;
		K[39] -= .4 * risk;
		risk = 0;
	} while (1);
	if (cpu() >= deadline) goto timeout;
	m->opt.timestep = dt;
	out[0] = out[1] = 0;
	FOR (a, U) {
		int j = motor(a);
		double u = plan->u[j] + lim(relax * plan->F[a][B], K[24]);
		if (issued) {
			double old = view[0].prev[j];
			// On broad support, center the command between the adjacent targets.
			double du = lim(old - u, .5);
			double next = plan[1].u[j] + (steps > 1 ? lim(relax * plan[1].F[a][B], K[24]) : 0);
			double rho = (j >= 19 ? K[22] : K[23]) + .10 * view[0].low + .25 * brake;
			double w = gait ? sat((view[0].low - .1) * 1.25) : 0;
			u += rho * du + w * ((.29 - rho) * du + .31 * lim(next - u, .5));
		}
		// Brake before a projected joint stop at command arrival.
		double v0 = plan->v[j + 6], v1 = plan[1].v[j + 6], speed = .7 * v0 + .3 * v1;
		double z = mix(plan->q[j + 7] + .023 * v0, plan[1].q[j + 7] + .012 * v1, .36);
		u -= lim(5 * stop(m, j, z, .5, .019), .37);
		u -= .04 * lim(excess(speed, j, .85, drives), 5);
		out[j] = u;
	}
	double du[U];
	mju_sub(du, out + 2, plan->u + 2, U);
	mem[25] = gait ? .68 * mem[25] + .32 * mju_norm(du, U) / sqrt(U) : 0;
	return -1;
timeout:
	m->opt.timestep = dt;
	mem[2] = 0;
	mju_copy(out, backup, 31);
	return -2;
failed:
	m->opt.timestep = dt;
	return -89;
}
