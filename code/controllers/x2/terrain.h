// Box terrain shared by the planner and the estimator.
// The terrain is every box geom of the world body; the floor is the plane z = 0.
#include <math.h>
#include <mujoco/mujoco.h>

#define MAXBOX 48
typedef struct {
	double c[3], h[3], cs, sn;  // centre, half sizes, cosine and sine of the yaw
} TBox;
typedef struct {
	int n;
	TBox b[MAXBOX];
} Terrain;

// Keep the boxes within `radius` of a point. Pass NULL to keep all.
static void terrain_read(const mjModel *m, Terrain *t, const double *near, double radius) {
	t->n = 0;
	for (int g = 0; g < m->ngeom && m->geom_bodyid[g] == 0; g++) {
		if (m->geom_type[g] != mjGEOM_BOX || t->n == MAXBOX) continue;
		const double *p = m->geom_pos + 3 * g, *s = m->geom_size + 3 * g, *q = m->geom_quat + 4 * g;
		if (near && hypot(p[0] - near[0], p[1] - near[1]) > radius + hypot(s[0], s[1])) continue;
		TBox *b = t->b + t->n++;
		double yaw = atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]));
		for (int k = 0; k < 3; k++) b->c[k] = p[k], b->h[k] = s[k];
		b->cs = cos(yaw), b->sn = sin(yaw);
	}
}

// Height of the walkable surface under (x, y). `margin` widens every top.
static double terrain_height(const Terrain *t, double x, double y, double margin) {
	double z = 0;
	for (int i = 0; i < t->n; i++) {
		const TBox *b = t->b + i;
		double dx = x - b->c[0], dy = y - b->c[1];
		if (fabs(b->cs * dx + b->sn * dy) <= b->h[0] + margin && fabs(b->cs * dy - b->sn * dx) <= b->h[1] + margin)
			z = fmax(z, b->c[2] + b->h[2]);
	}
	return z;
}

// Highest surface under (x, y) that lies below z + slack: what a body at height z can rest on.
static double terrain_below(const Terrain *t, double x, double y, double z, double slack) {
	double out = 0;
	for (int i = 0; i < t->n; i++) {
		const TBox *b = t->b + i;
		double dx = x - b->c[0], dy = y - b->c[1], top = b->c[2] + b->h[2];
		if (top <= z + slack && top > out && fabs(b->cs * dx + b->sn * dy) <= b->h[0] &&
		    fabs(b->cs * dy - b->sn * dx) <= b->h[1])
			out = top;
	}
	return out;
}

// Signed distance from p to the floor and the boxes, and the unit normal out of the nearest surface.
// A point up to 4 cm under a top leaves through that top; deeper points leave through the nearest face.
static double terrain_sdf(const Terrain *t, const double *p, double *n) {
	double best = p[2], side = 1e9, sn[3] = {0, 0, 1};
	int inside = 0;
	n[0] = n[1] = 0, n[2] = 1;
	for (int i = 0; i < t->n; i++) {
		const TBox *b = t->b + i;
		double dx = p[0] - b->c[0], dy = p[1] - b->c[1];
		double l[3] = {b->cs * dx + b->sn * dy, b->cs * dy - b->sn * dx, p[2] - b->c[2]}, d[3], out[3], dist = 0;
		for (int k = 0; k < 3; k++) {
			d[k] = fabs(l[k]) - b->h[k];
			out[k] = d[k] > 0 ? (l[k] > 0 ? d[k] : -d[k]) : 0;
			dist += out[k] * out[k];
		}
		if (dist > 0) {
			dist = sqrt(dist);
			if (dist < best) {
				best = dist;
				n[0] = (b->cs * out[0] - b->sn * out[1]) / dist;
				n[1] = (b->sn * out[0] + b->cs * out[1]) / dist;
				n[2] = out[2] / dist;
			}
			continue;
		}
		inside = 1;
		for (int k = 0; k < 2; k++)
			if (-d[k] < side) {
				side = -d[k];
				double s = l[k] > 0 ? 1 : -1;
				sn[0] = s * (k ? -b->sn : b->cs), sn[1] = s * (k ? b->cs : b->sn), sn[2] = 0;
			}
	}
	if (!inside) return best;
	double up = terrain_height(t, p[0], p[1], 0) - p[2];
	if (up <= .04 || up <= side) {
		n[0] = n[1] = 0, n[2] = 1;
		return -up;
	}
	n[0] = sn[0], n[1] = sn[1], n[2] = sn[2];
	return -side;
}
