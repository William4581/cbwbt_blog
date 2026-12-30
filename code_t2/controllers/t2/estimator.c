// State estimator for the T2: pose, velocity, command delay and calibration from joint encoders, one IMU and the targets sent so far.
// The model and mjData are private to this episode.
#include <mujoco/mujoco.h>

#define FOR(i, n) for (int i = 0; i < (n); i++)
#define REVERSE(i, n) for (int i = (n); i--;)
#define DT .005
#define SQUARE(x) ((x) * (x))
#define SAVED_STATE (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

// One contiguous 72-double row from the Python wrapper.
typedef double Vec3[3];
typedef struct {
    Vec3 gyro, accel;
    double quat[4], position[31], rate[31];
} Sample;

// Tangent-state covariance. The 37 position errors use three rotation coordinates.
// OUTPUTS counts the 37 rates and three IMU velocities predicted together.
enum {
    NV = 37, // velocity block, following 37 pose coordinates
    OUTPUTS = 40,
    COM = 74,      // trunk center-of-mass displacement in body coordinates
    FRICTION = 77, // log of the foot coefficient relative to 0.6
    BIAS = 78,
    MODES = 6,
    IMU = BIAS + MODES, // three auxiliary site velocities
    SIZE = 88
};

typedef float Row[SIZE];
#define VELOCITY_VARIANCE(i) P[NV + i][NV + i]
typedef struct {
    Row P[SIZE];
    double loss[11];        // relative cumulative costs for delays 0 through 10 ticks
    double com[3], bias[MODES + 1]; // bias[0] is always zero
    double half_yaw, drift, last_quat[4], log_friction;
    int lag, issued_at[8], applied, jitter;
    Vec3 tilt;
} Filter;

// Covariance and corrections are floats. MuJoCo state and dynamics are doubles.
static inline void add_row(int width, float *restrict dest, float *src, float scale) {
    FOR (i, width)
        dest[i] += scale * src[i];
}

// The two solves have widths 88 and 40, both multiples of eight.
// Gather into one row per pivot. In the backward pass read the unscaled
// rows from higher indices in elimination order. Apply the diagonal only
// on the way forward, before adding earlier rows.
typedef float Lane __attribute__((vector_size(32), aligned(4), may_alias));
_Static_assert(SIZE % 8 == 0 && OUTPUTS % 8 == 0, "covariance width");
__attribute__((always_inline)) static inline void solve(
        double factor[NV][NV], int width, float rhs[restrict][width]) {
    REVERSE (i, NV) {
        Lane y[SIZE / 8];
        FOR (t, width / 8) y[t] = ((Lane *)rhs[i])[t];
        for (int j = NV - 1; j > i; j--) {
            if (factor[j][i]) {
                float a = factor[j][i];
                FOR (t, width / 8) y[t] += a * ((Lane *)rhs[j])[t];
            }
        }
        FOR (t, width / 8) ((Lane *)rhs[i])[t] = y[t];
    }
    FOR (i, NV) {
        Lane y[SIZE / 8];
        FOR (t, width / 8) y[t] = (float)factor[i][i] * ((Lane *)rhs[i])[t];
        FOR (j, i) {
            if (factor[i][j]) {
                float a = factor[i][j];
                FOR (t, width / 8) y[t] += a * ((Lane *)rhs[j])[t];
            }
        }
        FOR (t, width / 8) ((Lane *)rhs[i])[t] = y[t];
    }
}

// An ordinary drive without contact has only its own spring and damping
// coefficients. In the dense vector dot product these two contributions
// accumulate in separate lanes. Keep both products rounded before the sum.
__attribute__((optimize("fp-contract=off")))
static void drive_row(float *restrict out, float *row, Row *cross, int k) {
    FOR (j, OUTPUTS)
        out[j] = row[k] * cross[j][k] + row[NV + k] * cross[j][NV + k];
}

// Symmetric covariance tiles. After propagation
// average both triangles. After direct observations only the upper is valid.
typedef float Four __attribute__((vector_size(16), aligned(4), may_alias));
typedef int Indices __attribute__((vector_size(16)));
static inline void transpose4(Four *r) {
    Four a = __builtin_shuffle(r[0], r[1], (Indices){0, 4, 1, 5});
    Four b = __builtin_shuffle(r[0], r[1], (Indices){2, 6, 3, 7});
    Four c = __builtin_shuffle(r[2], r[3], (Indices){0, 4, 1, 5});
    Four d = __builtin_shuffle(r[2], r[3], (Indices){2, 6, 3, 7});
    r[0] = __builtin_shuffle(a, c, (Indices){0, 1, 4, 5});
    r[1] = __builtin_shuffle(a, c, (Indices){2, 3, 6, 7});
    r[2] = __builtin_shuffle(b, d, (Indices){0, 1, 4, 5});
    r[3] = __builtin_shuffle(b, d, (Indices){2, 3, 6, 7});
}
static void mirror(Row *P, int average) {
    for (int i = 0; i < SIZE; i += 4) {
        for (int j = 0; j < i; j += 4) {
            Four upper[4];
            FOR (k, 4) upper[k] = *(Four *)&P[j + k][i];
            if (average) {
                Four lower[4];
                FOR (k, 4) lower[k] = *(Four *)&P[i + k][j];
                transpose4(lower);
                FOR (k, 4) *(Four *)&P[j + k][i] = upper[k] = .5f * (upper[k] + lower[k]);
            }
            transpose4(upper);
            FOR (k, 4) *(Four *)&P[i + k][j] = upper[k];
        }
        FOR (k, 4) FOR (j, k) {
            float *a = &P[i + k][i + j], *b = &P[i + j][i + k];
            *a = *b = average ? .5f * (*a + *b) : *b;
        }
    }
}

// Hip and ankle errors share two modes per side. Each knee has its own.
static int mode(int j) {
    static const int leg[31] = {[19] = 1, 2, 0, 3, 1, 2, 4, 5, 0, 6, 4, 5};
    return leg[j];
}

// Expand only the rows consumed by covariance propagation. Opposite
// edges can have different column patterns. Both use fixed-size storage.
static void edge(double *row, const mjData *d, int c) {
    int a=d->efc_J_rowadr[c];
    FOR (j,d->efc_J_rownnz[c])
        row[d->efc_J_colind[a+j]]=d->efc_J[a+j];
}

// The accelerometer and rotation updates depend on several state variables.
static void up(Row *P, float *delta, float *row, float residual, float variance) {
    Row projected = {0};
    FOR (j, SIZE)
        if (row[j]) {
            add_row(SIZE, projected, P[j], row[j]);
            residual -= delta[j] * row[j];
        }
    FOR (j, SIZE)
        variance += projected[j] * row[j];
    float precision = 1 / fmaxf(1e-10f, variance);
    add_row(SIZE, delta, projected, residual * precision);
    FOR (j, SIZE)
        add_row(SIZE, P[j], projected, -projected[j] * precision);
}

// Direct readings select one coordinate each. Defer covariance writes for
// four readings, correcting the next column with all earlier innovations.
__attribute__((optimize("no-associative-math"))) static void observe(Row *restrict P, float *delta, int index, float z, float variance,
                    Row *restrict projections, int rank) {
    Row *gain = projections + 4;
    float *u = projections[rank];
    __builtin_memcpy(u, P[index], sizeof(Row));
    FOR (j, index) u[j] = P[j][index];
    FOR (k, rank) {
        FOR (j, index)
            u[j] -= projections[k][index] * gain[k][j];
        for (int j = index; j < SIZE; j++)
            u[j] -= gain[k][index] * projections[k][j];
    }
    float precision = 1 / fmaxf(1e-10f, variance + u[index]);
    float increment = (z - delta[index]) * precision;
    add_row(SIZE, delta, u, increment);
    FOR (j, SIZE)
        gain[rank][j] = precision * u[j];
    // Sweep by columns so all rows in a tile use the same four projections.
    if (rank == 3) {
        for (int t = 0; t < SIZE; t += 8) {
            for (int j = 0; j <= t; j += 8) {
                Lane x[8];
                FOR (r, 8) x[r] = *(Lane *)&P[j + r][t];
                FOR (k, 4) {
                    Lane y = *(Lane *)&projections[k][t];
                    FOR (r, 8) x[r] -= gain[k][j + r] * y;
                }
                FOR (r, 8) *(Lane *)&P[j + r][t] = x[r];
            }
        }
    }
}

// The trunk is the floating base. Compute its inertial wrench
// derivatives directly, without a whole-body inverse dynamics pass.
static void trunk(mjModel *m, mjData *d, const double *v, Row *transition) {
    double *R = d->xmat + 9, *omega = d->cvel + 6, scale = -DT * m->body_mass[1];
    Vec3 alpha, accel, r, t, x;
    mju_mulMatVec3(alpha, R, d->qacc + 3);
    mju_sub3(r, d->xipos + 3, d->xpos + 3);
    mju_sub3(accel, d->qacc, m->opt.gravity);
    mju_cross(t, omega, r);
    mju_cross(x, omega, t);
    mju_addTo3(accel, x);
    mju_cross(t, alpha, r);
    mju_addTo3(accel, t);
    // Match mj_rnePostConstraint after integration. The derivative of
    // the motion axes uses the original velocity, multiplied by the new
    // joint rates, adding v × (omega_new - omega_old) to acceleration.
    mju_mulMatVec3(t, R, d->qvel + 3);
    mju_subFrom3(t, omega);
    mju_cross(x, v, t);
    mju_addTo3(accel, x);
    FOR (axis, 3) {
        Vec3 e, force, torque;
        FOR (i, 3) e[i] = R[3 * i + axis];
        mju_cross(t, omega, e);
        mju_cross(force, omega, t);
        mju_cross(t, alpha, e);
        mju_addTo3(force, t);
        mju_cross(torque, e, accel);
        mju_cross(t, r, force);
        mju_addTo3(torque, t);
        mju_mulMatTVec3(x, R, torque);
        FOR (i, 3) {
            transition[i][COM + axis] = scale * force[i];
            transition[i + 3][COM + axis] = scale * x[i];
        }
    }
}

// Compare world up in the gyro-smoothed sensor frame and in the
// contact-corrected trunk frame. Their cross product is the small rotation
// taking sensor into trunk coordinates, excluding the unobservable heading.
// Estimate only their persistent discrepancy. This need not equal the mount.
static void align_force(Filter *f, const double *q, const double *accel, int tick, double *out) {
    double sensor[9], trunk[9], *tilt = f->tilt;
    Vec3 error, first, second;
    mju_quat2Mat(sensor, f->last_quat);
    mju_quat2Mat(trunk, q);
    mju_cross(error, sensor+6, trunk+6);
    // Let the initial gyro attitude settle. Do not learn from inversions.
    double up = mju_clip(2 * trunk[8] - 1, 0, 1);
    double gain = .015 * up * mju_clip((tick - 48) / 48., 0, 1);
    FOR (i,3) tilt[i] += gain * (mju_clip(error[i], -.03, .03) - tilt[i]);
    // Suppress corrections near the angular noise floor. Rotate through
    // second order so sustained support does not inflate vertical gravity.
    double w = up * fmax(0, 1 - 4e-5 / (1e-12 + mju_dot3(tilt, tilt)));
    mju_cross(first, tilt, accel);
    mju_cross(second, tilt, first);
    mju_addScl3(out, accel, first, w);
    mju_addToScl3(out, second, .5 * w * w);
}

// Native filter entry point. Each row spans 5 ms. end_tick is
// exclusive, and targets contains all issued commands in encoder coordinates.
double cpu(void);
// GCC nested functions capture this call's model and each trial's initial state.
_Static_assert(sizeof(Sample) == 72 * sizeof(double), "sensor layout");
_Static_assert(sizeof(Filter) <= 64000, "filter storage");
int f(mjModel *model, mjData *state, Filter *filter, Sample *sample,
      double targets[][31], int end_tick, int count, int issued, const double drives[3][31], double deadline) {
    double *qvel = state->qvel, *qpos = state->qpos, *orientation = qpos + 3,
           *last_quat = filter->last_quat, *loss = filter->loss;
    Row *P = filter->P;
    int *issued_at = filter->issued_at;

    // The T2 limits braking and acceleration symmetrically. Start from the
    // untapered EFFORT, SPEED and STALL arrays even for repeated trials.
    void lim(double *velocity) {
        FOR (i, 31) {
            double bound = mju_clip(drives[2][i] * (1 - fabs(velocity[i + 6]) / drives[1][i]), 0, drives[0][i]);
            model->actuator_forcerange[2 * i] = -bound;
            model->actuator_forcerange[2 * i + 1] = bound;
        }
    }

    // An eight-entry ring covers the lag search at four or more ticks per command.
    // After a missed decision, approximate the previous command's arrival from the
    // packet length. This sets a persistent flag for less regular timing.
    issued_at[issued % 8] = end_tick;
    if (issued && count > 4) {
        issued_at[(issued - 1) % 8] = end_tick - 3;
        filter->jitter = 1;
    }

    void align_yaw(double *out, double angle) {
        mju_mulQuat(out, (double[4]){cos(angle), 0, 0, sin(angle)}, sample->quat);
    }

    // Use one sparse solver configuration for every prediction.
    model->opt.iterations = 5;
    model->opt.ls_iterations = 8;

    // Start from the preview supplied by reset. Estimate half the yaw discrepancy
    // from the relative quaternion and refine it with the horizontal gyro direction.
    // The 7.7 term keeps slow spins from giving a large heading correction.
    if (!issued) {
        model->opt.jacobian = mjJAC_SPARSE;
        model->opt.disableflags |= mjDSBL_ISLAND;
        double difference[4], preview_spin[3], measured[4];
        mju_rotVecQuat(preview_spin, qvel + 3, orientation);
        mju_negQuat(measured, sample->quat);
        mju_mulQuat(difference, orientation, measured);
        filter->half_yaw = atan2(difference[3], *difference);
        align_yaw(orientation, filter->half_yaw);
        mju_rotVecQuat(measured, sample->gyro, orientation);
        filter->half_yaw +=
            .5 * atan2(preview_spin[1] * measured[0] - preview_spin[0] * measured[1],
                       7.7 + preview_spin[0] * measured[0] + preview_spin[1] * measured[1]);
        align_yaw(orientation, filter->half_yaw);
        mju_copy(last_quat, sample->quat, 4);
        FOR (i, 3)
            qvel[3 + i] += .9 * (sample->gyro[i] - qvel[3 + i]);
        FOR (i, 31) {
            qpos[7 + i] += .99 * (sample->position[i] - qpos[7 + i]);
            qvel[6 + i] += .02 * (sample->rate[i] - qvel[6 + i]);
        }
        FOR (i, NV) {
            P[i][i] = SQUARE(i / 3 == 1 ? .028 : .006);
            VELOCITY_VARIANCE(i) = SQUARE(i < 2 ? .17 : i == 2 ? .075 : i < 6 ? .11 : .04);
        }
        FOR (j, 3)
            P[COM + j][COM + j] = SQUARE(j ? .027 : .014);
        FOR (j, MODES)
            P[BIAS + j][BIAS + j] = SQUARE(j % 3 == 2 ? .003 : .00212);
        if (cpu() >= deadline) return -2;
        return 4;
    }

    // Refine the initial state only on a complete, contiguous first packet.
    if (issued == 1 && end_tick == 4 && count == 4) {
        // Each encoder reading estimates its starting angle after subtracting the integrated rates.
        FOR (j, 31) {
            double displacement = 0, sum = 0;
            FOR (k, count) {
                displacement += DT * sample[k].rate[j];
                sum += sample[k].position[j] - displacement - qpos[7 + j];
            }
            qpos[7 + j] += sum / (count + 1);
        }
    }

    // The trunk IMU sits at the free joint origin. Integrate the previous
    // frame's specific force and linearize it in that frame's orientation.
    void imu_velocity(double *world, Row *jac, double *accel) {
        mju_copy3(world, qvel);
        if (jac)
            FOR (i, 3)
                jac[i][NV + i] = 1;
        if (!accel) return;
        Vec3 local, rotated;
        mju_scl3(local, accel, DT);
        mju_rotVecQuat(rotated, local, orientation);
        mju_addTo3(world, rotated);
        world[2] -= DT * 9.81;
        FOR (i, 3) {
            Vec3 axis = {0}, cross;
            axis[i] = 1;
            mju_cross(cross, axis, local);
            mju_rotVecQuat(rotated, cross, orientation);
            FOR (k, 3)
                jac[k][i + 3] = rotated[k];
        }
    }

    // Advance every physical sample, including any extra rows after a late call.
    // Snapshot layout is 38 qpos, 37 qvel, then 37 solver warm-start values.
    int stopped = 0;
    for (int tick = end_tick - count; tick < end_tick; tick++, sample++) {
        double saved[112];
        mj_getState(model, state, saved, SAVED_STATE);
        Row transition[OUTPUTS] = {0}, imu_jac[3] = {0}, delta = {0};
        Vec3 inertial, predicted, rotation_error;
        Vec3 specific;
        align_force(filter, orientation, sample->accel, tick, specific);
        imu_velocity(inertial, transition + NV, specific);
        // Wait 100 ms before adapting foot friction. Then allow a slow random walk.
        if (tick == 20)
            P[FRICTION][FRICTION] = .0961;
        if (tick >= 20)
            P[FRICTION][FRICTION] += 2e-6;

        // On a safety stop consume all remaining measurements once,
        // retaining the last completed prediction's calibration and delay.
        if (stopped) goto inertial_only;
        if (cpu() >= deadline) {
inertial_only:
            stopped = 1;
            // A late trial may already have advanced the prior.
            mj_setState(model, state, saved, SAVED_STATE);
            mju_copy3(qvel,inertial);
            mju_copy3(qvel+3,sample->gyro);
            mju_copy(qvel+6,sample->rate,31);
            mj_integratePos(model,qpos,qvel,DT);
            FOR (i,31) qpos[7+i] = sample->position[i] - filter->bias[mode(i)];
            mju_quatIntegrate(last_quat,sample->gyro,DT);
            continue;
        }
        int candidate = issued - 1, last_trial = -1, winner = 0, first_tie = 0;
        double best = 1e30, loss_now = 0, winner_loss = 0;

        // A trial restores the snapshot and changes only the installed target.
        // The first trial computes kinematics and contacts. Later trials reuse those
        // velocity-stage results. The logarithmic loss reduces the influence
        // of large outliers in joint rates and estimated site velocity.
        double run(int target) {
            mj_setState(model, state, saved, SAVED_STATE);
            mju_copy(state->ctrl, targets[target], 31);
            lim(qvel);
            if (last_trial < 0)
                mj_step(model, state); else {
                mj_forwardSkip(model, state, mjSTAGE_VEL, 1);
                mj_implicit(model, state);
            }
            last_trial = target;
            imu_velocity(predicted, 0, 0);
            mju_subFrom3(predicted, inertial);
            double score = 0;
            FOR (joint, 31)
                score += 2 * log1p(2 * SQUARE(qvel[6 + joint] - sample->rate[joint]));
            return score + 3 * log1p(8e4 * mju_dot3(predicted, predicted));
        }

        double next[11];
        int lag = filter->lag;
        // Longer delays can only select the same or an earlier command. Reuse each
        // command's score for tied arrivals. Center the cumulative scores at zero,
        // and permanently prune hypotheses that fall 45 loss units behind.
        FOR (delay, 11) {
            if (loss[delay] < 45) {
                while (candidate && issued_at[candidate % 8] + delay > tick)
                    candidate--;
                if (candidate != last_trial) {
                    if (cpu() >= deadline) goto inertial_only;
                    loss_now = run(candidate);
                }
                if ((next[delay] = loss[delay] + loss_now) < best) {
                    best = next[delay];
                    winner = candidate;
                    winner_loss = loss_now;
                    first_tie = lag = delay;
                } else if (next[delay] == best && delay < 9) {
                    lag = (delay + first_tie) / 2;
                }
            } else {
                next[delay] = 1e30;
            }
        }

        // The apparent lag includes computation time. Near a switch, a large error
        // can justify testing a one-command neighbor. The unsigned comparison accepts
        // ages equal to the lag or one tick earlier. Once timing varies, require a
        // smaller improvement and prevent the current lag search from going backward.
        int previous = filter->applied, jitter = filter->jitter;
        if (jitter && winner < previous)
            winner = previous; else if (tick >= 16 && winner_loss > (jitter ? 11 : 26)) {
            int advancing = winner > previous, neighbor = winner + (advancing ? -1 : 1),
                age = tick - issued_at[(winner + !advancing) % 8];
            if (neighbor < issued && age >= 0 && (unsigned)(lag - age) < 2) {
                double alignment = 0, norm2 = 0;
                FOR (joint, 31) {
                    double change = targets[neighbor][joint] - targets[winner][joint];
                    alignment += change * (sample->rate[joint] - qvel[joint + 6]);
                    norm2 += change * change;
                }

                // The alignment check is informative only when the last trial was the winner.
                // Otherwise, test the neighbor directly.
                if (last_trial != winner || alignment > .15 * sqrt(norm2)) {
                    if (cpu() >= deadline) goto inertial_only;
                    double alternative = run(neighbor);
                    if (alternative + (jitter ? 1 : fmax(16, alternative)) < winner_loss) {
                        winner = neighbor;
                        jitter = 1;
                    }
                }
            }
        }

        // Restore the selected prediction before using its dynamics and contacts.
        // The timing override changes the active target but leaves the lag bank intact.
        if (last_trial != winner) {
            if (cpu() >= deadline) goto inertial_only;
            run(winner);
        }
        if (cpu() >= deadline) goto inertial_only;
        // Commit only after all competing targets and the winner are solved.
        FOR (i, 11) loss[i] = next[i] - best;
        filter->lag = lag;
        filter->jitter = jitter;
        filter->applied = winner;
        imu_velocity(predicted, imu_jac, 0);

        // Approximate clearance under the lowest capsule. A sudden horizontal
        // mismatch increases velocity uncertainty during impacts.
        double gap = .3;
        FOR (j, model->ngeom) {
            if (!j || !model->geom_contype[j]) continue;
            double *size = model->geom_size + 3 * j;
            gap = fmin(gap, state->geom_xpos[3 * j + 2] - *size -
                                fabs(state->geom_xmat[j * 9 + 8]) * size[1]);
        }
        double vertical_error = inertial[2] - predicted[2];
        double shock =
            SQUARE(predicted[0] - inertial[0]) + SQUARE(predicted[1] - inertial[1]) > .06 ? .13 : 0;
        double mismatch = mju_dist3(predicted, inertial);

        // Linearize one tick of implicit dynamics about the winning prediction.
        // Only unsaturated drives add implicit damping. A saturated drive
        // contributes no gain derivative. The speed-dependent bound is held fixed.
        {
            double mass[NV][NV];
            mj_fullM(model, state, *mass);
            FOR (j, 31) {
                int dof = j + 6;
                double damping = -DT * model->actuator_biasprm[10 * j + 2],
                       force = state->actuator_force[j],
                       *range = model->actuator_forcerange + 2 * j;

                if (force <= *range + .001 || force >= range[1] - .001)
                    continue;
                mass[dof][dof] += damping;
                transition[dof][dof] = -DT * model->actuator_gainprm[j * 10];
                transition[dof][NV + dof] = -damping;
                if (mode(j))
                    transition[dof][FRICTION + mode(j)] = transition[dof][dof];
            }

            trunk(model, state, saved + 38, transition);

            // A small unexplained velocity change near support can be a ground impulse.
            // For each support near the floor, map three possible impulses into rate space.
            // Save these directions for a low-rank addition to process covariance.
            double noise[6][NV];
            int directions = 0;
            if (mismatch > .004 && !shock) {
                double factor[NV][NV];
                FOR (j, 2) {
                    // Blend endpoints near the lowest part of the capsule sole.
                    int foot = model->jnt_bodyid[25 + j * 6];
                    double point[3] = {0}, jac[3][NV], total = 0;
                    FOR (i, model->body_geomnum[foot]) {
                        int g = model->body_geomadr[foot] + i;
                        if (!model->geom_priority[g]) continue;
                        double *size = model->geom_size + 3 * g;
                        FOR (end, 2) {
                            Vec3 p;
                            FOR (k, 3)
                                p[k] = state->geom_xpos[3 * g + k] +
                                       (end ? size[1] : -size[1]) * state->geom_xmat[9 * g + 3 * k + 2];
                            p[2] -= size[0];
                            double w = fmax(0, .0045 - p[2]);
                            mju_addToScl3(point, p, w);
                            total += w;
                        }
                    }
                    if (!total) continue;
                    if (!directions) {
                        mju_copy(*factor, *mass, NV * NV);
                        mju_cholFactor(*factor, NV, 1e-8);
                    }
                    mju_scl3(point, point, 1 / total);
                    mj_jac(model, state, *jac, 0, point, foot);
                    FOR (i, 3) {
                        mju_cholSolve(noise[directions], *factor, jac[i], NV);
                        FOR (k, NV)
                            noise[directions][k] *= (i == 2 ? 10 : 5) * mismatch;
                        directions++;
                    }
                }
            }

            // Approximate the response of active constraints using dense Jacobians.
            // Opposite edges of the same friction pyramid share a normal and have
            // opposing tangents. Averaging them isolates the normal stiffness. Their
            // difference drives the log-friction derivative at priority geometries.
            FOR (constraint, state->nefc) {
                if (state->efc_state[constraint] == mjCNSTRSTATE_QUADRATIC) {
                    double jac[NV]={0}, other[NV]={0};
                    edge(jac,state,constraint);
                    double *kbip = state->efc_KBIP + constraint * 4, *peer = jac;
                    if (state->efc_type[constraint] == mjCNSTR_CONTACT_PYRAMIDAL) {
                        mjContact *contact = state->contact + state->efc_id[constraint];
                        int first = contact->efc_address,
                            opposite = first + ((constraint - first) ^ 1);
                        edge(other,state,opposite);
                        peer = other;
                        int *priority = model->geom_priority;
                        if (priority[contact->geom[0]] || priority[contact->geom[1]]) {
                            double force = state->efc_force[constraint],
                                   relative = kbip[1] * (state->efc_vel[constraint] -
                                                         state->efc_vel[opposite]);
                            FOR (i, NV)
                                relative += (jac[i] - peer[i]) * state->qacc[i];
                            double mu2 = SQUARE(*contact->friction);
                            double derivative = -2 * (1 + mu2 / (1 + mu2)) * force -
                                                .5 * state->efc_D[constraint] * relative;
                            FOR (i, NV) {
                                transition[i][FRICTION] +=
                                    DT * (.5 * (jac[i] - peer[i]) * force + jac[i] * derivative);
                            }
                        }
                    }
                    FOR (i, NV) {
                        if (jac[i]) {
                            double weight = state->efc_D[constraint] * jac[i];
                            FOR (j, NV) {
                                mass[i][j] += weight * jac[j];
                                transition[i][j] -=
                                    DT * weight * kbip[0] * kbip[2] * (jac[j] + peer[j]) * .5;
                                transition[i][NV + j] -= DT * weight * kbip[1] * jac[j];
                            }
                        }
                    }
                }
            }

            // A measured joint angle includes its bias. Subtract the physical-angle
            // derivative when converting to bias coordinates. The one-based mode id
            // makes FRICTION + id equal to BIAS + id - 1.
            FOR (j, 31) {
                if (mode(j)) {
                    FOR (i, NV)
                        transition[i][FRICTION + mode(j)] -= transition[i][6 + j];
                }
            }

            // Reverse elimination stores inverse pivots and negative multipliers in
            // the lower triangle. Reuse the factor for both covariance products.
            REVERSE (i, NV) {
                mass[i][i] = 1 / mass[i][i];
                REVERSE (j, i) {
                    if (mass[i][j]) {
                        double multiplier = -mass[i][j] * mass[i][i];
                        FOR (k, j + 1)
                            mass[j][k] += multiplier * mass[i][k];
                        mass[i][j] = multiplier;
                    }
                }
            }

            // Form cross_cov = F P and output_cov = F P F^T for the changed rows.
            // F applies inverse effective inertia to the rate increments and adds
            // the identity on old rates. Its final three rows predict IMU velocity.
            Row cross_cov[OUTPUTS];
            float output_cov[OUTPUTS][OUTPUTS];
            // Record sparsity while forming the first product. Real contacts
            // and sensor rows can alter any pattern, so test every tick.
            unsigned char column[OUTPUTS][IMU];
            int used[OUTPUTS] = {0};
            FOR (i, OUTPUTS) {
                Lane x[SIZE / 8] = {0};
                FOR (k, IMU) if (transition[i][k]) {
                    column[i][used[i]++] = k;
                    FOR (j, SIZE / 8)
                        x[j] += transition[i][k] * ((Lane *)P[k])[j];
                }
                __builtin_memcpy(cross_cov[i], x, sizeof x);
            }
            solve(mass, SIZE, cross_cov);
            FOR (i, NV)
                add_row(SIZE, cross_cov[i], P[NV + i], 1);
            FOR (i, OUTPUTS) {
                if (!used[i]) {
                    __builtin_memset(output_cov[i], 0, sizeof output_cov[i]);
                } else if (used[i] == 2 && column[i][1] == column[i][0] + NV) {
                    drive_row(output_cov[i], transition[i], cross_cov, column[i][0]);
                } else {
                    FOR (j, OUTPUTS) {
                        float sum = 0;
                        FOR (k, SIZE)
                            sum += transition[i][k] * cross_cov[j][k];
                        output_cov[i][j] = sum;
                    }
                }
            }
            solve(mass, OUTPUTS, output_cov);
            FOR (i, NV)
                FOR (j, OUTPUTS)
                    output_cov[i][j] += cross_cov[j][NV + i];
            FOR (i, OUTPUTS) {
                int index = i < NV ? NV + i : IMU + i - NV;
                FOR (j, IMU) {
                    if (j < NV || j >= COM)
                        P[index][j] = P[j][index] = cross_cov[i][j];
                }
                FOR (j, OUTPUTS)
                    P[index][j < NV ? NV + j : IMU + j - NV] = output_cov[i][j];
            }

            // Add process noise for acceleration, impacts and possible support impulses.
            FOR (i, NV) {
                VELOCITY_VARIANCE(i) += SQUARE((i < 3    ? .0014
                                             : i < 6  ? .013
                                             : i >= 25 ? .028
                                                       : .012) +
                                            .08 * fabs(qvel[i] - saved[38 + i]));
                if (i < 2)
                    VELOCITY_VARIANCE(i) += shock;
                FOR (direction, directions)
                    FOR (j, NV)
                        P[NV + i][NV + j] += noise[direction][i] * noise[direction][j];
            }

            // Integrate velocity uncertainty into pose on both sides and restore symmetry.
            FOR (i, NV)
                add_row(SIZE, P[i], P[NV + i], DT);
            FOR (i, SIZE)
                FOR (j, NV)
                    P[i][j] += DT * P[i][NV + j];
            mirror(P, 1);
        }

        // Inflate uncertainty further when the measured motion disagrees with the model.
        double rate_error = 0;
        FOR (i, 31)
            rate_error += SQUARE(qvel[i + 6] - sample->rate[i]);
        FOR (i, NV) {
            VELOCITY_VARIANCE(i) += SQUARE((i < 3 ? .42 : i < 6 ? 2.4 : 4) * mismatch);
            if (rate_error > 5.2 || shock)
                VELOCITY_VARIANCE(i) += i < 3 ? .0001 : i < 6 ? .004 : .08;
        }

        // Constrain the predicted site speed to the accelerometer-integrated speed.
        // The auxiliary IMU columns preserve correlation with the previous state.
        FOR (i, 3) {
            imu_jac[i][IMU + i] = -1;
            up(P, delta, imu_jac[i], inertial[i] - predicted[i], 1.1e-6);
        }

        // Track heading drift relative to gyro integration. Reuse predicted as a
        // world-frame rotation error here. Feed horizontal error back slowly and
        // reserve the vertical component for the heading correction.
        mju_quatIntegrate(last_quat, sample->gyro, DT);
        mju_subQuat(rotation_error, sample->quat, last_quat);
        mju_rotVecQuat(predicted, rotation_error, last_quat);
        filter->drift += .045 * (predicted[2] * tick / (tick + 195.) - filter->drift);
        predicted[2] = 0;
        double corrected[4] = {1};
        mju_quatIntegrate(corrected, predicted, .021);
        mju_mulQuat(last_quat, corrected, last_quat);
        align_yaw(corrected, filter->half_yaw - .5 * filter->drift);

        // Fuse the well-observed combination of local rotation errors first,
        // then apply weaker direct rotation, angular-rate and encoder observations.
        mju_subQuat(rotation_error, corrected, orientation);
        double rotation[9];
        mju_quat2Mat(rotation, orientation);
        double length = hypot(rotation[7], rotation[8]) + 1e-7, sine = rotation[7] / length,
               cosine = rotation[8] / length;
        up(P, delta, (Row){[4] = sine, cosine},
           rotation_error[1] * sine + rotation_error[2] * cosine, 7.06e-6);
        // The transition matrix is free to hold temporary observation rows.
        FOR (i, 34) {
            int j = i - 3, rank = 2 * (i % 2);
            double angle = i < 3 ? rotation_error[i] : sample->position[j] - qpos[i + 4] - filter->bias[mode(j)];
            double speed = (i < 3 ? sample->gyro[i] : sample->rate[j]) - qvel[i + 3];
            observe(P, delta, i + 3, angle, i < 3 ? .00084 : .0000333, transition, rank);
            observe(P, delta, NV + i + 3, speed, i < 3 ? .01333 : .08333, transition, rank + 1);
        }
        mirror(P, 0);

        // Inject the correction into the private state. Remove encoder bias from
        // physical angles and apply the corresponding actuator offset to future targets.
        double dx[NV];
        FOR (i, NV) {
            dx[i] = delta[i];
            qvel[i] += delta[NV + i];
        }
        FOR (i, MODES)
            filter->bias[i + 1] += delta[BIAS + i];
        FOR (j, 31) {
            if (mode(j)) {
                dx[j + 6] -= delta[FRICTION + mode(j)];
                model->actuator_biasprm[10 * j] =
                    -filter->bias[mode(j)] * model->actuator_gainprm[10 * j];
            }
        }
        mj_integratePos(model, qpos, dx, 1);

        // An upward acceleration with a predicted air gap suggests missed support.
        // Lower the estimate conservatively to let the next prediction make contact.
        if (gap > 0 && vertical_error > .016 + gap) {
            double correction = fmin(gap, .06);
            qpos[2] -= .7 * correction;
            qvel[2] -= .015 * correction / DT;
        }

        // Update the private model, limiting both friction increments and total shift.
        filter->log_friction =
            mju_clip(filter->log_friction + mju_clip(delta[FRICTION], -.07, .07), -.7, .7);
        FOR (i, model->ngeom) {
            if (model->geom_priority[i])
                model->geom_friction[3 * i] = .6 * exp(filter->log_friction);
        }
        FOR (i, 3) {
            double offset = mju_clip(filter->com[i] + delta[COM + i], -.12, .12);
            model->body_ipos[3 + i] += offset - filter->com[i];
            filter->com[i] = offset;
        }

    }

    if (stopped) return -2;
    if (cpu() >= deadline) return -2;
    // Search up to ten ticks to accommodate compute time. Report the full lag.
    return filter->lag;
}
