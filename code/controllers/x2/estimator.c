// State estimator for the X2: pose, velocity, command delay and calibration from joint encoders, one IMU and the targets sent so far.
// The model and mjData are private to this episode.
#include <mujoco/mujoco.h>

#include "terrain.h"

#define DT .005
#define SQUARE(x) ((x) * (x))
#define SAVED_STATE (mjSTATE_QPOS | mjSTATE_QVEL | mjSTATE_WARMSTART)

// One contiguous 72-double row from the Python wrapper.
typedef struct {
    double gyro[3], accel[3], quat[4], position[31], rate[31];
} Sample;

// Tangent-state covariance. The 37 position errors use three rotation coordinates.
// OUTPUTS counts the 37 rates and three IMU velocities predicted together.
enum {
    NV = 37, // velocity block, following 37 pose coordinates
    OUTPUTS = 40,
    COM = 74,      // torso center-of-mass displacement in body coordinates
    FRICTION = 77, // log of the foot coefficient relative to 0.6
    BIAS = 78,     // six grouped leg encoder offsets
    IMU = 84,      // three auxiliary site velocities, then one unused slot
    SIZE = 88
};

typedef float Row[SIZE];
typedef struct {
    Row P[SIZE];
    double loss[11];        // relative cumulative costs for delays 0 through 10 ticks
    double com[3], bias[7]; // bias[0] is always zero
    double half_yaw, drift, last_quat[4], log_friction;
    int lag, issued_at[8], applied, jitter;
} Filter;

// Covariance and corrections are floats. MuJoCo state and dynamics are doubles.
static void add_scaled(float *restrict dest, float *src, float scale) {
    for (int i = 0; i < SIZE; i++) {
        dest[i] += scale * src[i];
    }
}

// Site speed is base translation plus the velocity of the rotating lever arm.
// With an accelerometer reading this also predicts the velocity one tick later
// by integrating specific force in the body frame, then subtracting gravity.
// Optional Jacobian columns cover translation, small rotations and angular rate.
static void imu_velocity(double *world, Row *jac, double *qpos, double *qvel, double *arm,
                         double *accel) {
    double local[3];
    mju_cross(local, qvel + 3, arm);
    if (accel) {
        mju_addToScl3(local, accel, DT);
    }
    mju_rotVecQuat(world, local, qpos + 3);
    mju_addTo3(world, qvel);
    if (accel) {
        world[2] -= DT * 9.81;
    }
    if (jac) {
        for (int i = 0; i < 3; i++) {
            double axis[3] = {!i, i == 1, i == 2}, cross[3], derivative[3];
            jac[i][NV + i] = 1;
            for (int j = 0; j < 2; j++) {
                mju_cross(cross, axis, j ? arm : local);
                mju_rotVecQuat(derivative, cross, qpos + 3);
                for (int k = 0; k < 3; k++) {
                    jac[k][NV * j + i + 3] = derivative[k];
                }
            }
        }
    }
}

// Apply the factored inverse effective inertia to every right-hand side.
// Only the first NV rows need solving. The three IMU rows pass through.
static void solve(double factor[NV][NV], int width, float rhs[restrict][width]) {
    for (int i = NV; i--;) {
        for (int j = 0; j < i; j++) {
            if (factor[i][j]) {
                for (int k = 0; k < width; k++) {
                    rhs[j][k] += (float)factor[i][j] * rhs[i][k];
                }
            }
        }
        for (int k = 0; k < width; k++) {
            rhs[i][k] *= (float)factor[i][i];
        }
    }
    for (int i = 0; i < NV; i++) {
        for (int j = 0; j < i; j++) {
            if (factor[i][j]) {
                for (int k = 0; k < width; k++) {
                    rhs[i][k] += (float)factor[i][j] * rhs[j][k];
                }
            }
        }
    }
}

// Leg encoder modes. Hip and ankle pitch share an offset on each side,
// as do hip and ankle roll. Each knee has its own offset. Zero selects none.
static int id[31] = {1, 2, 0, 3, 1, 2, 4, 5, 0, 6, 4, 5};

// One scalar Kalman update. projected = P times the measurement row transposed.
// Apply the general rows first. Later direct observations use a single index
// and read only the upper triangle, which is mirrored after the last update.
// Rounding the row start down to 16 floats keeps the inner loop vector-friendly.
static void up(Row *P, float *delta, int index, float *row, float residual, float variance) {
    Row projected = {0};
    if (row) {
        for (int j = 0; j < SIZE; j++) {
            if (row[j]) {
                add_scaled(projected, P[j], row[j]);
                residual -= delta[j] * row[j];
            }
        }
        for (int j = 0; j < SIZE; j++) {
            variance += projected[j] * row[j];
        }
    } else {
        for (int j = 0; j < SIZE; j++) {
            projected[j] = j < index ? P[j][index] : P[index][j];
        }
        residual -= delta[index];
        variance += projected[index];
    }
    float precision = 1 / fmaxf(1e-10f, variance);
    add_scaled(delta, projected, residual * precision);
    for (int j = 0; j < SIZE; j++) {
        float gain = projected[j] * precision;
        for (int k = row ? 0 : j & ~15; k < SIZE; k++) {
            P[j][k] -= gain * projected[k];
        }
    }
}

// Entry point shared with the compact build. Each row spans 5 ms. end_tick is
// exclusive, and targets contains all issued commands in encoder coordinates.
// GCC nested functions capture this call's model and each trial's initial state.
_Static_assert(sizeof(Filter) <= 32000, "filter storage");
int f(mjModel *model, mjData *state, Filter *filter, Sample *sample,
      double targets[][31], int end_tick, int count, int issued) {
    double *qvel = state->qvel, *qpos = state->qpos, *orientation = qpos + 3,
           *arm = model->site_pos, *last_quat = filter->last_quat, *loss = filter->loss;
    Row *P = filter->P;
    int *issued_at = filter->issued_at;
    Terrain world;
    terrain_read(model, &world, qpos, 2.5);

    // Braking always has full torque. Recover that full limit before every trial
    // so the signed 90%-to-100% taper cannot accumulate, even after a reversal.
    void lim(double *velocity) {
        for (int i = 0; i < 31; i++) {
            double *range = model->actuator_forcerange + 2 * i, effort = fmax(-*range, range[1]),
                   speed = velocity[i + 6];
            *range = -effort;
            range[1] = effort;
            // Decode all 31 X2 speed ratings from the effort and drive index.
            range[speed > 0] *=
                fmax(0, fmin(1, 10 * (1 - fabs(speed) / (effort > 99    ? 11.936
                                                         : effort == 24 ? 15.077
                                                         : effort > 5   ? (i < 12 ? 13.087 : 13.088)
                                                         : i < 29       ? 4.188
                                                         : i < 30       ? 6.019
                                                                        : 6.28))));
        }
    }

    // An eight-entry ring covers the lag search at four or more ticks per command.
    // After a missed decision, approximate the previous command's arrival from the
    // packet length. This sets a persistent flag for less regular timing.
    issued_at[issued % 8] = end_tick;
    if (count > 4) {
        issued_at[(issued - 1) % 8] = end_tick - 3;
        filter->jitter = 1;
    }

    // Start from the preview supplied by reset. Estimate half the yaw discrepancy
    // from the relative quaternion and refine it with the horizontal gyro direction.
    // The 7.7 term keeps slow spins from giving a large heading correction.
    if (!issued) {
        model->opt.disableflags |= mjDSBL_ISLAND;
        double difference[4], preview_spin[3], measured[4];
        mju_rotVecQuat(preview_spin, qvel + 3, orientation);
        mju_negQuat(measured, sample->quat);
        mju_mulQuat(difference, orientation, measured);
        filter->half_yaw = atan2(difference[3], *difference);
        mju_mulQuat(orientation, (double[4]){cos(filter->half_yaw), 0, 0, sin(filter->half_yaw)},
                    sample->quat);
        mju_rotVecQuat(measured, sample->gyro, orientation);
        filter->half_yaw +=
            .5 * atan2(preview_spin[1] * measured[0] - preview_spin[0] * measured[1],
                       7.7 + preview_spin[0] * measured[0] + preview_spin[1] * measured[1]);
        mju_mulQuat(orientation, (double[4]){cos(filter->half_yaw), 0, 0, sin(filter->half_yaw)},
                    sample->quat);
        mju_copy(last_quat, sample->quat, 4);
        for (int i = 0; i < 3; i++) {
            qvel[3 + i] += .9 * (sample->gyro[i] - qvel[3 + i]);
        }
        for (int i = 0; i < 31; i++) {
            qpos[7 + i] += .99 * (sample->position[i] - qpos[7 + i]);
            qvel[6 + i] += .02 * (sample->rate[i] - qvel[6 + i]);
        }
        for (int i = 0; i < NV; i++) {
            P[i][i] = SQUARE(i < 3 ? .006 : i < 6 ? .028 : .006);
            P[NV + i][NV + i] = SQUARE(i < 2 ? .17 : i == 2 ? .075 : i < 6 ? .11 : .04);
        }
        for (int j = 0; j < 3; j++) {
            P[COM + j][COM + j] = SQUARE(j ? .027 : .014);
        }
        for (int j = 0; j < 6; j++) {
            P[BIAS + j][BIAS + j] = SQUARE(j % 3 == 2 ? .003 : .00212);
        }
        return 4;
    }

    // Advance every physical sample, including any extra rows after a late call.
    // Snapshot layout is 38 qpos, 37 qvel, then 37 solver warm-start values.
    for (int tick = end_tick - count; tick < end_tick; tick++, sample++) {
        double saved[112];
        mj_getState(model, state, saved, SAVED_STATE);
        Row transition[OUTPUTS] = {0}, imu_jac[3] = {0}, delta = {0};
        double inertial[3], predicted[3], rotation_error[3];
        imu_velocity(inertial, transition + NV, qpos, qvel, arm, sample->accel);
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
            if (last_trial < 0) {
                mj_step(model, state);
            } else {
                mj_forwardSkip(model, state, mjSTAGE_VEL, 1);
                mj_implicit(model, state);
            }
            last_trial = target;
            imu_velocity(predicted, 0, qpos, qvel, arm, 0);
            mju_subFrom3(predicted, inertial);
            double score = 0;
            for (int joint = 0; joint < 31; joint++) {
                score += 2 * log1p(2 * SQUARE(qvel[6 + joint] - sample->rate[joint]));
            }
            return score + 3 * log1p(8e4 * mju_dot3(predicted, predicted));
        }

        // Longer delays can only select the same or an earlier command. Reuse each
        // command's score for tied arrivals. Center the cumulative scores at zero,
        // and permanently prune hypotheses that fall 45 loss units behind.
        for (int delay = 0; delay < 11; delay++) {
            if (loss[delay] < 45) {
                while (candidate && issued_at[candidate % 8] + delay > tick) {
                    candidate--;
                }
                if (candidate != last_trial) {
                    loss_now = run(candidate);
                }
                if ((loss[delay] += loss_now) < best) {
                    best = loss[delay];
                    winner = candidate;
                    winner_loss = loss_now;
                    first_tie = filter->lag = delay;
                } else if (loss[delay] == best && delay < 9) {
                    filter->lag = (delay + first_tie) / 2;
                }
            } else {
                loss[delay] = 1e30;
            }
        }
        for (int i = 0; i < 11; i++) {
            loss[i] -= best;
        }

        // The apparent lag includes computation time. Near a switch, a large error
        // can justify testing a one-command neighbor. The unsigned comparison accepts
        // ages equal to the lag or one tick earlier. Once timing varies, require a
        // smaller improvement and prevent the current lag search from going backward.
        int previous = filter->applied, jitter = filter->jitter;
        if (jitter && winner < previous) {
            winner = previous;
        } else if (tick >= 16 && winner_loss > (jitter ? 11 : 26)) {
            int advancing = winner > previous, neighbor = winner + (advancing ? -1 : 1),
                age = tick - issued_at[(winner + !advancing) % 8];
            if (neighbor < issued && age >= 0 && (unsigned)(filter->lag - age) < 2) {
                double alignment = 0, norm2 = 0;
                for (int joint = 0; joint < 31; joint++) {
                    double change = targets[neighbor][joint] - targets[winner][joint];
                    alignment += change * (sample->rate[joint] - qvel[joint + 6]);
                    norm2 += change * change;
                }

                // The alignment check is informative only when the last trial was the winner.
                // Otherwise, test the neighbor directly.
                if (last_trial != winner || alignment > .15 * sqrt(norm2)) {
                    double alternative = run(neighbor);
                    if (alternative + (jitter ? 1 : fmax(16, alternative)) < winner_loss) {
                        winner = neighbor;
                        filter->jitter = 1;
                    }
                }
            }
        }

        // Restore the selected prediction before using its dynamics and contacts.
        // The timing override changes the active target but leaves the lag bank intact.
        filter->applied = winner;
        if (last_trial != winner) {
            run(winner);
        }
        imu_velocity(predicted, imu_jac, qpos, qvel, arm, 0);

        // Approximate clearance under the lowest capsule. A sudden horizontal
        // mismatch increases velocity uncertainty during impacts.
        double gap = .3;
        for (int j = 1; j < model->ngeom; j++) {
            if (!model->geom_bodyid[j]) {
                continue;
            }
            double *size = model->geom_size + 3 * j, *centre = state->geom_xpos + 3 * j,
                   low = centre[2] - *size - fabs(state->geom_xmat[j * 9 + 8]) * size[1];
            gap = fmin(gap, low - terrain_below(&world, centre[0], centre[1], low, .06));
        }
        double vertical_error = inertial[2] - predicted[2];
        double shock =
            SQUARE(predicted[0] - inertial[0]) + SQUARE(predicted[1] - inertial[1]) > .06 ? .13 : 0;
        double mismatch = mju_dist3(predicted, inertial);

        // Wait 100 ms before adapting foot friction. Then allow a slow random walk.
        if (tick == 20) {
            P[FRICTION][FRICTION] = .0961;
        }
        if (tick >= 20) {
            P[FRICTION][FRICTION] += 2e-6;
        }

        // Linearize one tick of implicit dynamics about the winning prediction.
        // Damping augments effective inertia even at saturation. A saturated drive
        // contributes no gain derivative. The speed-dependent bound is held fixed.
        {
            double mass[NV][NV];
            mj_fullM(model, state, *mass);
            for (int j = 0; j < 31; j++) {
                int dof = j + 6;
                double damping = -DT * model->actuator_biasprm[10 * j + 2],
                       force = state->actuator_force[j],
                       *range = model->actuator_forcerange + 2 * j;
                mass[dof][dof] += damping;
                if (force <= *range + .001 || force >= range[1] - .001) {
                    continue;
                }
                transition[dof][dof] = -DT * model->actuator_gainprm[j * 10];
                transition[dof][NV + dof] = -damping;
                if (id[j]) {
                    transition[dof][FRICTION + id[j]] = transition[dof][dof];
                }
            }

            // Body 18 is the torso. For each local COM shift, map the change in
            // inertial force and torque to generalized coordinates. Matrix and position
            // arrays use strides nine and three, giving offsets 162 and 54.
            double acceleration[6], velocity[6];
            mj_rnePostConstraint(model, state);
            mj_objectAcceleration(model, state, mjOBJ_BODY, 18, acceleration, 0);
            mj_objectVelocity(model, state, mjOBJ_BODY, 18, velocity, 0);
            for (int axis = 0; axis < 3; axis++) {
                double basis[3], cross[3], force[3], torque[3], generalized[NV] = {0};
                for (int i = 0; i < 3; i++) {
                    basis[i] = state->xmat[162 + 3 * i + axis];
                }
                mju_cross(cross, velocity, basis);
                mju_cross(force, velocity, cross);
                mju_cross(cross, acceleration, basis);
                mju_addTo3(force, cross);
                mju_cross(torque, basis, acceleration + 3);
                mj_applyFT(model, state, force, torque, state->xipos + 54, 18, generalized);
                for (int i = 0; i < NV; i++) {
                    transition[i][COM + axis] = -DT * model->body_mass[18] * generalized[i];
                }
            }

            // A small unexplained velocity change near support can be a ground impulse.
            // For each foot near the floor, map three possible impulses into rate space.
            // Save these directions for a low-rank addition to process covariance.
            double noise[6][NV];
            int directions = 0;
            if (mismatch > .004 && !shock) {
                double factor[NV][NV];
                mju_copy(*factor, *mass, NV * NV);
                mju_cholFactor(*factor, NV, 1e-8);
                for (int j = 0; j < 2; j++) {
                    int foot = 7 + j * 7;
                    double *rotation = state->xmat + 9 * foot, point[3], jac[3][NV];
                    mju_mulMatVec3(point, rotation,
                                   (double[3]){.038 - .087 * mju_clip(45 * rotation[6], -1, 1),
                                               -.034 * mju_clip(45 * rotation[7], -1, 1), -.073});
                    mju_addTo3(point, state->xpos + 3 * foot);
                    if (point[2] - terrain_below(&world, point[0], point[1], point[2], .06) > .0045) {
                        continue;
                    }
                    mj_jac(model, state, *jac, 0, point, foot);
                    for (int i = 0; i < 3; i++) {
                        mju_cholSolve(noise[directions], *factor, jac[i], NV);
                        for (int k = 0; k < NV; k++) {
                            noise[directions][k] *= (i == 2 ? 10 : 5) * mismatch;
                        }
                        directions++;
                    }
                }
            }

            // Approximate the response of active constraints using dense Jacobians.
            // Opposite edges of the same friction pyramid share a normal and have
            // opposing tangents. Averaging them isolates the normal stiffness. Their
            // difference drives the log-friction derivative at priority geometries.
            for (int constraint = 0; constraint < state->nefc; constraint++) {
                if (state->efc_state[constraint] == mjCNSTRSTATE_QUADRATIC) {
                    double *jac = state->efc_J + constraint * NV,
                           *kbip = state->efc_KBIP + constraint * 4, *peer = jac;
                    if (state->efc_type[constraint] == mjCNSTR_CONTACT_PYRAMIDAL) {
                        mjContact *contact = state->contact + state->efc_id[constraint];
                        int first = contact->efc_address,
                            opposite = first + ((constraint - first) ^ 1);
                        peer = state->efc_J + opposite * NV;
                        int *priority = model->geom_priority;
                        if (priority[contact->geom[0]] || priority[contact->geom[1]]) {
                            double force = state->efc_force[constraint],
                                   relative = kbip[1] * (state->efc_vel[constraint] -
                                                         state->efc_vel[opposite]);
                            for (int i = 0; i < NV; i++) {
                                relative += (jac[i] - peer[i]) * state->qacc[i];
                            }
                            double mu2 = SQUARE(*contact->friction);
                            double derivative = -2 * (1 + mu2 / (1 + mu2)) * force -
                                                .5 * state->efc_D[constraint] * relative;
                            for (int i = 0; i < NV; i++) {
                                transition[i][FRICTION] +=
                                    DT * (.5 * (jac[i] - peer[i]) * force + jac[i] * derivative);
                            }
                        }
                    }
                    for (int i = 0; i < NV; i++) {
                        if (jac[i]) {
                            double weight = state->efc_D[constraint] * jac[i];
                            for (int j = 0; j < NV; j++) {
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
            for (int j = 0; j < 12; j++) {
                if (id[j]) {
                    for (int i = 0; i < NV; i++) {
                        transition[i][FRICTION + id[j]] -= transition[i][6 + j];
                    }
                }
            }

            // Reverse elimination stores inverse pivots and negative multipliers in
            // the lower triangle. Reuse the factor for both covariance products.
            for (int i = NV; i--;) {
                mass[i][i] = 1 / mass[i][i];
                for (int j = i; j--;) {
                    if (mass[i][j]) {
                        double multiplier = -mass[i][j] * mass[i][i];
                        for (int k = 0; k < j + 1; k++) {
                            mass[j][k] += multiplier * mass[i][k];
                        }
                        mass[i][j] = multiplier;
                    }
                }
            }

            // Form cross_cov = F P and output_cov = F P F^T for the changed rows.
            // F applies inverse effective inertia to the rate increments and adds
            // the identity on old rates. Its final three rows predict IMU velocity.
            Row cross_cov[OUTPUTS] = {0};
            float output_cov[OUTPUTS][OUTPUTS];
            for (int i = 0; i < OUTPUTS; i++) {
                for (int k = 0; k < IMU; k++) {
                    if (transition[i][k]) {
                        add_scaled(cross_cov[i], P[k], transition[i][k]);
                    }
                }
            }
            solve(mass, SIZE, cross_cov);
            for (int i = 0; i < NV; i++) {
                add_scaled(cross_cov[i], P[NV + i], 1);
            }
            for (int i = 0; i < OUTPUTS; i++) {
                for (int j = 0; j < OUTPUTS; j++) {
                    float sum = 0;
                    for (int k = 0; k < SIZE; k++) {
                        sum += transition[i][k] * cross_cov[j][k];
                    }
                    output_cov[i][j] = sum;
                }
            }
            solve(mass, OUTPUTS, output_cov);
            for (int i = 0; i < NV; i++) {
                for (int j = 0; j < OUTPUTS; j++) {
                    output_cov[i][j] += cross_cov[j][NV + i];
                }
            }
            for (int i = 0; i < OUTPUTS; i++) {
                int index = i < NV ? NV + i : IMU + i - NV;
                for (int j = 0; j < IMU; j++) {
                    if (j < NV || j >= COM) {
                        P[index][j] = P[j][index] = cross_cov[i][j];
                    }
                }
                for (int j = 0; j < OUTPUTS; j++) {
                    P[index][j < NV ? NV + j : IMU + j - NV] = output_cov[i][j];
                }
            }

            // Add process noise for acceleration, impacts and possible support impulses.
            for (int i = 0; i < NV; i++) {
                P[NV + i][NV + i] += SQUARE((i < 3    ? .0014
                                             : i < 6  ? .013
                                             : i < 18 ? .028
                                                      : .012) +
                                            .08 * fabs(state->qvel[i] - saved[38 + i]));
                if (i < 2) {
                    P[NV + i][NV + i] += shock;
                }
                for (int direction = 0; direction < directions; direction++) {
                    for (int j = 0; j < NV; j++) {
                        P[NV + i][NV + j] += noise[direction][i] * noise[direction][j];
                    }
                }
            }

            // Integrate velocity uncertainty into pose on both sides and restore symmetry.
            for (int i = 0; i < NV; i++) {
                add_scaled(P[i], P[NV + i], DT);
            }
            for (int i = 0; i < SIZE; i++) {
                for (int j = 0; j < NV; j++) {
                    P[i][j] += DT * P[i][NV + j];
                }
            }
            for (int i = 0; i < SIZE; i++) {
                for (int j = 0; j < i; j++) {
                    P[i][j] = P[j][i] = .5f * (P[i][j] + P[j][i]);
                }
            }
        }

        // Inflate uncertainty further when the measured motion disagrees with the model.
        double rate_error = 0;
        for (int i = 0; i < 31; i++) {
            rate_error += SQUARE(qvel[i + 6] - sample->rate[i]);
        }
        for (int i = 0; i < NV; i++) {
            P[NV + i][NV + i] += SQUARE((i < 3 ? .42 : i < 6 ? 2.4 : 4) * mismatch);
            if (rate_error > 5.2 || shock) {
                P[NV + i][NV + i] += i < 3 ? .0001 : i < 6 ? .004 : .08;
            }
        }

        // Constrain the predicted site speed to the accelerometer-integrated speed.
        // The auxiliary IMU columns preserve correlation with the previous state.
        for (int i = 0; i < 3; i++) {
            imu_jac[i][IMU + i] = -1;
            up(P, delta, 0, imu_jac[i], inertial[i] - predicted[i], 1.1e-6);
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
        mju_mulQuat(corrected,
                    (double[4]){cos(filter->half_yaw - .5 * filter->drift), 0, 0,
                                sin(filter->half_yaw - .5 * filter->drift)},
                    sample->quat);

        // Fuse the well-observed combination of local rotation errors first,
        // then apply weaker direct rotation, angular-rate and encoder observations.
        mju_subQuat(rotation_error, corrected, orientation);
        double rotation[9];
        mju_quat2Mat(rotation, orientation);
        double length = hypot(rotation[7], rotation[8]) + 1e-7, sine = rotation[7] / length,
               cosine = rotation[8] / length;
        up(P, delta, 0, ((Row){[4] = sine, [5] = cosine}),
           rotation_error[1] * sine + rotation_error[2] * cosine, 7.06e-6);
        for (int i = 0; i < 3; i++) {
            up(P, delta, 3 + i, 0, rotation_error[i], .00084);
            up(P, delta, NV + i + 3, 0, sample->gyro[i] - qvel[i + 3], .01333);
        }
        for (int i = 0; i < 31; i++) {
            up(P, delta, i + 6, 0, sample->position[i] - qpos[i + 7] - filter->bias[id[i]],
               .0000333);
            up(P, delta, NV + i + 6, 0, sample->rate[i] - qvel[i + 6], .08333);
        }
        for (int i = 0; i < SIZE; i++) {
            for (int j = 0; j < i; j++) {
                P[i][j] = P[j][i];
            }
        }

        // Inject the correction into the private state. Remove encoder bias from
        // physical angles and apply the corresponding actuator offset to future targets.
        double dx[NV];
        for (int i = 0; i < NV; i++) {
            dx[i] = delta[i];
            qvel[i] += delta[NV + i];
        }
        for (int i = 0; i < 6; i++) {
            filter->bias[i + 1] += delta[BIAS + i];
        }
        for (int j = 0; j < 12; j++) {
            if (id[j]) {
                dx[j + 6] -= delta[FRICTION + id[j]];
                model->actuator_biasprm[10 * j] =
                    -filter->bias[id[j]] * model->actuator_gainprm[10 * j];
            }
        }
        mj_integratePos(model, qpos, dx, 1);

        // An upward acceleration with a predicted air gap suggests missed support.
        // Require stronger evidence at large gaps to avoid phantom contact during rotation.
        if (gap > 0 && vertical_error > .016 + gap) {
            double correction = fmin(gap, .06);
            qpos[2] -= .7 * correction;
            qvel[2] -= .015 * correction / DT;
        }

        // Update the private model, limiting both friction increments and total shift.
        filter->log_friction =
            mju_clip(filter->log_friction + mju_clip(delta[FRICTION], -.07, .07), -.7, .7);
        for (int i = 0; i < model->ngeom; i++) {
            if (model->geom_priority[i]) {
                model->geom_friction[3 * i] = .6 * exp(filter->log_friction);
            }
        }
        for (int i = 0; i < 3; i++) {
            double offset = mju_clip(filter->com[i] + delta[COM + i], -.12, .12);
            model->body_ipos[54 + i] += offset - filter->com[i];
            filter->com[i] = offset;
        }

    }

    // Search up to ten ticks to accommodate compute time. Report at most eight.
    return fmin(8, filter->lag);
}
