"""The domain randomization of official SuperMimic (HybridRobotics/supermimic 5efbf11 on mjlab_research dd51a9f), on the X2.

Source: supermimic/tasks/env_cfgs.py keeps three of mjlab's tracking events (foot_friction, base_com, encoder_bias) and drops
push_robot; the start ranges are those of mjlab's motion command. It has no push, no change of mass or motor strength, and no
command delay. All draws are uniform and held for the episode.
"""

import mujoco
import numpy as np

FRICTION = .3, 1.2                               # foot friction, the same for both feet
COM = np.array([.025, .05, .05])                 # torso centre of mass, m
ENCODER = .01                                    # joint encoder offset, rad: it shifts the readings and, through the drives, the targets
POSITION = np.array([.05, .05, .01])             # start of the root, m
TILT = np.array([.1, .1, .2])                    # roll, pitch, yaw about the world axes, rad
VELOCITY = np.array([.5, .5, .2])                # m/s, world frame
SPIN = np.array([.52, .52, .78])                 # rad/s, world frame
JOINT = .1                                       # rad, then clipped to the middle 90 % of the joint range
SOFT = .9
GRAVITY = .05                                    # noise on the measured gravity direction (estimator bench only)


def plant(model, rng):
    """Changes `model` in place and returns the encoder offsets [nu]."""
    model.geom_friction[model.geom_priority == 1, 0] = rng.uniform(*FRICTION)
    model.body_ipos[model.body("torso_link").id] += rng.uniform(-COM, COM)
    mujoco.mj_setConst(model, mujoco.MjData(model))
    return rng.uniform(-ENCODER, ENCODER, model.nu)


def start(model, data, rng):
    """Moves the start state in `data`, which holds the reference's first frame, off the reference."""
    matrix, world = np.zeros(9), np.zeros(3)
    mujoco.mju_quat2Mat(matrix, data.qpos[3:7])
    world[:] = matrix.reshape(3, 3) @ data.qvel[3:6]             # MuJoCo keeps the root's spin in the body frame
    data.qpos[:3] += rng.uniform(-POSITION, POSITION)
    half = rng.uniform(-TILT, TILT) / 2
    (cr, cp, cy), (sr, sp, sy) = np.cos(half), np.sin(half)
    turn = np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])
    quat = np.zeros(4)
    mujoco.mju_mulQuat(quat, turn, data.qpos[3:7])
    data.qpos[3:7] = quat
    mujoco.mju_quat2Mat(matrix, quat)
    data.qvel[:3] += rng.uniform(-VELOCITY, VELOCITY)
    data.qvel[3:6] = matrix.reshape(3, 3).T @ (world + rng.uniform(-SPIN, SPIN))
    middle, reach = model.jnt_range[1:].mean(1), np.ptp(model.jnt_range[1:], axis=1) / 2
    data.qpos[7:] = np.clip(data.qpos[7:] + rng.uniform(-JOINT, JOINT, model.nu), middle - SOFT * reach, middle + SOFT * reach)
