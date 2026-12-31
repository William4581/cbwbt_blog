"""Make a reference consistent with its terrain before it is tracked.

Recorded and generated clips pass their feet through the edges of boxes. A tracker that follows them kicks the box. `feet()` lifts a foot whose sole is
inside a box over that box (a swinging foot), or moves it out through the nearest face (a standing foot), smooths the change in time and solves the leg
joints for the new ankle pose with the pelvis unchanged. All other bodies keep their motion."""

import mujoco
import numpy as np

from . import motion, plant

SOLE = np.array([[.13, .044, -.073], [.13, -.044, -.073], [-.055, .044, -.073], [-.055, -.044, -.073], [.14, 0, -.05]])


def inside(boxes, p, margin=0.):
    """For a point inside a box: (height of the top over the point, shortest way out through a side as a vector); else None."""
    best = None
    for cx, cy, cz, hx, hy, hz, yaw in boxes:
        c, s, dx, dy = np.cos(yaw), np.sin(yaw), p[0] - cx, p[1] - cy
        l = np.array([c * dx + s * dy, c * dy - s * dx])
        gap = np.array([hx, hy]) + margin - np.abs(l)
        up = cz + hz - p[2]
        if gap.min() > 0 and up > 0 and p[2] > cz - hz - .05:
            k = int(gap[1] < gap[0])
            out = np.zeros(2)
            out[k] = gap[k] * (1 if l[k] > 0 else -1)
            world = np.array([c * out[0] - s * out[1], s * out[0] + c * out[1]])
            if best is None or up > best[0]:
                best = up, world
    return best


def spread(x, slope):
    """Upper envelope of x with a limited slope per frame, forward and backward."""
    x = x.copy()
    for t in range(1, len(x)):
        x[t] = max(x[t], x[t - 1] - slope)
    for t in range(len(x) - 2, -1, -1):
        x[t] = max(x[t], x[t + 1] - slope)
    return x


def feet(model, ref, boxes, clearance=.025, rise=1.2, stance_lift=.05):
    """Reference with both feet clear of the boxes. Returns (reference, largest lift in m, largest ankle error left by the leg solve in m)."""
    if not len(boxes):
        return ref, 0., 0.
    data, T = mujoco.MjData(model), len(ref)
    ids = [model.body(f"{s}_ankle_roll_link").id for s in ("left", "right")]
    lift, push = np.zeros((2, T)), np.zeros((2, T, 2))
    pose = np.zeros((2, T, 7))
    for t in range(T):
        data.qpos[:] = ref.qpos[t]
        mujoco.mj_kinematics(model, data)
        for f, i in enumerate(ids):
            pose[f, t] = *data.xpos[i], *data.xquat[i]
            points = data.xpos[i] + SOLE @ data.xmat[i].reshape(3, 3).T
            hits = [h for h in (inside(boxes, p) for p in points) if h]
            if not hits:
                continue
            up = max(h[0] for h in hits)
            speed = np.linalg.norm(ref.lin[t, 3 + 3 * f])
            low = points[:4, 2].min() < .03 or speed < .15   # resting on the floor, or resting
            if up > stance_lift and low and speed < .4:
                push[f, t] = max((h[1] for h in hits), key=np.linalg.norm) * 1.05
            else:
                lift[f, t] = up + clearance
    if not lift.any() and not push.any():
        return ref, 0., 0.
    q, worst = ref.qpos.copy(), 0.
    for f, i in enumerate(ids):
        lift[f] = spread(lift[f], rise * plant.DT)
        for k in range(2):
            push[f, :, k] = spread(np.maximum(push[f, :, k], 0), .5 * plant.DT) - spread(np.maximum(-push[f, :, k], 0), .5 * plant.DT)
        dofs = np.arange(6 + 6 * f, 12 + 6 * f)
        low, high = model.jnt_range[1 + 6 * f:7 + 6 * f].T
        jac = np.zeros((6, model.nv))
        for t in np.flatnonzero((lift[f] > 0) | (np.abs(push[f]).sum(1) > 0)):
            goal = pose[f, t, :3] + [*push[f, t], lift[f, t]]
            data.qpos[:] = q[t]
            for _ in range(12):
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                error = np.zeros(6)
                error[:3] = goal - data.xpos[i]
                mujoco.mju_subQuat(error[3:], pose[f, t, 3:], data.xquat[i])
                error[3:] = data.xmat[i].reshape(3, 3) @ error[3:]
                if np.linalg.norm(error[:3]) < 1e-4:
                    break
                mujoco.mj_jacBody(model, data, jac[:3], jac[3:], i)
                J = jac[:, dofs]
                step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), error * [1, 1, 1, .3, .3, .3])
                data.qpos[dofs + 1] = np.clip(data.qpos[dofs + 1] + step, low + .02, high - .02)
            q[t] = data.qpos
            worst = max(worst, float(np.linalg.norm(goal - data.xpos[i])))
    return rebuild(model, q), float(lift.max()), worst


def hand_points(model):
    """Centres of the balls that make up the contact shape of a wrist, in the wrist frame, and their radius: the wrist connector, or a hand's capsule."""
    g = next(i for i in range(model.ngeom) if model.geom_bodyid[i] == model.body("left_wrist_roll_link").id and model.geom_contype[i])
    centre, radius, half = model.geom_pos[g], model.geom_size[g, 0], model.geom_size[g, 1] * (model.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE)
    return np.array([centre - [0, 0, half], centre + [0, 0, half]]) if half else centre[None], float(radius)


def hands(model, ref, boxes, press=.01, rise=1.2, reach=.3):
    """Reference with the hands resting on box tops instead of inside them: a hand whose capsule dips into a top (by up to `reach`) is raised until it
    presses `press` into it, and the arm joints are solved for the raised wrist. Returns (reference, largest lift in m)."""
    if not len(boxes):
        return ref, 0.
    data, T = mujoco.MjData(model), len(ref)
    ids = [model.body(f"{s}_wrist_roll_link").id for s in ("left", "right")]
    HAND, radius = hand_points(model)
    lift, pose = np.zeros((2, T)), np.zeros((2, T, 7))
    for t in range(T):
        data.qpos[:] = ref.qpos[t]
        mujoco.mj_kinematics(model, data)
        for f, i in enumerate(ids):
            pose[f, t] = *data.xpos[i], *data.xquat[i]
            for p in data.xpos[i] + HAND @ data.xmat[i].reshape(3, 3).T:
                hit = inside(boxes, p - [0, 0, radius])
                if hit and hit[0] - press < reach:
                    lift[f, t] = max(lift[f, t], hit[0] - press)
    if not lift.any():
        return ref, 0.
    q = ref.qpos.copy()
    jac = np.zeros((6, model.nv))
    for f, i in enumerate(ids):
        lift[f] = spread(np.maximum(lift[f], 0), rise * plant.DT)
        dofs = np.arange(21 + 7 * f, 28 + 7 * f)
        low, high = model.jnt_range[16 + 7 * f:23 + 7 * f].T
        for t in np.flatnonzero(lift[f] > 0):
            goal = pose[f, t, :3] + [0, 0, lift[f, t]]
            data.qpos[:] = q[t]
            for _ in range(12):
                mujoco.mj_kinematics(model, data)
                mujoco.mj_comPos(model, data)
                error = np.zeros(6)
                error[:3] = goal - data.xpos[i]
                mujoco.mju_subQuat(error[3:], pose[f, t, 3:], data.xquat[i])
                error[3:] = data.xmat[i].reshape(3, 3) @ error[3:]
                if np.linalg.norm(error[:3]) < 1e-4:
                    break
                mujoco.mj_jacBody(model, data, jac[:3], jac[3:], i)
                J = jac[:, dofs] * np.array([1, 1, 1, .1, .1, .1])[:, None]
                step = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), error * [1, 1, 1, .1, .1, .1])
                data.qpos[dofs + 1] = np.clip(data.qpos[dofs + 1] + step, low + .02, high - .02)
            q[t] = data.qpos
    return rebuild(model, q), float(lift.max())


def rebuild(model, qpos):
    """A Reference from generalized positions alone: velocities by central differences, bodies by forward kinematics."""
    data, T = mujoco.MjData(model), len(qpos)
    qvel = np.zeros((T, model.nv))
    for k in range(T):
        a, b = max(k - 1, 0), min(k + 1, T - 1)
        mujoco.mj_differentiatePos(model, qvel[k], (b - a) * plant.DT, qpos[a], qpos[b])
    ids = [model.body(n).id for n in plant.TRACKED]
    state = []
    for a, b in zip(qpos, qvel):
        data.qpos[:], data.qvel[:] = a, b
        mujoco.mj_forward(model, data)
        state.append(motion.body_state(model, data, ids))
    pos, quat, lin, ang = (np.stack(x) for x in zip(*state))
    return motion.Reference(qpos, qvel, pos, quat, lin, ang)
