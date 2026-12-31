"""Reference clips (50 Hz) in the plant's coordinates."""

from dataclasses import dataclass

import mujoco
import numpy as np

from .plant import JOINTS, TRACKED


@dataclass(frozen=True)
class Reference:
    """Frames of a clip. qvel follows MuJoCo: world linear, body-frame angular root velocity."""

    qpos: np.ndarray  # [T, 38]
    qvel: np.ndarray  # [T, 37]
    pos: np.ndarray  # [T, 14, 3] tracked body origins, world
    quat: np.ndarray  # [T, 14, 4] wxyz
    lin: np.ndarray  # [T, 14, 3] world velocity of the body origins
    ang: np.ndarray  # [T, 14, 3] world

    def __len__(self):
        return len(self.qpos)

    def window(self, start, stop):
        return Reference(*(getattr(self, k)[start:stop] for k in self.__dataclass_fields__))


def rotate_inverse(q, v):
    """Rotate world vectors into the frame of unit quaternions wxyz."""
    w, u = q[..., :1], -q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def load(path):
    with np.load(path) as d:
        assert float(np.ravel(d["fps"])[0]) == 50
        joints = [list(d["joint_names"]).index(n) for n in JOINTS]
        bodies = [list(d["body_names"]).index(n) for n in TRACKED]
        q, dq = d["joint_pos"][:, joints].astype(float), d["joint_vel"][:, joints].astype(float)
        pos, quat, lin, ang = (d[k][:, bodies].astype(float)
                               for k in ("body_pos_w", "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"))
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    qpos = np.concatenate((pos[:, 0], quat[:, 0], q), 1)
    qvel = np.concatenate((lin[:, 0], rotate_inverse(quat[:, 0], ang[:, 0]), dq), 1)
    return Reference(qpos, qvel, pos, quat, lin, ang)


def slow(ref, factor):
    """The same motion stretched in time by `factor` (> 1 is slower): poses interpolated, velocities divided."""
    if factor == 1:
        return ref
    n = int(round((len(ref) - 1) * factor)) + 1
    x = np.linspace(0, len(ref) - 1, n)
    i = np.minimum(x.astype(int), len(ref) - 2)
    w = x - i

    def mix(a, quat=None):
        u, v = a[i], a[i + 1]
        f = w.reshape(-1, *([1] * (a.ndim - 1)))
        if quat is None:
            return (1 - f) * u + f * v
        out = (1 - f) * u + f * v
        for sl in quat:  # shorter arc, then renormalize
            sign = np.sign((u[..., sl] * v[..., sl]).sum(-1, keepdims=True))
            sign[sign == 0] = 1
            q = (1 - f) * u[..., sl] + f * sign * v[..., sl]
            out[..., sl] = q / np.linalg.norm(q, axis=-1, keepdims=True)
        return out

    return Reference(mix(ref.qpos, [slice(3, 7)]), mix(ref.qvel) / factor, mix(ref.pos), mix(ref.quat, [slice(0, 4)]),
                     mix(ref.lin) / factor, mix(ref.ang) / factor)


def terrain(path):
    """Boxes of a clip's terrain, rows (x, y, z, half x, half y, half z, yaw); none for a clip on the flat floor."""
    with np.load(path) as d:
        return d["boxes"].astype(float).reshape(-1, 7) if "boxes" in d else np.zeros((0, 7))


def body_state(model, data, ids, out=None):
    """Pose and world velocity of body origins after mj_forward: [N,3], [N,4], [N,3], [N,3]."""
    vel = np.empty((len(ids), 6))
    for k, i in enumerate(ids):
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_XBODY, i, vel[k], 0)
    return data.xpos[ids].copy(), data.xquat[ids].copy(), vel[:, 3:], vel[:, :3]
