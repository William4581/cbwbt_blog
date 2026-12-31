"""Whole-body tracker for the AgiBot X2 Ultra that uses only what the robot measures.

Every 20 ms, estimator.c turns the joint encoders, the pelvis IMU and the targets sent so far into the state of the robot, and plan.c plans the next 0.4 s
from it. Interface:

    controller = Controller(model)            # mujoco.MjModel of the X2
    controller.reset(None, preview)
    target = controller.act(obs, preview)     # 31 joint position targets, rad

obs: step (count of decisions), issued (all targets sent so far, [n, 31]) and the readings since the last call, one row per 5 ms, oldest first: gyro [k, 3]
and accel [k, 3] of the pelvis IMU in its own frame, quat [k, 4] (w, x, y, z), joint_pos and joint_vel [k, 31]. accel of the very first row is not a number.
preview: the next second of the reference motion, preview.qpos[0] is now.
"""

import ctypes as ct
import os
from types import SimpleNamespace
from time import thread_time
from pathlib import Path
import subprocess


import mujoco
import numpy as np


def compiled(name):
    """The shared library of a C file in this folder, built when it is missing or older than its source."""
    source = Path(__file__).with_name(name + ".c")
    library = source.with_suffix(".so")
    package = Path(mujoco.__file__).parent
    newest = max(source.stat().st_mtime_ns, source.with_name("terrain.h").stat().st_mtime_ns)
    if not library.exists() or library.stat().st_mtime_ns < newest:
        temporary = source.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "gcc",
                "-O3",
                "-march=native",
                "-ffast-math",
                "-shared",
                "-fPIC",
                "-I",
                package / "include",
                source,
                next(package.glob("libmujoco.so.*")),
                "-lm",
                "-o",
                temporary,
            ],
            check=True,
        )
        temporary.replace(library)  # several processes may compile at the same time
    return ct.CDLL(str(library))


# Without a deadline every command plans the full horizon, whatever the computer's load: repeatable runs for development.
# On terrain the limbs touch boxes and both estimator and planner take longer: two 5 ms ticks instead of one.
BUDGET = float(os.environ.get("CBWBT_BUDGET", .0047))
BUDGET_TERRAIN = float(os.environ.get("CBWBT_BUDGET", .0095))
# Clock of the reference on terrain: lag along the path that is tolerated, lag over which the clock slows to its lowest rate, that rate.
CLOCK = [float(x) for x in os.environ.get("CBWBT_CLOCK", ".08,.15,.15").split(",")]


class Window:
    """Frames of a clip read at a real-valued position and rate: poses interpolated, velocities scaled."""

    def __init__(self, ref, start, rate, count=51):
        x = np.minimum(start + rate * np.arange(count), len(ref) - 1)
        i = np.minimum(x.astype(int), len(ref) - 2)
        w = x - i
        scale = np.where(x < len(ref) - 1, rate, 0.)

        def mix(a, quat=()):
            f = w.reshape(-1, *([1] * (a.ndim - 1)))
            out = (1 - f) * a[i] + f * a[i + 1]
            for sl in quat:
                sign = np.where((a[i][..., sl] * a[i + 1][..., sl]).sum(-1, keepdims=True) < 0, -1., 1.)
                q = (1 - f) * a[i][..., sl] + f * sign * a[i + 1][..., sl]
                out[..., sl] = q / np.linalg.norm(q, axis=-1, keepdims=True)
            return out

        self.qpos, self.pos, self.quat = mix(ref.qpos, [slice(3, 7)]), mix(ref.pos), mix(ref.quat, [slice(0, 4)])
        self.qvel, self.lin = mix(ref.qvel) * scale[:, None], mix(ref.lin) * scale[:, None, None]

    def __len__(self):
        return len(self.qpos)


class Controller:
    """Fuse the readings first, then use the remaining time for the control horizon."""

    SENSORS = "stream"
    ref = None
    budget = BUDGET

    def __init__(self, model):
        self.nominal = model.__copy__()
        self.f = compiled("estimator").f
        self.f.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 3
        src = Path(__file__).with_name("plan.c")
        lib = compiled("plan")
        self.run = lib.run
        self.run.argtypes = [ct.c_void_p] * 12 + [ct.c_int] * 3 + [ct.c_double]
        self.run.restype = ct.c_int
        self.m = model
        self.d = mujoco.MjData(model)
        self.work = np.zeros(2**20 + 31, np.uint8)
        self.work = self.work[-self.work.ctypes.data % 32 :]
        self.out = np.zeros(31)
        # Backward and forward launches share ten channels. Each row is a knot in radians.
        self.launch = np.fromfile(src.with_name("launch.dat"), "<i2").reshape(26, 10) / 10000.0

        self.balance(model, lib.linearize)

    def balance(self, m, tick):
        """Linearize a synthetic press-up and stabilize the final two-hand equilibrium."""
        tick.argtypes = [ct.c_void_p] * 4
        tick.restype = None
        d = self.d
        table = Path(__file__).with_name("rise.dat").read_bytes()
        poses = np.frombuffer(table, "<f4", 76)
        d.qpos[:] = poses[:38]
        effort = m.actuator_gainprm[:29, 0] / m.actuator_forcerange[:29, 1]
        R = np.diag(0.15 * (effort**2 + 0.25))
        Q = np.diag(
            np.r_[0, 0, 55, 2, 7, 0, [0.75] * 31, 0.18, 0.18, 0.25, 0.02, 0.02, 0.01, [0.001] * 31]
        )
        A, B = np.empty((74, 74)), np.empty((74, 31))
        self.rise = []
        for i, u in enumerate(np.frombuffer(table, "<i2", offset=304).reshape(-1, 29) / 1e4):
            if i == 9:
                mujoco.mj_resetData(m, d)
                d.qpos[:] = poses[38:]
            d.ctrl[:29] = u
            q, v = d.qpos.copy(), d.qvel.copy()
            tick(m._address, d._address, A.ctypes.data, B.ctypes.data)
            for _ in range(3):
                tick(m._address, d._address, None, None)
            G = B[:, :29]
            for _ in range(2):
                G = A @ G + G
                A = A @ A
            self.rise.append((q, v, u, A.copy(), G))
        P = Q
        for i in reversed(range(10)):
            q, v, u, A, G = self.rise[i]
            for _ in range(220 if i == 9 else 1):
                H = G.T @ P
                K = -np.linalg.solve(R + H @ G, H @ A)
                P = Q + A.T @ P @ (A + G @ K)
                P = 0.5 * (P + P.T)
            self.rise[i] = q, v, u, K

    def terrain(self, model):
        """Use a model of the same robot with box terrain on its world body. Call before reset()."""
        self.nominal = model.__copy__()
        self.m = model.__copy__()
        self.d = mujoco.MjData(self.m)
        boxes = (model.geom_bodyid == 0) & (model.geom_type == mujoco.mjtGeom.mjGEOM_BOX)
        self.budget = BUDGET_TERRAIN if boxes.any() else BUDGET

    def clip(self, ref):
        """Give the whole reference. The controller then keeps its own clock and slows it while the robot is behind. Call before reset()."""
        self.ref, self.phase, self.rate = ref, 0., 1.

    def clock(self, position):
        """Advance the clock by one command and return the preview. `position` is the pelvis as estimated."""
        ref, i = self.ref, min(int(self.phase), len(self.ref) - 1)
        v = ref.qvel[i, :3]
        speed, rate = np.linalg.norm(v), 1.
        if speed > .15:
            lag = (ref.qpos[i, :3] - position) @ v / speed
            rate = float(np.clip(1 - (lag - CLOCK[0]) / CLOCK[1], CLOCK[2], 1))
        self.rate += .5 * (rate - self.rate)
        view = Window(ref, self.phase, self.rate)
        self.phase = min(self.phase + self.rate, len(ref) - 1.)
        return view

    def reset(self, obs, preview):
        self.model = self.nominal.__copy__()
        self.state = mujoco.MjData(self.model)
        self.filter = (ct.c_double * 4000)()
        self.state.qpos[:], self.state.qvel[:] = preview.qpos[0], preview.qvel[0]
        self.state.ctrl[:] = self.state.qpos[7:]
        self.work.fill(0)
        mujoco.mj_resetData(self.m, self.d)

    def act(self, obs, preview):
        deadline = thread_time() + self.budget
        rows = np.ascontiguousarray(
            np.hstack((obs.gyro, obs.accel, obs.quat, obs.joint_pos, obs.joint_vel)), dtype=float
        )
        sent = np.ascontiguousarray(obs.issued, dtype=float)
        state = self.state
        lag = self.f(
            self.model._address,
            state._address,
            self.filter,
            rows.ctypes.data,
            sent.ctypes.data,
            obs.step * 4,
            len(rows),
            len(sent),
        )
        d = self.d
        d.qpos[:], d.qvel[:], d.ctrl[:] = state.qpos, state.qvel, state.ctrl
        d.qacc_warmstart.fill(0)
        if self.ref is not None:
            preview = self.clock(state.qpos[:3])
        arrays = [
            self.work,
            self.out,
            self.launch,
            sent,
            preview.qpos,
            preview.qvel,
            preview.pos,
            preview.quat,
            preview.lin,
        ]
        # Body trajectories can be strided. C expects dense arrays.
        arrays = [np.ascontiguousarray(x, dtype=float) if x is not self.work else x for x in arrays]
        phase = self.run(
            self.m._address,
            self.model._address,
            d._address,
            *(x.ctypes.data for x in arrays),
            lag,
            len(sent),
            min(len(preview), 51),
            deadline,
        )
        if phase >= 0:
            q, v, u, K = self.rise[min(phase, 9)]
            error = np.empty(74)
            mujoco.mj_differentiatePos(self.m, error[:37], 1, q, d.qpos)
            error[37:] = d.qvel - v
            return u + np.clip(K @ error, -1.2, 1.2)
        return self.out.copy()
