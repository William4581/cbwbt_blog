"""Whole-body X2 tracker. Fixed calculation on an encoder and IMU stream."""

import ctypes as ct
import hashlib
import operator
import os
import time
from pathlib import Path
import subprocess

import mujoco
import numpy as np


ROOT = Path(__file__).resolve().parent


def compiled(name, palms=0):
    """The press estimates all joint offsets. Walking estimates six combinations."""
    source = ROOT / (name + ".c")
    key = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    library = ROOT / f"{name}.{mujoco.__version__}.{key}.{palms}.so"
    if not library.exists():
        package = Path(mujoco.__file__).parent
        temp = library.with_suffix(f".{os.getpid()}.so")
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", f"-DPALMS={palms}", "-shared", "-fPIC", "-I", package / "include", source,
                        next(package.glob("libmujoco.so.*")), "-lm", "-o", temp], check=True)
        temp.replace(library)
    return ct.CDLL(str(library))


def check(ok):
    if not ok:
        raise ValueError("Invalid X2 model, packet or reference")


def dense(x):
    a = np.asarray(x, float, "C")
    return a if a.flags.aligned else a.copy()


def reference(p):
    n = len(p)
    fields = [dense(x) for x in (p.qpos, p.qvel, p.pos, p.quat, p.lin)]
    check(n and [x.shape for x in fields] == [(n, 38), (n, 37), (n, 14, 3), (n, 14, 4), (n, 14, 3)])
    check(all(np.isfinite(x).all() for x in fields))
    return fields


class Controller:
    """Validate a serial stream, estimate state and plan the next motor targets."""

    SENSORS = "stream"
    previous = None

    def __init__(self, model):
        check((model.nq, model.nv, model.nu, model.na, model.njnt) == (38, 37, 31, 0, 32)
              and model.nbody == 35 and model.nsite and not mujoco.mj_isSparse(model)
              and not model.nflex and model.opt.timestep == .005
              and model.body_geomadr[7] >= 0 and model.geom_priority[model.body_geomadr[7]])
        self.planner = Planner(model.__copy__())
        self.nominal = model.__copy__()
        self.kernels = [compiled("estimator", i).f for i in range(2)]
        for kernel in self.kernels:
            kernel.argtypes = [ct.c_void_p] * 5 + [ct.c_int] * 3

    def reset(self, obs, preview):
        self.previous = None
        self.planner.faults = self.guards = 0
        self.planner.initial_len = len(preview)
        self.planner.reset()
        q, v, pos, quat, _ = reference(preview)
        self.model = self.nominal.__copy__()  # receives the calibration
        self.state = mujoco.MjData(self.model)
        xy = quat[0, 7, 1:3]
        self.palms = min(pos[0, 3, 2], pos[0, 6, 2]) > 1 and xy @ xy > .9
        self.f = self.kernels[int(self.palms)]
        self.filter = (ct.c_double * 8000)()
        self.state.qpos[:], self.state.qvel[:] = q[0], v[0]  # the first guess
        self.state.ctrl[:] = self.state.qpos[7:]
        self.previous, self.step = bytearray(), -1

    def act(self, obs, preview):
        start = time.thread_time()
        fields = reference(preview)
        sent = dense(obs.issued)
        samples = obs.gyro, obs.accel, obs.quat, obs.joint_pos, obs.joint_vel
        k, n, step = len(obs.gyro), len(sent), operator.index(obs.step)
        check(self.previous is not None and self.step < step < 2**26)
        # Exact append-only history. One 31-double row per successful call.
        history = self.previous
        check(sent.shape == (n, 31) and len(history) == 248 * max(n - 1, 0)
              and history.startswith(sent[:-1]))
        check((step, n, k) == (0, 0, 1) if self.step < 0 else n and k == 4 * (step - self.step))
        check(samples[0].shape == samples[1].shape == (k, 3) and samples[2].shape == (k, 4)
              and samples[3].shape == samples[4].shape == (k, 31))
        rows = dense(np.concatenate(samples, axis=1))
        if not n:
            rows[:, 3:6] = 0
        check(np.isfinite(rows).all() and np.isfinite(sent[-1:]).all())
        # A native failure requires a reset. Preflight errors can be retried.
        self.previous, self.step = None, step
        history.extend(sent[-1:])
        lag = self.f(self.model._address, self.state._address, self.filter, rows.ctypes.data,
                     sent.ctypes.data, step * 4, k, n)
        check(0 <= lag <= 122 and lag % 16 <= 10 and not self.state.warning.number.any())
        d = self.state
        check(abs(d.qpos).max() <= 1e5 and abs(d.qpos[7:]).max() <= 10 and abs(d.qvel).max() <= 1000
              and abs(d.ctrl).max() <= 100 and abs(d.qpos[3:7] @ d.qpos[3:7] - 1) <= .002)
        result = self.planner.act(self, sent, fields, lag, start)
        self.previous = history
        return result


class Planner:
    """Run one single-threaded planning sweep for each observed state."""

    def __init__(self, m):
        lib = compiled("plan")
        self.run = lib.run
        self.run.argtypes = [ct.c_void_p] * 11 + [ct.c_int] * 5 + [ct.c_double]
        self.nominal = m
        self.d = d = mujoco.MjData(m)
        self.work = np.zeros(700 * 1024 + 31, np.uint8)
        self.work = self.work[-self.work.ctypes.data % 32 :]
        self.out = np.zeros(31)
        # The launch angles use one scale per mirrored joint channel.
        self.launch = np.fromfile(ROOT / "launch.dat", "i1").reshape(26, 10) / [47, 53, 180, 440, 42, 55, 60, 109, 60, 470]

        # rise.dat holds a tripod pose, an equilibrium pose, nine press inputs and one hold input.
        # Synthesize a regulator from the two postures and a short press-up input.
        tick = lib.linearize
        tick.argtypes = [ct.c_void_p] * 4
        tick.restype = None
        pose, controls = np.fromfile(ROOT / "rise.dat", "(2,38)<f4,(10,29)<i2")[0]
        d.qpos[:] = pose[0]
        R = np.diag(0.15 * ((m.actuator_gainprm[:29, 0] / m.actuator_forcerange[:29, 1]) ** 2 + 0.25))
        P = Q = np.diag(
            np.r_[0, 0, 55, 2, 7, 0, [0.75] * 31, 0.18, 0.18, 0.25, 0.02, 0.02, 0.01, [0.001] * 31]
        )
        self.rise = []
        for i, u in enumerate(controls / 1e4):
            if i == 9:
                mujoco.mj_resetData(m, d)
                d.qpos[:] = pose[1]
            d.ctrl[:29] = u
            A, B = np.empty((74, 74)), np.empty((74, 31))
            q, v = d.qpos.copy(), d.qvel.copy()
            tick(m._address, d._address, A.ctypes.data, B.ctypes.data)
            for _ in range(3):
                tick(m._address, d._address, None, None)
            check(not d.warning.number.any())
            G = B[:, :29]
            for _ in range(2):
                G, A = A @ G + G, A @ A
            self.rise.append((q, v, u, A, G))
        for i in range(9, -1, -1):
            q, v, u, A, G = self.rise[i]
            for _ in range(100 if i == 9 else 1):
                H = G.T @ P
                K = -np.linalg.solve(R + H @ G, H @ A)
                P = Q + A.T @ P @ (A + G @ K)
            self.rise[i] = q, v, u, K

    def reset(self):
        self.m = self.nominal.__copy__()
        # Keep self-collisions and reduce redundant sole contacts on the private floor.
        m = self.m
        m.geom_conaffinity[m.geom_conaffinity == 1] = 3
        m.geom_contype[0], m.geom_conaffinity[0] = 2, 0
        for side in ("left", "right"):
            for row in (2, 6):
                m.geom_conaffinity[m.geom(f"{side}_foot{row}_collision").id] = 1
        # Lost parallel rows increase compliance. Preserve the total
        # stiffness by increasing the impedance of the retained rows.
        for side in ("left", "right"):
            for row in (1, 3, 4, 5, 7):
                geom = m.geom(f"{side}_foot{row}_collision")
                a = m.geom_solimp[geom.id,:2]
                a[:] = a / (a + (1-a) * 5/7)
        self.d = mujoco.MjData(self.m)
        self.work.fill(0)
        self.out.fill(0)
        mujoco.mj_resetData(self.m, self.d)

    def act(self, estimator, sent, fields, lag, start):
        state, d = estimator.state, self.d
        # Palm gains and the press trajectory share one nominal model.
        model = estimator.nominal if estimator.palms else estimator.model
        d.qpos[:], d.qvel[:], d.ctrl[:] = state.qpos, state.qvel, state.ctrl
        d.qacc_warmstart.fill(0)
        self.m.body_ipos[:] = model.body_ipos
        self.m.geom_friction[:] = model.geom_friction
        q, v, p, r, l = fields
        phase = self.run(
            self.m._address,
            d._address,
            self.work.ctypes.data, self.out.ctypes.data, self.launch.ctypes.data, sent.ctypes.data,
            q.ctypes.data, v.ctypes.data, p.ctypes.data, r.ctypes.data, l.ctypes.data,
            lag,
            len(sent),
            min(len(fields[0]), 51),
            int(estimator.palms),
            self.initial_len,
            start,
        )
        if phase == -90 and not d.warning.number.any():
            estimator.guards += 1
            if not len(sent):
                self.out[:29] = state.qpos[7:36]
            phase = -1
        if phase >= 0 and not d.warning.number.any():
            q, v, u, K = self.rise[min(phase, 9)]
            error = np.empty(74)
            mujoco.mj_differentiatePos(self.m, error[:37], 1, q, d.qpos)
            error[37:] = d.qvel - v
            self.out[:29] = u + np.clip(K @ error, -1.2, 1.2)
            self.out[29:] = 0
        if phase < -88 or d.warning.number.any() or not abs(self.out).max() <= 100:
            # With no reliable interval, neutralize the spring at the
            # estimated position. Retain passive drive damping for one call.
            self.reset()
            self.faults += 1
            self.out[:29] = state.qpos[7:36]
        return self.out.copy()
