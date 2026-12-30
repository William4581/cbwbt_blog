# Single-threaded T2 tracker. The nominal model, body order and motor order
# are the ones made by cbwbt.plant. The referee owns the issued-command log.
import tempfile
import ctypes as c, hashlib, os, subprocess, time
from pathlib import Path

import mujoco as mj
import numpy as np
from cbwbt import plant


# Compile both translation units together. Workers only see complete files.
root, pkg = Path(__file__).parent, Path(mj.__file__).parent
src = root / "estimator.c", root / "plan.c"
key = hashlib.sha256(b"split" + b"".join(x.read_bytes() for x in src)).hexdigest()
so = root / f"{mj.__version__}.{key}.so"
if not so.exists():
    # Use fast math for the kernels only. Linking with it can silently
    # change how the calling thread handles subnormal numbers.
    tmp = so.with_suffix(f".{os.getpid()}.so")
    with tempfile.TemporaryDirectory(dir=root) as stage:
        subprocess.check_call(["gcc", "-O3", "-march=native", "-ffast-math", "-fPIC",
                               "-I", pkg / "include", "-c", *src], cwd=stage)
        subprocess.check_call(["gcc", "-shared", "estimator.o", "plan.o",
                               next(pkg.glob("libmujoco.so.*")), "-lm", "-o", tmp], cwd=stage)
    tmp.replace(so)

lib = c.CDLL(str(so))
P, I = [c.c_void_p], [c.c_int]
lib.f.argtypes = P * 5 + I * 3 + P + [c.c_double]
lib.run.argtypes = P * 11 + I * 3 + [c.c_double]
drives = np.array([plant.EFFORT, plant.SPEED, plant.STALL], float)


def check(ok):
    if not ok:
        raise ValueError("Invalid T2 input")


# Keep each array alive in the caller. Passing the ctypes wrapper directly
# invokes ctypes.cast, creating cycles and long garbage collection pauses.
def buf(x, *shape):
    a = np.asarray(x, float, order="C")
    if not a.flags.aligned:
        a = a.copy()
    check(a.shape == shape and np.isfinite(a).all())
    return a


class Controller:
    SENSORS = "stream"

    def __init__(s, m):
        # Native kernels have fixed-size arrays for the compiled T2 layout.
        check(m.signature == plant.build().signature and not mj.mj_isSparse(m))
        s.nominal = m

    def reset(s, obs, p):
        s.step, s.n, s.stops = -1, 0, 0
        # Filter and planner each change their own private model.
        s.state, s.plan = (mj.MjData(s.nominal.__copy__()) for _ in range(2))
        s.state.qpos[:], s.state.qvel[:] = p.qpos[0], p.qvel[0]
        # Touch storage during reset. Planner rows require 32-byte alignment.
        s.filter = (c.c_double * 8000)()
        w = np.empty(700 * 1024 + 31, "B")
        w.fill(0)
        s.work = w[-w.ctypes.data % 32:]

    def act(s, o, p):
        # A single safety deadline includes the filter and the plan.
        deadline = time.thread_time() + .01675
        d, b = s.state, s.plan
        m, a = d.model, b.model
        t, n, k, h = o.step, s.n, len(o.gyro), len(p)
        check(h and s.step < t < 2**26 and (k == 4 * (t - s.step) if n else t == 0 and k == 1))
        sent = buf(o.issued, n, 31)
        rows = np.concatenate((o.gyro, o.accel, o.quat, o.joint_pos, o.joint_vel), axis=1)
        if not n:
            rows[:, 3:6] = 0
        ref = (buf(p.qpos, h, 38), buf(p.qvel, h, 37), buf(p.pos, h, 14, 3),
               buf(p.quat, h, 14, 4), buf(p.lin, h, 14, 3))

        rows = buf(rows, k, 72)
        lag = lib.f(m._address, d._address, s.filter, rows.ctypes.data, sent.ctypes.data,
                    4 * t, k, n, drives.ctypes.data, deadline)
        s.step, s.n = t, n + 1
        q = d.qpos
        check((lag == -2 or 0 <= lag <= 10) and not d.warning.number.any() and abs(q).max() <= 1e5
              and abs(q[7:]).max() <= 10 and abs(d.qvel).max() <= 1000
              and abs(q[3:7] @ q[3:7] - 1) <= .002)

        a.body_ipos[:], a.geom_friction[:] = m.body_ipos, m.geom_friction
        b.qpos[:], b.qvel[:] = q, d.qvel
        b.qacc_warmstart.fill(0)
        out = np.zeros(31)
        arrays = (s.work, out, drives, sent, *ref)
        code = lib.run(a._address, b._address, *(x.ctypes.data for x in arrays),
                       lag, n, min(h, 51), deadline)
        if code == -2:
            s.stops += 1
        if code < -88 or b.warning.number.any() or not abs(out).max() <= 100:
            # No usable trajectory. Keep the drive damping, clear the plan.
            s.work.fill(0)
            mj.mj_resetData(a, b)
            out[:2], out[2:] = 0, q[9:]
        return out
