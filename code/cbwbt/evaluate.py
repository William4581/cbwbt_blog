"""Closed-loop evaluation of a code controller on X2 clips.

    python -m cbwbt.evaluate controllers/NAME --clips LIST --root CLIP_DIR [--seeds 3] [--workers 16] [--out F.json]

A controller directory holds controller.py with a class Controller:

    Controller(model)             once per process; may compile C with gcc. `model` is the nominal MjModel (a copy).
    reset(obs, preview)           at the start of every episode
    act(obs, preview) -> target   every 20 ms: 29 (or 31) joint position targets in rad, MJCF joint order

A run survives if the robot never falls (score.failed). It is `done` if, in addition, both feet get at least half as high as in the reference, where the
reference lifts both high (cartwheels, handstands, flips), and if the head does not lie on the ground for more than half of the run
while the reference holds it at least 5 cm above (a handstand is not a headstand).

obs is a namespace: step, qpos, qvel (exact simulator state), lag (command delay in 5 ms ticks), ctrl (target now in
force), issued (all targets sent so far, [n, 31]), qacc_warmstart. preview is a Reference window: preview.qpos[0] is
the reference at the current instant, preview.qpos[1] the one the state is scored against after this command, up to
--preview frames ahead and shorter at the clip's end.

Condition `official` is the domain randomization of official SuperMimic (cbwbt/randomize.py): hidden foot friction, torso centre
of mass and joint encoder offsets, and a start off the reference; no push and no command delay. `official_delay` adds the delay.
The state in obs stays exact; obs.ctrl and obs.issued are the targets as sent, without the hidden encoder offsets.

A class with `SENSORS = "stream"` or `SENSORS = True` gets only the X2's sensor readings (cbwbt/sensors.py) as obs, in place of all of the above.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mujoco
import numpy as np

from . import motion, plant, randomize, repair, score, sensors

MAX_STEPS = 500
FEET = [plant.TRACKED.index(f"{side}_ankle_roll_link") for side in ("left", "right")]
OFFICIAL = "official", "official_delay"
BUILD_SUFFIXES = {".so", ".o", ".pyc"}


def source_bytes(folder):
    return sum(p.stat().st_size for p in Path(folder).rglob("*")
               if p.is_file() and p.suffix not in BUILD_SUFFIXES and p.suffix != ".md")


def load_controller(folder):
    path = Path(folder).resolve() / "controller.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(f"controller_{path.parent.name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Controller


def head_geom(model):
    """The sphere that stands for the head in contact."""
    return next(g for g in range(model.ngeom) if model.body(model.geom_bodyid[g]).name.startswith("head") and model.geom_contype[g] | model.geom_conaffinity[g])


def rng_for(clip, seed, salt):
    key = hashlib.sha256(f"{salt}:{Path(clip).name}:{seed}".encode()).digest()
    return np.random.default_rng(int.from_bytes(key[:8], "little"))


def perturb(model, rng):
    """Plant mismatch the controller is not told about."""
    m = copy.copy(model)
    scale = rng.uniform(.9, 1.1, m.nbody)
    m.body_mass[:] *= scale
    m.body_inertia[:] *= scale[:, None]
    m.body_ipos[m.body("torso_link").id] += rng.uniform(-.02, .02, 3)
    strength = rng.uniform(.9, 1.1, m.nu)
    m.actuator_gainprm[:, 0] *= strength
    m.actuator_biasprm[:, 1:3] *= strength[:, None]
    m.geom_friction[m.geom_priority == 1, 0] = rng.uniform(.4, .9)
    data = mujoco.MjData(m)
    mujoco.mj_setConst(m, data)
    return m


def on_top(model, data, boxes, feet):
    """Both ankles rest on the same height of terrain as given, within 6 cm, and the torso is upright."""
    upright = data.xmat[model.body("torso_link").id, 8] > .8
    return bool(upright and all(abs(data.xpos[f, 2] - .073 - h) < .06 for f, h in feet))


def surface(boxes, x, y, z=np.inf):
    """Height of the highest box top under (x, y) and below z; the floor is 0."""
    out = 0.
    for cx, cy, cz, hx, hy, hz, yaw in boxes:
        c, s, dx, dy = np.cos(yaw), np.sin(yaw), x - cx, y - cy
        if abs(c * dx + s * dy) <= hx and abs(c * dy - s * dx) <= hy and cz + hz <= z:
            out = max(out, cz + hz)
    return out


def mounted(ref, boxes, least=.25):
    """First frame at which the reference stands on a top that it has climbed, at least `least` above the lowest surface a foot was over before:
    both ankles on tops, pelvis 0.5 m over them, for 0.1 s. None if never; a reference that starts on a top has not climbed it."""
    run, low = 0, np.inf
    for t in range(len(ref)):
        tops = [surface(boxes, *ref.pos[t, f, :2], ref.pos[t, f, 2] + .02) for f in FEET]
        low = min(low, *tops)
        ok = (min(tops) >= low + least and all(abs(ref.pos[t, f, 2] - .073 - h) < .06 for f, h in zip(FEET, tops))
              and ref.qpos[t, 2] - max(tops) > .5 and np.linalg.norm(ref.qvel[t, :3]) < .6)
        run = run + 1 if ok else 0
        if run == 5:
            return t
    return None


def episode(controller, nominal, ref, clip, seed=0, condition="clean", preview=50, realtime=False, trace=False, boxes=None, hold=0, outcome=False, clock=False):
    """One clip from its first frame. Command delay: U{0..8} physics ticks, held. `boxes` is the clip's terrain; `hold` repeats
    the last frame for that many steps, to see whether the robot stays where the clip ends."""
    if boxes is None:
        boxes = motion.terrain(clip) if Path(clip).is_file() else np.zeros((0, 7))
    if len(boxes):
        nominal = plant.build(boxes=boxes)
    if hasattr(controller, "terrain"):
        controller.terrain(plant.build(boxes=boxes))
    if hold:
        last = lambda x: np.concatenate((x, np.repeat(x[-1:], hold, 0)))
        ref = motion.Reference(last(ref.qpos), np.concatenate((ref.qvel, np.zeros((hold, ref.qvel.shape[1])))), last(ref.pos), last(ref.quat),
                               np.concatenate((ref.lin, np.zeros((hold, 14, 3)))), np.concatenate((ref.ang, np.zeros((hold, 14, 3)))))
    if hasattr(controller, "clip"):
        controller.clip(ref if clock else None)
    rng = rng_for(clip, seed, "draw-v1")
    lag = int(rng.integers(0, 9))
    model = perturb(nominal, rng_for(clip, seed, "mismatch-v1")) if condition == "mismatch" else nominal
    bias = np.zeros(nominal.nu)
    if condition in OFFICIAL:
        model = copy.copy(nominal)
        bias = randomize.plant(model, rng_for(clip, seed, "official-plant-v1"))
        lag *= condition == "official_delay"
    push_rng = rng_for(clip, seed, "push-v1")
    steps = len(ref) - 1 if len(boxes) or hold else min(len(ref) - 1, MAX_STEPS)
    push_at, push_dir = int(push_rng.uniform(.25, .75) * steps), push_rng.uniform(0, 2 * np.pi)
    ids = [model.body(n).id for n in plant.TRACKED]
    height = plant.height_threshold(nominal)
    data = mujoco.MjData(model)
    data.qpos[:], data.qvel[:] = ref.qpos[0], ref.qvel[0]
    if condition in OFFICIAL:
        randomize.start(model, data, rng_for(clip, seed, "official-start-v1"))
    data.ctrl[:] = ref.qpos[0, 7:] - bias  # the drives servo on encoders that read `bias` too high
    mujoco.mj_forward(model, data)
    clock = time.process_time if realtime else time.perf_counter  # own processor time: the load of others is not the controller's
    due, issued, wall = [], [], []  # due: (physics tick, target)
    sums, total, fail, log, blocked, left, still = {}, 0., None, [], 0, 0, []
    fastest = beyond = 0.  # highest joint speed over its motor's limit; farthest a joint was pressed past its range, rad
    low, high = nominal.jnt_range[1:30].T
    lift = np.zeros(2)  # highest point of the lower ankle: robot, reference
    head, shadow, down = head_geom(nominal), mujoco.MjData(nominal), 0  # steps with the head on the ground where the reference holds it up
    previous = plant.DEFAULT_Q[7:].copy()

    noise = rng_for(clip, seed, "sensor-noise-v1")
    only_sensors = getattr(controller, "SENSORS", False)
    stream = sensors.Stream(nominal, rng_for(clip, seed, "sensor-v1"), ref.qpos[0, 3:7], offset=bias,
                            tilt=randomize.GRAVITY if condition in OFFICIAL else 0.) if only_sensors == "stream" else None
    if stream:
        stream.sample(data)

    def observe(k):
        if stream:
            return stream.packet(k, np.array(issued).reshape(-1, model.nu))
        if only_sensors:
            return sensors.read(model, data, bias, noise, k)
        return SimpleNamespace(step=k, qpos=data.qpos.copy(), qvel=data.qvel.copy(), lag=lag, ctrl=data.ctrl + bias,
                               issued=np.array(issued).reshape(-1, model.nu), qacc_warmstart=data.qacc_warmstart.copy())

    window = lambda k: ref.window(k, min(k + preview + 1, len(ref)))
    controller.reset(None if stream else observe(0), window(0))
    for k in range(steps):
        tick = k * plant.SUBSTEPS
        if tick >= blocked:
            obs, view = observe(k), window(k)
            start = clock()
            target = controller.act(obs, view)
            wall.append(clock() - start)
            target = np.r_[np.asarray(target, float)[:29], 0., 0.]
            if target.shape != (31,) or not np.isfinite(target).all():
                fail = "nonfinite command"
                break
            late = int(np.ceil(wall[-1] / model.opt.timestep)) if realtime else 0
            blocked = tick + late if late > plant.SUBSTEPS else 0  # a late tick skips the calls it overruns
            due.append((tick + lag + late, target))
            if not issued:
                data.ctrl[:] = target - bias  # the evaluator backfills its cleared delay line with the first command
            issued.append(target)
        if condition == "push" and k == push_at:
            data.qvel[:2] += .5 * np.array([np.cos(push_dir), np.sin(push_dir)])
        for j in range(plant.SUBSTEPS):
            while due and due[0][0] <= tick + j:
                data.ctrl[:] = due.pop(0)[1] - bias
            plant.limit_speed(model, data)
            mujoco.mj_step(model, data)
            if stream:
                stream.sample(data)
            fastest = max(fastest, np.abs(data.qvel[6:35] / plant.SPEED[:29]).max())
            beyond = max(beyond, (data.qpos[7:36] - high).max(), (low - data.qpos[7:36]).max())
        plant.limit_speed(model, data)
        mujoco.mj_forward(model, data)
        if not np.isfinite(data.qpos).all() or data.warning.number[mujoco.mjtWarning.mjWARN_BADQACC]:
            fail = "simulation"
            break
        body = motion.body_state(model, data, ids)
        lift = np.maximum(lift, [body[0][FEET, 2].min(), ref.pos[k + 1, FEET, 2].min()])
        shadow.qpos[:] = ref.qpos[k + 1]
        mujoco.mj_kinematics(nominal, shadow)
        radius = nominal.geom_size[head, 0]
        down += data.geom_xpos[head, 2] < radius + .005 and shadow.geom_xpos[head, 2] > radius + .05
        q = data.qpos[7:36]
        for name, value in score.errors(q, data.qvel[6:35], body, ref, k + 1).items():
            sums[name] = sums.get(name, 0.) + float(value)
        total += score.reward(q, body, ref, k + 1, issued[-1], previous)
        previous = issued[-1]
        if trace:
            log.append((data.qpos.copy(), data.qvel.copy(), data.ctrl.copy(), data.actuator_force.copy()))
        if score.failed(body, ref, k + 1, height):
            fail = "fell"
            left = left or k + 1
            if not outcome:
                break
        still.append((data.qpos[:2].copy(), float(np.linalg.norm(data.qvel[:3])), 1 - data.xmat[1, 8]))
    done = k + 1
    ms = 1e3 * np.array(wall)
    # Outcome on terrain: at the end the robot stands upright on the surfaces where the reference's feet end.
    ankles = [model.body(f"{side}_ankle_roll_link").id for side in ("left", "right")]
    goal = [(i, surface(boxes, *ref.pos[-1, f, :2], ref.pos[-1, f, 2] - .03)) for i, f in zip(ankles, FEET)]
    # Outcome: the pelvis ends where the reference's ends (0.5 m level, 0.15 m in height), as upright as the reference.
    lean = lambda q: 2 * (q[1]**2 + q[2]**2)
    arrived = (done == steps and np.linalg.norm(data.qpos[:2] - ref.qpos[-1, :2]) < .5 and abs(data.qpos[2] - ref.qpos[-1, 2]) < .15
               and lean(data.qpos[3:7]) < lean(ref.qpos[-1, 3:7]) + .134)
    # Held: over the last `hold` steps it also stayed upright and still (net travel under 0.15 m, RMS speed under 0.15 m/s).
    tail = still[-hold:] if hold else []
    held = bool(arrived and hold and len(tail) == hold and np.linalg.norm(tail[-1][0] - tail[0][0]) < .15
                and np.sqrt(np.mean([s[1]**2 for s in tail])) < .15 and max(s[2] for s in tail) < lean(ref.qpos[-1, 3:7]) + .134)
    climb = max(h for _, h in goal) - min(surface(boxes, *ref.pos[0, f, :2], ref.pos[0, f, 2] - .03) for f in FEET)
    done_too = fail is None and (lift[1] < .4 or lift[0] >= .5 * lift[1]) and down <= .5 * steps  # no bending down for a cartwheel, no headstand for a handstand
    # How it ends: height of pelvis over the surface below it, uprightness, the surface under the pelvis against the reference's.
    under = surface(boxes, *data.qpos[:2], data.qpos[2])
    end = dict(over=float(data.qpos[2] - under), up=float(data.xmat[model.body("torso_link").id, 8]), level=float(under),
               ref_level=float(surface(boxes, *ref.qpos[-1, :2], ref.qpos[-1, 2])), ref_over=float(ref.qpos[-1, 2] - surface(boxes, *ref.qpos[-1, :2], ref.qpos[-1, 2])),
               xy=float(np.linalg.norm(data.qpos[:2] - ref.qpos[-1, :2])))
    result = dict(clip=str(clip), seed=seed, end=end, condition=condition, lag_ms=5 * lag, survival=float(fail is None), done=float(done_too), lift=lift.tolist(),
                  arrived=float(arrived), held=float(held), phase=float(getattr(controller, "phase", done) if clock else done), left_at=left, feet_on=float(on_top(model, data, boxes, goal)), climb=float(climb), end_gap=float(np.linalg.norm(data.qpos[:3] - ref.qpos[-1, :3])),
                  head_down=float(down / done), fail=fail, steps=done, planned=steps, top_speed=float(fastest), past_range=float(beyond), normalized_return=total / (.1 * steps),
                  errors={a: b / done for a, b in sums.items()},
                  ms=dict(p50=float(np.median(ms)), p99=float(np.quantile(ms, .99)), max=float(ms.max()),
                          misses=int((ms > 20).sum())))
    return (result, log) if trace else result


_worker = {}


def _init(folder):
    model = plant.build()
    _worker.update(model=model, controller=load_controller(folder)(plant.build()), refs={})


def _run(job):
    path, seed, condition, preview, realtime, hold, outcome, slow, clock, fix, mount = job
    try:
        ref = motion.slow(motion.load(path), slow)
        if fix:
            ref = repair.feet(_worker["model"], ref, motion.terrain(path))[0]
            if fix > 1:
                ref = repair.hands(_worker["model"], ref, motion.terrain(path))[0]
        t = mounted(ref, motion.terrain(path)) if mount else None
        if t is not None:
            ref = ref.window(0, t + 1)
        result = episode(_worker["controller"], _worker["model"], ref, path, seed, condition, preview, realtime, hold=hold, outcome=outcome, clock=clock)
        result["part"] = "whole" if t is None else "mount"  # what was played: the whole clip, or up to standing on the box
        return result
    except Exception as error:  # a crash is a failed episode, reported as such
        return dict(clip=str(path), seed=seed, condition=condition, survival=0., steps=0, planned=1, errors={},
                    normalized_return=0., fail=f"crash: {type(error).__name__}: {error}"[:300],
                    ms=dict(p50=0., p99=0., max=0., misses=0))


def summarize(rows):
    done = [r for r in rows if r["survival"]]
    mean = lambda rs, f: float(np.mean([f(r) for r in rs])) if rs else None
    keys = sorted({k for r in rows for k in r["errors"]})
    return dict(episodes=len(rows), survival=mean(rows, lambda r: r["survival"]), done=mean(rows, lambda r: r.get("done", 0.)),
                arrived=mean(rows, lambda r: r.get("arrived", 0.)), held=mean(rows, lambda r: r.get("held", 0.)),
                progress=mean(rows, lambda r: r["steps"] / r["planned"]),
                normalized_return=mean(rows, lambda r: r["normalized_return"]),
                errors_all={k: mean([r for r in rows if k in r["errors"]], lambda r: r["errors"][k]) for k in keys},
                errors_survived={k: mean(done, lambda r: r["errors"][k]) for k in keys},
                crashes=sum(str(r["fail"]).startswith("crash") for r in rows),
                ms_p50=float(np.median([r["ms"]["p50"] for r in rows])),
                ms_p99=float(np.quantile([r["ms"]["p99"] for r in rows], .99)),
                ms_max=max(r["ms"]["max"] for r in rows), deadline_misses=sum(r["ms"]["misses"] for r in rows))


def run(folder, jobs, workers):
    """Episodes of one controller in parallel processes, in the order they finish."""
    load_controller(folder)(plant.build())  # build any compiled part once before the workers start
    with mp.get_context("spawn").Pool(min(workers, len(jobs)), _init, (str(folder),)) as pool:
        yield from pool.imap_unordered(_run, jobs)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("controller", type=Path)
    p.add_argument("--clips", type=Path, required=True, help="text file, one clip path per line relative to --root")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", type=int, default=1)
    p.add_argument("--first-seed", type=int, default=0)
    p.add_argument("--conditions", default="clean", help="comma list of clean, official, official_delay, push, mismatch")
    p.add_argument("--preview", type=int, default=50, help="future reference frames (20 ms each) the controller sees")
    p.add_argument("--realtime", action="store_true", help="delay every command by the processor time of its step, rounded up to 5 ms; overruns skip ticks")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--limit", type=int, help="only the first N clips")
    p.add_argument("--out", type=Path)
    p.add_argument("--hold", type=int, default=0, help="steps to stand on the last frame after the clip")
    p.add_argument("--slow", type=float, default=1., help="stretch every clip in time by this factor")
    p.add_argument("--clock", action="store_true", help="give the controller the whole clip, so that it can slow the reference while it is behind")
    p.add_argument("--repair", type=int, default=0, help="1: clear the reference's feet of the boxes first, 2: also rest its hands on the tops (cbwbt/repair.py)")
    p.add_argument("--mount", action="store_true", help="end a clip when its reference first stands on a box top that it climbed; other clips are played whole")
    p.add_argument("--outcome", action="store_true", help="go on after the robot leaves the reference; judge by where it ends")
    a = p.parse_args()
    clips = [c for c in a.clips.read_text().split("\n") if c.strip()][:a.limit]
    jobs = [(str(a.root / c), s, cond, a.preview, a.realtime, a.hold, a.outcome, a.slow, a.clock, a.repair, a.mount) for cond in a.conditions.split(",") for c in clips
            for s in range(a.first_seed, a.first_seed + a.seeds)]
    start, rows = time.time(), []
    for r in run(a.controller, jobs, a.workers):
        rows.append(r)
        print(f"{r['condition']:8s} {'ok  ' if r['survival'] else 'FAIL'} {'top' if r.get('arrived') else '   '} {r['steps']:3d}/{r['planned']:3d} "
              f"ret {r['normalized_return']:.3f} p99 {r['ms']['p99']:.2f} ms {Path(r['clip']).name[:70]} "
              f"s{r['seed']} {r['fail'] or ''}", flush=True)
    rows.sort(key=lambda r: (r["condition"], r["clip"], r["seed"]))
    out = dict(controller=a.controller.name, source_bytes=source_bytes(a.controller), clips=a.clips.name,
               preview=a.preview, realtime=a.realtime, seconds=time.time() - start,
               summary={c: summarize([r for r in rows if r["condition"] == c]) for c in a.conditions.split(",")})
    print(json.dumps(out, indent=1))
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(dict(out, episodes=rows)))


if __name__ == "__main__":
    main()
