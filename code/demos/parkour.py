"""Film of the program on box terrain (a second line `auto` says whether the hands touched a box), drawn like the films of film.py (path-traced, white studio).

    python demos/parkour.py --root CLIPS "CLIP.npz|mount|Title|Second line" ["CLIP.npz|full|Title|Second line" ...] [--out runs/parkour.mp4] [--stills]

Every part is one closed-loop run of controllers/x2 under the restrictions of the tests: sensors only, computing time counted as delay, hidden friction,
mass centre and encoder offsets (condition `official`). `mount` ends the clip when its reference first stands on a box top, `full` plays all of it; both
then hold the last pose. The reference is first cleared of the boxes (cbwbt/repair.py). A part whose run does not arrive is tried with the next seed
and reported. Needs ffmpeg and Blender 5 (environment FFMPEG, BLENDER, CYCLES, FONT as in film.py)."""

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

import film

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cbwbt import evaluate, motion, plant, repair

FPS, HOLD, LAST = 25, 75, 7.
film.NOTE = "No neural network, no sampling. Reads joint encoders and one IMU; the boxes are given to it."


def run(clip, mode, seeds):
    """One closed-loop run: generalized positions at 50 Hz, the boxes and a line about the run."""
    nominal, boxes = plant.build(), motion.terrain(clip)
    ref = repair.hands(nominal, repair.feet(nominal, motion.load(clip), boxes)[0], boxes)[0]
    if mode == "mount":
        ref = ref.window(0, evaluate.mounted(ref, boxes) + 1)
    controller = evaluate.load_controller(ROOT / "controllers/x2")(plant.build())
    for seed in seeds:
        result, log = evaluate.episode(controller, nominal, ref, clip, seed, "official", realtime=True, trace=True, outcome=True, hold=HOLD)
        note = (f"{Path(clip).name[:48]} seed {seed}: arrived {result['arrived']:.0f}, held {result['held']:.0f}, box {result['end']['ref_level']:.2f} m, "
                f"joint error {result['errors']['joint_position_rad']:.3f} rad, {result['ms']['p50']:.1f} ms a step")
        print(note, flush=True)
        if result["held"]:
            break
    return np.array([x[0] for x in log]), boxes, result


def hands_used(qpos, boxes):
    """Whether a wrist comes within 1 cm of a box in the shown part of the run."""
    model = plant.build()
    data = mujoco.MjData(model)
    wrists = [model.body(f"{s}_wrist_roll_link").id for s in ("left", "right")]
    points, radius = repair.hand_points(model)
    for q in qpos[max(0, len(qpos) - int(LAST / plant.DT))::2]:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        for i in wrists:
            for p in data.xpos[i] + points @ data.xmat[i].reshape(3, 3).T:
                for cx, cy, cz, hx, hy, hz, yaw in boxes:
                    c, s_, dx, dy = np.cos(yaw), np.sin(yaw), p[0] - cx, p[1] - cy
                    gap = np.maximum(np.abs([c * dx + s_ * dy, c * dy - s_ * dx, p[2] - cz]) - [hx, hy, hz], 0)
                    if np.linalg.norm(gap) < radius + .01:
                        return True
    return False


def scene(qpos, boxes, size, samples):
    """Where everything is, 25 times a second, over the last seconds of the run. The camera stands to the side of the path and turns a little."""
    model = plant.build()
    data, step = mujoco.MjData(model), round(1 / FPS / plant.DT)
    qpos = qpos[max(0, len(qpos) - int(LAST / plant.DT)):]
    frames = range(0, len(qpos), step)
    pos, quat = np.empty((len(frames), 1, model.nbody, 3)), np.empty((len(frames), 1, model.nbody, 4))
    for t, k in enumerate(frames):
        data.qpos[:] = qpos[k]
        mujoco.mj_kinematics(model, data)
        pos[t, 0], quat[t, 0] = data.xpos, data.xquat
    root = pos[:, 0, 1]
    look = root.copy()
    for t in range(1, len(look)):  # follow the pelvis slowly
        look[t] = look[t - 1] + .06 * (root[t] - look[t - 1])
    look[:, 2] = .5 * (root[:, 2].max() + .62)  # half the height of the head at its highest: floor and head stay between the lines of text
    travel = root[-1, :2] - root[0, :2]
    side = np.arctan2(travel[1], travel[0]) - np.pi / 2
    turn = side + np.deg2rad(np.linspace(-32, -8, len(look)))
    rise, far = np.deg2rad(11.), 8.8
    eye = look + far * np.stack([np.cos(rise) * np.cos(turn), np.cos(rise) * np.sin(turn), np.full(len(look), np.sin(rise))], 1)
    return dict(bodies=[model.body(i).name for i in range(model.nbody)], pos=pos, quat=quat, balls=np.zeros((len(look), 0, 4)), look=look, eye=eye, lens=62, size=size,
                samples=samples, boxes=boxes)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("parts", nargs="+", help="CLIP.npz|mount or full|title|second line")
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=ROOT / "runs/parkour.mp4")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--size", default="1280x720")
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--workers", type=int, default=2, help="Blenders at once")
    p.add_argument("--stills", action="store_true", help="three moments of every part as one picture, in place of the film")
    a = p.parse_args()
    size = tuple(int(x) for x in a.size.split("x"))
    work = a.out.with_suffix(".frames")
    shutil.rmtree(work, ignore_errors=True)
    pages = []
    for n, part in enumerate(a.parts):
        clip, mode, title, second = part.split("|")
        qpos, boxes, result = run(a.root / clip, mode, range(a.seeds))
        if second == "auto":
            second = "With the wrists on the box" if hands_used(qpos, boxes) else "Feet only"
            print("second line:", second, flush=True)
        s = scene(qpos, boxes, size, a.samples)
        if a.stills:
            pick = [int(x * (len(s["pos"]) - 1)) for x in (.45, .7, 1.)]
            s.update({k: s[k][pick] for k in ("pos", "quat", "balls", "look", "eye")})
        folder = work / str(n)
        folder.mkdir(parents=True)
        np.savez(folder / "scene.npz", **s)
        draw = lambda i: subprocess.run([os.environ.get("BLENDER", "blender"), "-b", "--python-exit-code", "1", "-P", Path(__file__).with_name("blender.py"), "--",
                                         folder / "scene.npz", folder, str(i), str(a.workers)], check=True, stdout=subprocess.DEVNULL)
        with ThreadPoolExecutor(a.workers) as pool:
            list(pool.map(draw, range(a.workers)))
        film.WORDS[n] = title, second
        pages += [film.words(n, Image.open(folder / f"{i:05d}.png"), i / FPS, 0) for i in range(len(s["pos"]))]
        if not a.stills:
            pages += [pages[-1]] * (FPS // 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if a.stills:
        rows = [np.asarray(x) for x in pages]
        Image.fromarray(np.vstack([np.hstack(rows[i:i + 3]) for i in range(0, len(rows), 3)])).save(a.out.with_suffix(".png"))
        print("saved", a.out.with_suffix(".png"))
    else:
        out = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", a.size, "-r", str(FPS), "-i", "-",
                                "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        for page in pages:
            out.stdin.write(page.tobytes())
        out.stdin.close()
        if out.wait():
            raise SystemExit("ffmpeg failed")
        print("saved", a.out, a.out.stat().st_size, "bytes")
    shutil.rmtree(work)


if __name__ == "__main__":
    main()
