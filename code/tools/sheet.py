"""Contact sheet of one run: the robot (solid) and the reference (blue) at evenly spaced steps, seen from the side.

    MUJOCO_GL=egl python tools/sheet.py controllers/x2_oracle CLIP.npz OUT.png [--from K --to K --n 12 --condition clean --azimuth 90]
Also prints, per shown step, the pelvis and foot heights of robot and reference."""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbwbt import evaluate, motion, plant

p = argparse.ArgumentParser()
p.add_argument("controller", type=Path)
p.add_argument("clip", type=Path)
p.add_argument("out", type=Path)
p.add_argument("--condition", default="clean")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--from", dest="start", type=int, default=0)
p.add_argument("--to", dest="stop", type=int)
p.add_argument("--n", type=int, default=12)
p.add_argument("--azimuth", type=float)
p.add_argument("--hold", type=int, default=0)
p.add_argument("--clock", action="store_true")
p.add_argument("--repair", type=int, default=0)
a = p.parse_args()
ref, boxes = motion.load(a.clip), motion.terrain(a.clip)
if a.repair:
    from cbwbt import repair
    ref, lift, left = repair.feet(plant.build(), ref, boxes)
    print("repair: lift %.3f m, leg solve error %.3f m" % (lift, left))
    if a.repair > 1:
        ref, lift = repair.hands(plant.build(), ref, boxes)
        print("hands lifted by up to %.3f m" % lift)
controller = evaluate.load_controller(a.controller)(plant.build())
result, log = evaluate.episode(controller, plant.build(), ref, a.clip, a.seed, a.condition, trace=True, outcome=True, hold=a.hold, clock=a.clock)
print({k: result[k] for k in ("survival", "arrived", "held", "left_at", "steps", "planned", "end_gap", "fail")})
robot = np.array([x[0] for x in log])
model = plant.build(visual=True, boxes=boxes)
data, other = mujoco.MjData(model), mujoco.MjData(model)
stop = min(a.stop or len(robot), len(robot))
steps = np.linspace(a.start, stop - 1, a.n).astype(int)
W, H = 480, 400
model.vis.global_.offwidth, model.vis.global_.offheight = W, H
camera, option, perturb = mujoco.MjvCamera(), mujoco.MjvOption(), mujoco.MjvPerturb()
travel = ref.qpos[min(stop, len(ref) - 1), :2] - ref.qpos[a.start, :2]
camera.distance, camera.elevation = 3.2, -8
camera.azimuth = a.azimuth if a.azimuth is not None else np.degrees(np.arctan2(travel[1], travel[0])) + 90
tiles = []
with mujoco.Renderer(model, H, W) as renderer:
    for k in steps:
        data.qpos[:], other.qpos[:] = robot[k], ref.qpos[min(k + 1, len(ref) - 1)]
        mujoco.mj_forward(model, data)
        mujoco.mj_forward(model, other)
        camera.lookat[:] = *(.5 * (robot[k][:2] + other.qpos[:2])), .5 * (robot[k][2] + other.qpos[2])
        renderer.update_scene(data, camera)
        first = renderer.scene.ngeom
        mujoco.mjv_addGeoms(model, other, option, perturb, mujoco.mjtCatBit.mjCAT_DYNAMIC, renderer.scene)
        for g in renderer.scene.geoms[first:renderer.scene.ngeom]:
            g.rgba[:] = (.15, .45, .95, .3)
        tiles.append(renderer.render().copy())
        feet = [data.body(f"{s}_ankle_roll_link").xpos[2] for s in ("left", "right")]
        rfeet = [other.body(f"{s}_ankle_roll_link").xpos[2] for s in ("left", "right")]
        print(f"k {k:4d} pelvis xyz {np.round(robot[k][:3], 2)} ref {np.round(other.qpos[:3], 2)} feet z {np.round(feet, 2)} ref {np.round(rfeet, 2)}")
cols = min(6, a.n)
rows = -(-a.n // cols)
sheet = Image.new("RGB", (cols * W, rows * H))
for i, t in enumerate(tiles):
    sheet.paste(Image.fromarray(t), ((i % cols) * W, (i // cols) * H))
a.out.parent.mkdir(parents=True, exist_ok=True)
sheet.save(a.out)
print("saved", a.out)
