# Parkour on boxes

The terrain is a set of boxes on the floor: rows `(x, y, z, half x, half y, half z, yaw)` of box centres. A clip carries them as `boxes` beside the
fields of `examples/squat_and_reach.npz`. `tools/convert_bundle.py` writes such clips from SuperMimic bundles (`<stem>_motion.npz`, `<stem>_terrain.npz`).

## Run

```bash
python -m cbwbt.evaluate controllers/x2 --clips LIST.txt --root CLIPS --conditions clean,official_delay --realtime \
       --repair 2 --mount --hold 150 --outcome --out runs/parkour.json
python tools/report.py runs/parkour.json --lists LIST.txt          # finished / held per list
python tools/ends.py runs/parkour.json --lists LIST.txt            # how the runs end
MUJOCO_GL=egl python tools/sheet.py controllers/x2 CLIP.npz runs/sheet.png --repair 2   # pictures of one run with its reference
python demos/parkour.py --root CLIPS "CLIP.npz|mount|Title|Second line"   # film, needs Blender 5 and ffmpeg
```

| Option | Meaning |
|---|---|
| `--repair 1` / `2` | clear the reference's feet of the boxes / also rest its hands on the tops |
| `--mount` | end each clip when its reference first stands on a top at least 25 cm high |
| `--hold N` | repeat the last frame for N steps of 20 ms |
| `--outcome` | go on after the robot leaves the reference; `arrived` and `held` judge where it ends |
| `--clock` | let the controller slow the reference while the robot is behind (did not help, off) |
| `--slow F` | stretch every clip in time |

`controllers/x2_oracle` is the same planner on the simulator's exact state, to tell planner faults from estimator faults.
`CBWBT_BUDGET=100` plans the full horizon at every command, so that runs repeat exactly. `CBWBT_TUNE="i=value"` overrides a terrain constant of `plan.c`.

## What the controller is told

The joint encoders and the pelvis IMU, as on the flat floor, the next second of the reference, and the boxes (as box geoms of its model).
It is not told its position; the estimator finds it from the contacts with the boxes in its own model.

## Changes to the program

- `terrain.h`: height of the surface under a point, and signed distance with the normal of the nearest face. A point up to 4 cm under a top
  leaves through that top, deeper points through the nearest face.
- `plan.c`: the four sole points and the ends of the limb capsules are tested against floor and boxes; each contact Jacobian is turned into its own
  frame, so that friction and the normal force act along the face. Limbs may touch when a box is within 0.8 m of the reference. Support, low
  support, flight and running cues use heights above the surface below. The time for one command is 9.5 ms near boxes (4.7 ms on the floor).
- `estimator.c`: the air gap and the foot impulses are measured from the surface below.

## What does not work yet

- Climbs on the knees, and landings from 60 cm and more.
- Climbs with the hands under randomization.
- Motions with sliding feet or jumps without a push: the program follows what it is given.
- There is no goal mode: something else has to choose and place the motion for an obstacle.
- Tested in simulation only, with the capsule model of this repository.
