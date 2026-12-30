# Test environment for the AgiBot X2 Ultra

Two controllers that make a simulated X2 Ultra follow human motion, and one simulation to test both.

| | Where | What it is | Size | Reads |
|---|---|---|---|---|
| **Program** | `controllers/x2/` | planner and state estimator in C, no neural network | 76 KB of source code | joint encoders and pelvis IMU, with noise |
| **SuperMimic** | `policies/supermimic/` | learned policy, 100,000 updates, weights included | 35.8 MB | joint encoders and two IMUs, with noise |

Both use only what the real robot measures. The program for the robot itself is in [`robot/`](robot/README.md).

## Install

Linux with `gcc` ([uv](https://docs.astral.sh/uv/) installs Python); `ffmpeg` only for films.

```bash
git clone https://github.com/fxxie2/cbwbt_blog.git && cd cbwbt_blog/code
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest
```

If ROS is active in your shell, run `unset PYTHONPATH` first.

## Test both controllers

```bash
python -m cbwbt.compare
```

This runs both on the example motion (two squats and a wave, 10 s), three random draws each, and prints one table. Both should finish 3/3.

## Watch a run

```bash
python -m cbwbt.play controllers/x2       examples/squat_and_reach.npz
python -m cbwbt.play policies/supermimic  examples/squat_and_reach.npz
```

A window opens; the blue robot is the reference. Add `--video runs/film.mp4` to save a film instead, `--seed 1` for another draw.

## Test on your own motions

The recorded human motions of the page are not included, because their licences do not allow passing them on. Any 50 Hz `.npz` file with the same fields as the example works; `tools/make_example.py` shows how to write one. List the files, one per line, and run

```bash
python -m cbwbt.compare --clips my_clips.txt --root my_data
```

## What the simulation enforces

| Limit | In the simulation |
|---|---|
| Motor torque | capped per joint, 120 N·m at hips and knees |
| Motor speed | no torque beyond the maker's limit, 11.9 rad/s at hips and knees; it falls off from 90 % |
| Joint range | firm stops at the X2's joint limits |
| Computing time | each command arrives late by the time its step took on one core, rounded up to 5 ms |
| Command delay | 0–40 ms more in the second row of each table |
| Friction, mass centre, joint offsets, start pose | drawn at random for each run, as in SuperMimic's own training; the controllers are not told |
| Sensor noise | on every reading of both controllers, with a hidden offset for each joint encoder; the program's heading also drifts (`cbwbt/sensors.py`) |

Not modelled: motor heating, battery sag, gear play, bending parts.

- Neither controller is told its position, its velocity, the contacts or the command delay. The program estimates them (`controllers/x2/estimator.c`).
- The program gets joint angles, rates and the IMU every 5 ms, SuperMimic once per 20 ms, as each was designed for.
- Computing time counts as delay, so keep the computer free during a test, or lower `--workers`.

A run counts as finished if the torso never gets 0.25 m too low or too high and never tilts far from the reference (`cbwbt/score.py`). In cartwheels, handstands and flips both feet must also get at least half as high as in the reference, and the head may not lie on the ground for more than half of the run.

## Results

Motions that the program was never tuned on, three random draws each, computing time counted as delay:

| Motions | Program | SuperMimic |
|---|---|---|
| LAFAN1 (walking, running, jumping, dancing, fighting) | 104 of 141 | **138** of 141 |
| Everyday motions | 259 of 276 | **270** of 276 |
| Crawling, rolling, getting up | 139 of 144 | 140 of 144 |

The program also completes 13 of 21 back flips and 7 of 12 cartwheels, but no front or side flips. In 9 of 27 handstands it presses up onto its hands after resting on its head for 20 to 49 % of the run. The numbers change by a few runs from one execution to the next, because computing times do: a second pass of the program gave 103, 262 and 140.

## Your own controller

To test your own controller, write a folder with a `controller.py` (interface: top of `cbwbt/evaluate.py`) and pass it to `cbwbt.compare` or `cbwbt.play`. The tests run with `python -m pytest tests`.

## Sources

Robot model and surfaces: AgiBot `x2_description`. The SuperMimic policy was trained for the X2 with the recipe of [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0) on several motion collections, among them BONES-SEED (motion data by [Bones Studio](https://bones.studio)) and LAFAN1 (Ubisoft La Forge).
