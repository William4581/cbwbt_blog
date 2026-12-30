# Test environment for the Booster T2

A program that makes a simulated Booster T2 follow human motion, and the simulation to test it. It started from the program for the X2 in [`../code/`](../code/README.md) and was rewritten for this robot by the same kind of AI agents.

`controllers/t2/` holds the planner and the state estimator in C and the Python that calls them: 89 KB of source code, no neural network. It reads the joint encoders and the IMU in the trunk, with noise, and returns the joint targets. **It has not run on a real T2 yet**, and there is no ROS 2 node for it.

## Test it

Linux with `gcc`. Use the environment of [`../code/`](../code/README.md) or make a new one:

```bash
cd cbwbt_blog/code_t2
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest

python -m cbwbt.compare                                             # one table, 3/3 in both rows
python -m cbwbt.play controllers/t2 examples/squat_and_reach.npz    # watch it; the blue robot is the reference
python -m pytest tests
```

Your own motions: any 50 Hz `.npz` file with the same fields as the example, listed one per line, with `python -m cbwbt.compare --clips my_clips.txt --root my_data`. Your own controller: a folder with a `controller.py` (interface: top of `cbwbt/evaluate.py`), passed to `cbwbt.compare` or `cbwbt.play`.

## What the simulation enforces

The same as for the X2, with the values of the T2: motor torque up to 135 N·m at hips and knees, no torque beyond the motor's top speed (20.9 rad/s there), firm joint stops, computing time counted as command delay, sensor noise, and hidden friction, mass centre and encoder offsets in every run. The hardware test in the second row adds late and lost commands, old sensor readings, weaker motors, joint friction, wrong masses, a misaligned IMU, a leaning floor, a shove and a computer one to three times slower. The table in [`../code/README.md`](../code/README.md#what-the-simulation-enforces) lists the ranges.

## Results

Motions that the program was never tuned on, three random draws each:

| Motions | Finished | Hardware test |
|---|---|---|
| LAFAN1 (walking, running, jumping, dancing, fighting) | 131 of 141 | 114 of 141 |
| Everyday motions | 219 of 246 | 210 of 246 |
| Crawling, rolling, getting up | 134 of 144 | 130 of 144 |
| Cartwheels | 22 of 24 | 21 of 24 |
| Side flips | 2 of 9 | 2 of 9 |
| Handstands | 1 of 24 | 1 of 24 |
| Back flips | 0 of 21 | 0 of 21 |
| Front flips | 0 of 3 | 0 of 3 |

A run counts as finished if the torso never gets 0.25 m too low or too high and never tilts far from the reference. In cartwheels, handstands and flips both feet must also get at least half as high as in the reference, and the head may not lie on the ground for more than half of the run.

## Sources

Robot model and surfaces: Booster T2 from [booster_assets](https://github.com/BoosterRobotics/booster_assets), BSD 3-Clause (`assets/LICENSE`). Contact shapes are simplified to capsules and spheres; joints, masses and joint ranges are unchanged. The example motion was written for this repository.
