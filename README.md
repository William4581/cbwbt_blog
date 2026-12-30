# Heuristic learning for humanoid whole-body tracking

Fengze Xie, Yuyang Wang, Yisong Yue

**No neural network. No sampling. No GPU.** Rules and a physics model.

Two programs make the humanoids AgiBot X2 Ultra and Booster T2 follow human motion without a neural network. They were not trained: AI agents (GPT-6.3 Astra) wrote them and improved them from one simulated experiment to the next, which is known as [heuristic learning](https://trinkle23897.github.io/learning-beyond-gradients/). Each is about 90 KB of source code that a person can read.

- **Model-based:** every 20 ms a program simulates its plan 0.32 s ahead through contact, improves the commands in one backward sweep (iLQR) and sends the first. It draws no random rollouts. Its cost weights were tuned offline in simulation.
- **Rule-based:** explicit rules place the feet, keep the balance and, on the X2, launch flips. No motion clip is stored inside. Two small tables (1.1 KB) for flips and handstands of the X2 were computed from the model of the robot.
- **Real time:** a new command takes about 3 ms on one core of a workstation processor and less than 10 ms at most, while 20 ms are available. The calculation is the same on every computer. No graphics processor.
- **Deployable:** a program reads only the robot's joint encoders and one IMU, respects the torque and speed limits of the motors, and estimates the delay of its commands. A ROS 2 node for the X2 is included ([`code/robot/`](code/robot/README.md)); the one for the T2 is not written yet.
- **Skills:** walking, running, jumping, dancing, crawling, rolling, getting up and cartwheels on both robots, back flips on the X2.
- **State of testing:** all results are from simulation, also under added delays, weaker motors, sensor errors and a slower computer. The ROS 2 node has been tested with a simulated robot on the same messages. **Nothing has run on a real robot yet.**

**Page:** https://fxxie2.github.io/cbwbt_blog/ · **Film:** [the program on the X2 beside the learned policy SuperMimic](site/films/side_by_side.mp4)

## Results

Finished runs on motions that the agents never saw, three random draws each. The harder test adds late commands, weaker motors, sensor errors, a leaning floor, a shove and a computer up to three times slower.

| | X2: program | X2: harder test | X2: SuperMimic | X2: SuperMimic, harder test | T2: program | T2: harder test |
|---|---|---|---|---|---|---|
| LAFAN1 (walking, running, jumping, fighting) | 111 of 141 | 100 of 141 | 138 of 141 | 133 of 141 | 131 of 141 | 114 of 141 |
| Everyday motions | 264 of 276 | 264 of 276 | 270 of 276 | 270 of 276 | 219 of 246 | 210 of 246 |
| Crawling, rolling, getting up | 138 of 144 | 136 of 144 | 140 of 144 | 140 of 144 | 134 of 144 | 130 of 144 |

## Test it

You need Linux with `gcc` and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/fxxie2/cbwbt_blog.git && cd cbwbt_blog/code
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest pillow

python -m cbwbt.compare                                                    # X2: the program and a learned policy, one table
python -m cbwbt.play controllers/x2       examples/squat_and_reach.npz     # watch the program
python -m cbwbt.play policies/supermimic  examples/squat_and_reach.npz     # watch the learned policy

cd ../code_t2
python -m cbwbt.compare                                                    # T2: the program
python -m cbwbt.play controllers/t2       examples/squat_and_reach.npz
```

More in [`code/README.md`](code/README.md) for the X2 and [`code_t2/README.md`](code_t2/README.md) for the T2: results, what the simulation enforces, how to test your own motions or your own controller. For the robot: [`code/robot/README.md`](code/robot/README.md).

## More demos

| ![A robot keeps dancing while orange balls hit it from all sides](media/dodgeball.webp) | ![Sixteen simulated X2 robots dance in step](media/crew.webp) |
|---|---|
| 24 balls of 1 kg at 8 m/s, without warning. The robot finished all 16 runs like this one. | 16 separate runs of the same program, each with its own hidden friction, mass centre and encoder offsets. All of them finish. |

The dance is code too: [`choreography.py`](code/demos/choreography.py) writes it from formulas, without motion capture. Throw balls yourself with `python demos/live.py`, SPACE throws.

## Contents

| Path | Content |
|---|---|
| `code/controllers/x2/` | the program for the X2: `plan.c` plans 0.32 s ahead, `estimator.c` finds the robot's state from its sensors, `controller.py` calls both; `launch.dat` and `rise.dat` hold the joint targets of a flip's launch and of a press-up on the hands |
| `code/robot/` | the program for the real X2 (ROS 2) |
| `code/policies/supermimic/` | the learned policy SuperMimic for the X2 with its weights (35.8 MB), for comparison |
| `code/cbwbt/` | the simulation with the limits of the real X2, scoring, viewer |
| `code/demos/` | the dance, the ball game and their films (`film.py` needs Blender and ffmpeg) |
| `code_t2/` | the program for the T2 in `controllers/t2/`, with its own simulation and tests |
| `site/` | the finished page with its films |
| `page.html`, `numbers/`, `build.py` | source of the page: `python3 build.py numbers/data.json numbers/codemap.json` writes `site/` (needs Node) |

## Licences and sources

- Code: MIT (`LICENSE`). Robot models and surfaces: AgiBot X2 (`code/assets/LICENSE`) and Booster T2 from [booster_assets](https://github.com/BoosterRobotics/booster_assets) (BSD 3-Clause, `code_t2/assets/LICENSE`). Typefaces and KaTeX: see `site/licenses/`.
- Motions in the films and tests: LAFAN1 by Ubisoft La Forge (CC BY-NC-ND 4.0) and BONES-SEED, motion data by [Bones Studio](https://bones.studio/). No motion files of either are included. The motions in `examples/` were written for this repository.
- The learned policy follows [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0). It was trained on motion data with non-commercial licences, so use its weights for research only.
