# Heuristic learning for humanoid whole-body tracking

Fengze Xie, Yuyang Wang

**No neural network. No sampling. No GPU.** Rules and a physics model.

A program makes the AgiBot X2 Ultra follow human motion without a neural network. It was not trained: AI agents (GPT-6.3 Astra) wrote it and improved it from one simulated experiment to the next, which is known as [heuristic learning](https://trinkle23897.github.io/learning-beyond-gradients/). It is 76 KB of source code that a person can read.

- **Model-based:** every 20 ms it simulates its plan 0.4 s ahead through contact, improves all commands in one backward sweep (iLQR) and sends the first. It draws no random rollouts. Its cost weights were tuned offline in simulation.
- **Rule-based:** explicit rules place the feet, keep the balance and launch a flip. No motion clip is stored inside. Two small tables (1.4 KB) for flips and handstands were computed from the model of the robot.
- **Real time:** a new command takes about 3 ms on one core of a workstation processor and 10 ms at most, while 20 ms are available. No graphics processor.
- **Deployable:** it reads only the robot's joint encoders and pelvis IMU, respects the torque and speed limits of the motors, and comes with a ROS 2 node for the X2 ([`code/robot/`](code/robot/README.md)).
- **Skills:** walking, running, jumping, dancing, crawling, rolling, getting up, cartwheels and back flips, all within the speed limits of the motors.
- **State of testing:** all results are from simulation. The ROS 2 node has been tested with a simulated robot on the same messages. **Nothing has run on a real X2 yet.**

**Page:** https://fxxie2.github.io/cbwbt_blog/ · **Film:** [the program beside the learned policy SuperMimic](site/films/side_by_side.mp4)

## Test it

You need Linux with `gcc` and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/fxxie2/cbwbt_blog.git && cd cbwbt_blog/code
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mujoco==3.11.0 numpy scipy pytest pillow

python -m cbwbt.compare                                                    # the program and a learned policy, one table
python -m cbwbt.play controllers/x2       examples/squat_and_reach.npz     # watch the program
python -m cbwbt.play policies/supermimic  examples/squat_and_reach.npz     # watch the learned policy
```

More in [`code/README.md`](code/README.md): results, what the simulation enforces, how to test your own motions or your own controller. For the robot: [`code/robot/README.md`](code/robot/README.md).

## More demos

| ![A robot keeps dancing while orange balls hit it from all sides](media/dodgeball.webp) | ![Sixteen simulated X2 robots dance in step](media/crew.webp) |
|---|---|
| 24 balls of 1 kg at 8 m/s, without warning. The robot finished 15 of 16 runs like this one. | 16 separate runs of the same program, each with its own hidden friction, mass centre and encoder offsets. All of them finish. |

The dance is code too: [`choreography.py`](code/demos/choreography.py) writes it from formulas, without motion capture. Throw balls yourself with `python demos/live.py`, SPACE throws.

## Contents

| Path | Content |
|---|---|
| `code/controllers/x2/` | the program: `plan.c` plans the next 0.4 s, `estimator.c` finds the robot's state from its sensors, `controller.py` calls both; `launch.dat` and `rise.dat` hold the joint targets of a flip's launch and of a press-up on the hands |
| `code/robot/` | the program for the real X2 (ROS 2) |
| `code/policies/supermimic/` | the learned policy SuperMimic with its weights (35.8 MB), for comparison |
| `code/cbwbt/` | the simulation with the limits of the real robot, scoring, viewer |
| `code/demos/` | the dance, the ball game and their films (`film.py` needs Blender and ffmpeg) |
| `site/` | the finished page with its films |
| `page.html`, `numbers/`, `build.py` | source of the page: `python3 build.py numbers/data.json numbers/codemap.json` writes `site/` (needs Node) |

## Licences and sources

- Code: MIT (`LICENSE`). Robot model and surfaces: AgiBot. Typefaces and KaTeX: see `site/licenses/`.
- Motions in the films and tests: LAFAN1 by Ubisoft La Forge (CC BY-NC-ND 4.0) and BONES-SEED, motion data by [Bones Studio](https://bones.studio/). No motion files of either are included. The motions in `code/examples/` were written for this repository.
- The learned policy follows [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic) (Apache-2.0). It was trained on motion data with non-commercial licences, so use its weights for research only.
