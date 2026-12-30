# On the robot

**This program has not run on a real X2 yet.** The node has been tested with a simulated robot that sends and receives the same ROS 2 messages, in real time: 500 decisions, typically 5.2 ms, 8.3 ms at most. The first runs belong on a crane, with a hand on the emergency stop.

The controller needs what the X2 publishes: 31 joint angles and rates, and orientation, angular rate and acceleration of the pelvis IMU. It has no other input, and no camera or motion capture is involved.

| File | Content |
|---|---|
| `host.py` | collects the messages, moves the robot to the first pose, calls the controller every 20 ms, stops it when something is wrong; no ROS |
| `x2_node.py` | the ROS 2 node around it, for the topics of the AgiBot SDK (`aimdk_msgs`) |

## Before the first run

1. Install on the robot's computer, into the Python of ROS 2, with the SDK workspace sourced:

   ```bash
   pip install mujoco==3.11.0 "numpy<2" scipy
   ```

2. Test there: `python -m pytest tests`. This drives the program with simulated messages.
3. Listen only. This computes everything and sends nothing:

   ```bash
   cd code && python -m robot.x2_node examples/squat_and_reach.npz
   ros2 service call /cbwbt/start std_srvs/srv/Trigger     # in a second terminal, robot standing upright
   ```

   At the end it prints the time per decision. **The slowest must stay well below 20 ms.** On a workstation core a decision takes about 3 ms and the slowest took 10 ms, and the computer of the robot may be slower. The planner shortens its look-ahead when a decision takes longer than 4.7 ms, but the estimator always needs its full time. Reserve a core for it: `taskset -c 3 python -m robot.x2_node ...`

## Moving the robot

1. Hang the robot on a crane, feet just touching the floor, and switch off its own motion control, so that nothing else commands the joints.
2. Start with `--send`. The joints move to the first pose of the motion within 3 s and hold it.
3. Lower the robot until it stands, then call `/cbwbt/start`.
4. `/cbwbt/stop` or Ctrl-C switches to damping at any time. The robot then sinks down, so keep it on the crane.

The program goes to damping by itself when the motion is over, when a sensor is silent for 50 ms, when a joint group reports an error, or when the pelvis leans 0.5 rad away from the reference. It does not start if the accelerometer or the posture do not match the first pose.

The motor gains and torque limits it sends are those of the simulation, in `assets/x2.json`.
