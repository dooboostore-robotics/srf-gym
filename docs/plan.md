English · [한국어](plan_KO.md)

# srf-gym plan

2026-12-23. Built together with the user. What is written here is **candidate work**, not a settled design. Code exists up to stage 1 (the Python package `srf_gym` · `examples/rl_recycling/ml/rl_nav`).

## Layout (decided by the user, 2026-12-23)

Tools, training and mission are three separate things. Dependencies go only upwards in this table.

| Place | What | What comes out |
|---|---|---|
| `libs/srf-gym` | **Training tools only** (classes): algorithms such as RL and teacher (teacher–student), the frame for setting up an environment, running many environments, the training loop with its iterations and epochs, checkpoints · report · ONNX export. Isaac Lab is the reference. **No task, no reward, no robot name in it** | A library |
| `examples/rl_recycling/ml/rl_nav` · `examples/rl_recycling/ml/rl_pick` | **Projects that learn** with the tools. Each has its own environment, observations, actions, **reward functions**, randomization, end conditions and settings here | Checkpoints `*.pt` · `report.html` along the way and at the end, `*.onnx` by export |
| `examples/rl_recycling` | **Where the recycling mission is really run**. Nav controller plugin that runs the ONNX · picking (proposal: approach and carrying stay with MoveIt, only the last grasping part is RL → ArmServoNode; settled in the design). **Policy on / off**: off = the present policy of examples/recycling-ws, on = the learned ONNX (driving and picking are switched separately) | Tables and reports comparing the same seed and the same mission |

`examples/recycling-ws` is not changed.

**Goal** (user, 2026-12-23): match the twin to the same world (calibration) and keep it in sync → teach **driving (the controller)** and **picking with the manipulator (pick)** in the gym by reinforcement learning (RL) → put them in and run them for real.
**What comes out**: two ONNX models = `drive.onnx` (driving) · `pick.onnx` (picking). The names are candidates.
**No real robot at hand now**: a truth simulation (a robot whose physical values are hidden and off, `truth_main.cpp` of physical-ai-ws) stands in for the real one. The learning side does not look at the hidden values of truth, and passing is measured **on truth**.
**Order**: the matching of srf-twin comes first. What is learned in a simulation that does not match does not work on the real robot.

**World and mission** (user): the recycling mission as it is — a closed maze (2.4 × 2.0 m), cans, PET bottles and cartons on the floor, 3 bins by kind, boxes that block the way, the same robot (wrist D435). Driving and picking are both in one mission, and the present way (nav2 controller · MoveIt · VLA) is already there to compare with. The world code is `srf-examples/examples/recycling-ws/simulator/world/`: use it without changing it (if it cannot be used, ask what to move).

## Decided (user, 2026-12-23)

- The comparison has the lidar on both with the policy on and off (`lidar+camera`).
- Learn with rigid objects, and measure with squashable ones too.
- In the first version the mission closes the gripper (the policy only decides "when to close").
- One Python environment only for the gym. To fetch: onnx · onnxscript · rsl_rl · tensordict and what comes with them (about 120 MB). torch · mujoco-warp, already installed, are not fetched again.
- Start stages 0 (plugging in) and 1 (tools). Design: [design.md](design.md)

## Decided (user, 2026-12-24)

- Layout, names and the way to run on the training side follow Isaac. What differs, and why, is in the table of `examples/rl_recycling/ml/README.md`.
- Reward terms and weights stay as they are. Changes come only after a comparison with "the present reward" on the same seed and the same number of steps.
- Boxes are dynamic obstacles: do not push them, stop or go around. So before the next training, add: a path that is made again at 1 Hz to go around boxes that were seen (Command), moving obstacles (on/off), and no penalty for standing and waiting when the way is fully blocked.
- The robot's body is not typed in by hand; it comes from the collision shapes of the model.

## To do

### 1. env — run one
- [ ] `reset(seed)` · `step(action)` → what is seen · score · end (`terminated` / `truncated` separate, as in Gymnasium)
- [ ] Check same seed = same result
- [ ] Names and units of what is seen and done the same as the robot's topics (`joint_states` · `arm_joint_command` · `cmd_vel` · wrist camera)

### 2. tasks — the tasks
- [ ] **Driving**: a controller that follows a path (the place of the nav2 controller: path · body velocity · lidar → `cmd_vel`). Path planning stays as it is
- [ ] **Picking**: object position · joints (later the wrist camera) → `arm_joint_command`
- [ ] Randomize start position · objects · physical values · camera noise. The widths come from the uncertainty srf-twin measured

### 3. vec — many at once
- [ ] Many without a window. Measure the speed, then decide whether to go to the GPU

### 4. Learning
- [ ] Imitation learning: leader · follower recordings (.mcap) → training data
- [ ] Reinforcement learning (first)
- [ ] Policy → ONNX. Compare with the present controller and arm planner **side by side on truth**: if it does not win, it is not used
- [ ] Two nodes that read the ONNX and run it: same topics as the real robot, so the same ones serve truth and the real robot. Speed limits and stopping (collision_monitor · twist_mux) stay outside the policy as they are

Leader · follower **control** is not here but in [srf-teleop](https://github.com/dooboostore-robotics/srf-teleop). Here its recordings are used.

## To decide together

1. Which of the two comes first (suggestion: driving — little to see and little to do, so the whole way can be walked once, quickly)
2. The pass line: how many recycling missions out of how many on truth (objects put in bins · touches of boxes and walls · time taken), next to the present way
3. Whether the learning side is Python (PyTorch). srf is C++, so then something must connect the two
4. Learn from the wrist camera image, or first from joints and object position
