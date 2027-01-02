English · [한국어](design_KO.md)

# srf-gym design (proposal)

2026-12-23. The work list and the layout decided by the user are in [plan.md](plan.md). Stages 0 and 1 (plugging in · training tools · the app of examples/rl_recycling and ml/rl_nav) have code: for how they look now see [architecture.md](architecture.md) and examples/rl_recycling/README.md. The rest is design; where a number differs from the code, the code is right.
Marks: **measured** = a number from running it on this PC, **read** = checked in the code or the original document, **estimate** = computed or guessed. Weights and widths without a mark are proposed starting values.

## 1. At a glance

- Learning = Python (PyTorch + RSL-RL + mujoco-warp, GPU). Running = C++ (ONNX Runtime). One **policy folder** joins the two.
- Driving RL = the place of the nav2 controller plugin. Picking RL = **only the last part, going down to grasp**, every moment → `arm_servo/joint_target`. Getting to the object, closing, lifting and carrying stay with the present MoveIt.
- `examples/recycling-ws` is not changed: the engine's per-node renaming (`Context::Options::remappings`) takes over the places of the `follow_path` and `move_action` servers (section 6; `examples/rl_recycling/main.cpp` does it this way).
- The first version learns with **rigid objects**. Soft objects give a different result because the MuJoCo versions differ (section 3).

## 2. Three places and their files

Dependencies go one way only: `examples/rl_recycling/ml/rl_*` (Python, training for recycling only) → `libs/srf-gym`, and `examples/rl_recycling` (C++ mission) → `libs/*` (it first used the sources of `examples/recycling-ws`; now it has its own copy and stands alone). Between training and mission there is only the policy folder (files).

### libs/srf-gym — tools only (Python package `srf_gym`)

| File | Class | Meaning | In Isaac Lab | First version |
|---|---|---|---|---|
| `src/srf_gym/envs/` | `BaseEnv` · `BaseEnvCfg` · `SceneCfg` | reset · step of many worlds. Action → physics → end → reward → reset → observation | ManagerBasedRLEnv · InteractiveSceneCfg | yes |
| `src/srf_gym/configclass.py` | `configclass` · `MISSING` · `override` | Settings = classes. `env.x.y=value` overrides | configclass · Hydra | yes |
| `src/srf_gym/registry.py` | `register` · `Task` | Task name → classes | gym.register · load_cfg_from_registry | yes |
| `src/srf_gym/agents/base_agent.py` | `BaseAgentCfg` | Base of the learner settings. Missing values are reported all together | RslRlOnPolicyRunnerCfg | yes |
| `src/srf_gym/commands/base_command.py` | `BaseCommand` | Draws what each episode is given (scene · path · object) | CommandTerm | yes |
| `src/srf_gym/terms.py` | `ObservationTerm` · `ActionTerm` · `RewardTerm` · `TerminationTerm` · `EventTerm` | Terms written as name, function, weight. Each term's value is logged separately | Observation / Action / Reward / Termination / Event Manager | yes |
| `src/srf_gym/articulation.py` · `sensors.py` | `Articulation` · `RayCaster` · `ContactSensor` | Places of joints and motors · lidar · touch | Articulation · RayCaster · ContactSensor | yes |
| `src/srf_gym/footprint.py` | `footprint` · `gap` | The robot's body (all collision shapes of the model projected on the floor as a polygon) and the gap to what is around | none (footprint of nav2) | yes |
| `src/srf_gym/world.py` | `WarpWorld` · `CpuWorld` | Runs one MJCF as N copies. The CPU one is for checking answers and debugging | SimulationContext | yes |
| `src/srf_gym/train.py` · `rsl_rl.py` | `Trainer` · `VecEnvAdapter` | Calls RSL-RL's `OnPolicyRunner`: checkpoints · scoring on the way · resuming | train.py of isaaclab_rl · RslRlVecEnvWrapper | yes |
| `src/srf_gym/evaluate.py` | `BaseEvaluation` | One episode per world. Policy and what it is compared with, on the same ruler | not in play.py | yes |
| `src/srf_gym/export.py` | `PolicyFolder` | pt → onnx + policy.yaml, compares the two outputs after exporting | exporter.py | yes |
| `src/srf_gym/report.py` | `Report` | One `report.html` (nothing from the network, pictures and videos from the folders next to it) | none | yes |
| `src/srf_gym/distill.py` | settings of `Teacher` · `Student` | Calls RSL-RL's `Distillation` | DistillationRunner | later |
| `src/srf_gym/curriculum.py` | `Curriculum` | Widens the ranges with the success rate | CurriculumManager | later |

- The C++ skeleton (empty folders `include/srf_gym/{env,tasks,vec}` · CMakeLists.txt) was removed in stage 1: there is only the Python package.
- Naming: files and parameters in snake_case, topics as on the robot (`joint_states`, `scan`, `cmd_vel`).

### examples/rl_recycling/ml/rl_nav · examples/rl_recycling/ml/rl_pick — the projects that learn

```text
examples/rl_recycling/ml/
  robot_cfg.py      the robot's numbers, shared by both tasks
  run-*.sh          four ways to run (thin wrappers that call srf_gym)
  rl_pick/
    __init__.py     registration
    env.py          observation · action · end · randomization   env_cfg.py  all its numbers
    command.py      what each episode is given                  reward.py   reward terms
    agent.py        values of the learner (PPO)                 evaluate.py what is measured · what to compare with
    runs/<time>/    checkpoints/*.pt · params/ · report.html · policy/   (not in git)
```

### examples/rl_recycling — the mission

| File | Class | Meaning |
|---|---|---|
| `main.cpp` | — | World + engine (`engine/` · `simulator/`, copied from recycling-ws) + the nodes below |
| `policy/policy_folder.{hpp,cpp}` | `PolicyFolder` | Checks policy.yaml + ONNX Runtime |
| `controllers/rl_nav_controller.*` | `RlNavController : NavControllerPlugin` | Driving policy. Fallback = RPP |
| `nodes/rl_pick_node.*` | `RlPickNode` | Picking policy. Receives `move_action`, does only the descent with the policy and passes the rest to the original MoveIt |
| `trial.cpp` · `trial.sh` · `pick_report.py` | — | Runs original · off · on with the same seeds and counts |
| `configs/rl_recycling.yaml` | — | Switching on · path of the policy folder |

The shape of the driving plugin (switching on · fallback controller · diagnostics with the reason) follows the existing `examples/default-ws/engine/nodes/rl_nav`.

### What to take and what to leave (read)

| Source | Taken | Left out · why |
|---|---|---|
| Isaac Lab 6.1 (BSD-3) | The split into managers, the order inside step, logging per reward term, the shape of settings classes · registration · overriding | Isaac Sim · USD · the Hydra package · scene management: our world is one MJCF. No code is copied, only the shape. The mimic part has another license and is not looked at |
| RSL-RL 5.4.1 (BSD-3) | PPO · Distillation · checkpoints · ONNX export **as a dependency, unchanged** (4,710 lines) | Writing PPO again |
| Gymnasium | The meaning of separating `terminated` / `truncated` (a timeout is truncated) | Depending on the package: RSL-RL uses `VecEnv` |

The other way we compared: using the present C++ world itself as the training environment. It is the most honest since the physics differs by 0, but at 621–891 steps per second on 4 cores, learning to pick takes more than a day (section 4). So it is used **only for evaluation**.

## 3. Physics from one model

**Way**: the world that C++ (`RecyclingWorld` + `WafflePiArm`) builds with mjSpec is exported with `mj_saveXML` and read by Python. No second, hand-written model is made. Truth is the same robot class with other physical values, so the origin is the same.

**Measured**: one world, one can pick (6.5 s) with the same motor commands; the can's position compared with C++ 3.3.0.

| Object | Ran on | Difference before closing (3.5 s) | Difference at the end | Height the can rose (C++) |
|---|---|---|---|---|
| rigid | CPU 3.11 | 0.02 mm | 0.7 mm | 8.1 cm (8.1) |
| rigid | CPU 3.11, noslip off | 0.03 mm | 2.8 mm | 8.1 cm (8.1) |
| rigid | warp, noslip off | 0.05 mm | 0.2–2.4 mm | 8.1 cm (8.1) |
| **soft** | CPU 3.11 | 0.07 mm | **43 mm** | **8.1 cm (3.9)** |
| **soft** | warp, noslip off | 0.25 mm | **43 mm** | **8.1 cm (3.9)** |

- **warp worlds drift apart from each other even on the same input**: with rigid objects the final positions were at most 6.7–10.9 mm apart (64–1024 worlds). The 0.2–2.4 mm in the table is world 0 among them. Soft: 0.1–0.2 mm; driving without objects: 0. Up to the closing every world is within 0.05 mm, and **all** 1024 **lifted** the can (two runs, both times).
- Why soft differs: reading the same XML back with 3.3.0 gives 3.3 cm, close to the C++ side, and putting the squashing rule into 3.11 left it at 8.1 cm. So it is not the saving or the rule; it looks like **a difference in flex handling between the MuJoCo versions (3.3.0 → 3.11)**. Whether the `dof="trilinear"` that was added so that 3.11 reads the file means exactly the same as in 3.3.0 could not be told apart (this is from one pick).
- Decision: the first version learns with `SRF_RECYCLING_WS_SOFT_ITEMS=0`. The mission is measured with both kinds of object and the difference reported. **A pick learned on rigid objects may slip in the soft mission.**

What needs touching when handing over (1–4 are measured):
1. The saved XML keeps a nameless `<default/>` that Python refuses → delete that line.
2. Soft objects need `dof="trilinear"` on `<flex>` before 3.11 reads them.
3. mujoco-warp 3.11 refuses noslip (`noslip solver not implemented`) → set it to 0. Elliptic friction · impratio 10 · implicitfast · MULTICCD · meshes · soft bodies were accepted. It warns that cylinder–box and cylinder–mesh have only one contact (to watch at the wheels and box edges).
4. Give `njmax` room. The default overflowed, and once there was a NaN. With 160 (rigid) there is no overflow. Training counts the worlds that overflowed and resets them.
5. **Not in the MJCF** (read): the velocity and acceleration profile of the arm motors, `servo_step` of ArmServo and the self-collision check are in C++. They are written again in torch and tested against command–position records written by C++.
6. It is open to change object shapes per world by `geom_dataid` and box and wall positions by `geom_pos` (read, not tried).

## 4. Speed and training time

**Measured**: physics steps of 2 ms. "Environment step" = 20 Hz (25 physics steps). The GPU is an RTX 5060 Laptop with 8 GB. Other programs were using 60–75 % of the GPU and the CPU load was 9–20, so these are **lower bounds**. Time for reward · reset · network · lidar rays is not in the GPU table.

| Model | Ran on | Physics steps/s | Environment steps/s | GPU memory |
|---|---|---|---|---|
| soft (present mission) | the whole C++ world, 1 core | 5,339 | 214 | — |
| soft | C++ mj_step, 1 / 4 cores | 6,003 / 15,529 | 240 / 621 | — |
| rigid | C++ mj_step, 1 / 4 cores | 8,466 / 22,283 | 339 / 891 | — |
| rigid | warp 64 / 256 | 50,877 / 147,903 | 2,035 / 5,916 | 222 / 350 MiB |
| rigid | warp **1024** / 2048 | **258,686** / 259,803 | **10,347** / 10,392 | 958 / 1,758 MiB |
| soft | warp 64 / 256 | 29,693 / 59,164 | 1,188 / 2,367 | 258 / 546 MiB |
| for driving (no objects) | warp 256 / 1024 / 2048 | 518,711 / 868,207 / 881,695 | 20,748 / 34,728 / 35,268 | 314 / 794 / 1,466 MiB |

CPU and warp 1024 (rigid) are the median of three runs, the other warp rows one run. Adding 36 lidar rays changed the CPU speed by less than runs differ from each other. The driving model was measured with the wheels standing still. **Beyond 1024 worlds it hardly gets faster.**

**Training time (estimate, physics only)**

| Task | Steps · basis | Time |
|---|---|---|
| Picking | 98.3 million (Isaac Lab reach: 4096 × 24 × 1000) – 147.5 million (lift: 4096 × 24 × 1500) | GPU 2.6–4.0 h. On 4 CPU cores 31–46 h |
| Driving | taken as 50 million (there is **no basis** for our task), 10 Hz = 17,600 steps per second | GPU 0.8 h |

**Real training speed (measured in stage 1, 2026-12-23)**: driving, 1024 worlds × 24 steps, with 360 lidar rays · reward · reset · network: median 2,136 steps per second, 4,355 at the fastest (the GPU was shared with other programs, load 12–26). That is 1/8–1/4 of the 17,600 for physics alone. The network is under 3 %; almost all of it is running the worlds.
So 50 million driving steps take **3.2–6.5 h** (not 0.8). Then again, after 100 iterations (2.46 million steps, 21 min) it already reached the goal in 83 % of the selection scenes. Picking has not been measured yet.

**Numbers from papers and examples (only those read in the original)**

| Source | Task | Numbers |
|---|---|---|
| MuJoCo Playground (arXiv 2502.08844) | Franka cube picking (from images) | 3 actions (y · z · gripper), 15 Hz, 10 min on one RTX 4090, 12 / 12 on the real robot. Gripper delay randomized up to 250 ms |
| Same paper | LEAP hand rotation | 8192 environments, 200 + 100 million steps, 20 Hz, object position noise 2 cm · 0.1 rad |
| ClutterDexGrasp (arXiv 2506.14317) | Hand grasping, teacher → student | teacher [1024, 512, 256], real 15 Hz, 83.9 % (167 tries) |
| Beach cleaning drive (Appl. Sci. 2025, 15, 10719) | Differential wheels, 36 lidar bins | 41 observations, 600,000 steps in about 3 h (RTX 3060), arrival +200 · collision −150 |
| Isaac Lab 6.1 examples | lift / anymal driving | [256, 128, 64] · 1500 iterations / [128, 128] · 8 steps × 1500 iterations |

No paper was found that taught picking with PPO to an arm of TurtleBot3 class. The closest is the cube picking of Playground.

## 5. Tasks

The tables below hold the values from design time. The present values are in `env.py` · `env_cfg.py` · `reward.py` of the task.

Observations are only what the real robot can get too. The simulation's answers are seen only by the critic (first version) and the teacher (later).

### examples/rl_recycling/ml/rl_nav (10 Hz, the action holds until the next step)

| What | Definition |
|---|---|
| 59 observations | 5 points ahead on the path (x, y, 0.30 m apart, base_link, m) 10 · minimum of 36 lidar bins (`scan`, m, up to 3.5) 36 · present v, w (`odom`) 2 · gyro z (`imu`, rad/s) 1 · the last 2 actions 4 · distance to the goal (m) and direction as sin · cos 3 · difference to the arrival heading as sin · cos 2 · is the arm holding an object 1 |
| 2 actions | v [−0.05, 0.26] m/s, w [−1.0, 1.0] rad/s → controller result → `cmd_vel_nav` |
| critic only | true pose · true velocity · distance to the nearest wall · physical values |
| reward | progress along the path +10/m · off the path −1/m · within 0.05 m of a wall or box −1 · touching −20 · action change −0.05 · arrival +20 |
| end | touching (terminated) · arrival 0.20 m, 0.35 rad (terminated) · 30 s (truncated) |
| randomization | positions of 1–3 boxes, start pose, path (collected from the present planner), wheel friction · motor · mass, lidar noise 1 cm · dropouts, delay 0–100 ms, localization error |

The velocity_smoother (0.5 m/s², 2.0 rad/s²) and collision_monitor that come after it go into the training environment too. Without them the robot moves differently from what was learned.
**Catch**: recycling-ws is camera-only by default (`SRF_RECYCLING_WS_SLAM_SENSORS=camera`), so there is neither `scan` nor collision_monitor. The comparison is made with `lidar+camera` for **both** off and on (to decide, 1).

### examples/rl_recycling/ml/rl_pick (20 Hz)

From when the hand is 8 cm above the object (`pre_grasp_m`) **until it stands where it should close**. At most 6 s. Closing and lifting are done by the mission with MoveIt, as now.

| What | Definition |
|---|---|
| 15 observations | 4 joints (`joint_states`, rad) · gripper position 1 (m) · grasp point − fingertip 3 (base_link, m) · fingertip pitch 1 (rad) · time since the object position was last seen 1 (s) · last action 5 |
| 5 actions | change of the joint targets 4 (±0.05 rad/step = 1.0 rad/s, the same as the ArmServo limit) · "close now" 1 (above 0 the policy ends and the mission closes) |
| critic only | the object's true pose · velocity · finger contact force · mass · friction |
| reward | reduction of the fingertip–object distance +5/m · lifted 5 cm after ending, closing and lifting +20 · distance the object was pushed −5/m · touching the floor or the body −1 · action change −0.01 |
| end | through the scoring of the lift after "close" · object pushed more than 15 cm · toppled · 6 s (truncated) |
| randomization | shape · mass · friction of the three objects, standing or lying, position, **position error** (can 1 cm, PET 2.4 cm: values in the comments of `pick.cpp`), moments when position updates stop, gripper delay 0–250 ms, physical values of the arm |

- In training, a fixed close-and-lift motion follows "close", and it scores whether the object was really grasped.
- The grasp point is at first the descent target given by the mission; when a new sighting arrives it moves by that much.
- The widths of the randomization come from the uncertainty srf-twin measured. Where there is none yet, the spread of `robot_physics.hpp` is used. The hidden values of truth are not looked at.
- Both networks start as [256, 128, 64] ELU (as Isaac Lab lift).

**The largest question**: to correct at every moment, the object position must arrive at every moment too. The mission gives it once, at the start; what comes with every image is `object_detector/shapes`. With a wrist camera the object may be hidden by the hand, or be nearer than the minimum range, in the last few cm. **Whether the position still arrives then has not been measured.** If it does not, the policy can only correct the arm's error and does not know the object was pushed. Measured in stage 2.

## 6. Plugging into the mission

### The present code (read)

| Place | Fact |
|---|---|
| Arm planner | `engine.cpp:286` fixed to `srf_moveit/CartesianPlanner`. **The baseline for "off"** |
| Driving | Fixed to RPP (`engine.cpp:429-464`), no way in from outside |
| `ArmServoNode` | **Already created and running** (`engine.cpp:246`). The on-screen servo and looking at an object while driving (`track.cpp`, `drive_track.cpp`) use `arm_servo/joint_target`. Picking does not |
| Picking | One function, `skill_pick_depth`, calls up · down · close · lift in turn. Each is a separate `move_action` goal, so **one alone can be intercepted from outside**. There is also a `vla_pick` action that replaces all four |

### Putting the policy on ArmServo

| Item | Now | Meaning |
|---|---|---|
| Input | `JointState` targets for joint1–4 | **Fits** the policy's action (present joints + change) |
| Limits | 1.0 rad/s · 4.0 rad/s² (changeable at run time), 100 Hz | Joins 20 Hz targets smoothly. MoveIt's picking runs at 0.35 rad/s × a factor of 2–3, so it is similar |
| Drop-out | After `input_timeout` 0.5 s it slows to a stop and lets go | If the policy dies, the arm stops. The safe side |
| mux | servo 40 > moveit 10, released after 0.5 s | Wins while picking. **It takes 1.0–1.1 s after the end until MoveIt takes over** |
| **Gripper** | A gripper value passed in is dropped and the last commanded one repeated | **The policy cannot close through this topic alone.** Fine for the first version, where the mission closes |
| Collision · floor | No check. Joint limits are ±180° | The policy node must look at fingertip height and self-collision of the next pose and block it |

To let the policy close by itself later, `ArmServoNode` must also accept `gripper_joint` arriving on `joint_target` (a few lines in srf-manipulation).

### How to plug in: without changing recycling-ws

The engine refuses two servers with the same name. So the original is moved aside by **a renaming that applies to one node only**. It works only when the server was made on the node: true for `move_group` and `controller_server`. `vla_pilot` makes it on the Context, so it **does not apply** there (`vla_pilot_node.cpp:155`).

- **Picking**: `move_action` of the `move_group` node → `move_action_base`. `RlPickNode` receives `move_action`.
  - Every goal is passed on to `move_action_base` as it is. **Only the descent goal** is done by the policy: when the goal just before was "to the top with the gripper open (0.0175)" and this one is at the same x · y, 8 cm lower, gripper kept (−1). Other skills (clearing away · changing place) go up with the gripper closed, so they do not match this shape. The values are read from the mission policy.
  - When the policy is done, it waits until ArmServo lets go (`input_timeout` 0.5 + mux 0.5; the first can be shortened at run time) and then answers success. This time counts into the "time" of the comparison.
  - Good: standing place · going up · closing · lifting · checking the grasp are **the same** with off and on. Only the descent differs, so the comparison is clean.
  - Weak: it is recognized by the shape of the goal, so if the mission changes the order of picking, it no longer catches. The interceptions are counted, and the test fails when the number differs from the number of pick attempts.
- **Why not the `vla_pick` way**: it needs one line of recycling-ws changed (`context` → `*this`), and its rules for ending and retrying differ from off (3 tries, the script when it fails to grasp), which muddles the comparison.
- **Driving**: `follow_path` of the engine's `controller_server` → `follow_path_base`. Our `ControllerServerNode` (with `RlNavController` in the registry) receives `follow_path`. The RPP parameters are read from the original node so that they are the same. `bt_navigator` calls the unchanged name.
- If this way is blocked: a few lines in `EngineOptions` that take a controller registry and a plugin name (default = as now). That changes recycling-ws, so ask first.

### Options compared (picking)

| Option | Good | Bad | Verdict |
|---|---|---|---|
| **In the control place: only the grasping part → ArmServo** | Corrects while seeing the real joints. Follows when a new position arrives. Uses an existing node | Collision checks must be added. 1 s to let go and hand over | **Default** |
| In the planner place: roll the policy to the end inside the model and give a trajectory | The whole of it can be checked before running | No correction while running. The request has no object position, and every arm motion goes through one plugin | Only for comparison |
| A new ros2_control controller | The standard place | mux and limits would have to be made again | No |

## 7. The policy folder, on and off

```yaml
# policy.yaml (next to policy.onnx)
format: 1
task: pick                     # nav | pick
rate_hz: 20.0
observations: [{name: joint_position, size: 4, unit: rad}, ...]   # order = input order
actions: [{name: joint_delta, size: 4, unit: rad, limit: 0.05}, {name: finish, size: 1}]
normalization: {inside_onnx: true, mean: [...], std: [...]}       # for the record and for checks. C++ does not apply it again
onnx_sha256: ...
trained: {commit: ..., seed: ..., steps: ..., model_sha256: ...}  # model_sha256 = contents of the world it was trained in (MJCF). Meshes count by file contents, not path, so it is the same on another PC
```

- `limit` is the end of the range with the larger absolute value (0.26 for driving v). Clipping to the real range (v is −0.05 … 0.26) happens inside the onnx.
- `samples.json`: a few sample rows `[{raw, observation, action}, ...]`. raw holds the original sensor values (driving: `pose` · `path` · `goal` in map, `scan` 360 rays (null for empty rays), `odom` [v, w], `imu` z, `previous_actions` [the last, the one before], `holding`). The C++ test builds the observation from raw and compares it with observation, then feeds that observation to the onnx and compares with action (difference within 1e-4). This way a mistake in the code that builds the observation shows up too.

- Checked when switching on: format · task · names · order · sizes · rate · onnx input and output sizes · hash. If any of them is off it **does not switch on** and gives the reason in the log and the diagnostics. It does not guess sizes backwards or fall back to "the first model if none".
- Driving: parameter `enable` (`set_parameters` at run time). It changes at the next tick, and when off the computation stops too. With no policy or a wrong one: RPP.
- Picking: parameter `enable` of `RlPickNode`. When off, every goal is passed on = the present CartesianPlanner. It changes **from the next descent on**. With no policy or a wrong one it passes on and says so.
- If while running the observation is older than 0.35 s or the output is NaN: driving hands over to RPP, picking stops and ends as a failure. The number of hand-overs is counted and written in the comparison table.
- Speed limits · twist_mux · collision_monitor · ArmServo limits stay outside the policy as they are.

**ONNX export (measured)**: Isaac Sim's Python fails with `Module onnx is not installed` / `No module named 'onnxscript'`. Isaac Lab 6.1's Python works, 6e-8 away from torch. What the new training environment has to fetch (installed size): onnx 81 MB · ml_dtypes 24 MB · onnxscript 6.9 MB · tensordict 5.0 MB · onnx_ir 1.6 MB · rsl_rl 0.7 MB, and protobuf (size not measured).

## 8. Comparison

Four conditions: off / driving only / picking only / both. Same seeds, same sensor settings, **the truth robot** (recycling world + a robot with hidden physical values).

- The present truth robot `VariedTurtleBot` has another `kind()`, so the recycling scorer does not find the robot. All that `WafflePiArm` adds is kind · radius · pose constants; parts such as the wrist camera are in the URDF. So `examples/rl_recycling` gets a subclass with matching kind and radius, given the recycling-ws URDF (not compiled yet).
- Measured: objects put in the right bin (main figure) · picks succeeded / tried · touches of boxes and walls (collisions of `recycling/truth`) · time · reasons for failure · number of fallbacks.
- Seeds: training 1–999, selection 1000–1099, **final comparison from 2000 (once only)**. Results are not claimed on seeds used for selection.
- First **off against off**: whether the original recycling-ws app and our app with everything off score the same. If they differ, the comparison means nothing.

How many are needed to say something (two-sided 5 %, power 80 %, paired by seed, computed):

| Baseline → learned | Pairs needed (correlation 0 / 0.3) |
|---|---|
| 55 % → 65 % | 379 / 267 |
| 55 % → 75 % | 91 / 66 |
| 55 % → 85 % | 39 / 29 |

55 % comes from the pick benchmark in a code comment (true positions, 120 tries: soft 61 · rigid 66). The baseline on truth is **not known yet**. So the verdict is per pick and per delivery with **100 pairs**; whole missions are only checked, 10 seeds per condition. One mission takes up to 30 min (the limit of the test tool), so 4 × 10 takes up to 20 h.

## 9. report.html

The same page as the board, for one run, in one file (`window.REPORT`): overview, skill, learning, health, every record. Learning curves (reward · success rate · length) · whether actions stick to the ends of their range (exploration std · output size · share at the ends · command change: always, without the task choosing them) · a curve per reward term · evaluations on the way with 95 % intervals, by situation and world by world · comparison with the baseline policy · number of overflows and NaN · steps per second · all settings (the same as `params/{env,agent}.yaml`) · commit · seed · model hash. Tokens · addresses · user names · home paths are left out (paths are relative to the repository).

## 10. Stages and pass lines

| Stage | What | Pass |
|---|---|---|
| 0 plugging in | Start `examples/rl_recycling` without a policy and take over the places by renaming. Do the descent with a simple straight line to ArmServo instead of the policy | off = the original app (within 3 successes over 30 pick pairs, a rough check). Once to the end with the straight descent |
| 1 tools | First version of srf-gym, 100 iterations of driving | Same seed = same result (CPU). CPU · warp: can position before closing within 1 mm, lifted or not the same as on the CPU in 95 % or more of the warp worlds. Arm profile reproduced within 0.01 rad. Real training speed written down |
| 2 measuring positions | Whether `object_detector/shapes` arrives while the hand goes down | Table of the share of new positions and their error from 8 to 0 cm at the fingertip. If they do not arrive, decide again with the user |
| 3 driving | Train → onnx → mission | Over 100 pairs of selection seeds the arrival rate is not below RPP and there are not more touches |
| 4 picking | Train → onnx → mission | On rigid objects baseline +20 percentage points (100 pairs). On soft objects and truth not below the baseline |
| 5 comparison | Four conditions, new seeds | Table and report. **If it does not win, say so and leave the default off** |

**Test for a wrong position or a pushed object**: once the hand is above the object, move the object by 0 · 1 · 2 · 3 cm with `sim/edit` and compare the success curves of off and on. The worth of correcting at every moment shows best here. If on is below off at 1 cm (can) and 2.4 cm (PET), there was no reason to put it in the control place, so the observations are looked at again first. The same curve is used when comparing the planner-place option.

The first training is driving (simple physics and no object-position problem, so train → onnx → mission is walked to the end the fastest). Plugging in picking and measuring positions come early to see the risks early.

## 11. Risks (largest first)

1. The object position may not arrive during the descent. Then RL gains little for picking (stage 2).
2. Soft objects: the physics learned in and the mission's differ (8.1 against 3.9 cm). Winning on rigid ones may still lose in the mission.
3. The lidar is off by default, so the comparison settings differ from the present default of the examples.
4. Taking over by renaming was checked only in the code. If it is blocked, a few lines of recycling-ws must change. Recognizing the descent by the shape of the goal is fragile too.
5. The real training time of picking is unknown (driving: measured in section 4). The GPU is shared with other work.

## 12. To decide together

1. **Lidar on during the comparison?** Suggestion: `lidar+camera` for both off and on. With the camera alone the robot does not see behind or beside itself, and there is no collision_monitor.
2. **What to do with soft objects?** Suggestion: learn on rigid ones and measure on both. Alternative: raise the mission simulator's MuJoCo to 3.11 to match (this changes the present picking results).
3. **Who closes the gripper?** Suggestion: in the first version the mission closes as now, and the policy decides only the descent and "when to close". To let the policy close, change a few lines of `ArmServoNode`.
4. **A new Python environment for training?** Suggestion: one venv for `libs/srf-gym` that fetches what section 7 lists. Do not lean on someone else's Isaac Lab environment.
