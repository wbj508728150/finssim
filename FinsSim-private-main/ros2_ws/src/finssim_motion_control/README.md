# finssim_motion_control

ROS2 package for terminal-driven motion commands that are converted into
8-thruster outputs for FinsSim vehicles through a selectable backend from
`python/finssim_rl`.

## What It Provides

Long-running node:

* `motion_controller`
  * subscribes to vehicle observations
  * accepts position, pose, and velocity commands
  * builds the backend observation vector
  * runs the selected controller or RL policy
  * publishes 8 thruster values to `/thrusters_out`
* `reset_service`
  * exposes the ROS2 reset service
  * publishes cancel, zero-thruster, and Unity reset messages

Helper CLIs:

* `send_position_goal`
* `send_velocity_command`
* `cancel_goal`
* `reset_vehicle`

## Supported Backends

Built-in backend names:

* `traditional_pid_position`
* `traditional_ff_velocity`
* `traditional_pid_velocity`
* `traditional_pid_ff_velocity`
* `traditional_pid_ff_eso_velocity`
* `ppo_control_for_pose`
* `ppo_control_for_velocity`
* `ppo_control_for_velocity_no_rotation`
* `ppo_control_v2_for_pose`
* `ppo_control_v2_for_velocity`
* `hybrid_pid_pose_v3`
* `hybrid_pid_pose_v3_random_tau`
* `hybrid_pid_frozen_v3`
* `hybrid_pid_pose_residual`
* `hybrid_pid_pose_residual_frozen`

Notes:

* pose backends consume the 20D pose observation and are suitable for point-to-point control
* velocity backends accept direct velocity commands
* some pose backends can also use a target orientation quaternion
* if a command contains orientation but the current backend or YAML disables it, the node prints a warning and ignores that orientation target

## Workspace And `.venv`

This workspace is expected to run inside `ros2_ws/.venv`.

First-time setup:

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/bootstrap_uv_env.sh
./scripts/colcon_build_uv.sh --packages-select finssim_motion_control
```

Recommended ways to run commands after that:

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position.yaml
```

Or source once and keep the shell:

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
source ./scripts/source_ros2_uv.sh
```

After sourcing, plain `ros2 run ...` works in that shell.

## State Inputs

Preferred mode:

* `odom_topic`
  * if provided, the node uses `nav_msgs/msg/Odometry` directly
* `pose_topic`
  * if provided and `odom_topic` is empty, the node uses pose plus IMU/DVL-derived velocities

Current FinsROV prototype mode:

* `pose_topic`
* `imu_topic`
* `depth_topic`
* `dvl_topic`
* `state_status_topic`

For real-vehicle runs, `state_status_topic` should normally be
`/finsrov/state/status`, published by `finsrov_state_estimation`. The controller
uses this topic as a navigation safety gate before calling any RL or traditional
backend.

Default safety parameters:

```yaml
state_status_topic: /finsrov/state/status
require_fusion_ready: true
state_timeout_sec: 0.5
allowed_vision_modes: [fresh, coast, hold]
```

With `require_fusion_ready: true`, the controller publishes zero thrust and does
not build RL/PID observations when:

* `/finsrov/pose`, `/finsrov/imu_link`, or `/finsrov/dvl_link` is missing or
  stale
* `/finsrov/state/status` is missing or stale
* fusion reports `initialized=false`
* fusion reports `ready=false`
* fusion reports a `vision_mode` outside `allowed_vision_modes`

This means all position/RL/velocity backends consume the same validated state.
Global position commands can still be accepted before the vehicle is ready, but
no thrust is produced until the navigation gate opens. Body-frame goals and
world-frame velocity commands need the current pose/orientation for conversion,
so they are rejected while the gate is closed.

The current Unity bridge can publish these streams directly from one script
without requiring a physically mounted IMU first. For Unity-only tests without
`/finsrov/state/status`, set `require_fusion_ready: false` in the YAML.

## Coordinate Frames

Real-vehicle ROS topics should use one physical convention before entering the
controller:

* `pool_world` is right-handed and z-up
* pressure depth is positive downward, so state estimation publishes
  `pose.position.z = -depth_m`
* body vectors use ROS-style physical axes before conversion: `x` forward,
  `y` left/right according to the calibrated body frame, and `z` up

The Unity-trained controllers keep their original model convention:

* controller/model `x`: forward
* controller/model `y`: up
* controller/model `z`: left

The conversion happens once inside `motion_controller` through:

```yaml
ros_to_controller_basis_indices: [0, 2, 1]
ros_to_controller_basis_signs: [1.0, 1.0, 1.0]
```

With the default mapping:

```text
controller.x = ros.x
controller.y = ros.z
controller.z = ros.y
```

This basis is applied consistently to ROS position, linear velocity, angular
velocity, body-frame command vectors, world-frame command vectors, and
quaternions. Quaternions are transformed as rotation matrices:

```text
R_controller = B * R_ros * B^T
```

Do not swap quaternion components by hand.

Command `header.frame_id` controls whether an incoming command is converted:

* `controller_world`, `controller_body`, `unity_*`, or `model_*`: already in
  model/controller coordinates, no remap is applied
* `pool_world`, `map`, `odom`, `base_link`, empty frame, or any other ROS frame:
  remapped through `ros_to_controller_basis_*`

The helper CLIs publish `controller_world` / `controller_body` so existing
commands keep their old model-coordinate meaning. If you publish standard ROS
commands manually, use `pool_world` for z-up world goals. For example, a target
at 1 m depth should be sent as `z=-1.0` in `pool_world`.

## Command Topics

Default input topics:

* `/motion_controller/command/position_world`
* `/motion_controller/command/position_body`
* `/motion_controller/command/pose_body`
* `/motion_controller/command/velocity_body`
* `/motion_controller/command/cancel`

Default status topics:

* `/motion_controller/status/active_pose`
* `/motion_controller/status/error_body`
* `/motion_controller/status/reached`

Default reset interfaces:

* service: `/motion_controller/reset_vehicle`
* topic pulse forwarded to Unity: `/finsrov/reset`

## Position And Pose Commands

`send_position_goal` always publishes once per call for `count` times, then exits.
It does not keep a node alive forever.

World-frame position:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_position_goal \
  --frame world --x 1.5 --y -0.5 --z 0.0
```

Body-frame relative position:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_position_goal \
  --frame body --x 2.0 --y 0.0 --z 0.0
```

Body-frame axis convention used by the controller:

* `x`: forward
* `y`: up
* `z`: left

So:

* `x > 0` means move forward
* `y > 0` means move up
* `z < 0` means move right

## Yaw Pitch Roll For Position Goals

`send_position_goal` now supports:

* `--yaw`
* `--pitch`
* `--roll`

These are angles in degrees, not angular rates.

World-frame pose target example:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_position_goal \
  --frame world --x 1.5 --y -0.5 --z 0.0 \
  --yaw 90 --pitch 0 --roll 0
```

For traditional PID position plus yaw evaluation, start the controller with:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position_yaw.yaml
```

Then send manual references with either `send_position_goal` or the clearer alias:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_position_yaw_goal \
  --frame world --x 1.5 --y -0.5 --z 0.0 --yaw 90
```

Semantics:

* `--frame world`: `yaw/pitch/roll` are absolute target orientation in controller world frame
* `--frame body`: `yaw/pitch/roll` are relative body-frame orientation offsets from the current vehicle attitude

Body-frame relative pose example:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_position_goal \
  --frame body --x 2.0 --y 0.0 --z 0.0 \
  --yaw 45 --pitch 0 --roll 0
```

Orientation targets are only used when both are true:

* YAML sets `use_target_orientation: true`
* the selected backend is marked as supporting target orientation

At the moment, ROS2-side target-orientation support is enabled for:

* `traditional_pid_position`
* `ppo_control_for_pose`
* `ppo_control_v2_for_pose`

Backend-specific behavior:

* `traditional_pid_position`: only yaw is used; pitch and roll are ignored with a warning
* `ppo_control_for_pose`: full target quaternion is used
* `ppo_control_v2_for_pose`: full target quaternion is used

For other backends, the command is still accepted but the node warns and ignores the orientation part.

Goal completion then checks:

* position error
* linear speed magnitude
* orientation error in degrees if orientation targeting is enabled

The tolerance is controlled by `orientation_tolerance_deg`.

## Velocity Commands

`motion_controller` can be switched between two control-source modes:

* `ros_manual`
  * ROS2 velocity/pose commands are accepted
  * the controller publishes thrusters on `pwm_topic`
* `unity_random`
  * ROS2 velocity/pose commands are ignored
  * the controller stops publishing thrusters so Unity-side random-reference control can own the vehicle

Switch modes:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control set_control_mode ros_manual
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control set_control_mode unity_random
```

Unity must match the selected mode. In `ros_manual`, disable Unity-side random
reference/control for the same vehicle and let Unity only publish sensors and
consume `/finsrov/thrusters_out`. In `unity_random`, let Unity own its random
reference/control path and use ROS2 only for monitoring topics.

Velocity command example:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.20 --vy 0.0 --vz 0.0
```

Velocity plus angular-rate example:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.20 --vy 0.0 --vz 0.0 \
  --wy 0.30 --wp 0.0 --wr 0.0
```

Angular CLI parameters are rates:

* `--wy`: yaw rate
* `--wp`: pitch rate
* `--wr`: roll rate

These are not target angles.

If you want terminal velocity commands to be respected directly, choose a
velocity backend such as:

* `traditional_pid_velocity`
* `traditional_pid_ff_eso_velocity`
* `ppo_control_v2_for_velocity`

Position-only backends reject direct velocity commands on purpose.

## Cancel And Reset

Cancel the active motion command:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control cancel_goal
```

`cancel_goal` cancels whichever command is active, whether it came from
`send_position_goal` or `send_velocity_command`. The old
`cancel_position_goal` command is still installed as a compatibility alias.

Call the reset service with the helper CLI:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control reset_service --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position.yaml
```

Then call it:

```bash
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control reset_vehicle
```

Or call the ROS2 service directly:

```bash
./scripts/run_ros2_uv.sh ros2 service call /motion_controller/reset_vehicle std_srvs/srv/Trigger "{}"
```

Reset behavior:

* `reset_service` publishes cancel to `/motion_controller/command/cancel`
* `reset_service` publishes zero thrusters to the configured `pwm_topic`
* `reset_service` publishes a reset pulse on the configured `reset_topic`
* Unity-side `FinsROVResetRosBridge` receives that pulse and restores the vehicle to its initial position, rotation, linear velocity, and angular velocity

## Key YAML Parameters

Common parameters you are likely to edit:

* `backend_name`
* `checkpoint_path`
* `control_rate_hz`
* `pwm_topic`
* `pose_topic`
* `imu_topic`
* `depth_topic`
* `dvl_topic`
* `use_target_orientation`
* `orientation_tolerance_deg`
* `reset_topic`
* `reset_service_name`

FinsROV examples live in:

* [ppo_control_for_pose.yaml](/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/ppo_control_for_pose.yaml)
* [traditional_pid_position.yaml](/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position.yaml)
* [traditional_pid_velocity.yaml](/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_velocity.yaml)

## Runtime Notes

RL and hybrid backends are loaded lazily from `python/finssim_rl`.

If your runtime environment has `stable-baselines3` compiled against NumPy 1.x
but the shell is using NumPy 2.x, those backends will fail to load. The
provided `.venv` scripts are there to avoid that mismatch and keep ROS2 and the
controller package on the same Python interpreter.

`motion_controller` catches runtime exceptions inside the periodic control
loop. If inference or observation construction fails after the node has started,
it clears the active command, publishes zero thrusters, logs the traceback, and
keeps the node alive so you can send a corrected command without restarting the
terminal. Startup failures such as an invalid YAML, missing backend dependency,
or missing checkpoint still stop the node because the controller cannot run in
that state.
