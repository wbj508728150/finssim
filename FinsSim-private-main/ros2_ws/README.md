# ros2_ws

Standard ROS2 workspace for running MARUS Unity through `grpc_ros_adapter`.

## Layout

```text
ros2_ws/
  src/
    finsrov_msgs/
    finssim_motion_control/
    finsrov_hardware_bridge/
    finsrov_perception/
    finsrov_perception_native/
    finsrov_state_estimation/
    finsrov_thruster_bridge/
    grpc_ros_adapter/
    uuv_sensor_msgs/
```

`finsrov_msgs` contains custom ROS2 interfaces used by the real-vehicle debug
and hardware bridge layers. `finssim_motion_control` is the controller/RL
inference package that publishes 8 normalized thruster values.
`finsrov_hardware_bridge` is the real-vehicle full-duplex MCU bridge.
`finsrov_perception_native` is the high-performance C++
AprilTag 3 camera pipeline for real-vehicle perception. `finsrov_perception`
keeps the Python GUI, calibration tools, and Python fallback nodes.
`finsrov_state_estimation` fuses vision, IMU, and depth into
the ROS topics consumed by the controller. `grpc_ros_adapter` is the ROS2 node
and gRPC server that Unity connects to.
`uuv_sensor_msgs` is the ROS2 port of the underwater sensor message package used by the adapter.

## Submodules

This workspace keeps the same upstream dependency model as the original
`grpc_ros_adapter` repository:

```text
src/grpc_ros_adapter                          -> MARUSimulator/grpc_ros_adapter
src/grpc_ros_adapter/grpc_ros_adapter/protobuf -> labust/labustsim-proto
src/uuv_sensor_msgs                            -> labust/uuv_sensor_msgs
```

After cloning the workspace repository, initialize them with:

```bash
git submodule update --init --recursive
```

`src/grpc_ros_adapter` is the upstream MARUS adapter submodule with local ROS2
packaging/import fixes in its worktree. `uuv_sensor_msgs` is based on the
upstream `noetic` branch, with local ROS2 Humble port changes in the submodule
worktree so it can be built by `colcon`.

## Python Environment

`ros2_ws` uses its own `uv`-managed `.venv` and should be treated as the only
Python runtime for this workspace.

Why this matters:

* ROS2 codegen uses the Python interpreter seen by `colcon` and CMake.
* `ros2 run` executes generated entry scripts, so a wrong shebang can silently
  jump back to `/usr/bin/python3`.
* user-site packages such as `~/.local/lib/python3.10/site-packages` can leak
  incompatible `numpy`, `matplotlib`, `stable-baselines3`, or `torch`.

The workspace scripts now solve this in one place:

* `.venv` is created by `uv`
* `PYTHONNOUSERSITE=1` is exported at runtime
* `COLCON_PYTHON_EXECUTABLE` and `Python3_EXECUTABLE` are forced to `.venv`
* generated ROS2 entry scripts are rewritten to use `.venv/bin/python`

If you already had an older `.venv` created with `--system-site-packages`,
`./scripts/bootstrap_uv_env.sh` will recreate it automatically.

## One-Time Setup

```bash
cd ./ros2_ws
./scripts/bootstrap_uv_env.sh
./scripts/colcon_build_uv.sh --cmake-clean-cache
```

After that, use one of these two entry patterns.

## Recommended Usage

Open a shell with the workspace environment loaded:

```bash
cd ./ros2_ws
source ./scripts/source_ros2_uv.sh
```

Or run a single command inside the correct environment:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic list
```

## Build

Always prefer the wrapper:

```bash
cd ./ros2_ws
./scripts/colcon_build_uv.sh
```

This wrapper loads ROS Humble, activates `.venv`, disables user-site imports,
forces the package build interpreter to `.venv/bin/python`, keeps `colcon`
itself on the ROS system toolchain for Humble compatibility, and patches
installed ROS2 entry scripts so `ros2 run` stays inside the workspace
environment.

注：受限于ROS2 Humble对于 `.venv`的支持，我们只能使用 `colcon_build_uv.sh`进行处理达到最好的效果，同时不支持 `--symlink-install`，因为这可能会影响后面修改 `python`到新的 `.venv`的shebang指定的问题。

## Run

Start the gRPC adapter:

```bash
cd ./ros2_ws
./scripts/launch_grpc_ros_adapter.sh
```

Run the motion controller:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/ppo_control_for_pose.yaml
```

Run any other ROS2 command the same way:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /FinsROV/thrusters_out
```

## Real FinsROV Hardware Pipeline

The real-vehicle pipeline keeps the controller/RL interface unchanged:

```text
camera -> finsrov_perception_native -> /finsrov/vision/pose_xy
MCU telemetry -> finsrov_hardware_bridge -> /finsrov/hardware/imu_raw, /finsrov/hardware/depth_raw
vision + IMU + depth -> finsrov_state_estimation -> /finsrov/pose, /finsrov/imu_link, /finsrov/depth_link, /finsrov/dvl_link
finssim_motion_control -> /finsrov/thrusters_out -> finsrov_hardware_bridge -> MCU thrusters
```

Build the real-vehicle packages:

```bash
cd ./ros2_ws
./scripts/colcon_build_uv.sh --packages-select \
  finsrov_msgs finsrov_hardware_bridge finsrov_perception_native finsrov_perception finsrov_state_estimation finssim_motion_control
```

Start the hardware bridge in dry-run mode first:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge hardware_bridge --ros-args \
  -p transport:=dry_run
```

For the current Ethernet hardware link, set the PC wired interface to
`192.168.0.10/24`; the lower computer is `192.168.0.2`.

Temporary IP setup example:

```bash
sudo ip addr add 192.168.0.10/24 dev enp2s0
ping -c 3 192.168.0.2
```

Start the real UDP bridge after the lower computer is online:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py
```

The hardware bridge starts disarmed by default and sends one disabled zero
frame on startup. This prevents an existing `/finsrov/thrusters_out` publisher
from moving the vehicle as soon as the bridge is launched.

Arm or disarm the downlink explicitly:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled false
```

Default hardware bridge parameters are in:

```text
src/finsrov_hardware_bridge/config/finsrov_hardware_bridge.yaml
```

Thruster layout mapping is documented in:

```text
../docs/hardware_bridge_thruster_mapping_zh-CN.md
```

Current bridge defaults map Unity canonical thrusters to MCU physical outputs
with:

```text
motor_order: [4, 0, 1, 7, 6, 2, 3, 5]
motor_signs: [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]
```

The default real-vehicle transport is UDP:

```text
bind:   0.0.0.0:54321
remote: 192.168.0.2:58766
```

The bridge subscribes to `/finsrov/thrusters_out`, sends 37-byte
`0xAA ... 0xBB` thruster frames, and publishes:

```text
/finsrov/hardware/imu_raw
/finsrov/hardware/depth_raw
/finsrov/hardware/thruster_cmd_echo
/finsrov/hardware/status
```

Check the receive side:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/status
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/hardware/imu_raw
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/hardware/depth_raw
```

Enable MCU-side thruster command echo dynamically:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_mask 1
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_echo_decimation 1
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/thruster_cmd_echo
```

`debug_mask` is a bitmask. Currently:

```text
0x00000001: thruster command echo from MCU
```

`debug_echo_decimation=10` means the MCU echoes every 10th valid thruster
command.

When echo is enabled, `/finsrov/hardware/thruster_cmd_echo` is the primary
verification topic for the downlink. Useful fields:

```text
received_thrust  -> MCU parsed from the host command frame
applied_thrust   -> thrust values the MCU reports as actually applied
accepted         -> whether the command passed MCU-side checks
reject_flags     -> MCU-side rejection / placeholder reason bits
```

Current firmware-side protection for direct thruster execution:

```text
per-thruster proportional mapping: host +/-1.0 -> MCU applied +/-0.4
MCU command timeout stop: 500 ms without a fresh thruster command
```

Quick verification:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/thruster_cmd_echo
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/thrusters_out std_msgs/msg/Float32MultiArray \
  "{data: [0.2, 0.1, -0.05, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

Disable all debug echo again with:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_mask 0
```

Send a safe zero-thruster test frame:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/thrusters_out std_msgs/msg/Float32MultiArray \
  "{data: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

Serial is still available for bench tests:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge hardware_bridge --ros-args \
  --params-file src/finsrov_hardware_bridge/config/finsrov_hardware_bridge.yaml \
  -p transport:=serial \
  -p serial_port:=/dev/ttyUSB0 \
  -p baudrate:=115200
```

## Perception Module

Start the high-performance C++ AprilTag 3 perception node:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag.launch.py
```

For the infrared camera profile:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag_ir.launch.py
```

The native node does not publish high-frequency `/finsrov/camera/image_raw`.
It directly reads the camera in C++, runs AprilTag 3, publishes lightweight
pose/status topics, and optionally publishes a low-rate JPEG debug stream:

```text
/finsrov/vision/pose_xy
/finsrov/vision/pose_3d_camera
/finsrov/vision/status
/finsrov/camera/status
/finsrov/camera/debug/compressed
```

Start the PyQt6 monitor in another terminal. It subscribes to the compressed
debug image, so it does not sit in the real-time detection path:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
```

The Python camera capture and AprilTag tracking chain remains available for
debugging and fallback:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception.launch.py
```

Default camera and tag parameters are in:

```text
src/finsrov_perception/config/camera.yaml
src/finsrov_perception/config/apriltag_tracker.yaml
src/finsrov_perception/calibration/pool_homography.yaml
```

Native AprilTag 3 details and parameter notes are documented in:

```text
src/finsrov_perception_native/docs/README.zh-CN.md
src/finsrov_perception/README.zh-CN.md
```

`pool_homography.yaml` is a placeholder. Replace its `image_points` and
`world_points` with measured pool calibration points before using the position
estimate for closed-loop control.

Check whether the native camera pipeline is alive:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/camera/status
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/vision/status
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/camera/debug/compressed
```

Check what AprilTag data is detected:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/status
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_xy
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_3d_camera
```

The status message reports whether a tag is detected, the selected tag id,
the pixel center, the homography-mapped world `x,y`, and the optional PnP
camera-frame 3D pose fields.

For on-site debugging, start the PyQt6 monitor after `perception.launch.py`:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
```

The GUI shows the live camera image, overlays the detected tag center, displays
camera open status and frame brightness statistics, and lists the latest
AprilTag `/finsrov/vision/status` and `/finsrov/vision/pose_xy` values.

Use the GUI camera selector to choose the physical camera. In the current lab
setup the LRCP USB3.0 device is the infrared camera and may show a black image;
the normal USB camera is usually:

```text
/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0
```

Click `Open / Apply` to switch the running `camera_capture` node to the selected
camera. Click `Stop Publishing` to release the camera and stop publishing
`/finsrov/camera/image_raw` without shutting down the ROS launch.

The same switch can be done from the command line:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/camera/control std_msgs/msg/String \
  "{data: '{\"device\":\"/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0\",\"width\":1280,\"height\":720,\"fps\":60.0,\"fourcc\":\"MJPG\",\"enabled\":true}'}"
```

Stop camera publishing without exiting the terminal:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/camera/control std_msgs/msg/String \
  "{data: '{\"enabled\":false}'}"
```

Start state fusion:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_state_estimation state_fusion.launch.py
```

The current real-vehicle state fusion path uses AprilTag PnP, pressure depth,
and IMU:

```text
/finsrov/vision/tag_poses_3d_camera  # typed PnP detections in camera frame
/finsrov/hardware/depth_raw          # pressure depth
/finsrov/hardware/imu_raw            # IMU quaternion, gyro, accel
        ↓
finsrov_state_estimation EKF
        ↓
/finsrov/pose
/finsrov/dvl_link
/finsrov/imu_link
```

The transform chain is:

```text
T_world_body = T_world_camera * T_camera_tag * T_tag_body
```

Edit camera and tag extrinsics here:

```text
src/finsrov_state_estimation/config/state_fusion_extrinsics.yaml
```

`T_world_camera` is currently an identity placeholder. For accurate pool-world
localization, replace it with the measured camera-to-pool transform. The default
`T_tag_body` entries for tag IDs `2`, `3`, and `4` are ported from the previous
infrared AprilTag calibration and should be updated if the tags are re-mounted.

The helper for calibrating `T_world_camera` is:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_state_estimation calibrate_world_camera --help
```

Chinese instructions are in:

```text
src/finsrov_state_estimation/docs/world_camera_extrinsic_calibration.zh-CN.md
```

The fused topics match the existing `motion_controller` config:

```text
/finsrov/pose
/finsrov/imu_link
/finsrov/depth_link
/finsrov/dvl_link
```

The ROS pose convention is:

```text
pose.position.x = pool_x
pose.position.y = pool_y
pose.position.z = depth_m
```

The current FinsROV controller configs remap this with:

```text
controller.x = ros.x
controller.y = ros.z
controller.z = ros.y
```

Run the motion controller against the real-vehicle topics:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position_yaw.yaml
```

Useful checks:

```bash
cd ./ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/tag_poses_3d_camera --once
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/pose
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/state/status
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/status
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/thrusters_out
```

`/finsrov/state/status` includes sensor freshness, used tag IDs, EKF covariance,
and the last reject reason. If the status says `unknown_tag_*`, add that tag ID
to `state_fusion_extrinsics.yaml`. If it says `*_mahalanobis_gate`, the
measurement was rejected as a jump relative to the current EKF state.

The MCU telemetry protocol is:

```text
0xA5 0x5A + type + version + payload_len + seq + mcu_time_ms + payload + CRC16-MODBUS
```

Payload v1 is little-endian:

```text
quat_wxyz[4] float32
angular_velocity_xyz[3] float32
linear_acceleration_xyz[3] float32
depth_m float32
pressure_pa float32
status_flags uint32
```

## What Each Script Does

* `scripts/bootstrap_uv_env.sh`
  creates or recreates a clean workspace `.venv`, then runs `uv sync`
* `scripts/source_ros2_uv.sh`
  source this into the current shell to load ROS, `.venv`, `install/setup.bash`,
  `PYTHONNOUSERSITE=1`, and `FINSSIM_REPO_ROOT`
* `scripts/run_ros2_uv.sh`
  executes one command inside that same prepared environment
* `scripts/colcon_build_uv.sh`
  builds the workspace and patches generated ROS2 Python entrypoints to `.venv`
* `scripts/launch_grpc_ros_adapter.sh`
  launches the MARUS ROS2 gRPC adapter in the same clean environment

## Manual Recovery

If you ever suspect the workspace was built with the wrong interpreter:

```bash
cd ./ros2_ws
rm -rf build install log
./scripts/bootstrap_uv_env.sh
./scripts/colcon_build_uv.sh --cmake-clean-cache
```

Unity `RosConnection` should point to:

```text
serverIP: localhost
serverPort: 30052
```

For a Unity vehicle named `BlueROV2`, publish PWM commands on:

```bash
ros2 topic pub -r 20 /bluerov2/pwm_out std_msgs/msg/Float32MultiArray \
  "{data: [0.15, 0.15, 0.15, 0.15]}"
```

The full guide is in:

```text
src/grpc_ros_adapter/docs/marus_unity_ros2_userguide.html
```
