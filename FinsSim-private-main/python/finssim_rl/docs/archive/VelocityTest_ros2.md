终端 1：启动 ROS2 gRPC bridge

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/launch_grpc_ros_adapter.sh
```

终端 2：启动 Unity 环境

如果不需要图形界面，优先用 headless：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/artifacts/unity_builds/rl/linux

./ControlForVelocity_ROS2.x86_64 \
  -batchmode \
  -nographics \
  -logFile /home/fins/UnderwaterSim/Code/FinsSim/artifacts/unity_builds/rl/linux/ControlForVelocity_ROS2_headless.log
```

如果想看图形化，使用小窗口：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/artifacts/unity_builds/rl/linux

./ControlForVelocity_ROS2.x86_64 \
  -screen-fullscreen 0 \
  -screen-width 960 \
  -screen-height 540 \
  -logFile ./ControlForVelocity_ROS2_window.log
```

终端 3：启动 traditional velocity PID 控制器（如果当前使用的是纯PID控制）

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_velocity.yaml
```



启动 traditional velocity FF 控制器

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_ff_velocity.yaml
```


确认当前 backend：

```bash
./scripts/run_ros2_uv.sh ros2 param get /motion_controller backend_name
```

正确结果应该是：

```text
String value is: traditional_pid_velocity
```

终端 4：发送自定义参考速度

注意：命令行中的 `--vx/--vy/--vz` 使用 ROS body 坐标；controller 日志中的 `ref_linear_xyz` 使用 controller 坐标。

ROS body 坐标：

```text
x = forward
y = left
z = up
```

controller 坐标：

```text
x = forward
y = up
z = left
```

所以 `--vz 0.1` 在 controller 日志里会显示为 `ref_linear_xyz=[0.0, 0.1, 0.0]`。

前进：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.20 --vy 0.0 --vz 0.0
```

向下：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.0 --vy 0.0 --vz -0.10

```

向左：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.0 --vy 0.10 --vz 0.0
```



混合：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws

./scripts/run_ros2_uv.sh ros2 run finssim_motion_control send_velocity_command \
  --frame body --vx 0.2 --vy 0.2 --vz -0.2
```


查看实时数据

看 DVL 速度：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/dvl_link
```

看位姿：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/pose
```

看 IMU：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/imu_link
```

看 PID 最终输出的推进器指令：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/thrusters_out
```

看话题频率：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/dvl_link
```

停止当前速度目标：

```bash
cd /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control cancel_goal
```
