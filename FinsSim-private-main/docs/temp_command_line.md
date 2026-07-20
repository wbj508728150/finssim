## 服务器训练

先在命令末尾加 `--dry-run` 检查配置是否符合预期。

如果在uv同步的时候已经使用了 `uv sync --all-packages`则后面可以直接使用 `finssim`命令行，否则要使用 `uv run --package finssim-cli finssim`

### 默认 CriticMultiHead

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
finssim marl train -c configs/marl/chasing_3chase1_end_to_end.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=1
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
finssim marl train -c configs/marl/chasing_3chase1_position_control_test.yaml
```

### 3Chase1 End-to-End Critic 对比

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_end_to_end_critic_multihead.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=1
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_end_to_end_critic_token_attention.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=2
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_end_to_end_critic_geometric.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=3
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_end_to_end_critic_flat_state.yaml
```

2026.6.6

2026.7.2 new reward v2

先用 dry-run 检查 resolved 参数，重点看 `run/entropy_coef=0.001`，训练后 TensorBoard 里 `train/target_yaw_abs_rad` 应该不超过 `0.5` 左右，并且应出现 `train/actor_std_mean`。

2026.7.4 backend fix v3：修复传统 PID 低层控制一米目标即满推的问题，重点看 `run/traditional_allocator_control_linear_range=10`、`run/traditional_yaw_kp=0`，以及 `train/thruster_norm` 是否明显低于之前的 `2.8`。

```bash
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_traditional_pose_controller_critic_multihead_backend_fix_v3.yaml --dry-run
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_traditional_pose_controller_critic_multihead_backend_fix_v3.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=1
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_traditional_pose_controller_critic_token_attention_backend_fix_v3.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_traditional_pose_controller_critic_flat_state_backend_fix_v3.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=1
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_traditional_pose_controller_critic_geometric_backend_fix_v3.yaml
```

eval需要在marl子目录

### Position Control 参考

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=4
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marl train -c configs/marl/chasing_3chase1_position_control_test.yaml
```

### TensorBoard

```bash
tensorboard --logdir artifacts/runs/marl --port 6006
```

重点对比这些 tag：

- `run/critic_variant`
- `run/critic_attention_heads`
- `train/critic_explained_variance`
- `train/critic_value_mean`
- `train/critic_target_mean`
- `train/advantage_abs_mean`
- `eval/ep_reward`

## MARLlib Benchmark

当前这组命令用于打通 FinsSim -> MARLlib -> Unity 3Chase1 的 benchmark 管线。注意：当前 MARLlib fork 的 Ray2 runner 仍是兼容层，需要后续接入真实 RLlib learner 后，训练曲线才可以作为严肃算法对比。

```bash
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_smoke.yaml --dry-run
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_smoke.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=0
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_mappo.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=1
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_ippo.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=2
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_happo.yaml
```

```bash
export DISPLAY=:0
export CUDA_VISIBLE_DEVICES=3
xvfb-run --auto-servernum --server-args='-screen 0 1280x1024x24' \
uv run --package finssim-cli finssim marllib train -c configs/marl/marllib_3chase1_maddpg.yaml
```

## ROS2

### Simulation

```bash
# build for the first time
cd ./ros2_ws
./scripts/bootstrap_uv_env.sh
./scripts/colcon_build_uv.sh --cmake-clean-cache

# start the server (保持常驻即可)
cd ./ros2_ws
source ./scripts/source_ros2_uv.sh
./scripts/launch_grpc_ros_adapter.sh

# monitor (rqt)
cd ./ros2_ws
source scripts/source_ros2_uv.sh
rqt

# start the finsrov reset service server （常驻即可）
cd ./ros2_ws
source scripts/source_ros2_uv.sh
ros2 run finssim_motion_control reset_service --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position_yaw.yaml

# call the reset service
ros2 run finssim_motion_control reset_vehicle
```

### Controller
```bash
# start the controller node
cd ./ros2_ws # if you open your terminal in the FinsSim workspace
source ./scripts/source_ros2_uv.sh
ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/traditional_pid_position_yaw.yaml


# ppo_control_for_pose
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control motion_controller --ros-args \
  --params-file /home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finssim_motion_control/config/FinsROV/ppo_control_for_pose.yaml

# send single command
cd ./ros2_ws
source scripts/source_ros2_uv.sh
ros2 run finssim_motion_control send_position_goal --frame world --x 2.0 --y -2.0 --z 0.0 
ros2 run finssim_motion_control send_position_goal --frame body --x 0.0 --y 0.0 --z 0.0 
ros2 run finssim_motion_control send_velocity_command --frame body --vx 0.20 --vy 0.0 --vz 0.0
ros2 run finssim_motion_control send_position_goal --frame world --x 0.0 --y -0.1 --z 0.0 --yaw 0 # 注意是unity坐标系约定 + frame=body表明是相对body的！
ros2 run finssim_motion_control send_position_goal --frame body --x 0.1 --y 1.0 --z 0.1 --yaw 0
./scripts/run_ros2_uv.sh ros2 run finssim_motion_control cancel_goal # cancel goal 
```

### Perception

```bash
cd ros2_ws/
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag.launch.py # 启动C++版本的AprilTag的ROS2包
cd ros2_ws/
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor # 低频monitor

# fusion node
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_state_estimation state_fusion.launch.py
```

### Hardware/Motor

```Shell
pkill -f "ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py"
pkill -f "finsrov_hardware_bridge/hardware_bridge"

# 自带debug的启动
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py \
  params_file:=/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finsrov_hardware_bridge/config/finsrov_hardware_bridge_v4_pro1.yaml \
  debug_mask:=1 \
  debug_echo_decimation:=1 \
  enabled:=true

# 用于标定motor
# ./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py \
#   params_file:=/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finsrov_hardware_bridge/config/finsrov_hardware_bridge_nature_test.yaml \
#   debug_mask:=1 \
#   debug_echo_decimation:=1 \
#   enabled:=true

./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test up --amplitude 0.6 --duration 60 --rate 60

# cd ros2_ws
# ./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py

# 启动debug并使能下位机
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_mask 1 
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_echo_decimation 1 
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true

# debug监视
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/thruster_cmd_echo

# 正式启动电机apply
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
# 紧急停止
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled false

# 修改映射和正反
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge motor_order "[4, 0, 1, 7, 6, 2, 3, 5]"
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge motor_signs "[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]"
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge motor_signs "[-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]"

# 下发命令
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub -r 20 /finsrov/thrusters_out std_msgs/msg/Float32MultiArray   "{data: [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```
