# MAPPO 位置目标 + 外部位置控制器使用指南

本文说明新增的 `MAPPO_POSITION_CONTROL` 分层架构：上层多智能体 MAPPO 输出位置目标，下层位置控制器把目标点转换成 Unity 环境需要的 8 个推进器推力。

## 1. 架构概览

新增入口配置：

```text
chasing_3_chase_1_position_control
```

数据流：

```text
3chase1 obs
  -> PositionMetaActor
  -> 3D delta_xyz_norm
  -> target_pos = obs[0:3] + delta_xyz_norm * position_delta_limit
  -> PositionControlBackend
  -> 8D thruster action
  -> Unity RLChase env
```

关键点：

- MAPPO 只训练上层 3D 位置动作，rollout buffer 里存的是 `delta_xyz_norm`。
- Unity 环境实际收到的仍然是 8D 推进器动作。
- 下层控制器默认冻结，不参与 PPO 梯度更新。
- 默认假设 `obs[0:3]` 是当前 agent 的世界坐标位置。
- 默认位置目标是世界坐标相对位移，不做机体系旋转。

新增文件：

- `underwater_marl/algorithms/mappo_multihead_position_controller.py`
- `underwater_marl/algorithms/position_control_backends.py`
- `underwater_marl/training/chasing_3_chase_1_config.py` 中注册了 `chasing_3_chase_1_position_control`

## 2. 下层控制器 backend

通过 `--controller-backend` 选择：

```text
traditional  # 默认：PD/PID 风格位置控制 + ThrustAllocator
sb3          # 使用外部 ControlForPosition 的 Stable-Baselines3 .zip 模型
hybrid       # traditional 与 sb3 输出加权混合
zero         # 调试用：永远输出 0 推力
```

### traditional

默认 backend，不需要外部模型权重。它会根据位置误差生成 6D 力/力矩 `tau`，再使用外部 RL 工程里的：

```text
/home/fins/UnderwaterSim/Code/RL/src/underwater_rl/models/thrust_allocator.py
```

转换为 8D 推进器推力。

### sb3

使用外部单体位置控制训练得到的 SB3 `.zip` 权重。默认加载类是：

```text
underwater_rl.models.ppo_control_v2:PPOVirtualControlModel
```

权重通常来自外部工程：

```text
/home/fins/UnderwaterSim/Code/RL/checkpoints/<exp_name>/best_model.zip
/home/fins/UnderwaterSim/Code/RL/checkpoints/<exp_name>/final_model.zip
/home/fins/UnderwaterSim/Code/RL/checkpoints/<exp_name>/ppo_virtual_control_underwater_model_*.zip
```

使用时只需要指定 `.zip` 路径。代码会先根据 checkpoint 路径向上查找外部 RL 工程的 `src/underwater_rl`，找不到时再退回默认路径：

```text
/home/fins/UnderwaterSim/Code/RL/src
```

也就是说，日常命令不需要单独指定 project src。

运行 `sb3` / `hybrid` 后端时，当前 UnderwaterMARL 的 Python 环境必须能导入外部模型依赖：

```text
stable_baselines3
underwater_rl.models.ppo_control_v2.PPOVirtualControlModel
```

如果报 `No module named 'stable_baselines3'`，说明当前 `.venv` 缺 SB3。重新安装本仓库依赖，或安装与 `/home/fins/UnderwaterSim/Code/RL` 环境一致的 SB3 版本。

`PPORewrite` 不应该放进 SB3 的 `site-packages`。它是外部 RL 项目的自定义算法基类，应放在外部项目自己的包里：

```text
/home/fins/UnderwaterSim/Code/RL/src/underwater_rl/models/ppo_rewrite.py
underwater_rl.models.ppo_rewrite.PPORewrite
```

UnderwaterMARL 加载 v2 checkpoint 时会先定位外部 RL 的 `src`，再导入 `underwater_rl.models.ppo_rewrite` 和 `underwater_rl.models.ppo_control_v2`。这里不再修改或伪装 Stable-Baselines3 的模块路径。

`sb3_controller_model_class` 默认为 `auto`：

```text
policy_action_dim=None -> stable_baselines3:PPO
policy_action_dim=6    -> underwater_rl.models.ppo_control_v2:PPOVirtualControlModel
```

`sb3_controller_frozen` 默认为 `True`。当前实现会把下层 SB3 控制器置为 `eval()`，关闭参数梯度，并在 `torch.no_grad()` 下执行推理。

当前不支持把 `sb3_controller_frozen=False` 当作“联合训练开关”。如果设成 `False`，代码会直接报错，因为当前 pipeline 仍然走 SB3 `predict()`，而且 MAPPO update 没有低层 controller 的训练目标。

因此旧版 `ControlForPoseBest/best_model.zip` 这种 8D 直接输出 checkpoint 会自动按普通 SB3 PPO 加载；v2 虚拟控制 checkpoint 才会走 `PPOVirtualControlModel` 和外部 RL 项目里的 `PPORewrite`。

### hybrid

同时调用 `traditional` 和 `sb3`，默认按配置中的权重线性混合后裁剪到 `[-1, 1]`。使用 `hybrid` 时也必须提供 SB3 `.zip`。

## 3. 开始训练

### 当前配置默认 sb3 后端

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --env_base_port 9940 \
  --overwrite
```

这会训练上层 MAPPO，底层使用 `chasing_3_chase_1_config.py` 里配置的 SB3 checkpoint。checkpoint 会保存到：

```text
checkpoints/chasing_3_chase_1_position_control__posctrl_sb3/
```

如果要切到传统控制器：

```bash
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_traditional \
  --env_base_port 9940 \
  --controller-backend traditional \
  --overwrite
```

### 使用外部 ControlForPosition 权重

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --env_base_port 9940 \
  --controller-backend sb3 \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip \
  --overwrite
```

注意：

- `--sb3-controller-checkpoint` 指的是下层 ControlForPosition 的 `.zip`，不是本仓库 MAPPO 的 checkpoint。
- 不需要再指定外部 RL 工程源码路径；一般只传这个 `.zip` 即可。
- 训练过程中本仓库保存的 checkpoint 只保存上层 MAPPO 权重和下层模型路径配置，不复制外部 SB3 权重。
- 如果换机器或移动外部 RL checkpoint，需要重新指定正确路径。

### 使用 hybrid 后端

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_hybrid \
  --env_base_port 9940 \
  --controller-backend hybrid \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip \
  --overwrite
```

当前 CLI 只暴露了 backend 和权重路径。若要改 hybrid 的 `neural_weight` / `traditional_weight`，在 `Chasing3Chase1PositionControlConfig.create_mappo_config()` 中调整 `config.hybrid_controller`。

## 4. 调整位置目标尺度

上层 actor 输出归一化动作：

```text
delta_xyz_norm in [-1, 1]^3
```

真实目标点计算：

```text
target_pos = obs[0:3] + delta_xyz_norm * position_delta_limit
```

默认：

```text
position_delta_limit = (3.0, 3.0, 3.0)
```

命令行覆盖：

```bash
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_limit5 \
  --position-delta-limit 5 5 3 \
  --env_base_port 9940 \
  --overwrite
```

建议：

- 训练初期用较小尺度，例如 `(2, 2, 2)` 或 `(3, 3, 3)`。
- 如果上层目标经常超过底层控制器可跟踪范围，PPO 会学得很不稳定。

## 5. 继续训练与评估

### 继续训练

```bash
python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --auto-resume \
  --controller-backend sb3 \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip \
  --env_base_port 9940
```

如果使用 `sb3` 或 `hybrid`，继续训练时也建议显式传入同一个 `--sb3-controller-checkpoint`，避免外部权重路径缺失。

### 评估

```bash
python scripts/eval.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --controller-backend sb3 \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip \
  --env_base_port 10040 \
  --num-envs 4 \
  --num-episodes 16 \
  --time-scale 1.0 \
  --visualize True
```

显式指定本仓库 MAPPO checkpoint：

```bash
python scripts/eval.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3 \
  --checkpoint-path checkpoints/chasing_3_chase_1_position_control__posctrl_sb3/step_50000.pt \
  --controller-backend sb3 \
  --sb3-controller-checkpoint /home/fins/UnderwaterSim/Code/RL/checkpoints/ppo_v2_pose/best_model.zip
```

## 6. ControlForPosition 观测适配

下层控制器接收 20D observation：

```text
[target_pos(3), target_quat(4), self_pos(3), self_quat(4), linear_vel(3), angular_vel(3)]
```

默认映射：

```text
self_pos     = MARL obs[0:3]
target_pos   = self_pos + delta_xyz_norm * position_delta_limit
target_quat  = (0, 0, 0, 1)
self_quat    = (0, 0, 0, 1)
linear_vel   = (0, 0, 0)
angular_vel  = (0, 0, 0)
```

如果 3chase1 的 obs 后续加入姿态或速度，可以在 `ControlForPositionObservationAdapterConfig` 里设置：

```python
self_quat_slice=(start, end)
linear_vel_slice=(start, end)
angular_vel_slice=(start, end)
```

## 7. 日志指标

新增训练指标：

```text
train/meta_actor_loss
train/critic_loss
train/target_delta_norm
train/thruster_norm
train/controller_backend_id
```

`controller_backend_id`：

```text
0 = zero
1 = traditional
2 = sb3
3 = hybrid
```

## 8. 常见问题

### SB3 权重路径为空

如果使用：

```bash
--controller-backend sb3
```

但没有传：

```bash
--sb3-controller-checkpoint ...
```

初始化会直接报错。这是预期行为，因为神经网络下层必须有外部 `.zip` 权重。

### CUDA 不可用

默认配置使用 `device="cuda"`。CPU 调试时加：

```bash
--device cpu
```

### Unity 端口冲突

训练和评估使用不同端口，例如：

```bash
--env_base_port 9940
```

如果机器上已有 Unity worker 没退出，换一个端口段。

### 外部 RL 工程触发 ML-Agents 网络访问

`traditional` 后端已直接按文件路径加载 `thrust_allocator.py`，避免导入外部 `underwater_rl.models.__init__` 时触发 ML-Agents registry 的远程访问。`sb3` 后端仍需要外部工程和 SB3 模型类可正常导入。

## 9. 最小 smoke 命令

不启动 Unity，只验证配置能创建：

```bash
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

python - <<'PY'
import numpy as np
from underwater_marl.training.config import get_config

cfg = get_config("chasing_3_chase_1_position_control")
cfg.device = "cpu"
train = cfg.create_train_config()
mappo = cfg.create_mappo_config(train)
role_ids = np.array([0, 1, 1, 2], dtype=np.int32)
alg = cfg.create_algorithm(13, 8, 52, 4, role_ids, mappo)
print(alg.policy_action_dim, alg.env_action_dim, type(alg.controller).__name__)
PY
```

期望输出类似：

```text
3 8 TraditionalPositionControllerBackend
```
