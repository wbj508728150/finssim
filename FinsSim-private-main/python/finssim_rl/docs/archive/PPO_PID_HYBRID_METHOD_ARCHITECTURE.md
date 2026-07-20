# PPO+PID 混合控制方法完整总结

本文档总结当前仓库中 `hybrid_pid_pose_v3` 一类 PPO+PID 混合控制方案的完整链路：从底层 Unity 水下环境，到 Python 侧 ML-Agents/Gym/SB3 通信，再到高层 PPO+PID 算法内部的动作生成、PID 参数映射、误差提取、推力分配和训练细节。

## 1. 方法总览

当前实现不是“PPO 直接输出 8 个推进器推力”，也不是“PPO 直接输出 PID 的 Kp/Ki/Kd”。当前 v3 方法的核心是：

```text
Unity 观测 obs
  -> Python ML-Agents / Gym Wrapper
  -> PPO 策略网络输出 12D 归一化极点动作
  -> 12D 极点动作映射为 12D PID 参数
  -> 从 obs 中提取 [x_error, y_error, z_error, yaw_error]
  -> 4 组单环 PID 生成 6D 控制力/力矩
  -> 推力分配矩阵生成 8D 推进器推力
  -> Unity 环境执行 8D 动作并返回下一步观测、奖励、done
```

PPO 负责学习“控制器参数如何随状态调整”，PID 负责把几何误差变成连续控制量，推力分配器负责把高层控制力/力矩转换成具体推进器命令。

核心文件：

| 文件 | 作用 |
| --- | --- |
| `src/underwater_rl/models/__init__.py` | Unity 环境创建、ML-Agents 到 Gym 包装、时间缩放和 worker_id 管理 |
| `scripts/train.py` | 训练入口，创建并行环境、加载配置、创建模型、注册回调、启动训练 |
| `scripts/eval.py` | 评估入口，加载模型并调用 `model.predict()` 输出环境动作 |
| `src/underwater_rl/training/hybrid_ppo_pid_config_v3.py` | 混合控制训练配置与模型工厂 |
| `src/underwater_rl/models/hybrid_ppo_pid_v3.py` | PPO 极点输出、极点到 PID 映射、观测误差解析、训练/推理动作转换 |
| `src/underwater_rl/models/pid_controller.py` | 四组单环 PID 控制器 |
| `src/underwater_rl/models/thrust_allocator.py` | 6D 控制力/力矩到 8D 推进器推力的矩阵分配 |
| `src/underwater_rl/models/ppo_rewrite.py` | 本项目使用的 PPO 改写版本，支持策略动作维度和环境动作维度分离 |

## 2. 底层 Unity 环境

Unity 侧负责真实仿真环境，包括水下潜器刚体、目标点、推进器、奖励函数、episode 终止条件、传感器观测等。Python 仓库没有包含 Unity C# 脚本源码，但从 Python 观测解析逻辑可以反推出当前 Unity `CollectObservations` 的主要约定。

当前 Python 侧按 20 维向量观测解析：

```text
[0:3]   target_pos
[3:7]   target_rot_quat_xyzw
[7:10]  self_pos
[10:14] self_rot_quat_xyzw
[14:17] linear_velocity
[17:20] angular_velocity
```

这里的四元数顺序是 Unity 常见的 `[x, y, z, w]`。位置和速度首先按 Unity 世界坐标解释，再在 Python 侧转换到潜器控制坐标系。


```

潜器机体控制坐标系：

```text
X: forward
Y: up
Z: left
```

```

这种映射让控制器可以用更符合潜器控制直觉的 `[前进, 上浮, 左移, 偏航]` 表达误差。

## 3. Unity 与 Python 的通信方式

本项目使用 Unity ML-Agents 作为通信层。训练时 Python 并不是直接读写 Unity 内存，而是启动 Unity binary build，并通过 ML-Agents 提供的进程通信接口交换数据。

环境创建链路在 `make_unity_env()` 中：

```text
Python SubprocVecEnv worker
  -> UnityEnvironment(file_name=env_path, worker_id=port_offset + rank)
  -> EngineConfigurationChannel 设置 time_scale
  -> UnityToGymWrapper 转为 Gym 接口
  -> SB3 VecEnv 统一调度
```

关键点：

| 项目 | 说明 |
| --- | --- |
| Unity binary | 通过 `env_path` 指定，例如 `ControlForPosition.x86_64` |
| `UnityEnvironment` | ML-Agents Python API，负责启动/连接 Unity 进程 |
| `UnityToGymWrapper` | 把 ML-Agents 环境包装成 Gym 风格的 `reset()` / `step(action)` |
| `SubprocVecEnv` | SB3 并行环境，每个子进程启动一个 Unity 实例 |
| `worker_id` | 每个 Unity 实例必须唯一，当前使用 `port_offset + rank` |
| `EngineConfigurationChannel` | 设置 Unity 引擎参数，当前主要设置 `time_scale` |

训练入口 `scripts/train.py` 中通过：

```text
SubprocVecEnv([
  make_unity_env(args.env_path, i, env_config, env_config.port_offset)
  for i in range(env_config.num_envs)
])
```

创建多个并行 Unity 环境。每个环境独立运行一个 Unity 进程，PPO 每次 rollout 会同时从多个环境收集样本。

通信循环可以概括为：

```text
Python: action_8d = model(obs)
Python -> Unity: env.step(action_8d)
Unity: 推进器执行动作，物理仿真推进
Unity -> Python: next_obs, reward, done, info
Python: 写入 rollout buffer，用 PPO 更新策略
```

## 4. Python 训练架构

### 4.1 配置系统

配置系统在 `src/underwater_rl/training/config.py` 中统一注册。混合方法配置来自：

```text
src/underwater_rl/training/hybrid_ppo_pid_config_v3.py
```

当前主要配置包括：

| 配置名 | 说明 |
| --- | --- |
| `hybrid_pid_pose_v3` | 默认位置控制配置，环境路径为 `ControlForPosition.x86_64` |
| `hybrid_pid_aggressive_v3` | 更高学习率和更强探索的配置 |
| `hybrid_pid_frozen_v3` | 历史名称保留；当前含义是冻结 PID 更新，保持默认 PID 参数 |

默认推荐配置 `hybrid_pid_pose_v3` 的主要 PPO 超参数：

```text
learning_rate = linear_schedule(2e-4)
n_steps       = 512
batch_size    = 256
n_epochs      = 10
gamma         = 0.99
gae_lambda    = 0.95
clip_range    = 0.2
ent_coef      = 0.005
vf_coef       = 0.5
max_grad_norm = 0.5
total_steps   = 5,000,000
```

### 4.2 训练主流程

`scripts/train.py` 的流程：

```text
1. 读取命令行参数 Args
2. 通过 get_config(args.config) 加载配置
3. 合并命令行参数和 env_config
4. 创建 logs/checkpoints 目录
5. 创建 SubprocVecEnv 并启动多个 Unity 环境
6. 创建 CheckpointCallback 和 EvalCallback
7. 创建 HybridPPOWithPIDv3 模型
8. 调用 model.learn()
9. 训练结束保存 final_model.zip
10. 关闭 Unity 环境
```

训练命令示例：

```bash
python scripts/train.py hybrid_pid_pose_v3 --exp-name pose_v3 --num-envs 8 --overwrite
```

如果多个训练任务并行运行，需要通过 `--port-offset` 错开 Unity worker 端口：

```bash
python scripts/train.py hybrid_pid_pose_v3 --exp-name pose_v3_b --num-envs 8 --port-offset 5000 --overwrite
```

### 4.3 评估流程

评估入口是 `scripts/eval.py`。评估时只创建一个 Unity 环境，并使用 `time_scale=1.0`：

```text
load_model_for_eval()
  -> HybridPPOWithPIDv3.load()
  -> 恢复 action_postprocess_fn
  -> model.predict(obs, deterministic=True)
  -> env.step(action_8d)
```

评估命令示例：

```bash
python -m scripts.eval hybrid_pid_pose_v3 --exp-name pose_v3 --model-type best --num-episodes 5
```

还可以用 `--force-zero-thrust` 做零推力基线测试，验证 Unity 环境本身的漂移、浮力和奖励行为。

## 5. PPO 与 PID 的混合方式

### 5.1 为什么要分离策略动作和环境动作

Unity 环境需要的是 8D 推进器推力：

```text
[T1, T2, T3, T4, T5, T6, T7, T8]
```

但 PPO 策略学习的不是这 8 个推力，而是 12D 归一化极点动作：

```text
[tau_d1, tau_d2, tau_d3,
 tau_surge1, tau_surge2, tau_surge3,
 tau_sway1, tau_sway2, tau_sway3,
 tau_yaw1, tau_yaw2, tau_yaw3]
```

因此项目使用改写版 `PPORewrite`，支持：

```text
policy_action_dim = 12
env.action_space  = 8
action_postprocess_fn: 12D -> 8D
```

这带来一个关键好处：PPO 的 rollout buffer 保存的是“策略实际采样的 12D 动作”，所以 PPO 的 log_prob、ratio、clip loss 都仍然在策略动作空间内计算；环境只看到后处理后的 8D 推进器动作。

### 5.2 训练时的数据流

`PPORewrite.collect_rollouts()` 的核心逻辑：

```text
obs_tensor = obs_as_tensor(last_obs)
policy_actions, values, log_probs = policy(obs_tensor)
sampled_actions = policy_actions.cpu().numpy()
clipped_policy_actions = clip(sampled_actions, [-1, 1])
env_actions = action_postprocess_fn(clipped_policy_actions, last_obs)
new_obs, rewards, dones, infos = env.step(env_actions)
rollout_buffer.add(last_obs, sampled_actions, rewards, values, log_probs)
```

注意两种动作的区别：

| 动作 | 维度 | 去向 |
| --- | ---: | --- |
| `sampled_actions` | 12 | 保存进 PPO rollout buffer，用于策略梯度更新 |
| `env_actions` | 8 | 发送给 Unity 环境执行 |

### 5.3 推理时的数据流

`HybridPPOWithPIDv3.predict()` 不走随机采样路径，而是直接从策略网络取动作均值：

```text
obs
  -> features_extractor
  -> mlp_extractor
  -> action_net 输出 12D
  -> map_policy_output_to_pid_params()
  -> PIDController()
  -> 8D 推进器动作
```

如果推理中发生异常，代码会返回全零推力作为安全兜底。

## 6. PPO 策略网络细节

混合模型使用 `HybridPPOPolicy`，它继承自 SB3 的 `ActorCriticPolicy`，但把动作分布替换成 `SquashedDiagGaussianDistribution`。

策略网络结构由配置指定：

```python
policy_kwargs={
    "net_arch": {"pi": [256, 256], "vf": [256, 256]},
    "activation_fn": nn.ReLU,
}
```

因此 actor 和 critic 各有两层 256 hidden units。

动作分布：

```text
latent_pi -> action_net -> mean_actions
log_std   -> Gaussian std
Gaussian sample -> tanh squash -> [-1, 1]
```

使用 tanh 压缩的原因是后续极点映射明确要求策略动作在 `[-1, 1]` 内，再映射到正极点范围。

模型初始化时还会做两个稳定性处理：

```text
action_net bias = 0.0
log_std = -3.0
```

因为当前映射设计中，策略动作为 0 时对应默认 PID 参数，所以 bias 初始化为 0 可以让训练从一个已知可用的默认 PID 控制器开始。`log_std=-3.0` 让初始探索方差较小，减少早期控制发散。

## 7. 极点动作到 PID 参数

### 7.1 默认 PID 参数

当前默认 PID 参数顺序是：

```text
depth: Kp=400.0, Ki=0.02, Kd=10.0
surge: Kp=50.0,  Ki=0.05, Kd=0.5
sway:  Kp=50.0,  Ki=0.01, Kd=0.5
yaw:   Kp=50.0,  Ki=0.01, Kd=0.5
```

在代码中是一个 12D 数组：

```text
[depth_Kp, depth_Ki, depth_Kd,
 surge_Kp, surge_Ki, surge_Kd,
 sway_Kp,  sway_Ki,  sway_Kd,
 yaw_Kp,   yaw_Ki,   yaw_Kd]
```

### 7.2 归一化动作到正极点

策略输出先裁剪到 `[-1, 1]`，再按对数尺度映射为正极点：

```text
ratio = (action + 1) / 2
log_tau = log(TAU_MIN) + ratio * (log(TAU_MAX) - log(TAU_MIN))
tau = exp(log_tau)
```

当前范围：

```text
TAU_MIN = 0.1
TAU_MAX = 270.0
TAU_EPS = 1e-6
```

使用对数尺度的好处是可以在很宽的正数范围内平滑搜索，避免线性尺度下小时间常数区域分辨率不足。

### 7.3 极点配置公式

每 3 个 `tau` 生成一组 PID 参数：

```text
Kp = (tau1 + tau2 + tau3) / (tau1 * tau2 * tau3)
Ki = 1 / (tau1 * tau2 * tau3)
Kd = (tau1*tau2 + tau2*tau3 + tau3*tau1) / (tau1 * tau2 * tau3)
```

这个公式可以理解为把三阶闭环期望极点展开后对应到 PID 控制器参数。PPO 学的是极点位置，代码再用确定性公式生成 PID 参数。

### 7.4 为什么 action=0 对应默认 PID

代码并不是直接把极点公式结果作为最终 PID，而是计算“相对 action=0 的调整量”：

```text
pid_adjusted = pole_to_pid(policy_action)
pid_at_zero  = pole_to_pid(zeros)
adjustment   = pid_adjusted - pid_at_zero
pid_final    = DEFAULT_PID_PARAMS + adjustment * stage_mask
```

因此当策略输出全 0 时：

```text
adjustment = 0
pid_final = DEFAULT_PID_PARAMS
```

这让训练初始点更可控，也使冻结阶段能够自然保持默认 PID。

## 8. 分阶段训练机制

当前训练阶段只影响哪些 12D 极点通道能更新梯度。阶段 mask 定义如下：

| 阶段 | 可训练通道 | 实际含义 |
| --- | --- | --- |
| `depth_only` | `0:3` | 只训练 depth 的三极点 |
| `outer_only` | `0:3` 和 `9:12` | 训练 depth + yaw，名称是历史遗留 |
| `all` | `0:12` | 训练 depth/surge/sway/yaw 全部四组 |
| `frozen` | 无 | 所有 PID 参数保持默认 |

阶段切换由训练进度控制：

```text
progress = num_timesteps / total_timesteps

progress < stage1_ratio:
    depth_only
progress < stage1_ratio + stage2_ratio:
    outer_only
else:
    all
```

默认 `stage1_ratio=0.3`，`stage2_ratio=0.3`。也就是说，前 30% 训练 depth，接下来 30% 训练 depth+yaw，最后 40% 训练全部控制通道。

实现方式不是手动冻结整个模块，而是在 `action_net.weight`、`action_net.bias` 和 `policy.log_std` 上注册梯度 hook，把未开放通道的梯度乘以 0。

## 9. 观测误差提取

### 9.1 观测归一化

`_normalize_obs_array()` 会把 Unity/Gym 可能返回的 dict、tuple、list 或带多余维度的数组统一成：

```text
(batch, obs_dim)
```

如果观测维度足够，按 20D Unity 观测格式解析；如果维度不足，则退回到简单状态格式。

### 9.2 位置误差

当 `obs_dim >= 14` 时：

```text
target_xyz_unity  = obs[:, 0:3]
self_xyz_unity    = obs[:, 7:10]
pos_diff_unity    = target_xyz_unity - self_xyz_unity
self_quat         = obs[:, 10:14]
```

然后用当前潜器四元数的逆旋转，把世界坐标误差转到 Unity 本地坐标：

```text
pos_error_unity_local = quat_rotate_inverse(self_quat, pos_diff_unity)
```

再映射到潜器机体控制坐标：

```text
pos_error_local = pos_unity_to_submarine(pos_error_unity_local)
```

最终得到：

```text
[x_error, y_error, z_error]
```

其中：

```text
x_error: 目标在潜器前后方向的误差
y_error: 目标在潜器上下方向的误差
z_error: 目标在潜器左右方向的误差
```

### 9.3 yaw 误差

当前 yaw 误差不是目标姿态四元数和当前姿态四元数的差，而是“目标点方向相对潜器当前朝向的偏角”：

```text
yaw_error = atan2(target_body_z, target_body_x)
```

也就是目标在机体系水平面内相对于前方 `+X` 的夹角。这样潜器会倾向于朝向目标点，而不是追踪某个外部设定的目标朝向。

为了避免接近目标时仍不断转向，设置了半径死区：

```text
YAW_HOLD_RADIUS_M = 0.2
```

当目标在水平面内的距离小于该半径时：

```text
yaw_error = 0
```

### 9.4 roll/pitch 屏蔽

当前控制只保留：

```text
[dx, dy, dz, yaw]
```

`extract_pose_error()` 先构造 6D：

```text
[dx, dy, dz, d_roll, d_pitch, d_yaw]
```

然后使用 mask：

```text
[1, 1, 1, 0, 0, 1]
```

把 roll/pitch 误差置零。送入当前 PID 控制器前，`build_error4_from_obs()` 明确取：

```text
[0, 1, 2, 5] -> [x_error, y_error, z_error, yaw_error]
```

## 10. PID 控制器内部

当前 PID 控制器是四组单环 PID：

```text
0: depth, 控制 y_error
1: surge, 控制 x_error
2: sway,  控制 z_error
3: yaw,   控制 yaw_error
```

输入：

```text
error:      (batch, 4)
pid_params: (batch, 12) -> reshape -> (batch, 4, 3)
```

每个 PID 环路计算：

```text
integral += error * dt
raw_derivative = (error - prev_error) / dt
filtered_derivative = (1 - r) * derivative_filter_state + r * raw_derivative

u = Kp * error + Ki * integral + Kd * filtered_derivative
```

其中：

```text
dt = 0.02
r = exp(-4)
```

控制器维护每个并行环境独立的状态：

```text
integral_state
prev_error_state
derivative_filter_state
```

当 batch size 改变时会重建状态，避免不同并行环境之间串扰。

### 10.1 积分与微分处理

积分项用于消除稳态误差，但容易造成 windup。当前实现对 `Ki * integral` 做上限裁剪：

```text
i_term <= output_range[1]
```

微分项使用低通滤波，减少观测噪声和离散差分引起的抖动。

### 10.2 yaw 死区和输出限幅

初始化混合模型时 PID 控制器使用：

```text
yaw_deadband_deg = 0.5
yaw_output_limit = 40.0
surge_output_limit = 30.0
sway_output_limit = 30.0
output_range = [-250, 250]
```

小于 yaw 死区的角度误差会被置零，用于抑制目标附近的来回摆动。

### 10.3 PID 输出到 6D 控制分量

四组 PID 输出被组合成 6D 控制力/力矩：

```text
control_6d = [Fx, Fy, Fz, Mx, My, Mz]
           = [u_surge, u_depth, u_sway, 0, u_yaw, 0]
```

也就是说当前不主动输出 roll 力矩 `Mx` 和 pitch 力矩 `Mz`。

## 11. 推力分配器

Unity 环境最终需要 8 个推进器推力。`ThrustAllocator` 把 6D 控制向量：

```text
tau = [Fx, Fy, Fz, Mx, My, Mz]
```

映射成：

```text
thrust_8d = [T1, T2, T3, T4, T5, T6, T7, T8]
```

推力器布局：

| 推进器 | 主要作用 |
| --- | --- |
| T1-T4 | 垂直推进器，主要产生 `Fy`，也可产生 roll/pitch 力矩 |
| T5-T8 | 水平推进器，主要产生 `Fx`、`Fz` 和 yaw 力矩 `My` |

当前实现使用固定矩阵：

```text
u = A * tau
```

其中 `A` 是 `8 x 6` 推力分配矩阵。随后进行：

```text
thrust_8d = thrust_8d / control_linear_range
thrust_8d = clamp(thrust_8d, -1, 1)
```

混合模型里创建的推力分配器使用：

```text
control_linear_range = 120.0
deadzone_comp = 0.0
```

因此 Unity 实际收到的是归一化到 `[-1, 1]` 的 8D 推进器命令。

## 12. PPO 算法训练细节

当前 PPO 更新仍然是标准 on-policy PPO，只是动作空间是内部的 12D 极点动作空间。

每轮更新流程：

```text
1. collect_rollouts 收集 n_steps * num_envs 条样本
2. 使用 GAE 计算 advantages 和 returns
3. 多个 epoch 遍历 rollout buffer
4. 计算新旧策略概率比 ratio
5. 使用 clipped surrogate objective 更新 actor
6. 使用 value loss 更新 critic
7. 加入 entropy loss 鼓励探索
8. 使用 max_grad_norm 做梯度裁剪
```

PPO clipped objective：

```text
ratio = exp(new_log_prob - old_log_prob)
L_clip = -mean(min(
    advantage * ratio,
    advantage * clip(ratio, 1 - clip_range, 1 + clip_range)
))
```

总损失：

```text
loss = policy_loss + ent_coef * entropy_loss + vf_coef * value_loss
```

需要注意：PPO 的 log_prob 计算针对的是 12D 极点动作，不是 8D 推进器动作。8D 推进器动作是后处理结果，不进入策略概率密度计算。

当前训练会记录：

```text
train/entropy_loss
train/policy_gradient_loss
train/value_loss
train/approx_kl
train/clip_fraction
train/loss
train/explained_variance
train/std
train/log_std_head3_mean
train/std_head3
train/log_std_head3_grad_norm
```

这些指标用于判断训练稳定性。尤其要关注：

| 指标 | 观察重点 |
| --- | --- |
| `clip_fraction` | 长期过高说明策略更新太剧烈 |
| `approx_kl` | 过高说明新旧策略偏离太大 |
| `value_loss` | 过大或 NaN 说明 critic 或 reward 尺度可能有问题 |
| `std` | 过大说明探索过强，过小说明策略可能过早收敛 |
| `ep_rew_mean` | 主要任务性能指标 |

## 13. 维度与数据类型总表

| 数据 | 维度 | 说明 |
| --- | ---: | --- |
| Unity vector observation | 20 | target/self pose + velocity |
| PPO observation tensor | `(batch, obs_dim)` | 由 Gym wrapper/VecEnv 提供 |
| policy action | 12 | PPO 采样的归一化极点动作 |
| pole params | 12 | 4 组 `[tau1, tau2, tau3]` |
| PID params | 12 | 4 组 `[Kp, Ki, Kd]` |
| PID error | 4 | `[x_error, y_error, z_error, yaw_error]` |
| control tau | 6 | `[Fx, Fy, Fz, Mx, My, Mz]` |
| env action | 8 | 8 个推进器推力，范围 `[-1, 1]` |

## 14. 训练稳定性设计

当前方法里有多处稳定性设计：

| 机制 | 目的 |
| --- | --- |
| action=0 对应默认 PID | 从可用控制器附近开始训练 |
| `log_std=-3.0` | 降低初期随机探索幅度 |
| tanh 高斯动作分布 | 保证策略动作在 `[-1, 1]` |
| 对数极点映射 | 在正极点范围内平滑搜索 |
| stage mask | 分阶段开放控制通道，降低早期耦合难度 |
| yaw hold radius | 接近目标后不强制朝向目标点 |
| yaw deadband | 抑制小角度来回抖动 |
| PID 输出限幅 | 防止单个控制通道输出过大 |
| 推力 clamp | Unity 接收动作始终在 `[-1, 1]` |
| PPO clip / grad norm | 限制策略更新幅度 |

如果训练不稳定，优先检查：

```text
1. Unity 观测字段顺序是否仍为 20D 约定
2. 坐标系符号是否与 Unity 推进器方向一致
3. yaw_error 正负方向是否与水平推进器差分方向一致
4. DEFAULT_PID_PARAMS 单独控制时是否能稳定接近目标
5. TAU_MIN 是否过小导致 PID 参数过大
6. learning_rate、batch_size、clip_range 是否导致 clip_fraction/approx_kl 过高
7. reward 是否鼓励稳定到达，而不是只鼓励瞬时接近
```

## 15. 当前方案与直接 PPO 的区别

| 项目 | 直接 PPO 推进器控制 | 当前 PPO+PID v3 |
| --- | --- | --- |
| 策略输出 | 8D 推进器推力 | 12D 极点参数 |
| 控制先验 | 少，主要靠学习 | 强，内置 PID 和推力分配 |
| 动作平滑性 | 依赖策略学习 | PID 自然带连续控制结构 |
| 可解释性 | 低 | 可以解释为 depth/surge/sway/yaw 四组控制器参数 |
| 样本效率 | 可能较低 | 通常更容易从可用控制器附近优化 |
| 风险 | 容易输出无物理结构的动作 | 受 PID 和推力分配约束，但表达能力受限 |

## 16. 当前方案与旧版混合方案的区别

| 项目 | 旧版思路 | 当前 v3 |
| --- | --- | --- |
| PPO 输出 | 曾经直接输出 PID 参数或缩放量 | 输出 12D 归一化极点 |
| PID 参数生成 | 手动缩放/截断 | 极点配置公式 |
| 控制自由度 | 曾考虑 roll/pitch 或双环结构 | 只控制 x/y/z/yaw |
| 动作转换位置 | 曾使用 wrapper | 模型内部 `action_postprocess_fn` |
| rollout buffer 保存 | 易与环境动作维度耦合 | 保存 12D 策略动作 |
| 环境动作 | 8D 推进器 | 8D 推进器 |

## 17. 典型调参入口

算法相关：

```text
learning_rate
n_steps
batch_size
n_epochs
clip_range
ent_coef
max_grad_norm
stage1_ratio
stage2_ratio
freeze_pid_updates
```

PID/极点相关：

```text
DEFAULT_PID_PARAMS
TAU_MIN
TAU_MAX
YAW_HOLD_RADIUS_M
yaw_deadband_deg
yaw_output_limit
surge_output_limit
sway_output_limit
output_range
```

推力分配相关：

```text
ThrustAllocator.A
control_linear_range
deadzone_comp
```

环境相关：

```text
env_path
num_envs
time_scale
no_graphics
port_offset
flatten_branched
allow_multiple_obs
```

## 18. 推荐验证步骤

在修改算法或 Unity 观测后，建议按以下顺序验证：

```bash
python3 tests/test_pole_mapping.py
```

检查极点映射的关键性质：

```text
1. 极点配置公式是否正确
2. tau 是否落在 [TAU_MIN, TAU_MAX]
3. action=0 是否返回 DEFAULT_PID_PARAMS
4. stage mask 是否只开放预期通道
```

再做零推力评估：

```bash
python -m scripts.eval hybrid_pid_pose_v3 --exp-name pose_v3 --force-zero-thrust
```

最后进行短训练并观察 TensorBoard：

```bash
python scripts/train.py hybrid_pid_pose_v3 --exp-name smoke_pose_v3 --num-envs 4 --overwrite
tensorboard --logdir=./logs --port=6007
```

重点看：

```text
rollout/ep_rew_mean
train/clip_fraction
train/approx_kl
train/value_loss
train/std
```

## 19. 一句话总结

当前 PPO+PID v3 是一个“PPO 学闭环极点，极点生成 PID，PID 依据 x/y/z/yaw 误差输出控制力，推力分配器转换为 8 个推进器命令”的分层混合控制架构。Unity 负责物理仿真和奖励，ML-Agents/Gym 负责通信和接口统一，SB3/PPO 负责策略优化，PID 和推力分配器负责把学习到的高层控制参数落到稳定、可解释的底层推进器动作上。
