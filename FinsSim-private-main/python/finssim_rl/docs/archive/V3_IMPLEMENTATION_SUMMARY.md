# PPO+PID v3 混合方法实现总结

## 当前版本目标

v3 当前已经不是早期的“PPO 直接输出 PID 参数”方案，而是改成了自适应极点布置法：

- PPO 输出 12 维归一化动作，表示 4 组极点参数 `[τ1, τ2, τ3]`
- 每组极点通过固定公式转换为一组 PID 参数 `[Kp, Ki, Kd]`
- 4 组 PID 分别对应 `depth, surge, sway, yaw`
- 实际控制只使用 `x, y, z, yaw` 四个自由度
- `roll/pitch` 姿态误差置零，不参与控制
- PID 控制器采用单环结构，从 `[x, y, z, yaw]` 误差直接输出控制量

最终运行链路是：

```text
观测 obs
  -> PPO policy 输出 12D 归一化极点动作
  -> 映射到正极点 τ in [TAU_MIN, TAU_MAX]
  -> 极点布置公式生成 12D PID 参数
  -> 从 obs 提取 4D 误差 [x, y, z, yaw]
  -> 单环 PID 输出 6D 控制分量
  -> ThrustAllocator 转换为 8D 推进器推力
  -> Unity 环境执行 8D 动作
```

## 核心文件

| 文件                                                       | 作用                                                       |
| ---------------------------------------------------------- | ---------------------------------------------------------- |
| `src/underwater_rl/models/hybrid_ppo_pid_v3.py`          | PPO 输出极点、极点转 PID、观测误差提取、12D 到 8D 动作转换 |
| `src/underwater_rl/models/pid_controller.py`             | 四组单环 PID 控制器，输出 6D 控制分量或 8D 推进器推力      |
| `src/underwater_rl/training/hybrid_ppo_pid_config_v3.py` | v3 训练配置                                                |
| `tests/test_pole_mapping.py`                             | 极点映射、默认 PID 起点、阶段 mask 的轻量测试              |
| `diagnose_training.py`                                   | 训练诊断建议，已更新为当前极点法                           |

## 动作维度

当前维度关系如下：

| 项目              | 维度 | 含义                                                 |
| ----------------- | ---: | ---------------------------------------------------- |
| PPO policy action |   12 | 4 组 `[τ1, τ2, τ3]` 的归一化极点动作            |
| PID 参数          |   12 | 4 组 `[Kp, Ki, Kd]`                                |
| PID 控制分量      |    6 | `[Fx, Fy, Fz, Mx, My, Mz]`，其中 `x前、y上、z左` |
| 环境动作          |    8 | 8 个推进器推力                                       |

早期文档中提到的 `3D PPO 参数`、`21D 双环 PID`、`param_scale`、`截断高斯 PID 范围约束` 都已经不是当前实现。

## 极点到 PID 参数

PPO 输出先被限制在 `[-1, 1]`，再通过对数尺度映射到正极点范围：

```python
tau = exp(log(TAU_MIN) + ratio * (log(TAU_MAX) - log(TAU_MIN)))
ratio = (action + 1) / 2
```

当前极点范围定义在 `hybrid_ppo_pid_v3.py`：

```python
TAU_MIN = 0.1
TAU_MAX = 270.0
```

每 3 个极点生成一组 PID 参数：

```text
Kp = (τ1 + τ2 + τ3) / (τ1 τ2 τ3)
Ki = 1 / (τ1 τ2 τ3)
Kd = (τ1τ2 + τ2τ3 + τ3τ1) / (τ1 τ2 τ3)
```

因此当前真正被范围约束的是极点 `τ`，不是手动约束后的 `Kp/Ki/Kd`。

## 控制自由度

位姿误差先保留：

```text
[dx, dy, dz, d_roll, d_pitch, d_yaw]
 -> [dx, dy, dz, 0, 0, d_yaw]
```

对应的角速度也只保留 yaw rate：

```text
[roll_rate, pitch_rate, yaw_rate]
 -> [0, 0, yaw_rate]
```

送入当前 `PIDController` 前会进一步整理成 4 维：

```text
[dx, dy, dz, d_yaw]
```

也就是说，当前 4 组 PID 分别控制 `depth/surge/sway/yaw`。roll/pitch 是姿态自由度，不再对应 PID 参数组。

## yaw 误差

当前 yaw 不再表示“最终目标姿态误差”，而是表示“当前朝向到目标点方向的误差”。

当潜器距离目标足够近时，不再要求保持某个目标朝向：

```python
YAW_HOLD_RADIUS_M = 0.2
yaw_error_deg = where(dist_xz > YAW_HOLD_RADIUS_M, yaw_error_deg, 0.0)
```

这符合“运动到目标位置并保持稳定，但不要求稳定时目标朝向”的任务目标。

## PID 控制器

`PIDController` 当前是四组单环 PID：

```text
0: depth
1: surge
2: sway
3: yaw
```

输入 PID 参数形状：

```text
(batch, 12) -> (batch, 4, 3)
```

每个 PID 环路使用的公式是：

```text
u = Kp * e + min(Ki * ∫e dt, u_max) + Kd * ((1-r) * E_(t-1) + r * de/dt)
r = exp(-4)
```

其中 `E` 是导数项低通滤波状态，用于降低噪声导致的控制震荡。

PID 输出 6D 控制分量：

```text
[Fx, Fy, Fz, Mx, My, Mz]
```

在潜器坐标系中，`Fy` 是垂向力，`Fz` 是横向力，`My` 是 yaw 力矩。当前 `Mx/Mz` 为 0，不主动控制 roll/pitch。

## PPO 与环境动作转换

当前没有使用旧的 `ActionConverterWrapper`。转换逻辑在 `HybridPPOWithPIDv3` 内部完成：

```python
action_postprocess_fn=self._policy_actions_to_env_actions
```

这样环境保持原生 8 维推进器动作空间，而 PPO 策略内部仍然输出 12 维极点动作。

训练时：

```text
policy_action_dim = 12
PPO buffer 保存 12D 极点动作
action_postprocess_fn 把 12D 转成环境需要的 8D
```

推理时：

```text
predict()
  -> action_net 输出 12D
  -> map_policy_output_to_pid_params()
  -> PIDController()
  -> 8D 推进器推力
```

## 分阶段训练

当前阶段 mask 定义如下：

| 阶段           | 可训练参数                              |
| -------------- | --------------------------------------- |
| `depth_only` | depth 的 3 个极点                       |
| `outer_only` | depth + yaw 的 6 个极点                 |
| `all`        | depth + surge + sway + yaw 的 12 个极点 |
| `frozen`     | 不训练极点，保持 `DEFAULT_PID_PARAMS` |

`outer_only` 这个名称是从旧双环结构保留下来的配置阶段名。当前单环结构中，它的实际含义是开始训练 yaw 相关极点；surge/sway 在该阶段仍使用默认 PID。

## 当前可用配置

`get_hybrid_control_configs_v3()` 当前提供 3 个配置：

| 配置名                       | 用途                                                          |
| ---------------------------- | ------------------------------------------------------------- |
| `hybrid_pid_pose_v3`       | 默认位置控制配置，使用 `ControlForPosition.x86_64`          |
| `hybrid_pid_aggressive_v3` | 更高学习率和探索系数的配置                                    |
| `hybrid_pid_frozen_v3`     | 历史名称保留；当前含义是跳过分阶段预热，直接进入 `all` 阶段 |

## 使用方式

默认训练：

```bash
export DISPLAY=:0
python -m scripts.train --config hybrid_pid_pose_v3 --exp-name hybrid_position --num-envs 12 --overwrite

# 随机 τ 初始化版本，原始 hybrid_pid_pose_v3 保持不变
python -m scripts.train --config hybrid_pid_pose_v3_random_tau --exp-name hybrid_position_random_tau --num-envs 12 --overwrite
--port-offset 25100 
```

激进配置：

```bash
python scripts/train.py hybrid_pid_aggressive_v3 --exp-name aggressive_v3 --num-envs 8 --overwrite 
```

不更新并显示实时环境图像：

```bash
export DISPLAY=:0
python -m scripts.train --config hybrid_pid_frozen_v3 --exp-name frozen_v3 --num-envs 1 --overwrite --show-graphics
```

使用传统方法速度控制并且实时显示环境图像。建议按 PID-only、PID+前馈、PID+前馈+ESO 逐级对照：

```bash
export DISPLAY=:0
python -m scripts.eval --config traditional_pid_velocity --num-episodes 3 --port-offset 30000 --show-graphics --window-width 1600 --window-height 900
python -m scripts.eval --config traditional_ff_velocity --num-episodes 3 --port-offset 30000 --show-graphics --window-width 1600 --window-height 900
python -m scripts.eval --config traditional_pid_ff_velocity --num-episodes 3 --port-offset 30000 --show-graphics --window-width 1600 --window-height 900
python -m scripts.eval --config traditional_pid_ff_eso_velocity --num-episodes 5 --port-offset 30000 --show-graphics
```

传统速度控制调试优先看 `VelocityPIDFFESO` 日志中的
`ref_linear_xyz / cur_linear_xyz / tau_pid / tau_ff / tau_eso / tau_cmd / alloc_scale_hv`。
当前默认值按“先稳住 y 轴”的思路设置：`feedforward_gain=(0.10, 0.03, 0.10)`，
`feedforward_accel_gain=(0, 0, 0)`，`eso_gain=(0.01, 0, 0.01)`。
如果 `y` 仍然震荡，优先继续降低 heave 的 PID 第二组参数 `[Kp, Ki, Kd]`；
如果加 ESO 后速度明显偏小，先降低 `eso_gain` 或 `eso_output_limit_xyz`，不要先加大 PID。

## 与旧版本的主要区别

| 项目         | 旧版本                     | 当前 v3                      |
| ------------ | -------------------------- | ---------------------------- |
| PPO 输出     | 3D PID 或 21D PID 相关参数 | 12D 极点参数                 |
| PID 参数来源 | 直接输出或缩放 PID 参数    | 极点布置公式生成             |
| 范围约束     | `pid_param_scale` / 截断 | `TAU_MIN/TAU_MAX` 约束极点 |
| PID 结构     | 双环或混合旧结构           | 四组单环 PID                 |
| 控制自由度   | 曾包含 roll/pitch          | 只控制 x/y/z/yaw             |
| Wrapper      | 曾用 Wrapper 做动作转换    | 已不用，模型内部转换         |
| 测试         | 截断高斯测试               | 极点映射测试                 |

## 验证方式

语法检查：

```bash
python3 -m py_compile \
  src/underwater_rl/models/hybrid_ppo_pid_v3.py \
  src/underwater_rl/models/pid_controller.py \
  src/underwater_rl/training/hybrid_ppo_pid_config_v3.py \
  tests/test_pole_mapping.py \
  diagnose_training.py
```

极点映射测试：

```bash
python3 tests/test_pole_mapping.py
```

测试覆盖的核心点：

- 极点布置公式是否正确
- `τ` 是否位于 `[TAU_MIN, TAU_MAX]`
- action 为 0 时是否严格返回 `DEFAULT_PID_PARAMS`
- 阶段 mask 是否按预期保留未训练组的默认 PID

## 调参建议

当前不再调 `pid_param_scale`，主要调这些量：

| 参数                          | 位置                     | 作用                                |
| ----------------------------- | ------------------------ | ----------------------------------- |
| `TAU_MIN`                   | `hybrid_ppo_pid_v3.py` | 极点最小值，过小会使 PID 参数变大   |
| `TAU_MAX`                   | `hybrid_ppo_pid_v3.py` | 极点最大值，过大可能使 PID 参数过小 |
| `YAW_HOLD_RADIUS_M`         | `hybrid_ppo_pid_v3.py` | 接近目标后停止要求 yaw 对准的半径   |
| `yaw_deadband_deg`          | `PIDController` 初始化 | yaw 小误差死区                      |
| `yaw_output_limit`          | `PIDController` 初始化 | yaw 控制力矩限幅                    |
| `stage1_ratio/stage2_ratio` | 配置文件                 | 分阶段训练比例                      |

如果训练不稳定，优先检查：

1. `TAU_MIN` 是否太小导致 PID 参数过大
2. yaw 误差符号是否与推进器响应一致
3. `YAW_HOLD_RADIUS_M` 是否过小导致到达目标后仍持续转向
4. surge/sway/yaw 对应的默认 PID 是否能产生正确方向的推进器输出
5. reward 是否真的鼓励到达目标后稳定，而不是只鼓励接近

## 总结

当前 v3 是一个“PPO 学极点、极点生成 PID、PID 经过推力分配控制推进器”的混合控制方法。它不再依赖手动 PID 范围缩放，也不再使用旧 Wrapper。核心约束集中在极点范围 `TAU_MIN/TAU_MAX`，控制目标集中在 `x/y/z/yaw` 四个自由度。
