# MAPPO Position-Control 训练链路说明

这份文档说明当前 `scripts/train.py` 在普通 8 推进器 MAPPO 和新增 position-control MAPPO 下的运行逻辑，重点是 `position_control_backends.py` 如何接入训练流程。

## 1. 两种动作接口

训练脚本现在不再只假设“策略输出就是 env action”。算法实例通过 `action_interface` 显式声明动作接口。

### direct_thruster

旧版 MAPPO 使用这个接口。

```text
actor 输出 8D thrust action
buffer 存 8D thrust action
env.step 收到 8D thrust action
PPO update 也基于 8D thrust action
```

对应配置在 `Chasing3Chase1Config.create_mappo_config()` 中设置：

```python
action_interface = "direct_thruster"
rollout_action_dim = chaser_team_action_dim  # 8
env_action_dim = chaser_team_action_dim      # 8
```

因此旧训练逻辑仍然保留：直接训练八个推进器，没有经过位置控制器。

### position_controller

新增的高层位置目标 MAPPO 使用这个接口。

```text
meta actor 输出 3D delta_xyz_norm
buffer 存 3D delta_xyz_norm
position_control_backends 把 target_pos 转成 8D thrust action
env.step 收到 8D thrust action
PPO update 只基于 3D 高层位置动作
```

对应配置在 `Chasing3Chase1PositionControlConfig.create_mappo_config()` 中设置：

```python
action_interface = "position_controller"
rollout_action_dim = 3
env_action_dim = 8
controller_backend = "traditional" | "sb3" | "hybrid" | "zero"
```

## 2. train.py 主流程

一次训练启动大致如下：

1. `tyro` 解析 CLI 参数。
2. `get_config(args.config)` 取得场景配置，例如 `chasing_3_chase_1_position_control`。
3. `base_config.create_train_config()` 生成通用 `TrainConfig`。
4. CLI 参数覆盖 `TrainConfig` 和 `base_config` 中的字段。
5. 创建训练 Unity env worker 和 eval Unity env worker。
6. 从 eval env 读取 `obs_size/action_size/n_agents/state_size/role_ids`。
7. `base_config.create_mappo_config(config)` 生成算法配置。
8. `base_config.create_algorithm(...)` 创建算法实例。
9. 根据 `algorithm.rollout_action_dim` 创建 `RolloutBuffer`。
10. 进入 rollout/update/eval/checkpoint 循环。

关键点是第 9 步：

```python
rollout_action_size = getattr(algorithm, "rollout_action_dim", action_size)
```

旧 MAPPO 的 `rollout_action_dim=8`，所以 buffer 存 8D 推进器动作。position-control MAPPO 的 `rollout_action_dim=3`，所以 buffer 存 3D 上层位置动作。

## 3. 动作选择函数

`train.py` 通过 `_select_env_and_buffer_actions()` 统一处理新旧算法：

```text
direct_thruster:
    env_actions = actor_actions
    buffer_actions = actor_actions

position_controller:
    env_actions = backend 输出的 8D 推进器
    buffer_actions = meta actor 输出的 3D delta_xyz_norm
```

这个函数只根据 `algorithm.action_interface` 判断，不根据动作维度猜测，因此不会把旧 8D MAPPO 误判成位置控制算法。

## 4. rollout 收集逻辑

`collect_rollout()` 每次让所有训练 env 各跑一个 episode：

1. reset 所有 env。
2. 当前 alive env 的 obs 组成 batch。
3. 构造当前 batch 的 `role_ids_current = np.tile(role_ids, (num_envs, 1))`。
4. 调用 `_select_env_and_buffer_actions(...)`。
5. 把 `env_actions` 发送给 Unity：

```python
mappo_conns[j].send(("step", actions_np[i]))
```

6. 把 `buffer_actions`、`log_probs`、obs、reward、state 等写入 episode 缓存。
7. episode 结束时 `rb.add(episodes[j])`。

对 position-control MAPPO 来说，Unity 从未看到 3D meta action；Unity 收到的一直是 backend 转换后的 8D 推进器动作。PPO buffer 也从不存 backend 的 8D 动作，只存上层策略实际采样的 3D 动作。

## 5. position-control 算法内部

`MAPPOMultiHeadPositionControlAlgorithm.select_action()` 的链路是：

```text
obs[B,A,obs_dim]
  -> 只取非 Prey 的 actor_indices
  -> PositionMetaActor 输出 delta_xyz_norm[B,chaser,3]
  -> target_pos = obs[...,0:3] + delta_xyz_norm * position_delta_limit
  -> PositionControlBackend.act(obs_actor, target_pos, role_ids_actor)
  -> env_actions_actor[B,chaser,8]
  -> 拼回 env_actions[B,A,8] 和 buffer_actions[B,A,3]
```

返回值为：

```python
env_actions, log_probs, chosen_heads, {"buffer_actions": buffer_actions}
```

其中：

- `env_actions`：发给 Unity 的 8D 推进器动作。
- `buffer_actions`：进入 PPO buffer 的 3D 高层位置动作。
- `log_probs`：3D 高层策略的 log prob。
- `chosen_heads`：multi-head actor 选中的角色 head。

`update()` 只使用 buffer 里的 3D 动作重新计算 log prob、ratio、entropy 和 PPO loss。底层 controller 不参与梯度更新。

## 6. position_control_backends.py

所有底层控制器实现同一个接口：

```python
PositionControlBackend.act(
    obs,
    target_positions,
    role_ids,
    deterministic=False,
) -> np.ndarray  # shape: [B, A, 8]
```

### Observation Adapter

`ControlForPositionObservationAdapter` 把 MARL obs 和目标位置转成外部 ControlForPosition 模型需要的 20D obs：

```text
[target_pos(3),
 target_quat(4),
 self_pos(3),
 self_quat(4),
 linear_vel(3),
 angular_vel(3)]
```

默认假设：

- `self_pos = obs[..., 0:3]`
- `target_quat = (0, 0, 0, 1)`
- `self_quat = (0, 0, 0, 1)`
- 速度缺失时填 0

### traditional

`TraditionalPositionControllerBackend` 使用位置误差做 PD：

```text
pos_error = target_pos - self_pos
thrusters = TraditionalPositionPIDModel.predict(control_obs)
tau = [Fx, Fy, Fz, Mx, My, Mz]
```

如果能加载外部 `ThrustAllocator`，就用它把 6D `tau` 分配成 8D 推进器；否则可以关闭 allocator，走简单 fallback。

### sb3

`SB3PositionControllerBackend` 加载外部 SB3 `.zip` checkpoint。配置字段：

```python
sb3_controller_checkpoint
sb3_controller_rl_project_src
sb3_controller_model_class
sb3_controller_frozen
```

`sb3_controller_model_class="auto"` 时会读取 checkpoint 里的 SB3 metadata：

```text
policy_action_dim is None -> stable_baselines3:PPO
policy_action_dim == 6   -> underwater_rl.models.ppo_control_v2:PPOVirtualControlModel
```

旧版 `ControlForPoseBest/best_model.zip` 属于第一类：普通 SB3 PPO，直接输出 8D 推进器。

v2 虚拟控制 checkpoint 属于第二类：`PPOVirtualControlModel` 输出 6D virtual control，再通过外部 RL 项目的 `ThrustAllocator` 转成 8D 推进器。

当前默认配置：

```text
sb3_controller_frozen = True
```

这意味着 backend 在加载后会做三件事：

1. 把 SB3 policy/module 置为 `eval()` 模式。
2. 把可见 `torch.nn.Module` 参数设为 `requires_grad=False`。
3. 在 `act()` 中用 `torch.no_grad()` 调 `model.predict(...)`。

因此当前 position-control 训练里，SB3 下层控制器只负责推理，不参与 MAPPO 的 PPO 反向传播。

把 `sb3_controller_frozen` 改成 `False` 目前也不会得到“联合训练”。当前实现会直接报错，原因有两个：

1. SB3 的 `predict()` 内部本身就是 `torch.no_grad()`，并且返回 NumPy action。
2. 当前 `MAPPOMultiHeadPositionControlAlgorithm.update()` 只优化高层 meta actor 和 critic，没有低层 SB3 controller 的 rollout、log-prob、loss 或 optimizer。

如果后面要做真正的非冻结联合训练，需要单独设计一条可训练低层控制器接口，而不是直接复用 `predict()`。

注意：`PPORewrite` 现在应该在外部 RL 项目自己的路径：

```text
/home/fins/UnderwaterSim/Code/RL/src/underwater_rl/models/ppo_rewrite.py
```

MARL 项目不会再把 `PPORewrite` 塞进或伪装成 Stable-Baselines3 的内部模块。

### hybrid

`HybridPositionControllerBackend` 同时调用 `sb3` 和 `traditional`：

```text
thrust = clip(neural_weight * sb3 + traditional_weight * traditional, -1, 1)
```

它适合在神经网络控制器不稳时混入传统控制器。

## 7. 你的调试命令对应的路径

当前命令：

```bash
export DISPLAY=:0
source /home/fins/UnderwaterSim/Code/UnderwaterMARL/.venv/bin/activate

python scripts/train.py \
  --config chasing_3_chase_1_position_control \
  --exp-name posctrl_sb3_debug \
  --env_base_port 1500 \
  --num-envs=1 \
  --num-eval-envs=1
```

这条命令会使用 `chasing_3_chase_1_position_control` 配置里的默认值：

```text
controller_backend = sb3
sb3_controller_checkpoint = /home/fins/UnderwaterSim/Code/RL/checkpoints/ControlForPoseBest/best_model.zip
sb3_controller_model_class = auto
sb3_controller_frozen = True
```

因此底层控制器会按普通 `stable_baselines3:PPO` 加载这个旧版 8D checkpoint。训练目标仍然是上层 3D `delta_xyz_norm` 策略；底层 SB3 控制器冻结，只负责把目标位置 obs 转为 8D 推进器。

如果要测试 v2/PPORewrite 路径，需要换成对应的 v2 checkpoint，或者显式传：

```bash
--sb3-controller-checkpoint /path/to/v2/best_model.zip
```

通常 `model_class=auto` 会自动识别；识别不了时再在 config 里指定：

```text
underwater_rl.models.ppo_control_v2:PPOVirtualControlModel
```

## 8. 关键不变量

- Env action 始终是 Unity 需要的 8D 推进器。
- 旧 MAPPO 的 PPO action 是 8D 推进器。
- position-control MAPPO 的 PPO action 是 3D `delta_xyz_norm`。
- 底层 controller 默认冻结，不参与 MAPPO 的 PPO update。
- SB3 backend 默认 `frozen=True`，即 `eval()` + `requires_grad=False` + `torch.no_grad()` 推理。
- 选择动作接口依据 `action_interface`，不是依据 action 维度猜测。
- 外部自定义 SB3 类属于外部 RL 项目，不属于 Stable-Baselines3 源码。
