# 3chase1 Local Observation Interface Plan v0

## Status

这是 `3chase1` 分层 RL 的 v0 共识稿。

本文件只锁定两部分：

- actor observation 接口
- meta action 接口

本文件不讨论以下内容：

- 主干网络选型
- 消融实验设计
- 低层控制器最终接法

现有 [architecture_plan.md](/home/fins/UnderwaterSim/Code/UnderwaterMARL/docs/3chase1/architecture_plan.md) 继续作为发散草稿保留。

## Agreed Actor Observation

### 设计原则

- actor observation 使用局部、相对、机体系表达
- 显式提供速度信息，不依赖 `LSTM` 或其他记忆模型去隐式推断速度
- `self role` 不进入 Unity actor observation，继续由 Python 侧 `role_ids -> one-hot` 注入策略网络

### Observation Fields

每个 Chaser 的 actor observation 由以下部分组成：

1. 自体线速度 `self_linear_velocity_body`
2. 自体角速度 `self_angular_velocity_body`
3. Fish 相对位置 `fish_relative_position_body`
4. Fish 相对速度 `fish_relative_velocity_body`
5. 两个队友固定槽位

每个队友槽位包含：

- `teammate_type_onehot`
- `teammate_relative_position_body`
- `teammate_relative_velocity_body`

### Slot Structure

- 队友信息使用两个固定槽位表达
- 槽位中显式保留 `teammate_type_onehot`
- 该设计目标是稳定表达队友语义，同时保留后续调整槽位规则的空间

## Agreed Meta Action

### Action Semantics

`meta action` 使用 `4D` 表达，语义定义为：

`[dx_body, dy_body, dz_body, yaw_rel]`

其中：

- 前 `3D` 表示自体坐标系下的相对位移子目标
- 后 `1D` 表示相对于当前朝向的 yaw 命令

### Consumption Rule

- `yaw_rel` 在策略输出端使用归一化标量表达
- translator 会将该标量映射到预设的 yaw 范围，再转换为 `yaw-only quaternion`

## Deferred Questions

以下问题在本次文档中只记录，不做定案。

### Controller Observation Gap

如果低层继续采用 `position controller`，则低层控制器需要更丰富的 `pose/control observation`。

但这些信息并不在当前高层 actor observation 中，因此需要额外的传递机制。

### Candidate Directions

候选方向暂时记录为：

- `virtual env agent`
  - 在 Unity 脚本中搭载一个虚拟环境 Agent，负责传递额外控制信息和相关 action
- `separate controller observation channel`
  - 由同一个 Chaser 或 Unity wrapper 额外导出一条独立的 controller observation 通道，专门提供给低层控制器

### Current Decision

- 当前状态：未决问题
- 处理方式：后续专题讨论
- 本文不对上述两种方向做优先级判断，也不提前锁定最终实现路线

## Implementation Decision Note

当前代码实现阶段，`controller_obs` 的自体 pose 数据流先采用以下路线：

- 不新增 `virtual env agent`
- 由同一个 `ChaserAgent` 同时导出两部分观测
  - 前缀：`actor_obs`
  - 后缀：`controller_obs`
- Python 侧保留这份组合观测
  - 高层 actor 只消费前缀 `actor_obs`
  - 冻结的低层 `position controller` 只消费后缀 `controller_obs`
- 当前 `meta action` 的 yaw 命令会先经过 translator，转换为 `yaw-only quaternion` 后再交给低层控制器

当前组合观测布局为：

- `28D actor_obs`
- `13D controller_obs`
- 总计 `41D`

其中 `controller_obs` 只承载低层控制器需要的自体信息：

- self position
- self quaternion
- linear velocity
- angular velocity
