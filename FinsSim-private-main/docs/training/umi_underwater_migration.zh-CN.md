# UMI Underwater 迁移到 FinsSim 的任务清单

## 已完成的合并骨架

1. 在 FinsSim 顶层 CLI 增加 `umi` backend：
   `finssim umi rollout -c configs/umi_underwater_rollout.yaml --dry-run`。
2. 增加 `python/finssim_umi` 包，用于承接 UMI 模仿学习方法。
3. 增加 UMI observation adapter，把仿真侧观测整理为 UMI diffusion policy 需要的键和值形状：
   `camera`、`qysea_camera`、`depth`、`depth_cam0`、`affordance_final`、`status`。
4. 增加 UMI action mapper，把 UMI 6 维 joystick-style 动作映射到 FinsSim Unity canonical 8 路推进器顺序。
5. 增加 rollout runner。当前 runner 支持注入 Gym/Gymnasium 风格环境；等 Unity RL backend 子模块恢复后，可直接把 FinsSim env factory 接进来。

## 你后续需要完成的复现任务

1. 初始化 FinsSim 缺失子模块或接入 Unity 环境包，提供 `reset()` / `step(action)` 接口。
2. 明确 Unity observation 字段名，并在进入 `UmiObservationAdapter.append()` 前映射到 UMI 标准字段。
3. 启动 UMI detached diffusion policy server，加载训练好的 checkpoint：
   `python -m diffusion_policy.deployment.detached_policy_inference -i <ckpt> --port 8766`。
4. 如果需要 affordance 在线推理，先把仿真图像接到 affordance server，再把输出写入 `affordance_final`。
5. 校准动作语义：当前 mapper 根据 UMI 真实机器人部署代码的 joystick action 做了保守映射，真实复现时需要用 FinsSim 单轴点动验证正负号和尺度。
6. 收集仿真演示数据时，按 UMI zarr schema 写入数据；训练时继续使用 UMI 的 `diffusion_policy/configs/train_diffusion_underwater.yaml`。
7. 评估指标建议至少包含：任务成功率、平均完成步数、碰撞/越界次数、推进器饱和率、与真实数据分布的 observation/action 统计差异。
