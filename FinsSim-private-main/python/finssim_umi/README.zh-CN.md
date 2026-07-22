# finssim_umi

`finssim_umi` 是 FinsSim 中用于复现 UMI underwater 模仿学习方法的 backend。

它的代码结构刻意对齐 `finssim_rl` 和 `finssim_marl`：

- `src/finssim_umi/cli.py`：轻量命令路由，负责把 `finssim-umi rollout` 转到 `scripts/rollout.py`
- `scripts/rollout.py`：rollout 主入口，使用 `tyro` 解析 dataclass 参数
- `src/finssim_umi/training/args.py`：命令行参数定义
- `src/finssim_umi/training/config.py`：UMI rollout 配置注册和 CLI 覆盖合并
- `src/finssim_umi/training/artifacts.py`：artifact 路径解析
- `src/finssim_umi/observation_adapter.py`：FinsSim/Unity observation 到 UMI policy observation 的适配
- `src/finssim_umi/action_mapping.py`：UMI 6 维动作到 FinsSim 8 路推进器动作的映射

## Dry-run / smoke 验证

```bash
finssim-umi rollout --smoke-no-env
```

或通过顶层 FinsSim CLI：

```bash
finssim umi rollout -c configs/umi_underwater_rollout.yaml --dry-run
```

## 真实 rollout

先启动 UMI policy server：

```bash
cd ../UMI_underwater-main
python -m diffusion_policy.deployment.detached_policy_inference \
  -i <checkpoint_path> \
  --ip 0.0.0.0 \
  --port 8766 \
  --device cuda
```

再运行 FinsSim UMI rollout：

```bash
finssim umi rollout -c configs/umi_underwater_rollout.yaml
```

当前环境创建由 `finssim_umi.env.make_unity_env` 提供（自带实现，**不再依赖 `finssim_rl`**）。真实
Unity rollout 需要安装可选依赖 `mlagents-envs`：`pip install 'finssim-umi[unity]'`，并且
`unity.env_path` 指向可运行的 Unity build。

## 观测 / 动作契约

UMI policy 的输入是一组命名观测（每个 key 堆叠 `(horizon, C, H, W)`，horizon=2，时间维在前）：
`camera(3,224,224)`、`qysea_camera(3,224,224)`、`depth(1,224,224)`、`depth_cam0(1,224,224)`、
`affordance_final(1,112,112)`、`status(3,)`，其中 `status = [compass, pitch, roll] / 360`。

Unity 的 `UnityToGymWrapper(allow_multiple_obs=True)` 返回的是**观测列表**而非命名 dict。因此需要在
配置里设置 `env_config.obs_key_map`（UMI key -> Unity 观测下标）把列表映射成命名 dict；否则 rollout
会抛出明确的 `TypeError` 提示。若 Unity build 尚未输出相机/深度等视觉观测，需要先在 Unity 侧补齐。

动作：UMI policy 每步输出 6 维 `[strafe, vertical, yaw, forward, gripper_close, gripper_open]`
（对应真实部署 14 维 ROV 指令的下标 `[0,1,2,3,5,6]`）。`action_mapping.py` 把前四个自由度混合成
FinsSim 8 路推进器 `[V_LF,V_LB,V_RB,V_RF,H_LF,H_RF,H_RB,H_LB]`；FinsSim 载体无夹爪，两个 gripper
通道在 `thrusters8` 模式下被丢弃（`movement6` 模式则原样保留 6 维）。
