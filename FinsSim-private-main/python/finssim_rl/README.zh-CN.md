[English](README.md) | [中文](README.zh-CN.md)

# finssim_rl

`finssim_rl` 是 FinsSim 的单智能体 RL backend，负责与 Unity 联动的训练和评估工作流，底层主要基于 SB3 和若干控制器实验。

这个仓库有两种使用方式：

- 作为独立 backend，通过 `finssim-rl` 直接启动
- 作为 FinsSim 托管 backend，由顶层 `finssim rl ...` 启动

## 快速开始

```bash
cd /path/to/FinsSim/python/finssim_rl
uv sync

uv run finssim-rl train \
  --config control_for_pose \
  --exp-name rl_dev \
  --env-path /path/to/UnityBuild.x86_64 \
  --num-envs 1 \
  --env-base-port 5005
```

独立运行默认输出：

```text
artifacts/runs/rl/{exp_name}/
  logs/
  checkpoints/
  tensorboard/
```

从 FinsSim 顶层托管启动：

```bash
cd /path/to/FinsSim
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml --dry-run
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml
```

## 文档入口

- Backend 使用说明：[English](docs/backend-usage.md) | [中文](docs/backend-usage.zh-CN.md)
- FinsSim 顶层工作流：[English](../../docs/training/rl-backends.md) | [中文](../../docs/training/rl-backends.zh-CN.md)

## 说明

- `finssim_rl` 当前使用自己独立的 Python 3.10 环境。
- 如果不传 `--output-dir`，输出会保留在 `python/finssim_rl/artifacts/` 下。
- 如果从 FinsSim 顶层启动，输出会被重定向到 `FinsSim/artifacts/`。
