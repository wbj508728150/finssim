[English](README.md) | [中文](README.zh-CN.md)

# FinsSim

FinsSim 是一个面向水下仿真的 Unity 平台，集成了 ROS2、强化学习训练工作流、并行 Unity 二进制环境执行，以及可插拔的物理和渲染后端。

这个仓库是 FinsSim 的顶层工作区，负责组织平台公共层和训练后端：

- `python/finssim_core`：轻量级公共配置、runtime、端口和实验工具
- `python/finssim_cli`：顶层 CLI，负责把命令路由到不同 trainer backend
- `python/finssim_rl`：单智能体 RL backend
- `python/finssim_marl`：多智能体 RL backend
- `ros2_ws`：ROS2 bridge 工作区
- `configs`：实验 YAML 配置
- `docs`：项目文档
- `external`：第三方依赖、许可证和备注

Unity 项目暂时没有并入当前仓库，后续会放到 `unity/` 目录下。

## 快速开始

从 GitHub clone 并初始化工作区：

```bash
git clone https://github.com/IWIN-FINS/FinsSim.git
cd FinsSim
git submodule update --init
uv sync
uv run --package finssim-cli finssim info
```

如果要直接进入 backend 独立运行，还需要分别准备各自环境：

```bash
cd python/finssim_rl
uv sync

cd ../finssim_marl
uv sync
```

使用 dry-run 预览 backend 命令，而不启动 Unity：

```bash
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml --dry-run
uv run --package finssim-cli finssim marl train -c configs/marl/example.yaml --dry-run
```

在 YAML 中设置好 `unity.env_path` 后，可以直接启动真实训练：

```bash
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml
uv run --package finssim-cli finssim marl train -c configs/marl/example.yaml
```

## 文档入口

- 平台训练工作流：[English](docs/training/rl-backends.md) | [中文](docs/training/rl-backends.zh-CN.md)
- `finssim_rl`：[English](python/finssim_rl/README.md) | [中文](python/finssim_rl/README.zh-CN.md)
- `finssim_marl`：[English](python/finssim_marl/README.md) | [中文](python/finssim_marl/README.zh-CN.md)

## 说明

- `finssim_rl` 和 `finssim_marl` 目前仍然使用各自独立的 Python 环境。
- 顶层 `finssim` CLI 负责 orchestration、artifact 和 metadata；真正的训练循环仍在 backend 内部执行。
- `ros2_ws` 已被顶层仓库直接管理，两个 trainer backend 目前仍保留为 submodule。
- `python/finssim_marl` 目前还带有自己的嵌套第三方依赖初始化逻辑；如果你要独立使用这个 backend，请再参考它目录下的 README。
