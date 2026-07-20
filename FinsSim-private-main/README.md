[English](README.md) | [中文](README.zh-CN.md)

# FinsSim

FinsSim is a Unity-based underwater simulation platform with ROS2 integration, RL training workflows, parallel Unity binary execution, and pluggable physics and rendering backends.

This repository is the top-level workspace. It keeps the shared platform layer separate from trainer-specific environments:

- `python/finssim_core`: lightweight shared config, runtime, port, and experiment utilities
- `python/finssim_cli`: top-level CLI that routes to trainer backends
- `python/finssim_rl`: single-agent RL backend
- `python/finssim_marl`: multi-agent RL backend
- `ros2_ws`: ROS2 bridge workspace
- `configs`: experiment YAML files
- `docs`: project documentation
- `external`: notes, licenses, and third-party dependency records

Unity is intentionally left out of this initial import and will be added later under `unity/`.

## Quick Start

Clone and initialize the workspace:

```bash
git clone https://github.com/IWIN-FINS/FinsSim.git
cd FinsSim
git submodule update --init
uv sync --all-packages
uv run --package finssim-cli finssim info
```

Prepare backend environments when you want to run them directly:

```bash
cd python/finssim_rl
uv sync

cd ../finssim_marl
uv sync
```

Preview backend commands without launching Unity:

```bash
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml --dry-run
uv run --package finssim-cli finssim marl train -c configs/marl/example.yaml --dry-run
```

Run real training after setting `unity.env_path` in the YAML config:

```bash
uv run --package finssim-cli finssim rl train -c configs/rl/example.yaml
uv run --package finssim-cli finssim marl train -c configs/marl/example.yaml
```

## Documentation

- Platform workflow: [English](docs/training/rl-backends.md) | [中文](docs/training/rl-backends.zh-CN.md)
- `finssim_rl`: [English](python/finssim_rl/README.md) | [中文](python/finssim_rl/README.zh-CN.md)
- `finssim_marl`: [English](python/finssim_marl/README.md) | [中文](python/finssim_marl/README.zh-CN.md)

## Notes

- `finssim_rl` and `finssim_marl` still keep separate Python environments.
- The top-level `finssim` CLI orchestrates experiments and artifacts; backend CLIs run the actual training loops.
- The ROS2 workspace is managed directly by this repository; trainer backends are currently kept as submodules.
- `python/finssim_marl` currently contains its own nested third-party dependency setup; if you need that backend standalone, follow its local README as well.
