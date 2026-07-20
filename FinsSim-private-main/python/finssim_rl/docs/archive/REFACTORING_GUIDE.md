# 重构指南：统一的训练框架

## 架构概述

重构后的训练系统采用模块化设计，分离了以下职责：

### 目录结构

```
RL/
├── scripts/
│   ├── __init__.py          # 包初始化
│   ├── args.py              # 命令行参数定义（Args dataclass）
│   ├── config.py            # 实验配置（Config 类和预定义配置）
│   ├── train.py             # 主训练脚本
│   ├── eval_ppo.py          # 原有评估脚本
│   ├── eval_sac.py          # 原有评估脚本
│   └── ...                  # 其他脚本
├── models/
│   ├── __init__.py          # 环境工厂函数
│   └── trainer.py           # 训练工具函数
├── checkpoints/             # 模型检查点
├── logs/                    # 训练日志
└── ...
```

## 文件说明

### `scripts/args.py`

定义了通用的命令行参数类 `Args`，包含：
- **实验配置**: `config`（必需），`exp_name`，`resume`，`overwrite`
- **路径配置**: `env_path`，`log_dir`，`checkpoint_dir`
- **并行配置**: `num_cpu`
- **设备配置**: `device`

```python
@dataclass
class Args:
    config: str  # 配置名称，如 'ppo_chase'
    exp_name: str = "default"
    resume: bool = False
    overwrite: bool = False
    env_path: str = "..."
    num_cpu: int = 32
    device: str = "cuda"
```

### `scripts/config.py`

定义了实验配置，包含：

1. **EnvironmentConfig**: 环境相关参数
2. **TrainingConfig**: 训练相关参数
3. **Config**: 完整的配置对象（包含模型类型和上述配置）
4. **CONFIGS 字典**: 预定义的配置（ppo_chase, sac_default, sac_aggressive）

```python
CONFIGS = {
    "ppo_chase": Config(...),
    "sac_default": Config(...),
    "sac_aggressive": Config(...),
}
```

### `models/__init__.py`

包含环境工厂函数 `make_unity_env`，用于创建单个 Unity 环境实例。

### `models/trainer.py`

包含核心训练工具函数：
- `find_latest_checkpoint()`: 查找最新检查点
- `setup_directories()`: 设置日志和检查点目录
- `make_callbacks()`: 创建训练回调
- `create_model()`: 创建 PPO 或 SAC 模型

### `scripts/train.py`

主训练脚本，通过 `tyro.cli(Args)` 接收命令行参数，协调各模块完成训练。

## 使用方法

### 基础用法

```bash
# 使用 ppo_chase 配置进行训练
python scripts/train.py ppo_chase

# 使用自定义实验名称
python scripts/train.py ppo_chase --exp-name my_ppo_test

# 覆盖已存在的实验
python scripts/train.py ppo_chase --exp-name my_ppo_test --overwrite

# 从断点处恢复训练
python scripts/train.py ppo_chase --exp-name my_ppo_test --resume
```

### 自定义参数

```bash
# 使用不同的环境
python scripts/train.py sac_default --env-path /path/to/env

# 使用不同的并行进程数
python scripts/train.py sac_aggressive --num-cpu 64

# 使用 CPU 进行训练
python scripts/train.py ppo_chase --device cpu

# 自定义日志和检查点路径
python scripts/train.py sac_default --log-dir ./my_logs --checkpoint-dir ./my_checkpoints
```

### 查看所有可用配置

在 `scripts/config.py` 中的 `CONFIGS` 字典中定义了所有可用配置。

目前预定义的配置有：
- **ppo_chase**: PPO 算法配置
- **sac_default**: SAC 算法默认配置
- **sac_aggressive**: SAC 算法激进配置

## 如何添加新的实验配置

1. 在 `scripts/config.py` 中的 `CONFIGS` 字典中添加新配置：

```python
CONFIGS = {
    # ... 现有配置 ...
    "my_new_config": Config(
        name="my_new_config",
        model_type="PPO",  # 或 "SAC"
        env_config=EnvironmentConfig(
            time_scale=15.0,  # 自定义参数
        ),
        training_config=TrainingConfig(
            learning_rate=1e-4,
            total_timesteps=1000_0000,
            # ... 其他训练参数 ...
        ),
    ),
}
```

2. 然后就可以使用新配置进行训练：

```bash
python scripts/train.py my_new_config --exp-name my_test
```

## 如何修改全局参数

全局参数在命令行中设置，通过 `Args` 类定义。常用参数包括：

- `--num-cpu`: 修改并行环境数量
- `--device`: 修改计算设备
- `--env-path`: 修改环境可执行文件路径
- `--log-dir`: 修改日志目录
- `--checkpoint-dir`: 修改检查点目录

## 参数的层次关系

从高到低的优先级：

1. **命令行参数** (`Args`)：最高优先级，通过 CLI 传递
2. **配置参数** (`Config`)：中等优先级，根据选择的配置自动设置
3. **默认值**：最低优先级，作为后备方案

例如：
- 模型类型（PPO vs SAC）由 `Config` 决定
- 训练超参数（学习率、buffer 大小等）由 `Config` 的 `TrainingConfig` 决定
- 并行进程数、设备等由 `Args` 决定（可在 CLI 覆盖）
- 环境参数由 `Config` 的 `EnvironmentConfig` 决定

## 模型位置

所有与模型相关的代码（环境创建、训练工具等）放在 `models/` 文件夹下：
- `models/__init__.py`: 环境工厂函数
- `models/trainer.py`: 训练工具函数

未来可以在 `models/` 中添加更多模块，例如：
- `models/ppo_model.py`: 自定义 PPO 模型
- `models/sac_model.py`: 自定义 SAC 模型
- `models/custom_env.py`: 自定义环境包装

## 依赖

需要安装的包：
- `tyro`: 用于 CLI 参数解析
- `stable-baselines3`: RL 算法库
- `mlagents_envs`: Unity ML-Agents 环境
- 其他原有依赖

如果还没有安装 `tyro`，可以运行：

```bash
pip install tyro
```

## 迁移说明

旧的 `train.py` 已被新的模块化版本完全替代。如果需要保留旧版本，可以：

```bash
git checkout <old-commit> -- scripts/train.py
```

但强烈建议使用新的模块化框架，因为它更容易维护和扩展。
