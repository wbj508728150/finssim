# 配置系统快速参考

## 核心架构图

```
┌─────────────────────────────────────────────────────────┐
│            scripts/config.py (基类)                      │
├─────────────────────────────────────────────────────────┤
│ • BaseEnvironmentConfig                                  │
│ • BaseTrainingConfig                                     │
│ • BaseConfig                                             │
│ • 动态注册表 (_CONFIGS_REGISTRY)                         │
└────────┬──────────────────────────────────┬──────────────┘
         │                                  │
    ┌────▼────┐                        ┌────▼────┐
    │ PPO     │                        │ SAC     │
    │ Control │                        │ Control │
    └────┬────┘                        └────┬────┘
    models/    │                    models/    │
    ppo_      │                    sac_      │
    control.py│                    control.py│
         │                                  │
    ┌────▼──────────────────┐        ┌────▼──────────────────┐
    │ PPOEnvironmentConfig  │        │ SACEnvironmentConfig  │
    │ PPOTrainingConfig     │        │ SACTrainingConfig     │
    │ PPOConfig             │        │ SACConfig             │
    └──────────────────────┘        └──────────────────────┘
```

## 配置参数层级

```
通用参数（BaseTrainingConfig）
├── learning_rate: float
├── gamma: float
├── total_timesteps: int
├── checkpoint_freq: int
└── eval_freq: int

PPO 特定（PPOTrainingConfig）
├── batch_size: int
├── n_steps: int
├── n_epochs: int
├── clip_range: float
└── ent_coef: float

SAC 特定（SACTrainingConfig）
├── batch_size: int
├── buffer_size: int
├── tau: float
├── train_freq: int
├── gradient_steps: int
└── learning_starts: int
```

## 快速命令

### 查看所有配置

```python
from scripts.config import list_configs
print(list_configs())
# ['ppo_aggressive', 'ppo_chase', 'sac_aggressive', 'sac_default', 'sac_gentle']
```

### 按模型类型过滤

```python
from scripts.config import list_configs_by_model

ppo_configs = list_configs_by_model("PPO")
sac_configs = list_configs_by_model("SAC")
```

### 获取特定配置

```python
from scripts.config import get_config

config = get_config("sac_default")
print(config.training_config.learning_rate)  # 0.0003
print(config.training_config.buffer_size)    # 1000000
```

### 打印所有配置详情

```python
from scripts.config import print_all_configs
print_all_configs()
```

## 当前可用的配置

### PPO 配置

| 名称 | 描述 | 用途 |
|------|------|------|
| ppo_chase | PPO for chasing target | 基础 PPO 训练 |
| ppo_aggressive | PPO with aggressive learning | 快速学习、高 LR |

### SAC 配置

| 名称 | 描述 | 用途 |
|------|------|------|
| sac_gentle | SAC with gentle learning rate | 稳定学习、小 buffer |
| sac_default | SAC with default parameters | 标准配置 |
| sac_aggressive | SAC with aggressive parameters | 快速学习、大 buffer |

## 使用模式

### 模式 1: 从命令行使用

```bash
# 使用默认配置训练
python scripts/train.py ppo_chase

# 自定义实验名和覆盖
python scripts/train.py sac_aggressive --exp-name my_exp --overwrite

# 从断点恢复
python scripts/train.py sac_default --exp-name my_exp --resume

# 自定义资源
python scripts/train.py sac_default --num-cpu 64 --device cuda
```

### 模式 2: 在 Python 代码中使用

```python
from scripts.config import get_config
from models import make_unity_env
from models.trainer import create_model
from scripts.args import Args

# 获取配置
config = get_config("sac_default")

# 创建环境
env_factory = make_unity_env(
    env_path="/path/to/env",
    rank=0,
    env_config=config.env_config
)

# 创建模型
args = Args(config="sac_default", num_cpu=32)
model = create_model(
    env=env,
    config=config,
    args=args
)
```

## 参数说明速查表

### PPO 参数

| 参数 | 类型 | 范围 | 说明 |
|------|------|------|------|
| learning_rate | float | 1e-5 ~ 1e-3 | 学习率 |
| batch_size | int | 32 ~ 256 | batch 大小 |
| n_steps | int | 1024 ~ 4096 | 收集步数 |
| n_epochs | int | 5 ~ 20 | 更新轮数 |
| clip_range | float | 0.1 ~ 0.4 | 剪裁范围 |
| gamma | float | 0.95 ~ 0.999 | 折扣因子 |

### SAC 参数

| 参数 | 类型 | 范围 | 说明 |
|------|------|------|------|
| learning_rate | float | 1e-5 ~ 1e-3 | 学习率 |
| buffer_size | int | 50k ~ 200k | Buffer 容量 |
| batch_size | int | 64 ~ 512 | batch 大小 |
| tau | float | 0.001 ~ 0.01 | 软更新系数 |
| train_freq | int | 8 ~ 64 | 更新频率 |
| gradient_steps | int | 8 ~ 64 | 梯度步数 |
| learning_starts | int | 500 ~ 2000 | 预热步数 |
| gamma | float | 0.95 ~ 0.999 | 折扣因子 |

## 环境配置参数

| 参数 | 类型 | 说明 |
|------|------|------|
| no_graphics | bool | 无图形模式 |
| flatten_branched | bool | 展平分支动作 |
| allow_multiple_obs | bool | 多个观察 |
| time_scale | float | 环境速度倍数 |
| uint8_visual | bool | 使用 uint8 视觉 |

## 添加新配置的步骤

### 步骤 1: 创建配置类

在 `models/xxx_control.py` 中：

```python
@dataclass
class XxxTrainingConfig(BaseTrainingConfig):
    # 添加特定参数
    specific_param: int = 100
```

### 步骤 2: 定义配置

```python
def get_xxx_control_configs():
    return {
        "xxx_custom": XxxConfig(
            name="xxx_custom",
            training_config=XxxTrainingConfig(
                # 设置参数
            )
        )
    }
```

### 步骤 3: 注册配置

在 `scripts/config.py` 的 `_register_configs()` 中添加：

```python
try:
    from models.xxx_control import get_xxx_control_configs
    xxx_configs = get_xxx_control_configs()
    _CONFIGS_REGISTRY.update(xxx_configs)
except ImportError:
    pass
```

### 步骤 4: 使用

```bash
python scripts/train.py xxx_custom
```

## 常见问题

**Q: 为什么 PPO 没有 buffer_size？**
A: PPO 是 on-policy 算法，不使用经验回放，所以没有 buffer。

**Q: 为什么 SAC 有 tau 但 PPO 没有？**
A: SAC 使用软更新目标网络，PPO 没有目标网络，所以不需要 tau。

**Q: 如何创建一个新的模型算法配置？**
A: 创建新的模型文件（如 `models/td3_control.py`），定义特定的配置类，然后在 `scripts/config.py` 中注册。

**Q: 配置可以动态修改吗？**
A: 可以通过 `register_config()` 函数动态注册新配置，或创建新配置对象后使用。

---

**最后更新**: 2026 年 2 月 15 日
