# 配置继承架构详解

## 新的架构设计

配置系统现在采用**继承式设计**，根据算法特点定制参数：

```
BaseEnvironmentConfig
    ↓
    ├── PPOEnvironmentConfig
    ├── SACEnvironmentConfig
    └── ...

BaseTrainingConfig
    ↓
    ├── PPOTrainingConfig
    ├── SACTrainingConfig
    └── ...

BaseConfig
    ↓
    ├── PPOConfig
    ├── SACConfig
    └── ...
```

## 文件结构

```
scripts/
└── config.py              # 基类定义
    ├── BaseEnvironmentConfig    # 环境基类
    ├── BaseTrainingConfig       # 训练基类
    └── BaseConfig               # 配置基类

models/
├── ppo_control.py         # PPO 特定配置
│   ├── PPOEnvironmentConfig
│   ├── PPOTrainingConfig
│   └── PPOConfig
└── sac_control.py         # SAC 特定配置
    ├── SACEnvironmentConfig
    ├── SACTrainingConfig
    └── SACConfig
```

## 基类（scripts/config.py）

基类只包含**所有算法都需要的通用参数**：

```python
@dataclass
class BaseEnvironmentConfig:
    """环境基础配置"""
    no_graphics: bool = True
    flatten_branched: bool = True
    allow_multiple_obs: bool = False
    uint8_visual: bool = False

@dataclass
class BaseTrainingConfig:
    """训练基础配置"""
    learning_rate: float = 3e-4
    gamma: float = 0.99
    total_timesteps: int = 500_0000
    checkpoint_freq: int = 50000
    eval_freq: int = 5000
```

## PPO 特定配置（models/ppo_control.py）

PPO 扩展基类并添加 PPO 特定参数：

```python
@dataclass
class PPOEnvironmentConfig(BaseEnvironmentConfig):
    """PPO 特定的环境配置"""
    time_scale: float = 10.0

@dataclass
class PPOTrainingConfig(BaseTrainingConfig):
    """PPO 特定的训练配置"""
    batch_size: int = 64
    n_steps: int = 2048          # PPO 特定
    n_epochs: int = 10           # PPO 特定
    clip_range: float = 0.2      # PPO 特定
    ent_coef: float = 0.0        # PPO 特定
```

## SAC 特定配置（models/sac_control.py）

SAC 扩展基类并添加 SAC 特定参数：

```python
@dataclass
class SACEnvironmentConfig(BaseEnvironmentConfig):
    """SAC 特定的环境配置"""
    time_scale: float = 10.0

@dataclass
class SACTrainingConfig(BaseTrainingConfig):
    """SAC 特定的训练配置"""
    batch_size: int = 256
    buffer_size: int = 100_0000      # SAC 特定
    tau: float = 0.005               # SAC 特定
    train_freq: int = 32             # SAC 特定
    gradient_steps: int = 32         # SAC 特定
    learning_starts: int = 1000      # SAC 特定
```

## 使用示例

### 获取 PPO 配置

```python
from scripts.config import get_config

# 获取 PPO 配置
ppo_config = get_config("ppo_chase")

# 访问通用参数
learning_rate = ppo_config.training_config.learning_rate  # 3e-4

# 访问 PPO 特定参数
clip_range = ppo_config.training_config.clip_range        # 0.2
n_steps = ppo_config.training_config.n_steps              # 2048
```

### 获取 SAC 配置

```python
from scripts.config import get_config

# 获取 SAC 配置
sac_config = get_config("sac_aggressive")

# 访问通用参数
learning_rate = sac_config.training_config.learning_rate  # 1e-3

# 访问 SAC 特定参数
buffer_size = sac_config.training_config.buffer_size      # 200_0000
tau = sac_config.training_config.tau                       # 0.01
```

## 对比不同配置

### PPO 配置对比

| 配置名 | learning_rate | batch_size | clip_range | n_epochs | total_timesteps |
|--------|---------------|-----------|-----------|----------|-----------------|
| ppo_chase | 3e-4 | 64 | 0.2 | 10 | 500k |
| ppo_aggressive | 5e-4 | 128 | 0.3 | 20 | 1000k |

### SAC 配置对比

| 配置名 | learning_rate | buffer_size | batch_size | tau | total_timesteps |
|--------|---------------|-------------|-----------|-----|-----------------|
| sac_gentle | 1e-4 | 500k | 128 | 0.001 | 500k |
| sac_default | 3e-4 | 1000k | 256 | 0.005 | 500k |
| sac_aggressive | 1e-3 | 2000k | 512 | 0.01 | 1000k |

## 参数含义

### PPO 特定参数

- **n_steps**: 每次更新前收集的环境步数（更大意味着更多经验）
- **n_epochs**: 数据的学习轮数（更多轮数可能导致过拟合）
- **clip_range**: 策略剪裁范围（防止大的策略更新）
- **ent_coef**: 熵系数（鼓励探索，默认为 0 表示不鼓励）

### SAC 特定参数

- **buffer_size**: 经验回放缓冲区的容量（更大可以学习更多样化的经验）
- **tau**: 软更新系数（控制目标网络更新的平滑度）
- **train_freq**: 多少个环境步后训练一次模型
- **gradient_steps**: 每次训练时的梯度步数（更多步数意味着更多学习）
- **learning_starts**: 开始学习前的预热步数（收集初始经验）

## 添加新模型类型

要添加新的强化学习算法（如 TD3），只需：

1. 创建 `models/td3_control.py`
2. 定义特定的配置类：

```python
# models/td3_control.py
from dataclasses import dataclass, field
from scripts.config import BaseConfig, BaseEnvironmentConfig, BaseTrainingConfig

@dataclass
class TD3EnvironmentConfig(BaseEnvironmentConfig):
    time_scale: float = 10.0

@dataclass
class TD3TrainingConfig(BaseTrainingConfig):
    batch_size: int = 100
    buffer_size: int = 1_000_000
    # 其他 TD3 特定参数...

@dataclass
class TD3Config(BaseConfig):
    model_type: str = "TD3"
    env_config: TD3EnvironmentConfig = field(default_factory=TD3EnvironmentConfig)
    training_config: TD3TrainingConfig = field(default_factory=TD3TrainingConfig)

def get_td3_control_configs():
    return {
        "td3_default": TD3Config(...),
    }
```

3. 在 `scripts/config.py` 的 `_register_configs()` 中添加：

```python
try:
    from models.td3_control import get_td3_control_configs
    td3_configs = get_td3_control_configs()
    _CONFIGS_REGISTRY.update(td3_configs)
except ImportError:
    pass
```

## 优势

### 1. **类型安全**
   - 继承确保配置的正确性
   - IDE 可以提供类型提示和自动补全
   - 减少运行时错误

### 2. **关注点分离**
   - 基类包含通用部分
   - 每个算法文件只关注自己的参数
   - 代码更清晰易读

### 3. **易于扩展**
   - 添加新算法只需创建新文件
   - 无需修改基类
   - 已有配置不受影响

### 4. **参数隔离**
   - 算法特定的参数只出现在对应的类中
   - 防止参数污染
   - 配置更直观

### 5. **文档自动生成**
   - 通过类型注解和 docstring，工具可以自动生成文档
   - IDE 显示完整的参数列表和说明

## 实际用法

### 列出所有配置

```bash
python -c "from scripts.config import list_configs; print(list_configs())"
# ['ppo_aggressive', 'ppo_chase', 'sac_aggressive', 'sac_default', 'sac_gentle']
```

### 列出特定模型的配置

```bash
python -c "from scripts.config import list_configs_by_model; print(list_configs_by_model('PPO'))"
# ['ppo_aggressive', 'ppo_chase']
```

### 打印所有配置详情

```bash
python -c "from scripts.config import print_all_configs; print_all_configs()"
```

### 在训练脚本中使用

```bash
python scripts/train.py ppo_chase --exp-name my_ppo
python scripts/train.py sac_aggressive --num-cpu 64
```

---

**设计日期**: 2026 年 2 月 15 日
**版本**: 3.0（继承式设计）
