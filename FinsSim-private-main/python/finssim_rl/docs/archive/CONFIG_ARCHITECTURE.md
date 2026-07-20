# 配置系统重构指南

## 架构升级

配置系统已升级为**模块化、可扩展的设计**，采用以下架构：

```
scripts/config.py (配置基类 + 动态注册)
    ↑
    ├── models/ppo_control.py (PPO 配置)
    ├── models/sac_control.py (SAC 配置)
    └── 其他模型配置...
```

## 新的目录结构

```
scripts/
├── config.py                 # 基类、接口、动态注册表
└── args.py                   # 命令行参数

models/
├── __init__.py              # 环境工厂函数
├── trainer.py               # 训练工具函数
├── ppo_control.py          # ✨ PPO 配置和模型相关代码
├── sac_control.py          # ✨ SAC 配置和模型相关代码
└── ...                      # 其他模型配置
```

## 核心概念

### 1. 基类 (`scripts/config.py`)

定义配置的基础结构：

```python
@dataclass
class BaseConfig:
    """配置基类"""
    name: str                      # 配置名称
    model_type: str               # 模型类型 (PPO/SAC)
    description: str              # 描述
    env_config: EnvironmentConfig  # 环境配置
    training_config: TrainingConfig # 训练配置
```

### 2. 动态注册表

配置通过动态注册加载：

```python
# 自动发现并加载所有模型配置
_register_configs()

# 获取配置
config = get_config("sac_default")

# 列出所有配置
all_configs = list_configs()

# 按模型类型列出
ppo_configs = list_configs_by_model("PPO")
```

### 3. 模型配置文件

每个模型类型对应一个配置文件：

**models/ppo_control.py**
```python
@dataclass
class PPOControlConfig(BaseConfig):
    """PPO Control 配置"""
    model_type: str = "PPO"

def get_ppo_control_configs() -> Dict[str, PPOControlConfig]:
    """返回所有 PPO 配置"""
    return {
        "ppo_chase": PPOControlConfig(...),
        "ppo_aggressive": PPOControlConfig(...),
    }
```

**models/sac_control.py**
```python
@dataclass
class SACControlConfig(BaseConfig):
    """SAC Control 配置"""
    model_type: str = "SAC"

def get_sac_control_configs() -> Dict[str, SACControlConfig]:
    """返回所有 SAC 配置"""
    return {
        "sac_default": SACControlConfig(...),
        "sac_aggressive": SACControlConfig(...),
        "sac_gentle": SACControlConfig(...),
    }
```

## 当前可用配置

### PPO 配置

- **ppo_chase**: PPO 标准配置（用于追踪任务）
- **ppo_aggressive**: PPO 激进配置（更高学习率、更大 batch）

### SAC 配置

- **sac_default**: SAC 默认配置
- **sac_aggressive**: SAC 激进配置（更高学习率、更大 buffer）
- **sac_gentle**: SAC 温和配置（较低学习率、较小 buffer）

## 使用方法

### 基本用法

```bash
# 列出所有可用配置
python -c "from scripts.config import print_all_configs; print_all_configs()"

# 训练模型
python scripts/train.py sac_default --exp-name my_test
python scripts/train.py ppo_chase --exp-name my_ppo_test
python scripts/train.py sac_gentle --num-cpu 64
```

### 编程使用

```python
from scripts.config import (
    get_config,
    list_configs,
    list_configs_by_model,
)

# 获取特定配置
config = get_config("sac_default")
print(f"模型: {config.model_type}")
print(f"学习率: {config.training_config.learning_rate}")

# 列出所有配置
configs = list_configs()
print(f"可用配置: {configs}")

# 按模型类型列出
ppo_configs = list_configs_by_model("PPO")
print(f"PPO 配置: {ppo_configs}")
```

## 如何添加新配置

### 1. 为现有模型添加配置

编辑对应的模型文件，例如添加到 `models/sac_control.py`：

```python
def get_sac_control_configs() -> Dict[str, SACControlConfig]:
    return {
        # ... 现有配置 ...
        "sac_custom": SACControlConfig(
            name="sac_custom",
            model_type="SAC",
            description="自定义 SAC 配置",
            training_config=TrainingConfig(
                learning_rate=2e-4,
                buffer_size=150_0000,
                # ... 其他参数 ...
            ),
        ),
    }
```

然后使用：
```bash
python scripts/train.py sac_custom --exp-name my_custom_test
```

### 2. 添加新的模型类型

创建新文件 `models/my_model_control.py`：

```python
"""自定义模型配置"""
from dataclasses import dataclass, field
from typing import Dict
from scripts.config import EnvironmentConfig, TrainingConfig, BaseConfig

@dataclass
class MyModelControlConfig(BaseConfig):
    """我的模型配置"""
    model_type: str = "MyModel"

def get_my_model_control_configs() -> Dict[str, MyModelControlConfig]:
    return {
        "my_model_default": MyModelControlConfig(
            name="my_model_default",
            model_type="MyModel",
            description="自定义模型配置",
            training_config=TrainingConfig(...),
        ),
    }
```

然后在 `scripts/config.py` 中的 `_register_configs()` 添加：

```python
def _register_configs():
    # ... 现有注册代码 ...
    
    try:
        from models.my_model_control import get_my_model_control_configs
        my_configs = get_my_model_control_configs()
        _CONFIGS_REGISTRY.update(my_configs)
    except ImportError:
        pass
```

## 优势

### 1. **关注点分离**
   - 基类和通用代码在 `scripts/config.py`
   - 模型特定代码在各自的模型文件
   - 易于理解和维护

### 2. **可扩展性**
   - 添加新模型类型只需创建新文件
   - 无需修改核心系统代码
   - 配置独立管理

### 3. **单一职责**
   - 每个文件负责特定模型的配置
   - 配置与模型实现关系密切
   - 便于同步更新

### 4. **易于测试**
   - 配置独立，可单独测试
   - 模型和配置分离
   - 配置变更不影响其他模块

### 5. **团队协作**
   - 不同团队成员可独立维护各自的模型配置
   - 减少合并冲突
   - 代码审查更容易

## API 参考

### 获取配置

```python
def get_config(config_name: str) -> BaseConfig
```
获取指定名称的配置。

### 列出配置

```python
def list_configs() -> list
```
返回所有可用配置的名称列表。

```python
def list_configs_by_model(model_type: str) -> list
```
返回指定模型类型的配置列表。

### 手动注册

```python
def register_config(config: BaseConfig) -> None
```
手动注册配置（用于动态配置）。

### 打印配置

```python
def print_all_configs() -> None
```
打印所有配置的详细信息。

## 配置文件示例

### `models/ppo_control.py`

```python
from models.ppo_control import get_ppo_control_configs

# 获取所有 PPO 配置
configs = get_ppo_control_configs()

for name, config in configs.items():
    print(f"{name}: {config.description}")
```

### `models/sac_control.py`

```python
from models.sac_control import get_sac_control_configs

# 获取所有 SAC 配置
configs = get_sac_control_configs()

for name, config in configs.items():
    print(f"{name}: LR={config.training_config.learning_rate}")
```

## 未来改进

可以进一步优化：

1. **配置版本管理**: 为配置添加版本号
2. **配置继承**: 创建配置模板，其他配置继承
3. **配置验证**: 添加配置验证规则
4. **配置导出**: 支持导出为 YAML/JSON
5. **配置管理 UI**: Web 界面管理配置

---

**更新日期**: 2026 年 2 月 15 日
**架构版本**: 2.0（模块化设计）
