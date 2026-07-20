# 配置注册方式更新

## 变更说明

配置注册方式已从**动态导入**改为**显式定义**，所有配置现在直接在 `scripts/config.py` 中定义和导入。

## 新的注册方式

### 之前（动态导入）
```python
def _register_configs():
    try:
        from models.ppo_control import get_ppo_control_configs
        ppo_configs = get_ppo_control_configs()
        _CONFIGS_REGISTRY.update(ppo_configs)
    except ImportError:
        pass
```

### 现在（显式定义）
```python
from models.ppo_control import get_ppo_control_configs
from models.sac_control import get_sac_control_configs

_CONFIGS = [
    #
    # PPO Configs
    #
    *get_ppo_control_configs().values(),
    
    #
    # SAC Configs
    #
    *get_sac_control_configs().values(),
]

_CONFIGS_DICT: Dict[str, BaseConfig] = {config.name: config for config in _CONFIGS}
```

## 优势

✅ **一目了然** - 所有配置列表清晰可见  
✅ **易于扩展** - 添加新配置只需一行  
✅ **IDE 友好** - 更好的代码补全和导航  
✅ **错误提示明确** - 缺少依赖会立即报错  
✅ **性能更好** - 无需动态导入，启动更快  

## 添加新配置类型

如果需要添加新的模型算法配置（如 TD3），只需：

1. 创建 `models/td3_control.py` 定义配置
2. 在 `scripts/config.py` 中导入：
```python
from models.td3_control import get_td3_control_configs
```

3. 在 `_CONFIGS` 列表中添加：
```python
_CONFIGS = [
    *get_ppo_control_configs().values(),
    *get_sac_control_configs().values(),
    #
    # TD3 Configs
    #
    *get_td3_control_configs().values(),  # ← 新增
]
```

## API 保持不变

所有 API 保持完全兼容：

```python
from scripts.config import (
    get_config,              # 获取单个配置
    list_configs,            # 列出所有配置
    list_configs_by_model,   # 按类型列出
    register_config,         # 动态注册新配置
    print_all_configs,       # 打印配置详情
)
```

## 内部实现

| 函数 | 原理 |
|------|------|
| `get_config()` | 从 `_CONFIGS_DICT` 查找 |
| `list_configs()` | 从 `_CONFIGS` 列表排序 |
| `list_configs_by_model()` | 遍历 `_CONFIGS` 过滤 |
| `register_config()` | 追加到 `_CONFIGS` 和 `_CONFIGS_DICT` |

---

**更新日期**: 2026 年 2 月 15 日
