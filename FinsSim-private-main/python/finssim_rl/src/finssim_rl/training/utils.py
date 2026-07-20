import numpy as np
from typing import Callable

# 1. 线性衰减
def linear_schedule(initial_value: float, min_value: float = 1e-5) -> Callable[[float], float]:
    """
    线性衰减，但绝不低于 min_value
    """
    def func(progress_remaining: float) -> float:
        """
        progress_remaining 从 1.0 降到 0.0（代表训练进度）。
        """
        # 计算当前的线性值
        current_lr = progress_remaining * initial_value
        # 返回当前值和最小值的较大者
        return max(current_lr, min_value)
    return func

# 2. 余弦退火
def cosine_schedule(initial_value: float) -> Callable[[float], float]:
    def func(progress_remaining: float) -> float:
        # progress_remaining 从 1.0 降到 0.0
        return 0.5 * initial_value * (1 + np.cos((1 - progress_remaining) * np.pi))
    return func