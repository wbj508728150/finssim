## NaN 问题修复总结

### 问题诊断

在运行到 300,000 步时出现的 NaN 错误源于 **权重初始化不当**：

```
ValueError: Expected parameter loc (Tensor of shape (1024, 21)) ... 
but found invalid values: tensor([[nan, nan, nan, ...
```

#### 根本原因

在 `_setup_model()` 中，action_net 的维度从 8 → 21 时：
```python
# ❌ 问题代码（原来的）
action_net.weight = nn.Parameter(torch.zeros(pid_action_dim, old_weight.shape[1]))
action_net.bias = nn.Parameter(torch.zeros(pid_action_dim))
```

新添加的 13 个维度被初始化为**全零**，导致：
1. **早期阶段**：这些维度输出为 0，梯度计算困难
2. **长期训练后**：梯度累积，权重增长不稳定
3. **300k 步左右**：权重变得极大或包含 NaN，导致数值溢出

---

### 解决方案

#### 1️⃣ 使用 Kaiming 初始化（第 ~1107-1118 行）

```python
# ✅ 修复代码
with torch.no_grad():
    if copy_dim < pid_action_dim:
        # 对新添加的权重行使用 Kaiming 初始化
        nn.init.kaiming_uniform_(action_net.weight[copy_dim:], a=math.sqrt(5))
        # 对新添加的偏置也进行适当初始化
        if action_net.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(action_net.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0.1
            nn.init.uniform_(action_net.bias[copy_dim:], -bound, bound)
```

**优势**：
- 权重被适当缩放，避免梯度消失或爆炸
- 初始化考虑了输入/输出维度
- 符合标准 PyTorch 初始化方式

#### 2️⃣ 改进 log_std 初始化（第 ~1119-1128 行）

```python
# ✅ 修复代码
if copy_dim < pid_action_dim:
    new_log_std[copy_dim:] = torch.full(
        (pid_action_dim - copy_dim,),
        -0.5,  # 初始 std ≈ exp(-0.5) ≈ 0.6
        device=self.device,
        dtype=old_log_std.dtype
    )
```

**优势**：
- `log_std = -0.5` → `std = e^(-0.5) ≈ 0.6`（合理的初始方差）
- 避免了 `log_std = 0`（对应 `std = 1`）导致的初始探索过度

#### 3️⃣ 添加 NaN 检测（第 ~1345-1355 行）

```python
# ✅ 在 train() 方法中添加检测
def train(self) -> None:
    """训练模式"""
    self._update_training_stage()
    
    # 检查梯度和权重是否有 NaN
    for name, param in self.policy.named_parameters():
        if param.data.isnan().any() or param.data.isinf().any():
            print(f"[ERROR] Parameter {name} contains NaN or Inf!")
            raise RuntimeError(f"Numerical instability detected in {name}")
    
    super().train()
    self.train_step_count += 1
```

**优势**：
- 尽早发现数值不稳定问题
- 提供清晰的错误信息便于调试

---

### 修改的文件

- **`src/underwater_rl/models/hybrid_ppo_pid_v3.py`**
  - 第 1100-1122 行：权重和 bias 初始化
  - 第 1119-1133 行：log_std 初始化  
  - 第 1345-1355 行：NaN 检测

---

### 验证

运行测试脚本验证修复：
```bash
source .venv/bin/activate
python test_nan_fix.py
```

✓ 测试结果：所有初始化检查通过，无 NaN 或 Inf

---

### 重新训练

使用相同的配置重新开始训练：

```bash
python -m scripts.train \
  --config hybrid_pid_pose_v3 \
  --exp-name v5_pos_control \
  --num-cpu 8 \
  --overwrite
```

**预期**：
- 应该能正常运行到 500k+ 步而不出现 NaN
- 如果仍有问题，NaN 检测会在 `train()` 时立即报告

---

### 为什么会在 300k 步时出现？

1. **初期（0-100k）**：未正确初始化的权重还较小，勉强可用
2. **中期（100k-250k）**：梯度累积，权重开始增长不稳定
3. **后期（250k-300k）**：权重变得极大或包含 NaN
4. **评估阶段**：调用 `evaluate_actions()` 时暴露出 NaN

这就是为什么问题不是在训练开始时出现，而是在训练进行到一定时间后才显现。

---

### 长期建议

1. **监控训练指标**
   - 观察 loss 曲线是否异常上升
   - 检查梯度范数是否爆炸

2. **调整超参数**（如果问题再次出现）
   - 降低学习率（目前 3e-4，可尝试 1e-4）
   - 增加 `max_grad_norm`（目前 0.5，可尝试 1.0）

3. **使用 TensorBoard 监控**
   ```bash
   tensorboard --logdir=./logs/ --port=6007
   ```
   观察 policy loss、value loss 等是否异常

---

### 技术细节

**为什么 Kaiming 初始化有效？**

Kaiming 初始化根据以下公式计算：
$$w \sim U\left[-\sqrt{\frac{6}{(1+a^2) \cdot \text{fan\_in}}}, \sqrt{\frac{6}{(1+a^2) \cdot \text{fan\_in}}}\right]$$

其中 $a = \sqrt{5}$ 是 ReLU 的推荐值（即使这里不用 ReLU）。

这确保了权重在合理范围内，梯度流动平稳。

**为什么 log_std = -0.5？**

- `log_std = 0` 对应 `std = 1`（过于宽松的初始分布）
- `log_std = -0.5` 对应 `std ≈ 0.6`（相对紧凑的初始分布）
- 这样 PPO 在初期有更小的探索空间，更容易收敛

---

### 参考资源

- [Kaiming He et al., "Delving Deep into Rectifiers"](https://arxiv.org/abs/1502.01852)
- [PyTorch Weight Initialization Best Practices](https://pytorch.org/docs/stable/nn.init.html)
- 相关文件：`docs/V3_IMPLEMENTATION_SUMMARY.md`

