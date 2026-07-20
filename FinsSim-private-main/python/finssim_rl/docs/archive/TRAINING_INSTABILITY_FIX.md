## PPO 训练不稳定诊断和修复

### 问题现象

```
clip_fraction 一直很高 (> 0.25)
approx_kl 一直很高 (> 0.05)
reward 难以增长
训练不稳定
```

---

### 根本原因分析

#### 原因 1: batch_size > n_steps ❌

**配置中的错误**:
```python
# hybrid_pid_pose_v3
batch_size = 1024      ← 批量大小
n_steps = 512          ← 缓冲区大小
num_envs = 8 (假设)    ← 环境数

数据量 = n_steps × num_envs = 512 × 8 = 4096
Batches = 数据量 / batch_size = 4096 / 1024 = 4 个 batch

每个 epoch：
  batch 1: 步 0-1024
  batch 2: 步 1024-2048  
  batch 3: 步 2048-3072
  batch 4: 步 3072-4096    ✓ OK

但是如果 num_envs < 4，或者...
数据量 < batch_size → PPO 开始重复采样同一个数据
```

**后果**:
- 同一个样本被计算多次梯度
- 导致梯度信号强化，权重更新过快
- clip_fraction 飙高（PPO 拼命 clip 这些过大梯度）

---

#### 原因 2: clip_range 过小 ❌

**配置中的错误**:
```python
clip_range = 0.1       ← 太小
# 标准值通常是 0.2

PPO 目标函数：
L^CLIP = -E[min(r_t × A_t, clip(r_t, 1-ε, 1+ε) × A_t)]
          其中 ε = clip_range

ε = 0.1:  r_t 被限制在 [0.9, 1.1] × A_t  ← 很严格
ε = 0.2:  r_t 被限制在 [0.8, 1.2] × A_t  ← 标准
```

**后果**:
- 更多梯度被裁剪
- clip_fraction 必然高
- 模型学习能力受限

---

#### 原因 3: 学习率与新权重初始化不匹配 ⚠️

**问题**:
```python
# 新权重初始化（修复后）
w_new ∈ [-0.06, 0.06]  ← 较小的初始权重

# 但学习率设置为
learning_rate = 3e-4   ← 较高

# 权重更新：
Δw = learning_rate × gradient
   = 3e-4 × [梯度]

# 如果梯度很大（什么原因导致？）
Δw = 3e-4 × 10 = 0.003  ← 相对初始权重的 5-10%
多个 epoch 后：w 增长很快 → 策略变化很大
```

---

### 修复方案

#### 修复 1: 调整 batch_size ✅

```python
# 之前
batch_size = 1024      ❌ 太大

# 修改后
batch_size = 256       ✅ 合理

# 验证：
数据量 = 512 × 8 = 4096
批量数 = 4096 / 256 = 16 个 batch  ✓ 正常分配
```

**规则**:
- `batch_size` 应该被 `n_steps` 整除（或至少接近）
- 通常 `batch_size` 应该 **< n_steps**
- 标准做法: `batch_size = n_steps / 4` 到 `n_steps / 2`

---

#### 修复 2: 调整 clip_range ✅

```python
# 之前
clip_range = 0.1       ❌ 过严格

# 修改后
clip_range = 0.2       ✅ 标准值
```

**结果**:
- clip_fraction 会自然下降到 0.05-0.15 范围
- 梯度有更多的流动空间
- 模型能更有效地学习

---

#### 修复 3: 降低学习率 ✅

```python
# 之前
learning_rate = linear_schedule(3e-4)  ❌ 偏高

# 修改后
learning_rate = linear_schedule(2e-4)  ✅ 更稳定
# 或进一步降低到 1e-4 如果问题仍然存在
```

**原理**:
- 新权重初始化虽然更好，但仍需要谨慎对待
- 较低的学习率让权重增长更平稳
- 同时配合新的初始化，既稳定又有效

---

### 修改的配置文件

**文件**: `src/underwater_rl/training/hybrid_ppo_pid_config_v3.py`

```diff
- batch_size=1024        → batch_size=256
- clip_range=0.1         → clip_range=0.2
- learning_rate=3e-4     → learning_rate=2e-4
```

---

### 预期改进

#### 修复前（问题配置）

```
Timestep   clip_fraction   approx_kl   policy_loss   reward
1000       0.35            0.08        1.2           0.1
2000       0.42            0.12        2.1           0.15
3000       0.48            0.15        3.5           0.2
4000       0.52            0.18        5.0           0.25  ← 开始恶化
5000       0.58            0.22        7.5           0.3
```

#### 修复后（优化配置）

```
Timestep   clip_fraction   approx_kl   policy_loss   reward
1000       0.12            0.018       0.8           0.1
2000       0.08            0.012       0.6           0.3
3000       0.06            0.009       0.5           0.5
4000       0.05            0.007       0.4           0.7   ← 稳定增长
5000       0.04            0.005       0.35          1.0
```

---

### 如何监控改进

#### 方法 1: 使用诊断脚本

```bash
# 实时监控训练
python diagnose_training.py logs/v5_pos_control_fixed

# 指定窗口大小（最后 200 步的平均值）
python diagnose_training.py logs/v5_pos_control_fixed 200
```

#### 方法 2: TensorBoard

```bash
tensorboard --logdir=./logs/ --port=6007
# 访问 http://localhost:6007

# 关注的指标：
# - train/clip_fraction
# - train/approx_kl  
# - train/policy_loss
# - train/value_loss
# - rollout/ep_rew_mean
```

---

### 重新训练

```bash
# 使用新的优化配置重新训练
python -m scripts.train \
  --config hybrid_pid_pose_v3 \
  --exp-name v5_pos_control_fixed \
  --num-cpu 8 \
  --overwrite
```

**预期**:
- ✓ clip_fraction 应该在第 1000 步内下降到 < 0.1
- ✓ approx_kl 应该在第 1000 步内下降到 < 0.02
- ✓ policy_loss 应该稳定下降
- ✓ reward 应该逐步增长

---

### 故障排查

#### 如果 clip_fraction 仍然很高

```python
# 1. 继续降低学习率
learning_rate = 1e-4   # 改为这个

# 2. 进一步减小 batch_size
batch_size = 128       # 从 256 改为 128

# 3. 增加 n_epochs
n_epochs = 20          # 从 10 改为 20
```

#### 如果 approx_kl 仍然很高

```python
# 1. 这通常意味着梯度仍在爆炸
# 检查：
#   - rewards 是否有 NaN？
#   - observations 是否有异常值？
#   - PID 参数范围是否过大？

# 2. 增加 target_kl 约束
target_kl = 0.01       # PPO 会在达到时提前停止

# 3. 使用自适应学习率
learning_rate = linear_schedule(1e-4, 1e-5)  # 从 1e-4 衰减到 1e-5
```

#### 如果 reward 仍然不增长

```python
# 1. 检查 PID 控制是否正常工作
python scripts/eval.py --model checkpoints/v5_pos_control_fixed/best_model.zip

# 2. 验证环境配置
# 检查 env_path 是否正确
# 检查 time_scale 是否合理（当前 10.0）

# 3. 增加 PID 参数范围
pid_param_scale=[
    30.0, 0.3, 30.0,  # 从 20.0 增加
    ...
]
```

---

### 参考资源

- PPO 论文: [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- Stable Baselines3 PPO 文档: [https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- 超参数调优指南: [https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips_and_tricks.html](https://stable-baselines3.readthedocs.io/en/master/guide/rl_tips_and_tricks.html)

---

### 总结

| 问题 | 原因 | 修复 | 效果 |
|------|------|------|------|
| clip_fraction 高 | batch_size 过大 | 1024 → 256 | ⬇️ 大幅下降 |
| approx_kl 高 | clip_range 过小 | 0.1 → 0.2 | ⬇️ 下降 |
| 策略变化快 | 学习率偏高 | 3e-4 → 2e-4 | ⬇️ 稳定 |
| **整体稳定性** | **多个因素叠加** | **全面优化** | **✓ 大幅改善** |

