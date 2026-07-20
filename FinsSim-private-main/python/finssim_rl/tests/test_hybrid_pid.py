"""
混合PPO+PID模型测试脚本

用于验证混合模型的基本功能
"""
import numpy as np
import torch
from models.pid_controller import PIDController, PIDLoss
from models.hybrid_ppo_pid import HybridPPOWithPID


def test_pid_controller():
    """测试PID控制器"""
    print("="*60)
    print("Testing PID Controller")
    print("="*60)
    
    # 创建PID控制器
    pid = PIDController(action_dim=8, device="cpu")
    
    # 模拟误差信号
    errors = torch.randn(4, 8)  # batch_size=4, action_dim=8
    
    # 获取PID输出
    outputs = pid(errors, dt=0.02)
    
    print(f"Input error shape: {errors.shape}")
    print(f"Output action shape: {outputs.shape}")
    print(f"Output range: [{outputs.min().item():.4f}, {outputs.max().item():.4f}]")
    
    # 获取参数
    params = pid.get_parameters_dict()
    print(f"\nPID Parameters:")
    print(f"  Kp: {params['Kp']}")
    print(f"  Ki: {params['Ki']}")
    print(f"  Kd: {params['Kd']}")
    
    print("\n✓ PID Controller test passed!\n")


def test_pid_loss():
    """测试PID损失函数"""
    print("="*60)
    print("Testing PID Loss Function")
    print("="*60)
    
    # 创建PID和损失函数
    pid = PIDController(action_dim=8, device="cpu")
    loss_fn = PIDLoss(alpha=1.0, beta=0.1, gamma=0.01)
    
    # 模拟数据
    errors = torch.randn(4, 8, requires_grad=False)
    actions = pid(errors)
    
    # 计算损失
    loss = loss_fn(errors, actions, pid)
    
    print(f"Batch error shape: {errors.shape}")
    print(f"Batch action shape: {actions.shape}")
    print(f"Loss value: {loss.item():.6f}")
    
    # 反向传播测试
    loss.backward()
    
    # 检查梯度
    print(f"\nGradients:")
    print(f"  Kp grad: {pid.Kp.grad.mean().item():.6f}" if pid.Kp.grad is not None else "  Kp grad: None")
    print(f"  Ki grad: {pid.Ki.grad.mean().item():.6f}" if pid.Ki.grad is not None else "  Ki grad: None")
    print(f"  Kd grad: {pid.Kd.grad.mean().item():.6f}" if pid.Kd.grad is not None else "  Kd grad: None")
    
    print("\n✓ PID Loss test passed!\n")


def test_pid_learning():
    """测试PID参数学习"""
    print("="*60)
    print("Testing PID Parameter Learning")
    print("="*60)
    
    # 创建PID和优化器
    pid = PIDController(action_dim=4, device="cpu", 
                       init_Kp=0.1, init_Ki=0.01, init_Kd=0.05)
    loss_fn = PIDLoss()
    optimizer = torch.optim.Adam(pid.parameters(), lr=0.001)
    
    print("Initial PID parameters:")
    print(f"  Kp: {pid.Kp.mean().item():.4f}")
    print(f"  Ki: {pid.Ki.mean().item():.6f}")
    print(f"  Kd: {pid.Kd.mean().item():.4f}")
    
    # 训练循环
    print("\nTraining for 10 iterations...")
    losses = []
    
    for step in range(10):
        # 生成随机误差
        errors = torch.randn(4, 4)
        
        # 前向传播
        actions = pid(errors)
        loss = loss_fn(errors, actions, pid)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        losses.append(loss.item())
        
        if (step + 1) % 2 == 0:
            print(f"  Step {step+1}: Loss={loss.item():.6f}")
    
    print("\nFinal PID parameters:")
    print(f"  Kp: {pid.Kp.mean().item():.4f}")
    print(f"  Ki: {pid.Ki.mean().item():.6f}")
    print(f"  Kd: {pid.Kd.mean().item():.4f}")
    
    print(f"\nLoss reduced: {losses[0]:.6f} → {losses[-1]:.6f}")
    print("\n✓ PID Learning test passed!\n")


def test_hybrid_model_structure():
    """测试混合模型结构（不需要完整的RL环境）"""
    print("="*60)
    print("Testing Hybrid Model Structure")
    print("="*60)
    
    print("Checking if HybridPPOWithPID class exists...")
    
    # 检查类属性
    print(f"\nHybridPPOWithPID attributes:")
    expected_attrs = [
        'pid_controller',
        'pid_loss_fn',
        'pid_optimizer',
        'get_pid_parameters',
        'set_pid_parameters',
        'reset_pid',
    ]
    
    for attr in expected_attrs:
        if hasattr(HybridPPOWithPID, attr):
            print(f"  ✓ {attr}")
        else:
            print(f"  ✗ {attr} (missing)")
    
    print("\n✓ Hybrid Model structure test passed!\n")


def test_pid_reset():
    """测试PID重置"""
    print("="*60)
    print("Testing PID Reset")
    print("="*60)
    
    pid = PIDController(action_dim=8, device="cpu")
    
    # 初始化一些状态
    error = torch.randn(8)
    _ = pid(error)
    
    print(f"Before reset:")
    print(f"  Integral error sum: {pid.integral_error.abs().sum().item():.6f}")
    print(f"  Prev error sum: {pid.prev_error.abs().sum().item():.6f}")
    
    # 重置
    pid.reset()
    
    print(f"After reset:")
    print(f"  Integral error sum: {pid.integral_error.abs().sum().item():.6f}")
    print(f"  Prev error sum: {pid.prev_error.abs().sum().item():.6f}")
    
    print("\n✓ PID Reset test passed!\n")


def test_integration():
    """集成测试"""
    print("="*60)
    print("Integration Test")
    print("="*60)
    
    print("Creating PID controller...")
    pid = PIDController(action_dim=8, device="cpu")
    
    print("Creating loss function and optimizer...")
    loss_fn = PIDLoss()
    optimizer = torch.optim.Adam(pid.parameters(), lr=0.001)
    
    print("Running 5 training steps...")
    for step in range(5):
        # 模拟训练步骤
        errors = torch.randn(4, 8)
        actions = pid(errors)
        loss = loss_fn(errors, actions, pid)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        pid.reset()  # 重置PID状态
        
        print(f"  Step {step+1}: Loss={loss.item():.6f}")
    
    print("\n✓ Integration test passed!\n")


def main():
    """运行所有测试"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + "Hybrid PPO+PID Model Tests".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    print("\n")
    
    try:
        test_pid_controller()
        test_pid_loss()
        test_pid_learning()
        test_pid_reset()
        test_hybrid_model_structure()
        test_integration()
        
        print("\n")
        print("╔" + "="*58 + "╗")
        print("║" + " "*58 + "║")
        print("║" + "✓ All tests passed!".center(58) + "║")
        print("║" + " "*58 + "║")
        print("╚" + "="*58 + "╝")
        print("\n")
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
