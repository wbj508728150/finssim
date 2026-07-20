"""
推力分配器

将6维力/力矩向量 τ = [Fx, Fy, Fz, Mx, My, Mz] 通过推力分配矩阵 A (8x6)
映射到8个推进器的控制输出 u = Aτ，输出范围为 [-1, 1]。

推力器布局：
- 垂直推进器 1-4：主要用于垂向力 Fy 及滚转/俯仰力矩 Mx, Mz
- 水平推进器 5-8：主要用于纵向力 Fx、横向力 Fz 及偏航力矩 My
"""

import torch


class ThrustAllocator(torch.nn.Module):
    """6维力/力矩 -> 8D 推力输出 [-1, 1]。使用推力分配矩阵 A (8x6)。"""

    @staticmethod
    def _resolve_device(device: str) -> str:
        if device == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return device

    def __init__(
        self,
        device: str = "cpu",
        deadzone_comp: float = 0.0,
        control_linear_range: float = 50.0,
        allocation_mode: str = "matrix",
        debug_print_interval: int = 100,
    ) -> None:
        super().__init__()
        resolved_device = self._resolve_device(device)
        self.device = resolved_device
        self.deadzone_comp = float(deadzone_comp)
        self.control_linear_range = max(float(control_linear_range), 1e-6)
        self.allocation_mode = str(allocation_mode)
        self.debug_print_interval = max(int(debug_print_interval), 0)

        # 推力分配矩阵 A (8x6)
        # 潜器控制坐标系: x向前, y向上, z向左
        # 控制顺序 [Fx, Fy, Fz, Mx, My, Mz]
        # = [纵向力, 垂向力, 横向力, 滚转力矩, 偏航力矩, 俯仰力矩]
        #
        # 力矩计算（左手定则）:
        #   Mx(滚转) = y*Fz - z*Fy  (绕x轴旋转)
        #   My(偏航) = z*Fx - x*Fz  (绕y轴旋转)
        #   Mz(俯仰) = x*Fy - y*Fx  (绕z轴旋转)
        #
        # Unity action/engine 顺序（从上往下看，x向前，z向左）:
        #   T1/Vertical1 = 左前, T2/Vertical2 = 左后
        #   T3/Vertical3 = 右后, T4/Vertical4 = 右前
        #   T5/Horizontal1 = 左前, T6/Horizontal2 = 左后
        #   T7/Horizontal3 = 右后, T8/Horizontal4 = 右前
        #
        # 垂直推进器位置（x=前后±0.25, z=左右±0.25）:
        #   垂直1(左前): x=+0.25, z=+0.25  -> Mx=-0.25*Fy, Mz=+0.25*Fy
        #   垂直2(左后): x=-0.25, z=+0.25  -> Mx=-0.25*Fy, Mz=-0.25*Fy
        #   垂直3(右后): x=-0.25, z=-0.25  -> Mx=+0.25*Fy, Mz=-0.25*Fy
        #   垂直4(右前): x=+0.25, z=-0.25  -> Mx=+0.25*Fy, Mz=+0.25*Fy
        #
        # 水平推进器按 Unity 场景中的实际 thrustDirection：
        #   T5/Horizontal1: +x -z
        #   T6/Horizontal2: +x +z
        #   T7/Horizontal3: -x +z
        #   T8/Horizontal4: -x -z
        #
        # 因此纯前进(+Fx)应为 T5/T6 正、T7/T8 负；
        # 纯左移(+Fz)应为 T5/T8 负、T6/T7 正。
        #
        # 正则化伪逆矩阵 A = (T^T*T + λI)^(-1)*T^T，λ=1e-4
        # 其中 T 是 6x8 的推力分配矩阵
        thrust_allocation_matrix = torch.tensor(
            [
                # T1 / Vertical1: 左前
                [ 0.000000,  0.249400,  0.000000, 1.601400,  0.000000,  -1.883600],
                # T2 / Vertical2: 左后
                [ 0.000000,  0.249400,  0.000000, 1.601400,  0.000000, 1.883600],
                # T3 / Vertical3: 右后
                [ 0.000000,  0.249400,  0.000000,  -1.601400,  0.000000, -1.883600],
                # T4 / Vertical4: 右前
                [ 0.000000,  0.249400,  0.000000,  -1.601400,  0.000000, 1.883600],
                # T5 / Horizontal1: 左前
                [ 0.353600,  0.000000, -0.353600,  0.000000,  0.951000,  0.000000],
                # T6 / Horizontal2: 左后
                [ 0.353600,  0.000000,  0.353600,  0.000000,  0.951000,  0.000000],
                # T7 / Horizontal3: 右后
                [-0.353600,  0.000000,  0.353600,  0.000000,  0.951000,  0.000000],
                # T8 / Horizontal4: 右前
                [-0.353600,  0.000000, -0.353600,  0.000000,  0.951000,  0.000000],
            ],
            dtype=torch.float32,
            device=resolved_device,
        )
        self.register_buffer('A', thrust_allocation_matrix)

        # Unity HydrodynamicAxisIdentifier.cs 的默认线性轴映射。
        # 这个模式只用于线速度传统控制，避免在不需要力矩控制时由不准确
        # 的 6D 伪逆矩阵引入偏航力矩。
        linear_axis_map = torch.tensor(
            [
                # Fx/surge, Fy/heave, Fz/sway, Mx/roll, My/yaw, Mz/pitch
                [ 0.0, 1.0,  0.0, -1.0, 0.0, -1.0],  # Vertical1
                [ 0.0, 1.0,  0.0, -1.0, 0.0,  1.0],  # Vertical2
                [ 0.0, 1.0,  0.0,  1.0, 0.0, -1.0],  # Vertical3
                [ 0.0, 1.0,  0.0,  1.0, 0.0,  1.0],  # Vertical4
                [-1.0, 0.0,  1.0,  0.0, 1.0,  0.0],  # Horizontal1
                [-1.0, 0.0, -1.0,  0.0, 1.0,  0.0],  # Horizontal2
                [ 1.0, 0.0, -1.0,  0.0, 1.0,  0.0],  # Horizontal3
                [ 1.0, 0.0,  1.0,  0.0, 1.0,  0.0],  # Horizontal4
            ],
            dtype=torch.float32,
            device=resolved_device,
        )
        self.register_buffer("linear_axis_map", linear_axis_map)

        # 调试计数器
        self._debug_step_count = 0

    def _apply_deadzone_comp(self, thrust: torch.Tensor) -> torch.Tensor:
        if self.deadzone_comp <= 0.0:
            return thrust
        pos = thrust > 0
        neg = thrust < 0
        out = thrust.clone()
        out[pos] = out[pos] + self.deadzone_comp
        out[neg] = out[neg] - self.deadzone_comp
        return out

    def forward(self, tau: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tau: (batch, 6)/(6,) 力/力矩向量
                 [Fx, Fy, Fz, Mx, My, Mz]
                 - Fx: 纵向力 (前进方向)
                 - Fy: 垂向力 (上浮方向)
                 - Fz: 横向力 (向左)
                 - Mx: 滚转力矩
                 - My: 偏航力矩
                 - Mz: 俯仰力矩

        Returns:
            thrust_8d: (batch, 8) 或 (8,)
                       8个推进器推力输出，范围 [-1, 1]
        """
        self._debug_step_count += 1

        is_batched = tau.dim() > 1
        if not is_batched:
            tau = tau.unsqueeze(0)

        tau = tau.to(self.device)

        if tau.shape[1] != 6:
            raise ValueError(f"Expected tau with last dim == 6, got {tau.shape[1]}")

        if self.allocation_mode == "axis_map":
            thrust_8d = torch.matmul(tau, self.linear_axis_map.T)
        else:
            # u = A * tau，A 为 (8, 6) 的推力分配矩阵
            # 结果为 (batch, 8)
            thrust_8d = torch.matmul(tau, self.A.T)

        thrust_8d = self._apply_deadzone_comp(thrust_8d)

        # 线性映射到 [-1, 1]
        thrust_8d = thrust_8d / self.control_linear_range
        thrust_8d = torch.clamp(thrust_8d, -1.0, 1.0)

        if self.debug_print_interval > 0 and self._debug_step_count % self.debug_print_interval == 0:
            sample = thrust_8d[0].detach().cpu().numpy()
            values = ", ".join(f"T{i + 1}={float(v):+.4f}" for i, v in enumerate(sample))
            print(f"[ThrustAllocator Step {self._debug_step_count}] {values}", flush=True)

        if not is_batched:
            thrust_8d = thrust_8d.squeeze(0)

        return thrust_8d
