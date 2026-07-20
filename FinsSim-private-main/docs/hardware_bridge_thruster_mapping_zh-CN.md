# FinsROV 硬件 Bridge 推进器映射说明

本文说明 `/finsrov/thrusters_out` 到下位机 MCU 8 路电机的顺序映射。当前约定是：

- 控制器、RL、仿真侧统一发布 Unity canonical 顺序。
- `finsrov_hardware_bridge` 负责把 Unity canonical 顺序转换成 MCU 物理电机顺序。
- MCU 只负责安全执行：enable 检查、限幅、超时停机、实际 `SetThrottle()`。

## Unity Canonical 输入顺序

`/finsrov/thrusters_out` 使用仿真文档 `unity/RLControl/Docs/UUV_Thruster_Layout_Canonical.md` 中的 8 路顺序：

```text
index 0: V_LF = Vertical1   左前垂直
index 1: V_LB = Vertical2   左后垂直
index 2: V_RB = Vertical3   右后垂直
index 3: V_RF = Vertical4   右前垂直
index 4: H_LF = Horizontal1 左前水平
index 5: H_RF = Horizontal2 右前水平
index 6: H_RB = Horizontal3 右后水平
index 7: H_LB = Horizontal4 左后水平
```

因此控制器侧应始终按这个顺序发布：

```text
[V_LF, V_LB, V_RB, V_RF, H_LF, H_RF, H_RB, H_LB]
```

## MCU 物理电机顺序

当前 `reference_code/FineSUB/Interface/Examples/TaskSUB.cpp` 中 MCU direct command 使用下面的物理顺序：

```text
MCU index 0: M1 motorLFLower 左前 lower，水平
MCU index 1: M2 motorLFUpper 左前 upper，垂直
MCU index 2: M3 motorLBUpper 左后 upper，垂直
MCU index 3: M4 motorLBLower 左后 lower，水平
MCU index 4: M5 motorRBLower 右后 lower，水平
MCU index 5: M6 motorRBUpper 右后 upper，垂直
MCU index 6: M7 motorRFUpper 右前 upper，垂直
MCU index 7: M8 motorRFLower 右前 lower，水平
```

也就是 MCU 期望收到：

```text
[H_LF, V_LF, V_LB, H_LB, H_RB, V_RB, V_RF, H_RF]
```

## 当前 Bridge 映射

`ros2_ws/src/finsrov_hardware_bridge/config/finsrov_hardware_bridge.yaml` 中当前配置为：

```yaml
motor_order: [4, 0, 1, 7, 6, 2, 3, 5]
motor_signs: [-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]
```

`motor_order` 的含义是：

```text
MCU output i = /finsrov/thrusters_out[motor_order[i]] * motor_signs[i] * output_scale
```

所以当前映射表是：

```text
MCU M1 LF lower <- input 4 H_LF
MCU M2 LF upper <- input 0 V_LF
MCU M3 LB upper <- input 1 V_LB
MCU M4 LB lower <- input 7 H_LB
MCU M5 RB lower <- input 6 H_RB
MCU M6 RB upper <- input 2 V_RB
MCU M7 RF upper <- input 3 V_RF
MCU M8 RF lower <- input 5 H_RF
```

`motor_signs` 用于修正单个物理电机的正负方向。当前实测配置为 MCU output 0、3、4、7 反向，MCU output 1、2、5、6 保持正向。现场点动后如果发现某一路方向反了，把对应 MCU output index 的符号在 `1.0` 和 `-1.0` 之间切换。

## 运行时调整

启动 bridge：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py
```

如果要启动时直接选择配置文件、打开 debug echo、并 arm bridge，可以直接使用 launch arguments：

```bash
./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py \
  params_file:=/home/fins/UnderwaterSim/Code/FinsSim/ros2_ws/src/finsrov_hardware_bridge/config/finsrov_hardware_bridge_nature_test.yaml \
  debug_mask:=1 \
  debug_echo_decimation:=1 \
  enabled:=true
```

`debug_mask`、`debug_echo_decimation`、`enabled` 是启动时 parameter override。它们会覆盖 YAML 里的同名值；不传时就完全使用 YAML。

如果 `enabled:=true`，bridge 启动时的 startup zero frame 也会使用 `enabled=True`。如果 `enabled:=false`，startup zero frame 使用 `enabled=False`。

查看当前映射：

```bash
./scripts/run_ros2_uv.sh ros2 param get /hardware_bridge motor_order
./scripts/run_ros2_uv.sh ros2 param get /hardware_bridge motor_signs
./scripts/run_ros2_uv.sh ros2 topic echo --once /finsrov/hardware/status
```

运行时修改顺序：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge motor_order "[4, 0, 1, 7, 6, 2, 3, 5]"
```

运行时修改符号：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge motor_signs "[-1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0]"
```

修改 `motor_order` 或 `motor_signs` 时，bridge 会立即发送一帧 `enabled=false` 的 0 推力帧，避免热切换映射时保留旧输出。

如果运行时设置数组时报类似 `value must be a float array`，说明当前运行的 `/hardware_bridge` 还是旧代码。重新 build 并重启 bridge：

```bash
cd ros2_ws
./scripts/colcon_build_uv.sh --packages-select finsrov_hardware_bridge
./scripts/run_ros2_uv.sh ros2 launch finsrov_hardware_bridge hardware_bridge.launch.py
```

现场调试时仍建议先 disarm：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled false
```

确认映射无误后再 arm：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
```

## 单电机点动验证

打开 MCU echo：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_mask 1
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_echo_decimation 1
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/thruster_cmd_echo
```

先 disarm，确认不会动：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled false
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/thrusters_out std_msgs/msg/Float32MultiArray \
  "{data: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

echo 里应该看到 `enabled: false`、`accepted: false`、`applied_thrust` 全 0。

确认安全后 arm，再点动某一路：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/thrusters_out std_msgs/msg/Float32MultiArray \
  "{data: [0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}"
```

这条命令点动的是 Unity canonical 的 `V_LF`。按当前映射，它会被 bridge 转到 MCU M2 `motorLFUpper`。由于 MCU 固件内部还有 40% 限幅映射，echo 中该路 `applied_thrust` 预计约为 `0.08`。

如果点动 `V_LF` 时实际动的不是左前垂直电机，说明 `motor_order` 需要改。如果动的是左前垂直但方向反了，说明 `motor_signs` 对应 MCU output index 需要改成 `-1.0`。

## 聚合动作验证

除了手写 `ros2 topic pub`，也可以使用 `finsrov_hardware_bridge` 提供的测试发送器。它参照 Unity 文件：

```text
unity/RLControl/Assets/Scripts/ControlForPosition.cs
```

里的 `Heuristic()` 生成 `/finsrov/thrusters_out`，用于快速验证“前进/后退/转向/上浮/下潜”时电机顺序和符号是否整体正确。

启动 bridge 后，先打开 echo：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_mask 1
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge debug_echo_decimation 1
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/hardware/thruster_cmd_echo --full-length
```

建议第一轮先 disarm，只检查 echo 中的 `received_thrust/applied_thrust/accepted/reject_flags`：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled false
```

打印某个模式但不发送：

```bash
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test forward --amplitude 0.2 --print-only
```

按 20Hz 发送 3 秒：

```bash
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test forward --amplitude 0.2 --rate 20 --duration 3
```

可用模式：

| mode | Unity canonical 输出 |
|---|---|
| `forward` | `[0, 0, 0, 0, +a, +a, -a, -a]` |
| `backward` | `[0, 0, 0, 0, -a, -a, +a, +a]` |
| `turn_left` | `[0, 0, 0, 0, +t, +t, +t, +t]` |
| `turn_right` | `[0, 0, 0, 0, -t, -t, -t, -t]` |
| `up` | `[+a, +a, +a, +a, 0, 0, 0, 0]` |
| `down` | `[-a, -a, -a, -a, 0, 0, 0, 0]` |
| `stop` | `[0, 0, 0, 0, 0, 0, 0, 0]` |
| `index` | 只点动一个 Unity canonical index |

其中 `a = --amplitude`，`t = clamp(--amplitude, -turn_limit, +turn_limit)`。默认 `--turn-limit 0.1`，和 Unity heuristic 里的转向限幅一致。

示例：

```bash
# 前进
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test forward --amplitude 0.2

# 后退
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test backward --amplitude 0.2

# 左转 / 右转
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test turn_left --amplitude 0.1
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test turn_right --amplitude 0.1

# 上浮 / 下潜
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test up --amplitude 0.15
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test down --amplitude 0.15

# 只点动 canonical index 7，即 H_LB
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test index --index 7 --amplitude 0.15
```

确认 echo 和物理响应都正确后，再 arm 小幅测试：

```bash
./scripts/run_ros2_uv.sh ros2 param set /hardware_bridge enabled true
./scripts/run_ros2_uv.sh ros2 run finsrov_hardware_bridge send_thruster_test forward --amplitude 0.15 --duration 2
```

注意：`forward/backward/turn_left/turn_right` 的名字沿用 Unity heuristic 中正负输入的语义。实船实际表现如果相反，先不要改控制器算法，优先根据 echo 和物理电机响应判断是 `motor_order` 错、`motor_signs` 错，还是整体正方向定义需要调整。

## 持久化修改

运行时 `ros2 param set` 只影响当前运行的 bridge。确认现场映射后，把最终值写回：

```text
ros2_ws/src/finsrov_hardware_bridge/config/finsrov_hardware_bridge.yaml
```

然后重新 build 让 install 配置同步：

```bash
cd ros2_ws
./scripts/colcon_build_uv.sh --packages-select finsrov_hardware_bridge
```

重启 bridge 后再次检查：

```bash
./scripts/run_ros2_uv.sh ros2 param get /hardware_bridge motor_order
./scripts/run_ros2_uv.sh ros2 param get /hardware_bridge motor_signs
```
