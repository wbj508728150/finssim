# FinsROV 感知节点与 GUI 使用说明

这个包负责固定俯视相机采图、AprilTag 检测，以及现场调试 GUI。GUI 不直接做控制算法，它通过 ROS topic 控制 `camera_capture` 节点使用哪个相机、是否发布图像，并实时显示相机和 AprilTag 状态。

## 启动方式

实船实时链路推荐使用新的 C++ AprilTag 3 节点：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag.launch.py
```

红外相机配置：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag_ir.launch.py
```

这个 native 节点在 C++ 中直接完成：

```text
相机读取 -> AprilTag 3 检测 -> 发布 /finsrov/vision/status 和 /finsrov/vision/pose_xy
```

它不会发布高频 `/finsrov/camera/image_raw`。GUI 只订阅低频 JPEG 调试图：

```text
/finsrov/camera/debug/compressed
```

所以 GUI 打开与否不会进入实时检测主路径。

启动监视 GUI：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
```

Python 一体化节点仍保留，适合调试、对比和不方便使用 native 节点时回退。它在同一个 Python 进程内完成：

```text
相机读取 -> AprilTag 检测 -> 发布 /finsrov/vision/status 和 /finsrov/vision/pose_xy -> GUI 显示
```

它不会发布 `/finsrov/camera/image_raw`，避免 Python ROS2 大图像消息传输造成低帧率。

启动 RGB Python 一体化感知节点，默认自带 GUI：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception direct_perception.launch.py
```

Python 后台运行，不启动 GUI：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception direct_perception.launch.py no_gui:=true
```

也可以直接运行 Python 节点：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception direct_perception --no-gui --ros-args \
  --params-file src/finsrov_perception/config/direct_perception.yaml
```

Python 红外一体化感知节点：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception direct_perception_ir.launch.py
```

旧的拆分链路仍可用于调试 raw image topic：

先启动感知链路：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception.launch.py
```

再启动 GUI：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
```

如果使用已经标定过的红外相机参数，启动红外专用 launch：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception_ir.launch.py
```

红外 launch 默认使用：

```text
config/camera_ir.yaml
config/apriltag_tracker_ir.yaml
calibration/ir_apriltag_camera.yaml
```

## 当前相机选择

当前机器上通常会看到两个可采集设备：

```text
/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 -> /dev/video2
/dev/v4l/by-id/usb-Generic_LRCP_USB3.0__U_200901010001-video-index0 -> /dev/video0
```

其中：

```text
/dev/video2: 普通 USB Camera
/dev/video0: LRCP USB3.0 红外相机，可能显示黑画面
```

GUI 里建议优先选择稳定路径：

```text
/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0
```

## GUI 控制项

GUI 右侧上方 `Camera Control` 区域会控制 `/finsrov/camera/control`。

| 控制项              | 作用                                                                                                  |
| ------------------- | ----------------------------------------------------------------------------------------------------- |
| 相机下拉框          | 选择要打开的 V4L2 相机设备。GUI 会过滤 `/dev/video1`、`/dev/video3` 这类 metadata 设备。          |
| `Refresh`         | 重新扫描当前连接的相机。插拔 USB 相机后点这个按钮。                                                   |
| `W`               | 设置图像宽度，默认 `1280`。                                                                         |
| `H`               | 设置图像高度，默认 `720`。                                                                          |
| `FPS`             | 设置采集帧率，默认 `60.0`。                                                                         |
| `FourCC`          | 设置视频格式，默认 `MJPG`。                                                                         |
| `Open / Apply`    | 把当前 GUI 设置发送给 `camera_capture`，节点会释放旧相机并打开新相机。                              |
| `Stop Publishing` | 发送 `enabled=false`，释放相机并停止发布图像/调试图，但不会关闭 ROS 节点或终端。 |

## GUI 监视参数

GUI 右侧会显示三类信息：相机状态、AprilTag 状态、位姿状态。

### Camera

这些数据来自 `/finsrov/camera/status`，可由 `camera_capture`、Python 一体化节点或 C++ native 节点发布。

| 字段        | 含义                                                                                                |
| ----------- | --------------------------------------------------------------------------------------------------- |
| `control` | GUI 控制相机节点使用的 topic，默认 `/finsrov/camera/control`。                                    |
| `status`  | 相机状态 topic，默认 `/finsrov/camera/status`。                                                   |
| `age`     | 距离最近一次相机状态消息的时间。持续变大说明 `camera_capture` 没有运行或状态没有发布。            |
| `count`   | GUI 收到的相机状态消息数量。                                                                        |
| `enabled` | 相机节点是否允许采集和发布图像。`false` 表示已停止发布。                                          |
| `opened`  | OpenCV 是否成功打开当前相机。`true` 才说明相机句柄已打开。                                        |
| `device`  | 当前相机设备路径。                                                                                  |
| `size`    | 当前请求的图像宽高。                                                                                |
| `fps`     | 当前请求的采集帧率。                                                                                |
| `fourcc`  | 当前请求的视频格式，例如 `MJPG`。                                                                 |
| `actual`  | OpenCV 打开相机后读回来的实际宽高、FPS、FourCC。注意，请求 `60fps` 不代表相机实际会给 `60fps`。 |
| `frames`  | 相机节点已采集的图像帧数。native 链路下它不是 `/image_raw` 发布帧数。                            |
| `pub hz`  | 相机采集频率估计值。native 链路下它表示采集 Hz，不表示 ROS 大图传输 Hz。                         |
| `gui hz`  | GUI 实际收到并处理的调试图频率。native 链路下由 `debug_image_rate_hz` 控制，通常只有 5Hz 左右。 |
| `mean`    | 最近一帧图像的像素均值。接近 `0` 通常表示黑屏或镜头被遮挡。                                       |
| `min/max` | 最近一帧图像的最小/最大像素值。黑屏通常会表现为 `min=0` 且 `max` 很低。                         |
| `error`   | 相机打开或读取失败时的错误信息。正常时为空字符串。                                                  |

判断相机是否真的正常打开，优先看：

```text
enabled=true
opened=true
frames 持续增加
mean 不是接近 0
GUI 左侧有实时画面
```

### Topics / Counters / Age

这些是 GUI 自己统计的订阅状态。

| 字段           | 含义                                                                |
| -------------- | ------------------------------------------------------------------- |
| `image`      | 旧 raw 图像 topic，默认 `/finsrov/camera/image_raw`。native 实时链路不使用它。 |
| `debug`      | native 调试图 topic，默认 `/finsrov/camera/debug/compressed`。    |
| `pose`       | AprilTag 映射后的二维位姿 topic，默认 `/finsrov/vision/pose_xy`。 |
| `pnp`        | native PnP 多 tag topic，默认 `/finsrov/vision/tag_poses_3d_camera`。 |
| `status`     | AprilTag 检测状态 topic，默认 `/finsrov/vision/status`。          |
| `fusion`     | 状态融合状态 topic，默认 `/finsrov/state/status`。                |
| `images`     | GUI 收到的图像消息数量。                                            |
| `poses`      | GUI 收到的 `/finsrov/vision/pose_xy` 消息数量。                   |
| `pnp`        | GUI 收到的 PnP 多 tag 消息数量。                                   |
| `status`     | GUI 收到的 `/finsrov/vision/status` 消息数量。                    |
| `fusion`     | GUI 收到的 `/finsrov/state/status` 消息数量。                     |
| `image age`  | 距离最近一帧图像的时间。                                            |
| `pose age`   | 距离最近一次位姿消息的时间。                                        |
| `pnp age`    | 距离最近一次 PnP 多 tag 消息的时间。                                |
| `status age` | 距离最近一次 AprilTag 状态消息的时间。                              |
| `fusion age` | 距离最近一次状态融合状态消息的时间。                                  |

如果相机节点正常，`image age` 应该维持在很小的值。如果 AprilTag 没识别到，`images` 仍会增加，但 `poses` 可能不增加。

`images` 是 GUI 从启动到当前累计收到的显示图像消息数，不是瞬时帧率。native 链路下它累计的是 `/finsrov/camera/debug/compressed` 的低频 JPEG，不是采集到的原始相机帧。括号里的 `Hz` 才是 GUI 估算的实时接收频率。

### Detection

这些数据来自 `/finsrov/vision/status`，可由 `apriltag_tracker`、Python 一体化节点或 C++ native 节点发布。

| 字段         | 含义                                                         |
| ------------ | ------------------------------------------------------------ |
| `detected` | 当前是否检测到目标 AprilTag。                                |
| `tag_id`   | 当前检测到或选中的 AprilTag ID。                             |
| `family`   | 当前帧实际选中的 AprilTag 字典。红外配置会自动尝试多个 family，并选择检测数量最多的结果。 |
| `ids`      | 当前帧检测到的所有 tag id。                                  |
| `targets`  | 当前配置允许用于定位的目标 tag id。                          |
| `pixel`    | tag 中心点在图像中的像素坐标 `[u, v]`。                    |
| `world`    | 通过 `pool_homography.yaml` 映射后的世界坐标和 debug yaw。 |

native C++ 节点会在调试图中标注当前 AprilTag family 下通过 hamming 过滤的所有 tag。颜色语义固定为：

```text
绿色: tag_id 命中 target_tag_ids / target_tag_id，会进入定位和状态融合候选
黄色: 检测到了，但不是 target，只用于现场确认和调试
```

每个 tag 只显示简短标签：

```text
id=<tag_id> err=<reprojection_error_px> z=<camera_z>
```

GUI 右侧有固定排序的多 tag 表格，按 `tag_id` 升序显示：

| 列 | 含义 |
| --- | --- |
| `ID` | AprilTag ID。 |
| `Age` | 距离最近一次收到该 tag PnP 的时间。 |
| `Margin` | AprilTag 检测置信度。 |
| `Err` | PnP 重投影误差，单位 px。 |
| `Cam X/Y/Z` | tag 在相机坐标系下的位置，单位 m。 |
| `Target` | 是否命中 native 节点配置的目标 tag。 |
| `Used` | 当前 `state_fusion` 是否使用了这个 tag。 |
| `State` | `live` 或 `stale`。短时间丢失时保留为 `stale`，避免表格行快速跳动。 |

状态融合摘要来自 `/finsrov/state/status`：

```text
used_tag_ids
reject_reason
vision_fresh / imu_fresh / depth_fresh
```

这用于区分“perception 检测到了 tag”和“EKF 实际接受了 tag”。

### Pose XY

这些数据来自 `/finsrov/vision/pose_xy`。

| 字段      | 含义                                |
| --------- | ----------------------------------- |
| `x`     | 水池世界系下的 `x` 位置，单位 m。 |
| `y`     | 水池世界系下的 `y` 位置，单位 m。 |
| `cov_x` | `x` 方向协方差。                  |
| `cov_y` | `y` 方向协方差。                  |

注意：`/finsrov/vision/pose_xy` 只提供视觉测得的平面位置。深度来自硬件水压计，最终由 `finsrov_state_estimation` 融合后发布到 `/finsrov/pose`。

## 命令行等价操作

切换到普通 USB Camera：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/camera/control std_msgs/msg/String \
  "{data: '{\"device\":\"/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0\",\"width\":1280,\"height\":720,\"fps\":60.0,\"fourcc\":\"MJPG\",\"enabled\":true}'}"
```

停止相机发布但不退出节点：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic pub --once /finsrov/camera/control std_msgs/msg/String \
  "{data: '{\"enabled\":false}'}"
```

查看相机状态：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/camera/status
```

查看图像发布频率：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic hz /finsrov/camera/image_raw
```

查看 AprilTag 检测状态：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/status
```

查看视觉二维位置：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_xy
```

## AprilTag 识别调整和标定

如果使用 C++ native 节点，AprilTag 检测参数主要在这里调整：

```text
ros2_ws/src/finsrov_perception_native/config/direct_apriltag_rgb.yaml
ros2_ws/src/finsrov_perception_native/config/direct_apriltag_ir.yaml
```

关键 native 参数：

| 参数 | 作用 |
| --- | --- |
| `family` / `tag_families` | AprilTag 3 family。实时链路建议只启用实际使用的 family。 |
| `target_tag_ids` | 目标 tag id 列表。`[-1]` 表示不筛选；红外默认 `[2, 3, 4]`。 |
| `camera_calibration_file` | 相机内参和畸变参数。native C++ 会用它做 `solvePnP`。 |
| `marker_length_m` | AprilTag 编码区域边长，单位 m。native C++ 会用它做 `solvePnP`。 |
| `publish_pnp_pose` | 是否发布 `/finsrov/vision/pose_3d_camera`。 |
| `pnp_pose_topic` | AprilTag 在相机坐标系下的 3D 位姿 topic。 |
| `pnp_array_topic` | 多 AprilTag PnP topic，默认 `/finsrov/vision/tag_poses_3d_camera`。 |
| `pnp_frame_id` | PnP 输出坐标系，RGB 默认 `finsrov_overhead_camera`，红外默认 `finsrov_overhead_ir_camera`。 |
| `nthreads` | AprilTag 3 内部检测线程数。 |
| `quad_decimate` | 检测降采样倍率，越大越快但远处/小 tag 更容易漏检。 |
| `quad_sigma` | 输入图像平滑。一般保持 `0.0`。 |
| `refine_edges` | 是否细化边缘。通常保持 `true`。 |
| `decode_sharpening` | 解码锐化参数。默认 `0.25`。 |
| `debug_image_enabled` | 是否发布低频 JPEG 调试图。 |
| `debug_image_rate_hz` | GUI 调试图发布频率，不影响相机采集频率。 |
| `debug_image_width` | GUI 调试图缩放宽度。 |

如果使用 Python 拆分链路，AprilTag 检测参数在这里调整：

```text
ros2_ws/src/finsrov_perception/config/apriltag_tracker.yaml
```

红外相机的 AprilTag 配置在：

```text
ros2_ws/src/finsrov_perception/config/apriltag_tracker_ir.yaml
```

关键参数：

| 参数 | 作用 |
| --- | --- |
| `image_topic` | 输入图像 topic，默认 `/finsrov/camera/image_raw`。 |
| `pose_topic` | 输出视觉二维位置 topic，默认 `/finsrov/vision/pose_xy`。 |
| `status_topic` | 输出检测状态 topic，默认 `/finsrov/vision/status`。 |
| `tag_family` | AprilTag 字典类型，当前是 `DICT_APRILTAG_36H11`。实际打印的 tag 字典必须和这里一致。 |
| `tag_families` | 可选的多个 AprilTag 字典。配置后 tracker 会逐个尝试，并选择检测数量最多的 family。 |
| `target_tag_id` | 指定识别哪个 tag。`-1` 表示检测到哪个就用哪个；实船建议改成潜器上贴的固定 tag ID。 |
| `target_tag_ids` | 可选的多个目标 tag id。红外旧标定使用 `[2, 3, 4]`。 |
| `marker_length_m` | tag 边长，红外旧标定为 `0.098m`。 |
| `camera_calibration_file` | 相机内参、畸变和旧多 tag PnP 外参归档文件。红外配置使用 `ir_apriltag_camera.yaml`。 |
| `homography_file` | 像素坐标到水池世界坐标的单应性标定文件。 |
| `max_detection_age_sec` | 状态新鲜度阈值，目前主要用于状态显示。 |
| `covariance_xy` | 发布 `/finsrov/vision/pose_xy` 时填入的 `x/y` 协方差。 |
| `publish_debug_status` | 是否发布 JSON 调试状态。GUI 依赖这个状态显示 tag 信息。 |
| `corner_refinement_method` | 角点细化方法。红外旧标定使用 `CORNER_REFINE_SUBPIX`。 |

红外配置移植自旧 C++ 工程：

```text
/home/fins/UnderwaterSim/Code/ApriltagPose/write_bot_pose.cpp
/home/fins/UnderwaterSim/Code/ApriltagPose/pose.json
```

已移植的旧参数：

```text
相机分辨率: 2560x1440
相机矩阵:
  fx = 1133.601568364087
  skew = -0.744532833265443
  cx = 1372.239661307784
  fy = 1132.798445477066
  cy = 681.4712328352829
畸变: [-0.012542313742548, 0.028249637903642, 0, 0, -0.077709834004884]
tag 边长: 0.098 m
目标 tag ids: [2, 3, 4]
corner refinement: CORNER_REFINE_SUBPIX
```

这些参数保存在：

```text
ros2_ws/src/finsrov_perception/calibration/ir_apriltag_camera.yaml
```

注意：C++ native 节点会同时发布单个最佳 AprilTag 和多 AprilTag 的 PnP 结果：

```text
/finsrov/vision/pose_3d_camera
/finsrov/vision/tag_poses_3d_camera
```

其中 `position.z` 是 tag 到相机的光轴方向距离，不是水压计意义上的水深。`state_fusion` 使用 `/finsrov/vision/tag_poses_3d_camera`、相机外参和 `T_tag_body` 把多 tag PnP 转成 ROV 位姿候选，再和水压计/IMU 融合。Python tracker 仍然主要是“tag 像素中心 + homography”的二维平面定位。

位置矫正主要改这里：

```text
ros2_ws/src/finsrov_perception/calibration/pool_homography.yaml
```

这个文件里的两组点必须一一对应：

```yaml
image_points:
  - [u0, v0]
  - [u1, v1]
  - [u2, v2]
  - [u3, v3]
world_points:
  - [x0, y0]
  - [x1, y1]
  - [x2, y2]
  - [x3, y3]
```

含义：

```text
image_points: 相机画面里的像素坐标，单位 pixel
world_points: 水池世界坐标，单位 m
```

标定流程建议：

1. [ ] 在水池平面选至少 4 个容易量到真实坐标的点，最好覆盖相机视野四角。
2. [ ] 把 AprilTag 或明显标记放到这些点上，从 GUI 的 `Detection pixel` 读取像素中心 `[u, v]`。
3. [ ] 用卷尺或水池坐标记录对应真实 `[x, y]`。
4. [ ] 把像素点填入 `image_points`，真实坐标填入 `world_points`。
5. [ ] 重启 `apriltag_tracker` 或整个 `perception.launch.py`。
6. [ ] 再把 tag 放到几个不参与标定的位置，检查 GUI 里的 `world` 和 `/finsrov/vision/pose_xy` 是否接近真实坐标。

如果 `pixel` 很稳定但 `world` 偏差大，问题通常在 `pool_homography.yaml`。如果 `pixel` 本身跳动大，先处理光照、曝光、tag 清晰度、分辨率和相机安装稳定性。

## 常见现象

### GUI 是黑的

优先看 `Camera` 区域：

```text
opened=true 但 mean 接近 0
```

这种情况通常是选到了红外相机，或者当前光照/曝光导致画面黑。切换到普通 USB Camera。

如果是：

```text
opened=false
error=failed to open camera ...
```

说明相机设备路径不对、相机被其他进程占用，或者 USB 设备没有正常枚举。

### 图像有了，但是没有识别到 tag

检查：

```text
detected=false
images 持续增加
poses 不增加
```

这种情况说明相机链路正常，问题在 tag 是否入镜、tag ID 是否匹配、图像是否清晰、或者 `apriltag_tracker.yaml` 里的 `target_tag_id` 设置。

### tag 识别到了，但位置不对

检查 `pool_homography.yaml`。当前视觉位置依赖俯视相机的单应性标定：

```text
calibration/pool_homography.yaml
```

如果标定点不准确，`pixel` 会正常，但 `world` 和 `/finsrov/vision/pose_xy` 会偏。
