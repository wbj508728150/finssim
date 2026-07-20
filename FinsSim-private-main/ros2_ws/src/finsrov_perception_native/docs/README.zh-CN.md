# finsrov_perception_native 使用说明

这个包提供实船推荐的高速视觉链路：

```text
V4L2 相机 -> C++ OpenCV VideoCapture -> AprilTag 3 C detector
          -> /finsrov/vision/pose_xy
          -> /finsrov/vision/pose_3d_camera
          -> /finsrov/vision/status
          -> /finsrov/camera/status
          -> /finsrov/camera/debug/compressed
```

它不发布高频 `/finsrov/camera/image_raw`，避免 ROS2 大图像序列化、Python 解码和 GUI 绘制拖慢检测。

## 启动

RGB 相机：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag.launch.py
```

红外相机：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception_native direct_apriltag_ir.launch.py
```

GUI 单独启动：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
```

GUI 订阅的是 `/finsrov/camera/debug/compressed`，默认 5Hz、640px 宽的 JPEG 调试图。检测主线程仍然直接处理相机原始帧，不需要等 GUI。

## 配置文件

```text
config/direct_apriltag_rgb.yaml
config/direct_apriltag_ir.yaml
```

常用参数：

| 参数 | 说明 |
| --- | --- |
| `device` | 相机路径。推荐使用 `/dev/v4l/by-id/...` 稳定路径；节点内部会解析到 `/dev/videoN` 打开。 |
| `width` / `height` / `fps` / `fourcc` | 请求的相机格式。实际值以 `/finsrov/camera/status` 为准。 |
| `family` | 单个 AprilTag family，例如 `tag25h9`、`tag36h11`。 |
| `tag_families` | 可选 family 列表。为了速度，实船应只保留实际打印的 family。 |
| `target_tag_ids` | 目标 tag id 列表。`[-1]` 表示任何 id 都可用于定位。 |
| `camera_calibration_file` | 相机内参和畸变参数。PnP 3D 位姿必须使用它。 |
| `marker_length_m` | AprilTag 编码区域边长，单位 m。PnP 3D 位姿必须使用它。 |
| `publish_pnp_pose` | 是否发布 `/finsrov/vision/pose_3d_camera`。 |
| `pnp_pose_topic` | PnP 3D 位姿输出 topic。 |
| `pnp_frame_id` | PnP 结果所在坐标系，默认是相机坐标系。 |
| `nthreads` | AprilTag 3 内部线程数。 |
| `quad_decimate` | 检测降采样倍率。增大可以提速，但小标签更容易漏检。 |
| `max_hamming` | 允许纠错 bit 数。越大误检风险越高。 |
| `homography_file` | tag 像素中心到水池世界 `x,y` 的单应性标定文件。 |
| `debug_image_rate_hz` | GUI 调试图发布频率，不等于检测频率。 |

## 2D 和 3D 输出的区别

当前 native 节点同时输出两种位置：

```text
/finsrov/vision/pose_xy
```

这是 tag 中心像素点经过 `pool_homography.yaml` 映射得到的水池平面 `x,y`。它适合固定俯视相机做平面定位。

```text
/finsrov/vision/pose_3d_camera
```

这是使用 `camera_calibration_file` 中的相机内参/畸变、`marker_length_m` 和 AprilTag 四个角点，通过 `cv::solvePnP` 得到的 tag 在相机坐标系下的 3D 位姿。`position.z` 是 tag 到相机的光轴方向距离，不是水压计意义上的水深。

检测状态 `/finsrov/vision/status` 中也会包含：

```text
pnp_valid
pnp_camera_xyz
pnp_camera_quat_xyzw
pnp_reprojection_error_px
pnp_marker_length_m
```

## GUI 图像方案

实时检测线程和 GUI 显示是分开的：

```text
capture thread:   只保留最新相机帧
detection thread: 处理最新帧，跳过积压旧帧
debug timer:      低频压缩一张带 overlay 的 JPEG 给 GUI
```

这样做的结果是：

```text
/finsrov/camera/status 中的 frame_count / publish_fps 代表相机采集情况
/finsrov/vision/status 中的 detection_fps 代表 AprilTag 检测情况
GUI 的 images Hz 代表调试 JPEG 接收频率
```

所以看到 GUI 只有 5Hz 是正常的，不代表检测只有 5Hz。

## 验证

查看可执行文件：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 pkg executables finsrov_perception_native
```

查看相机状态：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/camera/status --once --full-length
```

查看检测状态：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/status --once --full-length
```

查看视觉定位输出：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_xy
```

查看 AprilTag PnP 3D 输出：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_3d_camera
```

如果相机打不开，先查占用：

```bash
fuser -v /dev/video0 /dev/video1 /dev/video2 /dev/video3
```

同一个相机通常只能被一个采集进程独占。不要同时启动 Python `direct_perception` 和 native 节点去抢同一个 `/dev/videoN`。

## 依赖

该包依赖系统级库：

```text
OpenCV
yaml-cpp
AprilTag 3
pkg-config
```

当前机器已验证：

```bash
pkg-config --modversion apriltag
pkg-config --modversion opencv4
pkg-config --modversion yaml-cpp
```
