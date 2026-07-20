# RGB 相机与 AprilTag 标定说明

本文说明 `finsrov_perception` 中 RGB 相机参数、相机标定、AprilTag 检测参数和 AprilTag 位置标定流程。

## 0. 标定脚本目录组织

标定脚本放在 ROS2 包内：

```text
ros2_ws/src/finsrov_perception/finsrov_perception/calibration_tools/
```

当前脚本：

| 可执行入口 | Python 文件 | 用途 |
| --- | --- | --- |
| `capture_chessboard_images` | `capture_chessboard_images.py` | 从相机采集棋盘格图片。 |
| `calibrate_camera_chessboard` | `calibrate_camera_chessboard.py` | 用棋盘格图片求相机内参和畸变。 |
| `scan_fiducial_tags` | `scan_fiducial_tags.py` | 扫描当前画面，尝试多个 ArUco/AprilTag 字典，识别 tag family 和 id。 |
| `collect_homography_points` | `collect_homography_points.py` | 检测 AprilTag 中心，采集像素点和水池世界坐标，生成 homography YAML。 |
| `evaluate_homography_yaml` | `evaluate_homography_yaml.py` | 读取 homography YAML，打印点覆盖范围、拟合误差和留一验证误差。 |

推荐输出位置：

```text
ros2_ws/src/finsrov_perception/calibration/rgb_camera.yaml
ros2_ws/src/finsrov_perception/calibration/pool_homography.yaml
```

这些脚本通过 `setup.py` 注册为 ROS2 可执行入口，构建后使用：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception <入口名> --help
```

## 1. RGB 相机当前参数

RGB 相机默认配置文件：

```text
config/camera.yaml
```

当前参数：

```yaml
device: /dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0
width: 1280
height: 720
fps: 60.0
fourcc: MJPG
frame_id: finsrov_overhead_camera
image_topic: /finsrov/camera/image_raw
control_topic: /finsrov/camera/control
status_topic: /finsrov/camera/status
enabled: true
reopen_interval_sec: 1.0
status_rate_hz: 1.0
log_every_n: 120
```

字段含义：

| 参数 | 含义 |
| --- | --- |
| `device` | V4L2 相机设备路径。建议使用 `/dev/v4l/by-id/...`，比 `/dev/video2` 更稳定。 |
| `width` / `height` | 请求的图像分辨率。 |
| `fps` | 请求的采集帧率。注意这是请求值，不保证相机实际接受。 |
| `fourcc` | 视频格式。RGB 相机建议使用 `MJPG`，不要优先用 `YUYV`。 |
| `frame_id` | ROS 图像消息的坐标系名字。 |
| `image_topic` | 发布原始图像的 topic。 |
| `control_topic` | GUI 或命令行切换相机参数的控制 topic。 |
| `status_topic` | 相机状态 topic。 |
| `enabled` | 是否启动后立即采集并发布图像。 |
| `reopen_interval_sec` | 打开失败后重试间隔。 |
| `status_rate_hz` | 相机状态发布频率。 |
| `log_every_n` | 每发布多少帧打印一次日志。 |

当前机器上 RGB 相机通常是：

```text
/dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 -> /dev/video2
```

当前查询到的 RGB 相机能力：

```text
MJPG:
  2592x1944: 30/25/20/15/10/5 fps
  2560x1440: 30/25/20/15/10/5 fps
  2048x1536: 30/25/20/15/10/5 fps
  1920x1080: 30/25/20/15/10/5 fps
  1600x1200: 30/25/20/15/10/5 fps
  1280x720:  30/25/20/15/10/5 fps
  1024x768:  30/25/20/15/10/5 fps
  800x600:   30/25/20/15/10/5 fps
  640x480:   30/25/20/15/10/5 fps

YUYV:
  高分辨率帧率明显更低；1280x720 只有约 5 fps，640x480 才能到 30 fps。
```

结论：

```text
RGB 相机在 1280x720 + MJPG 下最高通常是 30 fps，不是 60 fps。
```

虽然 `camera.yaml` 中 `fps` 当前写的是 `60.0`，但实际打开后要看 GUI 的：

```text
Camera -> actual
Camera -> pub hz
Camera -> gui hz
```

## 2. RGB 相机内参标定

相机内参标定用于得到：

```text
camera_matrix: fx, fy, cx, cy, skew
distortion_coefficients: k1, k2, p1, p2, k3
image_width, image_height
```

如果只做俯视平面 `x/y` 定位，当前 homography 流程不强制需要内参；但如果后续要做完整 PnP、真实尺寸姿态估计、畸变校正，必须标定 RGB 相机内参。

### 2.1 固定采集参数

先确定实船运行时使用的分辨率和 FourCC，例如：

```text
1280x720 MJPG 30 fps
```

标定时必须使用和实船运行时一致或可明确缩放的分辨率。不要用 `640x480` 标定后直接套到 `1280x720`，除非同步缩放内参。

启动 RGB 相机：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception.launch.py
```

查看实际参数：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/camera/status --once --full-length
```

确认：

```text
opened=true
actual_width=1280
actual_height=720
actual_fourcc=MJPG
publish_fps 接近目标帧率
```

### 2.2 采集棋盘格图片

准备棋盘格标定板，要求：

```text
棋盘格内角点数量已知，例如 9x6
单格边长已知，例如 0.025 m
```

采集建议：

1. 固定相机焦距、曝光、分辨率和 FourCC。
2. 采集 20 到 40 张不同姿态的棋盘格图片。
3. 棋盘格覆盖画面中心、四角、边缘。
4. 有近有远，有轻微旋转和倾斜。
5. 避免运动模糊、反光、过曝、欠曝。

可以从 `/finsrov/camera/image_raw` 保存图像，或者用 OpenCV 直接从相机采集。保存图像时不要压缩成会明显损伤角点的格式。

本包提供了直接用 OpenCV 从相机采集棋盘格图片的脚本：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception capture_chessboard_images \
  --device /dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --fourcc MJPG \
  --pattern-cols 9 \
  --pattern-rows 6 \
  --max-images 40 \
  --output-dir calibration_images/rgb_chessboard_1280x720
```

窗口快捷键：

```text
space 或 c: 保存当前帧
q 或 esc: 退出
```

如果加上 `--auto`，脚本会在检测到棋盘格时按最小时间间隔自动保存：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception capture_chessboard_images \
  --device /dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --fourcc MJPG \
  --pattern-cols 9 \
  --pattern-rows 6 \
  --max-images 40 \
  --auto \
  --output-dir calibration_images/rgb_chessboard_1280x720
```

### 2.3 用 OpenCV 标定

用 OpenCV 标定时调用：

```text
cv2.findChessboardCorners
cv2.cornerSubPix
cv2.calibrateCamera
```

本包对应脚本：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception calibrate_camera_chessboard \
  --images "calibration_images/rgb_chessboard_1280x720/*.png" \
  --pattern-cols 17 \
  --pattern-rows 17 \
  --square-size 0.05 \
  --camera-name finsrov_overhead_rgb_camera \
  --output src/finsrov_perception/calibration/rgb_camera.yaml \
  --preview-dir calibration_images/rgb_chessboard_1280x720_preview
```

注意：

```text
--pattern-cols / --pattern-rows 是棋盘格内角点数量，不是格子数量。
--square-size 单位是 m。
默认假设 USB 相机像素是方形像素，并固定 fx/fy 比例。
```

如果确实需要让 `fx` 和 `fy` 独立估计，可以加：

```bash
--free-aspect-ratio
```

但普通 USB 相机通常不建议这样做。对于棋盘姿态变化不够、距离变化不够的数据集，自由估计 `fx/fy` 很容易过拟合出很大的焦距和畸变，即使重投影误差仍然很低。标定脚本会额外输出：

```text
estimated FOV
dataset quality
camera matrix fx/fy/cx/cy
```

如果看到 `fx/fy` 差别很大，或者畸变参数非常夸张，优先重新采集棋盘图，或者使用默认固定 aspect ratio 的结果。

标定输出建议保存为：

```text
calibration/rgb_camera.yaml
```

推荐格式：

```yaml
camera_name: finsrov_overhead_rgb_camera
image_width: 1280
image_height: 720
camera_matrix:
  rows: 3
  cols: 3
  data: [fx, skew, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
distortion_model: plumb_bob
distortion_coefficients:
  rows: 1
  cols: 5
  data: [k1, k2, p1, p2, k3]
reprojection_error_px: 0.0
```

标定质量判断：

```text
平均重投影误差 < 0.5 px: 通常很好
0.5 px 到 1.0 px: 通常可用
> 1.0 px: 建议重新采集或检查棋盘格尺寸/角点数量
```

## 3. AprilTag 检测参数

### 3.1 先确认板子的 family 和 id

不要先猜 `tag_family`。第一步应当用扫描脚本确认板子到底属于哪个字典、id 是多少：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception scan_fiducial_tags \
  --device /dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --fourcc MJPG
```

如果使用红外相机：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception scan_fiducial_tags \
  --device /dev/v4l/by-id/usb-Generic_LRCP_USB3.0__U_200901010001-video-index0 \
  --width 2560 \
  --height 1440 \
  --fps 25 \
  --fourcc MJPG
```

输出示例：

```text
detected: DICT_APRILTAG_36H11: ids=[3]
```

这说明配置中应使用：

```yaml
tag_family: DICT_APRILTAG_36H11
target_tag_id: 3
```

如果扫描脚本也检测不到，先检查：

```text
tag 是否完整入镜
tag 是否过小或模糊
相机是否对焦
曝光是否过暗/过曝
打印是否缺少白边
当前相机是不是红外相机导致 RGB 打印对比度不够
```

### 3.2 配置 tracker

默认 AprilTag 配置：

```text
config/apriltag_tracker.yaml
```

红外旧标定配置：

```text
config/apriltag_tracker_ir.yaml
```

关键参数：

| 参数 | 含义 |
| --- | --- |
| `tag_family` | 单个 AprilTag 字典，例如 `DICT_APRILTAG_36H11`。 |
| `tag_families` | 多个候选字典。配置后会逐个检测，选择检测数量最多的 family。 |
| `target_tag_id` | 单个目标 tag id。`-1` 表示不限制。 |
| `target_tag_ids` | 多个目标 tag id。红外旧配置使用 `[2, 3, 4]`。 |
| `marker_length_m` | tag 黑白编码区域的边长，单位 m。PnP 需要它；当前 2D homography 状态也会显示它。 |
| `camera_calibration_file` | 相机内参/畸变文件。PnP 需要它。 |
| `homography_file` | 像素到水池世界 `x/y` 的单应性文件。当前 `/finsrov/vision/pose_xy` 主要依赖它。 |
| `corner_refinement_method` | 角点细化方法。可选 `CORNER_REFINE_NONE`、`CORNER_REFINE_SUBPIX`、`CORNER_REFINE_CONTOUR`、`CORNER_REFINE_APRILTAG`。 |
| `covariance_xy` | 发布视觉平面位置时的 `x/y` 协方差。 |

RGB 相机建议第一版使用：

```yaml
tag_family: DICT_APRILTAG_36H11
target_tag_id: <潜器上的固定 tag id>
marker_length_m: <实测 tag 边长>
corner_refinement_method: CORNER_REFINE_APRILTAG
```

如果不确定 tag family，可以临时使用多 family：

```yaml
tag_families:
  - DICT_APRILTAG_16H5
  - DICT_APRILTAG_25H9
  - DICT_APRILTAG_36H10
  - DICT_APRILTAG_36H11
```

现场稳定后建议只保留实际使用的 family，这样速度更快。

## 4. AprilTag 位置标定：Homography

当前 `apriltag_tracker` 发布 `/finsrov/vision/pose_xy` 的方式是：

```text
检测 tag 中心像素 [u, v]
通过 pool_homography.yaml 映射到水池世界坐标 [x, y]
```

这个流程适合固定俯视相机 + 水面/水池平面近似固定的场景。

标定文件：

```text
calibration/pool_homography.yaml
```

格式：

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

要求：

```text
image_points 和 world_points 必须一一对应
至少 4 对点
点位最好覆盖整个工作区域
world_points 单位是 m
```

### 4.1 标定步骤

1. 固定相机位置、角度、焦距和分辨率。
2. 在水池平面选 4 个以上真实坐标已知的位置。
3. 把 AprilTag 中心依次放到这些位置。
4. 打开 GUI：

   ```bash
   cd ros2_ws
   ./scripts/run_ros2_uv.sh ros2 run finsrov_perception perception_monitor
   ```

5. 对每个点记录 GUI 中：

   ```text
   Detection -> pixel
   ```

6. 同时记录该点真实水池坐标：

   ```text
   [x_m, y_m]
   ```

7. 填入 `pool_homography.yaml`。
8. 重启 tracker：

   ```bash
   cd ros2_ws
   ./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception.launch.py
   ```

9. 用没有参与标定的点验证误差。

也可以用脚本直接采集 AprilTag 中心点并生成 `pool_homography.yaml`：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception collect_homography_points \
  --device /dev/v4l/by-id/usb-DSJ_USB_Camera_200901010001-video-index0 \
  --width 1280 \
  --height 720 \
  --fps 30 \
  --fourcc MJPG \
  --tag-family DICT_APRILTAG_36H11 \
  --target-tag-id <潜器上的 tag id> \
  --output src/finsrov_perception/calibration/pool_homography.yaml
```

窗口快捷键：

```text
c: 记录当前检测到的 tag 中心。终端会提示输入该点真实世界坐标 x y，单位 m。
u: 删除上一组点。
s: 保存当前标定文件。
q 或 esc: 退出。若点数不少于 4，退出时会自动保存。
```

采集时建议至少 4 个点，实际最好 6 到 12 个点，覆盖相机视野和潜器工作区域。

检查当前 homography 点质量：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 run finsrov_perception evaluate_homography_yaml \
  src/finsrov_perception/calibration/pool_homography.yaml
```

注意：如果只有 4 个点，homography 会精确穿过这 4 个点，因此拟合误差可能接近 0，但这不代表未参与标定的位置也准确。建议采集 6 到 12 个点，再看 `Leave-one-out validation` 的误差。

### 4.2 验证标准

查看：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/status
./scripts/run_ros2_uv.sh ros2 topic echo /finsrov/vision/pose_xy
```

判断：

```text
pixel 稳定，world 不准: homography 标定点或坐标系定义有问题
pixel 自己跳动: 图像质量、曝光、tag 尺寸、tag 清晰度或检测参数有问题
单个区域准确，边缘误差大: 标定点覆盖范围不够，或相机畸变未处理
```

## 5. AprilTag 尺寸和打印要求

PnP 和尺度估计时，`marker_length_m` 必须是 tag 编码区域的边长，不是纸张外边框。

建议：

```text
tag 尺寸尽量大
黑白边缘清晰
贴附平整
防水保护层不要强反光
tag 平面和潜器刚体连接稳定
```

如果使用多个 tag：

```text
每个 tag 的 id 必须不同
测量每个 tag 相对潜器坐标系的位置和朝向
保存为 tag 到 robot 的外参矩阵
```

红外旧配置中的 tag 2/3/4 外参已经保存在：

```text
calibration/ir_apriltag_camera.yaml
```

## 6. RGB 与红外配置的关系

RGB 默认配置：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception.launch.py
```

红外旧标定配置：

```bash
cd ros2_ws
./scripts/run_ros2_uv.sh ros2 launch finsrov_perception perception_ir.launch.py
```

两者没有重写感知逻辑，只是使用不同的相机设备、分辨率和 AprilTag 参数。

当前二维位置输出仍然依赖：

```text
calibration/pool_homography.yaml
```

如果后续要使用 RGB 或红外相机做完整 6D 位姿，需要新增或启用 PnP 流程，输入包括：

```text
camera_matrix
distortion_coefficients
marker_length_m
tag_transforms_robot
检测到的 tag 角点像素坐标
```
