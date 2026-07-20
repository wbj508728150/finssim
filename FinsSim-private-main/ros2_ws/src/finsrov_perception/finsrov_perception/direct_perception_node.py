from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import deque

import cv2
import numpy as np
from PyQt6.QtWidgets import QApplication
import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.utilities import remove_ros_args
from std_msgs.msg import String

from .apriltag_tracker_node import TAG_DICTIONARIES, resolve_package_path
from .calibration import load_pixel_to_world_homography, pixel_to_world_xy
from .camera_capture_node import parse_bool
from .perception_monitor import PerceptionMonitor


class DirectPerceptionNode(Node):
    def __init__(self) -> None:
        super().__init__("direct_perception")

        self._device = str(self.declare_parameter("device", "/dev/video0").value)
        self._width = int(self.declare_parameter("width", 1280).value)
        self._height = int(self.declare_parameter("height", 720).value)
        self._fps = float(self.declare_parameter("fps", 30.0).value)
        self._fourcc = str(self.declare_parameter("fourcc", "MJPG").value)
        self._enabled = bool(self.declare_parameter("enabled", True).value)
        self._camera_frame_id = str(self.declare_parameter("camera_frame_id", "finsrov_overhead_camera").value)
        self.camera_control_topic = str(self.declare_parameter("control_topic", "/finsrov/camera/control").value)
        self.camera_status_topic = str(self.declare_parameter("camera_status_topic", "/finsrov/camera/status").value)
        self._reopen_interval_sec = float(self.declare_parameter("reopen_interval_sec", 1.0).value)
        self._status_rate_hz = float(self.declare_parameter("status_rate_hz", 1.0).value)

        self.pose_topic = str(self.declare_parameter("pose_topic", "/finsrov/vision/pose_xy").value)
        self.status_topic = str(self.declare_parameter("status_topic", "/finsrov/vision/status").value)
        self.image_topic = str(self.declare_parameter("image_topic", "<local camera frame>").value)
        self._pose_frame_id = str(self.declare_parameter("frame_id", "pool_world").value)
        self._tag_family = str(self.declare_parameter("tag_family", "DICT_APRILTAG_36H11").value)
        self._tag_families = [
            str(value)
            for value in self.declare_parameter("tag_families", [self._tag_family]).value
            if str(value)
        ]
        self._target_tag_id = int(self.declare_parameter("target_tag_id", -1).value)
        self._target_tag_ids = [int(value) for value in self.declare_parameter("target_tag_ids", [-1]).value]
        self._homography_file = str(self.declare_parameter("homography_file", "calibration/pool_homography.yaml").value)
        self._camera_calibration_file = str(self.declare_parameter("camera_calibration_file", "").value)
        self._max_detection_age_sec = float(self.declare_parameter("max_detection_age_sec", 0.2).value)
        self._covariance_xy = float(self.declare_parameter("covariance_xy", 0.0025).value)
        self._publish_debug_status = bool(self.declare_parameter("publish_debug_status", True).value)
        self._marker_length_m = float(self.declare_parameter("marker_length_m", 0.0).value)
        self._corner_refinement_method = str(
            self.declare_parameter("corner_refinement_method", "CORNER_REFINE_APRILTAG").value
        )
        self._corner_refinement_win_size = int(self.declare_parameter("corner_refinement_win_size", 5).value)
        self._corner_refinement_max_iterations = int(
            self.declare_parameter("corner_refinement_max_iterations", 30).value
        )
        self._corner_refinement_min_accuracy = float(
            self.declare_parameter("corner_refinement_min_accuracy", 0.05).value
        )

        if not self._tag_families:
            self._tag_families = [self._tag_family]
        for tag_family in self._tag_families:
            if tag_family not in TAG_DICTIONARIES:
                raise ValueError(f"unsupported tag_family {tag_family!r}")
        if self._target_tag_id >= 0 and self._target_tag_ids == [-1]:
            self._target_tag_ids = [self._target_tag_id]

        self._homography_path = resolve_package_path(self._homography_file)
        self._homography = load_pixel_to_world_homography(self._homography_path)
        self._camera_calibration_path = (
            resolve_package_path(self._camera_calibration_file) if self._camera_calibration_file else None
        )
        self._camera_calibration = self._load_camera_calibration(self._camera_calibration_path)
        self._detectors = self._create_detectors()

        self._pose_pub = self.create_publisher(PoseWithCovarianceStamped, self.pose_topic, 10)
        self._status_pub = self.create_publisher(String, self.status_topic, 10)
        self._camera_status_pub = self.create_publisher(String, self.camera_status_topic, 10)
        self.create_subscription(String, self.camera_control_topic, self._control_callback, 10)

        self.latest_bgr: np.ndarray | None = None
        self.latest_pose: PoseWithCovarianceStamped | None = None
        self.latest_status: dict = {}
        self.latest_camera_status: dict = {}
        self.image_count = 0
        self.pose_count = 0
        self.status_count = 0
        self.camera_status_count = 0
        self.last_image_time = 0.0
        self.last_pose_time = 0.0
        self.last_status_time = 0.0
        self.last_camera_status_time = 0.0
        self.image_times: deque[float] = deque(maxlen=240)
        self.pose_times: deque[float] = deque(maxlen=240)
        self.status_times: deque[float] = deque(maxlen=240)
        self.camera_status_times: deque[float] = deque(maxlen=120)

        self._capture = None
        self._last_open_attempt = -1e9
        self._last_error = ""
        self._last_frame_mean = None
        self._last_frame_min = None
        self._last_frame_max = None
        self._negotiated_width = None
        self._negotiated_height = None
        self._negotiated_fps = None
        self._negotiated_fourcc = ""
        self._last_status_time = self._now_sec()
        self._last_status_frame_count = 0
        self._publish_fps = 0.0
        self._detection_count = 0
        self._miss_count = 0

        self._capture_timer = self.create_timer(1.0 / max(self._fps, 1.0), self._capture_and_detect_once)
        self._status_timer = self.create_timer(1.0 / max(self._status_rate_hz, 0.1), self._publish_camera_status)

        self.get_logger().info(
            f"direct_perception started: device={self._device}, size={self._width}x{self._height}, "
            f"fps={self._fps}, pose_topic={self.pose_topic}, status_topic={self.status_topic}, "
            f"tag_families={self._tag_families}, target_tag_ids={self._target_tag_ids}, "
            f"image_raw_pub=<disabled>"
        )

    def destroy_node(self) -> bool:
        self._close_capture()
        return super().destroy_node()

    def send_camera_control(self, command: dict) -> None:
        self._apply_camera_control(command)

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _create_detectors(self):
        detectors = {}
        for tag_family in self._tag_families:
            dictionary = cv2.aruco.getPredefinedDictionary(TAG_DICTIONARIES[tag_family])
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = self._corner_refinement_constant(self._corner_refinement_method)
            params.cornerRefinementWinSize = self._corner_refinement_win_size
            params.cornerRefinementMaxIterations = self._corner_refinement_max_iterations
            params.cornerRefinementMinAccuracy = self._corner_refinement_min_accuracy
            detectors[tag_family] = cv2.aruco.ArucoDetector(dictionary, params)
        return detectors

    def _open_capture(self) -> bool:
        now = self._now_sec()
        if now - self._last_open_attempt < self._reopen_interval_sec:
            return False
        self._last_open_attempt = now
        self._close_capture()

        capture = cv2.VideoCapture(self._device, cv2.CAP_V4L2)
        if len(self._fourcc) >= 4:
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self._fourcc[:4]))
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self._width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self._height)
        capture.set(cv2.CAP_PROP_FPS, self._fps)
        if not capture.isOpened():
            self._last_error = f"failed to open camera {self._device}"
            self.get_logger().warn(self._last_error)
            self._capture = None
            return False

        self._capture = capture
        self._negotiated_width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self._negotiated_height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._negotiated_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fourcc_int = int(capture.get(cv2.CAP_PROP_FOURCC))
        self._negotiated_fourcc = "".join(chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)).strip()
        self._last_error = ""
        self.get_logger().info(
            f"opened camera {self._device}: actual={self._negotiated_width}x{self._negotiated_height} "
            f"fps={self._negotiated_fps:.2f}, fourcc={self._negotiated_fourcc}"
        )
        return True

    def _close_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _capture_and_detect_once(self) -> None:
        if not self._enabled:
            return
        if self._capture is None and not self._open_capture():
            return
        assert self._capture is not None
        ok, frame = self._capture.read()
        if not ok or frame is None:
            self._last_error = "camera read failed; will reopen"
            self.get_logger().warn(self._last_error)
            self._close_capture()
            return
        if frame.ndim != 3 or frame.shape[2] != 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        self.latest_bgr = frame
        now = time.monotonic()
        self.image_count += 1
        self.last_image_time = now
        self.image_times.append(now)

        self._last_frame_mean = float(frame.mean())
        self._last_frame_min = int(frame.min())
        self._last_frame_max = int(frame.max())
        self._last_error = ""

        self._detect_and_publish(frame)

    def _detect_and_publish(self, frame: np.ndarray) -> None:
        stamp = self.get_clock().now().to_msg()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detected_family, corners, ids = self._detect_best_family(gray)
        if ids is None or len(ids) == 0:
            self._miss_count += 1
            self._publish_detection_status(False, None, None, None, detected_family, [])
            return

        selected_index = self._select_detection(ids)
        detected_ids = [int(v[0]) for v in ids]
        if selected_index is None:
            self._miss_count += 1
            self._publish_detection_status(False, None, None, None, detected_family, detected_ids)
            return

        tag_id = int(ids[selected_index][0])
        tag_corners = np.asarray(corners[selected_index], dtype=np.float64).reshape(4, 2)
        center = tag_corners.mean(axis=0)
        world_x, world_y = pixel_to_world_xy(self._homography, (float(center[0]), float(center[1])))
        edge = tag_corners[1] - tag_corners[0]
        tag_yaw_rad = math.atan2(float(edge[1]), float(edge[0]))

        pose = PoseWithCovarianceStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self._pose_frame_id
        pose.pose.pose.position.x = float(world_x)
        pose.pose.pose.position.y = float(world_y)
        pose.pose.pose.orientation.w = 1.0
        pose.pose.covariance[0] = self._covariance_xy
        pose.pose.covariance[7] = self._covariance_xy
        pose.pose.covariance[14] = 1e6
        pose.pose.covariance[21] = 1e6
        pose.pose.covariance[28] = 1e6
        pose.pose.covariance[35] = 1e6
        self._pose_pub.publish(pose)

        self.latest_pose = pose
        now = time.monotonic()
        self.pose_count += 1
        self.last_pose_time = now
        self.pose_times.append(now)
        self._detection_count += 1
        self._publish_detection_status(
            True,
            tag_id,
            (float(center[0]), float(center[1])),
            (world_x, world_y, tag_yaw_rad),
            detected_family,
            detected_ids,
        )

    def _detect_best_family(self, gray: np.ndarray):
        best_family = "none"
        best_corners = []
        best_ids = None
        best_count = -1
        for tag_family, detector in self._detectors.items():
            corners, ids, _ = detector.detectMarkers(gray)
            count = 0 if ids is None else len(ids)
            if count > best_count:
                best_family = tag_family
                best_corners = corners
                best_ids = ids
                best_count = count
        return best_family, best_corners, best_ids

    def _select_detection(self, ids) -> int | None:
        flat_ids = [int(v[0]) for v in ids]
        if any(tag_id < 0 for tag_id in self._target_tag_ids):
            return 0
        for target_tag_id in self._target_tag_ids:
            for index, tag_id in enumerate(flat_ids):
                if tag_id == target_tag_id:
                    return index
        return None

    def _publish_detection_status(
        self,
        detected: bool,
        tag_id: int | None,
        pixel_xy: tuple[float, float] | None,
        world_xy_yaw: tuple[float, float, float] | None,
        detected_family: str,
        detected_ids: list[int],
    ) -> None:
        if not self._publish_debug_status:
            return
        payload = {
            "detected": detected,
            "tag_id": tag_id,
            "detected_family": detected_family,
            "detected_ids": detected_ids,
            "target_tag_ids": self._target_tag_ids,
            "pixel_xy": pixel_xy,
            "world_xy_yaw": world_xy_yaw,
            "detections": self._detection_count,
            "misses": self._miss_count,
            "max_detection_age_sec": self._max_detection_age_sec,
            "marker_length_m": self._marker_length_m,
        }
        if self._camera_calibration:
            payload["camera_calibration"] = {
                "image_width": self._camera_calibration.get("image_width"),
                "image_height": self._camera_calibration.get("image_height"),
                "camera_name": self._camera_calibration.get("camera_name"),
            }
        self.latest_status = payload
        now = time.monotonic()
        self.status_count += 1
        self.last_status_time = now
        self.status_times.append(now)

        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self._status_pub.publish(msg)

    def _publish_camera_status(self) -> None:
        opened = bool(self._capture is not None and self._capture.isOpened())
        now_ros = self._now_sec()
        elapsed = max(now_ros - self._last_status_time, 1e-9)
        frame_delta = self.image_count - self._last_status_frame_count
        self._publish_fps = frame_delta / elapsed
        self._last_status_time = now_ros
        self._last_status_frame_count = self.image_count

        payload = {
            "enabled": self._enabled,
            "opened": opened,
            "device": self._device,
            "width": self._width,
            "height": self._height,
            "fps": self._fps,
            "fourcc": self._fourcc,
            "actual_width": self._negotiated_width,
            "actual_height": self._negotiated_height,
            "actual_fps": self._negotiated_fps,
            "actual_fourcc": self._negotiated_fourcc,
            "frame_count": self.image_count,
            "publish_fps": self._publish_fps,
            "last_frame_mean": self._last_frame_mean,
            "last_frame_min": self._last_frame_min,
            "last_frame_max": self._last_frame_max,
            "last_error": self._last_error,
            "image_raw_pub": False,
        }
        self.latest_camera_status = payload
        now = time.monotonic()
        self.camera_status_count += 1
        self.last_camera_status_time = now
        self.camera_status_times.append(now)

        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self._camera_status_pub.publish(msg)

    def _control_callback(self, msg: String) -> None:
        try:
            command = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self._last_error = f"invalid camera control JSON: {exc}"
            self.get_logger().warn(self._last_error)
            return
        if not isinstance(command, dict):
            self._last_error = "camera control message must be a JSON object"
            self.get_logger().warn(self._last_error)
            return
        self._apply_camera_control(command)

    def _apply_camera_control(self, command: dict) -> None:
        old_fps = self._fps
        if "device" in command:
            self._device = str(command["device"])
        if "width" in command:
            self._width = int(command["width"])
        if "height" in command:
            self._height = int(command["height"])
        if "fps" in command:
            self._fps = float(command["fps"])
        if "fourcc" in command:
            self._fourcc = str(command["fourcc"])
        if "enabled" in command:
            self._enabled = parse_bool(command["enabled"])

        self._close_capture()
        self._last_open_attempt = -1e9
        if self._fps != old_fps:
            self.destroy_timer(self._capture_timer)
            self._capture_timer = self.create_timer(1.0 / max(self._fps, 1.0), self._capture_and_detect_once)
        self.get_logger().info(
            f"camera control applied: device={self._device}, size={self._width}x{self._height}, "
            f"fps={self._fps}, fourcc={self._fourcc}, enabled={self._enabled}"
        )
        self._publish_camera_status()

    @staticmethod
    def _corner_refinement_constant(name: str) -> int:
        constants = {
            "CORNER_REFINE_NONE": cv2.aruco.CORNER_REFINE_NONE,
            "CORNER_REFINE_SUBPIX": cv2.aruco.CORNER_REFINE_SUBPIX,
            "CORNER_REFINE_CONTOUR": cv2.aruco.CORNER_REFINE_CONTOUR,
            "CORNER_REFINE_APRILTAG": cv2.aruco.CORNER_REFINE_APRILTAG,
        }
        if name not in constants:
            raise ValueError(f"unsupported corner_refinement_method {name!r}")
        return constants[name]

    def _load_camera_calibration(self, path) -> dict:
        if not path:
            return {}
        try:
            import yaml

            with path.open("r", encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        except Exception as exc:
            self.get_logger().warn(f"failed to load camera calibration {path}: {exc}")
            return {}


def parse_cli_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Direct camera + AprilTag perception node.")
    parser.add_argument("--no-gui", action="store_true", help="Run without the built-in PyQt6 GUI.")
    return parser.parse_args(remove_ros_args(args=argv)[1:])


def main(args=None) -> None:
    argv = sys.argv if args is None else [sys.argv[0], *args]
    cli_args = parse_cli_args(argv)
    rclpy.init(args=args)
    node = DirectPerceptionNode()
    try:
        if cli_args.no_gui:
            rclpy.spin(node)
        else:
            app = QApplication(sys.argv)
            window = PerceptionMonitor(node)
            window.setWindowTitle("FinsROV Direct Perception Monitor")
            window._image_label.setText("Waiting for local camera frame")
            window.show()
            app.exec()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
