from __future__ import annotations

import json
import math
import os
from pathlib import Path

import cv2
import numpy as np
import rclpy
from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from geometry_msgs.msg import PoseWithCovarianceStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .calibration import load_pixel_to_world_homography, pixel_to_world_xy


TAG_DICTIONARIES = {
    "DICT_APRILTAG_16H5": cv2.aruco.DICT_APRILTAG_16H5,
    "DICT_APRILTAG_16h5": cv2.aruco.DICT_APRILTAG_16H5,
    "DICT_APRILTAG_25H9": cv2.aruco.DICT_APRILTAG_25H9,
    "DICT_APRILTAG_25h9": cv2.aruco.DICT_APRILTAG_25H9,
    "DICT_APRILTAG_36H10": cv2.aruco.DICT_APRILTAG_36H10,
    "DICT_APRILTAG_36h10": cv2.aruco.DICT_APRILTAG_36H10,
    "DICT_APRILTAG_36H11": cv2.aruco.DICT_APRILTAG_36H11,
    "DICT_APRILTAG_36h11": cv2.aruco.DICT_APRILTAG_36H11,
}


class AprilTagTrackerNode(Node):
    def __init__(self) -> None:
        super().__init__("apriltag_tracker")

        self._image_topic = str(self.declare_parameter("image_topic", "/finsrov/camera/image_raw").value)
        self._pose_topic = str(self.declare_parameter("pose_topic", "/finsrov/vision/pose_xy").value)
        self._status_topic = str(self.declare_parameter("status_topic", "/finsrov/vision/status").value)
        self._frame_id = str(self.declare_parameter("frame_id", "pool_world").value)
        self._tag_family = str(self.declare_parameter("tag_family", "DICT_APRILTAG_36H11").value)
        self._tag_families = [
            str(value)
            for value in self.declare_parameter("tag_families", [self._tag_family]).value
            if str(value)
        ]
        self._target_tag_id = int(self.declare_parameter("target_tag_id", -1).value)
        self._target_tag_ids = [int(value) for value in self.declare_parameter("target_tag_ids", [-1]).value]
        self._homography_file = str(
            self.declare_parameter(
                "homography_file",
                "calibration/pool_homography.yaml",
            ).value
        )
        self._max_detection_age_sec = float(self.declare_parameter("max_detection_age_sec", 0.2).value)
        self._covariance_xy = float(self.declare_parameter("covariance_xy", 0.0025).value)
        self._publish_debug_status = bool(self.declare_parameter("publish_debug_status", True).value)
        self._camera_calibration_file = str(self.declare_parameter("camera_calibration_file", "").value)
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
        self._camera_calibration_path = (
            resolve_package_path(self._camera_calibration_file) if self._camera_calibration_file else None
        )
        self._homography = load_pixel_to_world_homography(self._homography_path)
        self._camera_calibration = self._load_camera_calibration(self._camera_calibration_path)
        self._detectors = {}
        for tag_family in self._tag_families:
            dictionary = cv2.aruco.getPredefinedDictionary(TAG_DICTIONARIES[tag_family])
            params = cv2.aruco.DetectorParameters()
            params.cornerRefinementMethod = self._corner_refinement_constant(self._corner_refinement_method)
            params.cornerRefinementWinSize = self._corner_refinement_win_size
            params.cornerRefinementMaxIterations = self._corner_refinement_max_iterations
            params.cornerRefinementMinAccuracy = self._corner_refinement_min_accuracy
            self._detectors[tag_family] = cv2.aruco.ArucoDetector(dictionary, params)

        self._pose_pub = self.create_publisher(PoseWithCovarianceStamped, self._pose_topic, 10)
        self._status_pub = self.create_publisher(String, self._status_topic, 10)
        self._sub = self.create_subscription(Image, self._image_topic, self._image_callback, 10)
        self._last_detection_sec: float | None = None
        self._detection_count = 0
        self._miss_count = 0

        self.get_logger().info(
            f"apriltag_tracker started: image_topic={self._image_topic}, pose_topic={self._pose_topic}, "
            f"tag_families={self._tag_families}, target_tag_ids={self._target_tag_ids}, "
            f"marker_length_m={self._marker_length_m}, homography={self._homography_path}, "
            f"camera_calibration={self._camera_calibration_path or '<disabled>'}"
        )

    def _image_callback(self, msg: Image) -> None:
        try:
            image = self._image_msg_to_bgr(msg)
        except Exception as exc:
            self.get_logger().warn(f"failed to decode image: {exc}")
            return

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        detected_family, corners, ids = self._detect_best_family(gray)
        if ids is None or len(ids) == 0:
            self._miss_count += 1
            self._publish_status(False, None, None, None, detected_family, [])
            return

        selected_index = self._select_detection(ids)
        if selected_index is None:
            self._miss_count += 1
            self._publish_status(False, None, None, None, detected_family, [int(v[0]) for v in ids])
            return

        tag_id = int(ids[selected_index][0])
        tag_corners = np.asarray(corners[selected_index], dtype=np.float64).reshape(4, 2)
        center = tag_corners.mean(axis=0)
        world_x, world_y = pixel_to_world_xy(self._homography, (float(center[0]), float(center[1])))
        edge = tag_corners[1] - tag_corners[0]
        tag_yaw_rad = math.atan2(float(edge[1]), float(edge[0]))

        pose = PoseWithCovarianceStamped()
        pose.header.stamp = msg.header.stamp
        pose.header.frame_id = self._frame_id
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
        self._last_detection_sec = self.get_clock().now().nanoseconds * 1e-9
        self._detection_count += 1
        self._publish_status(
            True,
            tag_id,
            (float(center[0]), float(center[1])),
            (world_x, world_y, tag_yaw_rad),
            detected_family,
            [int(v[0]) for v in ids],
        )

    def _select_detection(self, ids) -> int | None:
        flat_ids = [int(v[0]) for v in ids]
        if any(tag_id < 0 for tag_id in self._target_tag_ids):
            return 0
        for target_tag_id in self._target_tag_ids:
            for index, tag_id in enumerate(flat_ids):
                if tag_id == target_tag_id:
                    return index
        return None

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

    def _publish_status(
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
        msg = String()
        msg.data = json.dumps(payload, separators=(",", ":"))
        self._status_pub.publish(msg)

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

    def _load_camera_calibration(self, path: Path | None) -> dict:
        if not path:
            return {}
        try:
            import yaml

            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as exc:
            self.get_logger().warn(f"failed to load camera calibration {path}: {exc}")
            return {}
        return data

    @staticmethod
    def _image_msg_to_bgr(msg: Image) -> np.ndarray:
        if msg.encoding == "bgr8":
            array = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            return array.copy()
        if msg.encoding == "rgb8":
            array = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)
            return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
        if msg.encoding in {"mono8", "8UC1"}:
            array = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width)
            return cv2.cvtColor(array, cv2.COLOR_GRAY2BGR)
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")


def resolve_package_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path

    repo_root = os.environ.get("FINSSIM_REPO_ROOT")
    if repo_root:
        source_path = Path(repo_root) / "ros2_ws" / "src" / "finsrov_perception" / path
        if source_path.exists():
            return source_path

    try:
        package_share = Path(get_package_share_directory("finsrov_perception"))
    except PackageNotFoundError:
        package_share = Path(__file__).resolve().parents[1]
    return package_share / path


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AprilTagTrackerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
