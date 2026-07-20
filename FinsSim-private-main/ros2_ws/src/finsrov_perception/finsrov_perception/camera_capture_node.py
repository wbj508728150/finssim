from __future__ import annotations

import json

import cv2
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String


class CameraCaptureNode(Node):
    def __init__(self) -> None:
        super().__init__("camera_capture")

        self._device = str(self.declare_parameter("device", "/dev/video0").value)
        self._width = int(self.declare_parameter("width", 1280).value)
        self._height = int(self.declare_parameter("height", 720).value)
        self._fps = float(self.declare_parameter("fps", 60.0).value)
        self._frame_id = str(self.declare_parameter("frame_id", "finsrov_overhead_camera").value)
        self._image_topic = str(self.declare_parameter("image_topic", "/finsrov/camera/image_raw").value)
        self._control_topic = str(self.declare_parameter("control_topic", "/finsrov/camera/control").value)
        self._status_topic = str(self.declare_parameter("status_topic", "/finsrov/camera/status").value)
        self._fourcc = str(self.declare_parameter("fourcc", "MJPG").value)
        self._enabled = bool(self.declare_parameter("enabled", True).value)
        self._reopen_interval_sec = float(self.declare_parameter("reopen_interval_sec", 1.0).value)
        self._log_every_n = int(self.declare_parameter("log_every_n", 120).value)
        self._status_rate_hz = float(self.declare_parameter("status_rate_hz", 1.0).value)

        self._pub = self.create_publisher(Image, self._image_topic, 10)
        self._status_pub = self.create_publisher(String, self._status_topic, 10)
        self.create_subscription(String, self._control_topic, self._control_callback, 10)

        self._capture = None
        self._frame_count = 0
        self._last_frame_mean = None
        self._last_frame_min = None
        self._last_frame_max = None
        self._last_error = ""
        self._last_open_attempt = -1e9
        self._last_status_time = self._now_sec()
        self._last_status_frame_count = 0
        self._publish_fps = 0.0
        self._negotiated_width = None
        self._negotiated_height = None
        self._negotiated_fps = None
        self._negotiated_fourcc = ""
        self._timer = self.create_timer(1.0 / max(self._fps, 1.0), self._capture_once)
        self._status_timer = self.create_timer(1.0 / max(self._status_rate_hz, 0.1), self._publish_status)
        self.get_logger().info(
            f"camera_capture started: device={self._device}, size={self._width}x{self._height}, "
            f"fps={self._fps}, enabled={self._enabled}, image_topic={self._image_topic}, "
            f"control_topic={self._control_topic}, status_topic={self._status_topic}"
        )

    def destroy_node(self) -> bool:
        self._close_capture()
        return super().destroy_node()

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _close_capture(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _reset_capture_timer(self) -> None:
        self.destroy_timer(self._timer)
        self._timer = self.create_timer(1.0 / max(self._fps, 1.0), self._capture_once)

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

    def _capture_once(self) -> None:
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

        self._last_frame_mean = float(frame.mean())
        self._last_frame_min = int(frame.min())
        self._last_frame_max = int(frame.max())
        self._last_error = ""

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self._frame_id
        msg.height = int(frame.shape[0])
        msg.width = int(frame.shape[1])
        msg.encoding = "bgr8"
        msg.is_bigendian = 0
        msg.step = int(frame.shape[1] * 3)
        msg.data = frame.tobytes()
        self._pub.publish(msg)

        self._frame_count += 1
        if self._log_every_n > 0 and self._frame_count % self._log_every_n == 0:
            self.get_logger().info(f"published {self._frame_count} camera frames")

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

        old_fps = self._fps
        old_device = self._device
        old_enabled = self._enabled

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
            self._reset_capture_timer()

        self.get_logger().info(
            f"camera control applied: device={self._device}, size={self._width}x{self._height}, "
            f"fps={self._fps}, fourcc={self._fourcc}, enabled={self._enabled}"
        )
        if old_enabled and not self._enabled:
            self.get_logger().info("camera publishing stopped")
        elif (not old_enabled and self._enabled) or old_device != self._device:
            self.get_logger().info("camera will reopen on next capture tick")
        self._publish_status()

    def _publish_status(self) -> None:
        opened = bool(self._capture is not None and self._capture.isOpened())
        now = self._now_sec()
        elapsed = max(now - self._last_status_time, 1e-9)
        frame_delta = self._frame_count - self._last_status_frame_count
        self._publish_fps = frame_delta / elapsed
        self._last_status_time = now
        self._last_status_frame_count = self._frame_count
        msg = String()
        msg.data = json.dumps(
            {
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
                "frame_count": self._frame_count,
                "publish_fps": self._publish_fps,
                "last_frame_mean": self._last_frame_mean,
                "last_frame_min": self._last_frame_min,
                "last_frame_max": self._last_frame_max,
                "last_error": self._last_error,
            },
            separators=(",", ":"),
        )
        self._status_pub.publish(msg)


def parse_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "enable", "enabled"}
    return bool(value)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = CameraCaptureNode()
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
