from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Sequence
import traceback

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, TwistStamped, Vector3Stamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool, Empty, Float32MultiArray, String

from .backend_loader import load_backend
from .math_utils import (
    inverse_rotate_vector,
    quat_angle_error_rad,
    quat_from_controller_ypr,
    quat_multiply,
    quat_normalize,
    reorder_vector,
    rotate_vector,
    transform_quat_basis,
)
from .observations import build_pose20_observation, build_velocity_normalized_observation
from .state_estimator import VehicleStateEstimator


@dataclass
class MotionCommand:
    mode: str
    source_frame: str
    issued_at_sec: float
    target_position_world: np.ndarray | None = None
    target_orientation_world: np.ndarray | None = None
    desired_linear_velocity_body: np.ndarray | None = None
    desired_angular_velocity_ypr: np.ndarray | None = None


CONTROL_MODE_ROS_MANUAL = "ros_manual"
CONTROL_MODE_UNITY_RANDOM = "unity_random"
CONTROL_MODES = {CONTROL_MODE_ROS_MANUAL, CONTROL_MODE_UNITY_RANDOM}


def _normalize_control_mode(value: str) -> str:
    mode = str(value).strip().lower().replace("-", "_")
    aliases = {
        "ros": CONTROL_MODE_ROS_MANUAL,
        "manual": CONTROL_MODE_ROS_MANUAL,
        "ros_manual": CONTROL_MODE_ROS_MANUAL,
        "unity": CONTROL_MODE_UNITY_RANDOM,
        "random": CONTROL_MODE_UNITY_RANDOM,
        "unity_random": CONTROL_MODE_UNITY_RANDOM,
    }
    if mode not in aliases:
        raise ValueError(f"unknown control_mode `{value}`; expected one of {sorted(CONTROL_MODES)}")
    return aliases[mode]


def _vec3_param(node: Node, name: str, default: Sequence[float]) -> tuple[float, float, float]:
    values = node.declare_parameter(name, list(default)).value
    array = np.asarray(values, dtype=np.float32).reshape(-1)
    if array.shape[0] < 3:
        array = np.pad(array, (0, 3 - array.shape[0]), constant_values=0.0)
    elif array.shape[0] > 3:
        array = array[:3]
    return (float(array[0]), float(array[1]), float(array[2]))


def _string_param(node: Node, name: str, default: str) -> str:
    return str(node.declare_parameter(name, default).value).strip()


def _string_list_param(node: Node, name: str, default: Sequence[str]) -> tuple[str, ...]:
    values = node.declare_parameter(name, list(default)).value
    if isinstance(values, str):
        return (values.strip(),) if values.strip() else ()
    return tuple(str(value).strip() for value in values if str(value).strip())


def _optional_quat(quat_xyzw: Sequence[float]) -> np.ndarray | None:
    quat = np.asarray(quat_xyzw, dtype=np.float32).reshape(-1)
    if quat.shape[0] < 4:
        quat = np.pad(quat, (0, 4 - quat.shape[0]), constant_values=0.0)
    elif quat.shape[0] > 4:
        quat = quat[:4]
    if float(np.linalg.norm(quat)) <= 1e-8:
        return None
    return quat_normalize(quat)


def _quat_to_controller_rpy_deg(quat_xyzw: Sequence[float]) -> np.ndarray:
    quat = quat_normalize(quat_xyzw).astype(np.float64)
    x, y, z, w = quat

    sinr = 2.0 * (w * x - y * z)
    sinr = float(np.clip(sinr, -1.0, 1.0))
    roll = np.arcsin(sinr)
    pitch = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    yaw = np.arctan2(2.0 * (w * y + x * z), 1.0 - 2.0 * (x * x + y * y))
    return np.degrees(np.array([roll, pitch, yaw], dtype=np.float64)).astype(np.float32)


def _wrap_to_180(angle_deg: float | np.ndarray) -> np.ndarray:
    angle = np.asarray(angle_deg, dtype=np.float32)
    return ((angle + 180.0) % 360.0 - 180.0).astype(np.float32)


def _yaw_only_target_quat(quat_xyzw: Sequence[float]) -> np.ndarray:
    yaw_deg = float(_quat_to_controller_rpy_deg(quat_xyzw)[2])
    return quat_from_controller_ypr(np.deg2rad(yaw_deg), 0.0, 0.0)


def _yaw_error_deg(current_quat_xyzw: Sequence[float], target_quat_xyzw: Sequence[float]) -> float:
    current_yaw_deg = float(_quat_to_controller_rpy_deg(current_quat_xyzw)[2])
    target_yaw_deg = float(_quat_to_controller_rpy_deg(target_quat_xyzw)[2])
    return float(abs(_wrap_to_180(target_yaw_deg - current_yaw_deg)))


def _is_controller_frame(frame_id: str | None) -> bool:
    frame = (frame_id or "").strip().lower()
    return "controller" in frame or "unity" in frame or "model" in frame


def _vector_to_controller_frame(vec_xyz: Sequence[float], basis_matrix: np.ndarray, frame_id: str | None) -> np.ndarray:
    vector = np.asarray(vec_xyz, dtype=np.float32).reshape(3)
    if _is_controller_frame(frame_id):
        return vector.astype(np.float32, copy=True)
    return reorder_vector(vector, basis_matrix)


def _quat_to_controller_frame(quat_xyzw: Sequence[float], basis_matrix: np.ndarray, frame_id: str | None) -> np.ndarray:
    if _is_controller_frame(frame_id):
        return quat_normalize(quat_xyzw)
    return transform_quat_basis(quat_xyzw, basis_matrix)


def _load_installed_default_params() -> dict:
    try:
        config_path = (
            Path(get_package_share_directory("finssim_motion_control"))
            / "config"
            / "controller.yaml"
        )
    except Exception:
        return {}

    if not config_path.is_file():
        return {}

    try:
        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return {}

    params = data.get("motion_controller", {}).get("ros__parameters", {})
    return params if isinstance(params, dict) else {}


class MotionControllerNode(Node):
    def __init__(self) -> None:
        super().__init__("motion_controller")
        config_defaults = _load_installed_default_params()

        vehicle_name = _string_param(self, "vehicle_name", str(config_defaults.get("vehicle_name", "FinsROV")))
        control_rate_hz = float(
            self.declare_parameter("control_rate_hz", float(config_defaults.get("control_rate_hz", 20.0))).value
        )
        backend_name = _string_param(
            self,
            "backend_name",
            str(config_defaults.get("backend_name", "traditional_pid_position")),
        )
        checkpoint_path = _string_param(self, "checkpoint_path", str(config_defaults.get("checkpoint_path", "")))
        device = _string_param(self, "device", str(config_defaults.get("device", "auto")))
        self._position_tolerance = float(
            self.declare_parameter("position_tolerance", float(config_defaults.get("position_tolerance", 0.15))).value
        )
        self._orientation_tolerance_deg = float(
            self.declare_parameter(
                "orientation_tolerance_deg",
                float(config_defaults.get("orientation_tolerance_deg", 10.0)),
            ).value
        )
        self._velocity_tolerance = float(
            self.declare_parameter("velocity_tolerance", float(config_defaults.get("velocity_tolerance", 0.05))).value
        )
        self._use_target_orientation = bool(
            self.declare_parameter(
                "use_target_orientation",
                bool(config_defaults.get("use_target_orientation", False)),
            ).value
        )
        self._stop_on_goal_reached = bool(
            self.declare_parameter("stop_on_goal_reached", bool(config_defaults.get("stop_on_goal_reached", True))).value
        )
        self._frame_id = _string_param(
            self,
            "controller_frame_id",
            str(config_defaults.get("controller_frame_id", "controller_world")),
        )
        self._control_mode = _normalize_control_mode(
            _string_param(
                self,
                "control_mode",
                str(config_defaults.get("control_mode", CONTROL_MODE_ROS_MANUAL)),
            )
        )
        self._control_mode_topic = _string_param(
            self,
            "control_mode_topic",
            str(config_defaults.get("control_mode_topic", "/motion_controller/control_mode")),
        )

        basis_indices = tuple(
            int(v)
            for v in self.declare_parameter(
                "ros_to_controller_basis_indices",
                list(config_defaults.get("ros_to_controller_basis_indices", [0, 2, 1])),
            ).value
        )
        basis_signs = tuple(
            float(v)
            for v in self.declare_parameter(
                "ros_to_controller_basis_signs",
                list(config_defaults.get("ros_to_controller_basis_signs", [1.0, 1.0, 1.0])),
            ).value
        )
        self._outer_loop_kp = np.asarray(
            _vec3_param(
                self,
                "position_outer_loop_kp",
                tuple(config_defaults.get("position_outer_loop_kp", (0.8, 0.6, 0.8))),
            ),
            dtype=np.float32,
        )
        self._max_body_velocity = np.asarray(
            _vec3_param(
                self,
                "max_body_velocity",
                tuple(config_defaults.get("max_body_velocity", (0.30, 0.20, 0.30))),
            ),
            dtype=np.float32,
        )

        default_pwm_topic = str(config_defaults.get("pwm_topic", "/thrusters_out"))
        default_pose_topic = f"/{vehicle_name}/pose"
        default_imu_topic = f"/{vehicle_name}/imu_link"
        default_depth_topic = f"/{vehicle_name}/depth_link"
        default_dvl_topic = f"/{vehicle_name}/dvl_link"

        pwm_topic = _string_param(self, "pwm_topic", default_pwm_topic) or default_pwm_topic
        odom_topic = _string_param(self, "odom_topic", str(config_defaults.get("odom_topic", "")))
        pose_topic = _string_param(self, "pose_topic", str(config_defaults.get("pose_topic", default_pose_topic)))
        imu_topic = _string_param(self, "imu_topic", str(config_defaults.get("imu_topic", default_imu_topic)))
        depth_topic = _string_param(self, "depth_topic", str(config_defaults.get("depth_topic", default_depth_topic)))
        dvl_topic = _string_param(self, "dvl_topic", str(config_defaults.get("dvl_topic", default_dvl_topic)))
        self._state_status_topic = _string_param(
            self,
            "state_status_topic",
            str(config_defaults.get("state_status_topic", "/finsrov/state/status")),
        )
        self._require_fusion_ready = bool(
            self.declare_parameter(
                "require_fusion_ready",
                bool(config_defaults.get("require_fusion_ready", True)),
            ).value
        )
        self._state_timeout_sec = float(
            self.declare_parameter(
                "state_timeout_sec",
                float(config_defaults.get("state_timeout_sec", 0.5)),
            ).value
        )
        self._allowed_vision_modes = _string_list_param(
            self,
            "allowed_vision_modes",
            tuple(config_defaults.get("allowed_vision_modes", ("fresh", "coast", "hold"))),
        )

        self._command_position_world_topic = _string_param(
            self,
            "command_position_world_topic",
            str(config_defaults.get("command_position_world_topic", "/motion_controller/command/position_world")),
        )
        self._command_position_body_topic = _string_param(
            self,
            "command_position_body_topic",
            str(config_defaults.get("command_position_body_topic", "/motion_controller/command/position_body")),
        )
        self._command_pose_body_topic = _string_param(
            self,
            "command_pose_body_topic",
            str(config_defaults.get("command_pose_body_topic", "/motion_controller/command/pose_body")),
        )
        self._command_velocity_topic = _string_param(
            self,
            "command_velocity_body_topic",
            str(config_defaults.get("command_velocity_body_topic", "/motion_controller/command/velocity_body")),
        )
        self._command_cancel_topic = _string_param(
            self,
            "command_cancel_topic",
            str(config_defaults.get("command_cancel_topic", "/motion_controller/command/cancel")),
        )
        self._status_active_topic = _string_param(
            self,
            "status_active_pose_topic",
            str(config_defaults.get("status_active_pose_topic", "/motion_controller/status/active_pose")),
        )
        self._status_error_topic = _string_param(
            self,
            "status_error_body_topic",
            str(config_defaults.get("status_error_body_topic", "/motion_controller/status/error_body")),
        )
        self._status_reached_topic = _string_param(
            self,
            "status_reached_topic",
            str(config_defaults.get("status_reached_topic", "/motion_controller/status/reached")),
        )
        self._pwm_pub = self.create_publisher(Float32MultiArray, pwm_topic, 10)
        self._goal_active_pub = self.create_publisher(PoseStamped, self._status_active_topic, 10)
        self._goal_error_pub = self.create_publisher(Vector3Stamped, self._status_error_topic, 10)
        self._goal_reached_pub = self.create_publisher(Bool, self._status_reached_topic, 10)

        self.create_subscription(PoseStamped, self._command_position_world_topic, self._goal_global_callback, 10)
        self.create_subscription(Vector3Stamped, self._command_position_body_topic, self._goal_body_callback, 10)
        self.create_subscription(PoseStamped, self._command_pose_body_topic, self._goal_body_pose_callback, 10)
        self.create_subscription(TwistStamped, self._command_velocity_topic, self._velocity_command_callback, 10)
        self.create_subscription(Empty, self._command_cancel_topic, self._goal_cancel_callback, 10)
        self.create_subscription(String, self._control_mode_topic, self._control_mode_callback, 10)
        if self._state_status_topic:
            self.create_subscription(String, self._state_status_topic, self._fusion_status_callback, 10)

        self._estimator = VehicleStateEstimator(
            self,
            odom_topic=odom_topic,
            pose_topic=pose_topic,
            imu_topic=imu_topic,
            depth_topic=depth_topic,
            dvl_topic=dvl_topic,
            basis_indices=basis_indices,
            basis_signs=basis_signs,
        )
        self._backend = load_backend(
            backend_name,
            checkpoint_path=checkpoint_path,
            device=device,
        )

        self._active_command: MotionCommand | None = None
        self._goal_reached_latched = False
        self._last_idle_zero_sec = 0.0
        self._last_control_exception: str | None = None
        self._fusion_status_received = False
        self._last_fusion_status_sec: float | None = None
        self._fusion_ready = False
        self._fusion_initialized = False
        self._fusion_vision_mode = "unknown"
        self._fusion_reject_reason = ""
        self._last_navigation_gate_state: tuple[bool, str] | None = None

        period = 1.0 / max(control_rate_hz, 1e-3)
        self.create_timer(period, self._safe_control_step)

        self.get_logger().info(
            f"motion controller started: backend={backend_name}, pwm_topic={pwm_topic}, "
            f"odom_topic={odom_topic or '<disabled>'}, pose_topic={pose_topic or '<disabled>'}, imu_topic={imu_topic}, "
            f"depth_topic={depth_topic}, dvl_topic={dvl_topic}, use_target_orientation={self._use_target_orientation}, "
            f"control_mode={self._control_mode}, control_mode_topic={self._control_mode_topic}, "
            f"state_status_topic={self._state_status_topic or '<disabled>'}, "
            f"require_fusion_ready={self._require_fusion_ready}, state_timeout_sec={self._state_timeout_sec:.3f}"
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _publish_zero_pwm(self) -> None:
        msg = Float32MultiArray()
        msg.data = [0.0] * 8
        self._pwm_pub.publish(msg)

    def _set_control_mode(self, mode: str) -> None:
        next_mode = _normalize_control_mode(mode)
        if next_mode == self._control_mode:
            self.get_logger().info(f"control mode already `{self._control_mode}`")
            return

        previous_mode = self._control_mode
        self._control_mode = next_mode
        self._active_command = None
        self._goal_reached_latched = False
        self._backend.reset()
        if next_mode == CONTROL_MODE_UNITY_RANDOM:
            self._publish_zero_pwm()
            self._publish_goal_status(
                target_position_world=None,
                target_orientation_world=None,
                error_body=None,
                reached=False,
            )
        self.get_logger().info(f"control mode changed: {previous_mode} -> {next_mode}")

    def _control_mode_callback(self, msg: String) -> None:
        try:
            self._set_control_mode(msg.data)
        except ValueError as exc:
            self.get_logger().warning(str(exc))

    def _fusion_status_callback(self, msg: String) -> None:
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError as exc:
            self.get_logger().warning(f"ignored malformed fusion status JSON: {exc}")
            return

        self._fusion_status_received = True
        self._last_fusion_status_sec = self._now_sec()
        self._fusion_ready = bool(payload.get("ready", False))
        self._fusion_initialized = bool(payload.get("initialized", False))
        self._fusion_vision_mode = str(payload.get("vision_mode", "unknown"))
        self._fusion_reject_reason = str(payload.get("reject_reason", ""))

    def _check_navigation_ready(self, now_sec: float) -> tuple[bool, str]:
        if not self._estimator.is_fresh(now_sec, self._state_timeout_sec):
            return False, "state_topics_stale_or_missing"

        if self._require_fusion_ready:
            if not self._state_status_topic:
                return False, "fusion_status_topic_disabled"
            if not self._fusion_status_received or self._last_fusion_status_sec is None:
                return False, "fusion_status_missing"
            if self._state_timeout_sec > 0.0 and now_sec - self._last_fusion_status_sec > self._state_timeout_sec:
                return False, "fusion_status_stale"
            if not self._fusion_initialized:
                return False, f"fusion_uninitialized(mode={self._fusion_vision_mode})"
            if not self._fusion_ready:
                suffix = f", reject={self._fusion_reject_reason}" if self._fusion_reject_reason else ""
                return False, f"fusion_not_ready(mode={self._fusion_vision_mode}{suffix})"
            if self._allowed_vision_modes and self._fusion_vision_mode not in self._allowed_vision_modes:
                return False, f"fusion_vision_mode_not_allowed(mode={self._fusion_vision_mode})"

        return True, "ready"

    def _log_navigation_gate_change(self, ready: bool, reason: str) -> None:
        state = (ready, reason)
        if state == self._last_navigation_gate_state:
            return
        self._last_navigation_gate_state = state
        if ready:
            self.get_logger().info(f"[LOG] controller navigation gate open: {reason}")
        else:
            self.get_logger().warning(f"[LOG] controller navigation gate closed: {reason}")

    def _publish_goal_status(
        self,
        *,
        target_position_world: np.ndarray | None,
        target_orientation_world: np.ndarray | None,
        error_body: np.ndarray | None,
        reached: bool,
    ) -> None:
        reached_msg = Bool()
        reached_msg.data = bool(reached)
        self._goal_reached_pub.publish(reached_msg)

        if target_position_world is not None:
            goal_msg = PoseStamped()
            goal_msg.header.stamp = self.get_clock().now().to_msg()
            goal_msg.header.frame_id = self._frame_id
            goal_msg.pose.position.x = float(target_position_world[0])
            goal_msg.pose.position.y = float(target_position_world[1])
            goal_msg.pose.position.z = float(target_position_world[2])
            if target_orientation_world is not None:
                goal_msg.pose.orientation.x = float(target_orientation_world[0])
                goal_msg.pose.orientation.y = float(target_orientation_world[1])
                goal_msg.pose.orientation.z = float(target_orientation_world[2])
                goal_msg.pose.orientation.w = float(target_orientation_world[3])
            else:
                goal_msg.pose.orientation.w = 1.0
            self._goal_active_pub.publish(goal_msg)

        if error_body is not None:
            error_msg = Vector3Stamped()
            error_msg.header.stamp = self.get_clock().now().to_msg()
            error_msg.header.frame_id = "controller_body"
            error_msg.vector.x = float(error_body[0])
            error_msg.vector.y = float(error_body[1])
            error_msg.vector.z = float(error_body[2])
            self._goal_error_pub.publish(error_msg)

    def _resolve_target_orientation(self, requested_orientation_world: np.ndarray | None) -> np.ndarray | None:
        if requested_orientation_world is None:
            return None
        if not self._use_target_orientation:
            self.get_logger().warning(
                "received target orientation, but `use_target_orientation` is false in the current YAML; "
                "orientation target will be ignored"
            )
            return None
        if self._backend.observation_mode != "pose20":
            self.get_logger().warning(
                f"received target orientation, but backend `{self._backend.name}` uses observation "
                f"`{self._backend.observation_mode}` and cannot consume target orientation; ignoring it"
            )
            return None
        if not self._backend.supports_target_orientation:
            self.get_logger().warning(
                f"received target orientation, but backend `{self._backend.name}` is marked as not using target "
                "orientation in ROS2; orientation target will be ignored"
            )
            return None
        target_orientation_mode = self._backend.target_orientation_mode
        if target_orientation_mode == "yaw_only":
            requested_rpy_deg = _quat_to_controller_rpy_deg(requested_orientation_world)
            if abs(float(requested_rpy_deg[0])) > 1e-3 or abs(float(requested_rpy_deg[1])) > 1e-3:
                self.get_logger().warning(
                    f"backend `{self._backend.name}` only supports yaw alignment in ROS2; "
                    "requested roll/pitch will be ignored"
                )
            return _yaw_only_target_quat(requested_orientation_world)
        return quat_normalize(requested_orientation_world)

    def _set_position_command(
        self,
        target_position_world: np.ndarray,
        source_frame: str,
        target_orientation_world: np.ndarray | None = None,
    ) -> None:
        if self._control_mode != CONTROL_MODE_ROS_MANUAL:
            self.get_logger().warning(
                f"ignored position command while control_mode=`{self._control_mode}`; "
                f"switch to `{CONTROL_MODE_ROS_MANUAL}` first"
            )
            return
        resolved_orientation = self._resolve_target_orientation(target_orientation_world)
        self._active_command = MotionCommand(
            mode="position",
            source_frame=source_frame,
            issued_at_sec=self._now_sec(),
            target_position_world=np.asarray(target_position_world, dtype=np.float32).reshape(3),
            target_orientation_world=resolved_orientation,
        )
        self._goal_reached_latched = False
        self._backend.reset()
        orientation_suffix = ", orientation_target=enabled" if resolved_orientation is not None else ""
        self.get_logger().info(
            "new position command accepted: "
            f"frame={source_frame}, target=[{target_position_world[0]:+.3f}, "
            f"{target_position_world[1]:+.3f}, {target_position_world[2]:+.3f}]{orientation_suffix}"
        )

    def _goal_global_callback(self, msg: PoseStamped) -> None:
        target = _vector_to_controller_frame(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            self._estimator.basis_matrix,
            msg.header.frame_id,
        )
        target_orientation_world = _optional_quat(
            [
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ]
        )
        if target_orientation_world is not None:
            target_orientation_world = _quat_to_controller_frame(
                target_orientation_world,
                self._estimator.basis_matrix,
                msg.header.frame_id,
            )
        self._set_position_command(target, "world", target_orientation_world)

    def _goal_body_callback(self, msg: Vector3Stamped) -> None:
        now_sec = self._now_sec()
        self._estimator.advance(now_sec)
        state = self._estimator.snapshot(now_sec)
        ready, reason = self._check_navigation_ready(now_sec)
        self._log_navigation_gate_change(ready, reason)
        if not ready or state is None:
            self.get_logger().warning("ignored body-frame goal because vehicle state is not ready yet")
            return

        offset_body = _vector_to_controller_frame(
            [
                msg.vector.x,
                msg.vector.y,
                msg.vector.z,
            ],
            self._estimator.basis_matrix,
            msg.header.frame_id,
        )
        target_world = state.position_world + rotate_vector(state.orientation_world_body, offset_body)
        self._set_position_command(target_world, "body")

    def _goal_body_pose_callback(self, msg: PoseStamped) -> None:
        now_sec = self._now_sec()
        self._estimator.advance(now_sec)
        state = self._estimator.snapshot(now_sec)
        ready, reason = self._check_navigation_ready(now_sec)
        self._log_navigation_gate_change(ready, reason)
        if not ready or state is None:
            self.get_logger().warning("ignored body-frame pose goal because vehicle state is not ready yet")
            return

        offset_body = _vector_to_controller_frame(
            [
                msg.pose.position.x,
                msg.pose.position.y,
                msg.pose.position.z,
            ],
            self._estimator.basis_matrix,
            msg.header.frame_id,
        )
        target_world = state.position_world + rotate_vector(state.orientation_world_body, offset_body)
        relative_orientation_body = _optional_quat(
            [
                msg.pose.orientation.x,
                msg.pose.orientation.y,
                msg.pose.orientation.z,
                msg.pose.orientation.w,
            ]
        )
        if relative_orientation_body is not None:
            relative_orientation_body = _quat_to_controller_frame(
                relative_orientation_body,
                self._estimator.basis_matrix,
                msg.header.frame_id,
            )
        target_orientation_world = (
            quat_multiply(state.orientation_world_body, relative_orientation_body)
            if relative_orientation_body is not None
            else None
        )
        self._set_position_command(target_world, "body", target_orientation_world)

    def _velocity_command_callback(self, msg: TwistStamped) -> None:
        if self._control_mode != CONTROL_MODE_ROS_MANUAL:
            self.get_logger().warning(
                f"ignored velocity command while control_mode=`{self._control_mode}`; "
                f"switch to `{CONTROL_MODE_ROS_MANUAL}` first"
            )
            return
        if self._backend.observation_mode != "velocity_normalized_body":
            self.get_logger().warning(
                f"backend `{self._backend.name}` does not accept direct velocity commands; "
                "use a velocity backend or send a position command instead"
            )
            return

        frame_hint = (msg.header.frame_id or "").strip().lower()
        linear_ros = np.array(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z],
            dtype=np.float32,
        )
        angular_ros = np.array(
            [msg.twist.angular.x, msg.twist.angular.y, msg.twist.angular.z],
            dtype=np.float32,
        )

        if "world" in frame_hint or "map" in frame_hint or "odom" in frame_hint:
            now_sec = self._now_sec()
            self._estimator.advance(now_sec)
            state = self._estimator.snapshot(now_sec)
            ready, reason = self._check_navigation_ready(now_sec)
            self._log_navigation_gate_change(ready, reason)
            if not ready or state is None:
                self.get_logger().warning("ignored world-frame velocity command because vehicle state is not ready yet")
                return
            linear_world = _vector_to_controller_frame(linear_ros, self._estimator.basis_matrix, msg.header.frame_id)
            angular_world = _vector_to_controller_frame(angular_ros, self._estimator.basis_matrix, msg.header.frame_id)
            linear_body = inverse_rotate_vector(state.orientation_world_body, linear_world)
            angular_body_xyz = inverse_rotate_vector(state.orientation_world_body, angular_world)
            source_frame = "world"
        else:
            linear_body = _vector_to_controller_frame(linear_ros, self._estimator.basis_matrix, msg.header.frame_id)
            angular_body_xyz = _vector_to_controller_frame(angular_ros, self._estimator.basis_matrix, msg.header.frame_id)
            source_frame = "body"

        angular_body_ypr = np.array(
            [
                angular_body_xyz[1],
                angular_body_xyz[2],
                angular_body_xyz[0],
            ],
            dtype=np.float32,
        )

        self._active_command = MotionCommand(
            mode="velocity",
            source_frame=source_frame,
            issued_at_sec=self._now_sec(),
            desired_linear_velocity_body=np.asarray(linear_body, dtype=np.float32).reshape(3),
            desired_angular_velocity_ypr=np.asarray(angular_body_ypr, dtype=np.float32).reshape(3),
        )
        self._goal_reached_latched = False
        self._backend.reset()
        self.get_logger().info(
            "new velocity command accepted: "
            f"frame={source_frame}, linear_body=[{linear_body[0]:+.3f}, {linear_body[1]:+.3f}, {linear_body[2]:+.3f}], "
            f"angular_ypr=[{angular_body_ypr[0]:+.3f}, {angular_body_ypr[1]:+.3f}, {angular_body_ypr[2]:+.3f}]"
        )

    def _goal_cancel_callback(self, _msg: Empty) -> None:
        self._active_command = None
        self._goal_reached_latched = False
        self._publish_zero_pwm()
        self._publish_goal_status(target_position_world=None, target_orientation_world=None, error_body=None, reached=False)
        self.get_logger().info("active command cancelled")

    def _safe_control_step(self) -> None:
        try:
            self._control_step()
            self._last_control_exception = None
        except Exception as exc:
            exception_name = type(exc).__name__
            exception_message = str(exc)
            exception_key = f"{exception_name}: {exception_message}"
            self._active_command = None
            self._goal_reached_latched = False
            self._publish_zero_pwm()
            self._publish_goal_status(
                target_position_world=None,
                target_orientation_world=None,
                error_body=None,
                reached=False,
            )
            if exception_key != self._last_control_exception:
                self.get_logger().error(
                    "control step failed; active command cleared and zero PWM published. "
                    f"{exception_key}\n{traceback.format_exc()}"
                )
                self._last_control_exception = exception_key

    def _goal_is_reached(
        self,
        error_world: np.ndarray,
        linear_velocity_body: np.ndarray,
        current_orientation_world: np.ndarray,
        target_orientation_world: np.ndarray | None,
    ) -> tuple[bool, float | None]:
        position_error = float(np.linalg.norm(error_world))
        velocity_norm = float(np.linalg.norm(linear_velocity_body))
        orientation_error_deg = None
        if target_orientation_world is not None:
            if self._backend.target_orientation_mode == "yaw_only":
                orientation_error_deg = _yaw_error_deg(current_orientation_world, target_orientation_world)
            else:
                orientation_error_deg = float(
                    np.degrees(quat_angle_error_rad(current_orientation_world, target_orientation_world))
                )
        reached = position_error <= self._position_tolerance and velocity_norm <= self._velocity_tolerance
        if orientation_error_deg is not None:
            reached = reached and orientation_error_deg <= self._orientation_tolerance_deg
        return reached, orientation_error_deg

    def _control_step(self) -> None:
        if self._control_mode == CONTROL_MODE_UNITY_RANDOM:
            return

        now_sec = self._now_sec()
        self._estimator.advance(now_sec)
        state = self._estimator.snapshot(now_sec)

        if state is None or self._active_command is None:
            if now_sec - self._last_idle_zero_sec >= 0.5:
                self._publish_zero_pwm()
                self._last_idle_zero_sec = now_sec
            if self._active_command is None:
                self._publish_goal_status(
                    target_position_world=None,
                    target_orientation_world=None,
                    error_body=None,
                    reached=False,
                )
            return

        ready, reason = self._check_navigation_ready(now_sec)
        self._log_navigation_gate_change(ready, reason)
        if not ready:
            self._goal_reached_latched = False
            if now_sec - self._last_idle_zero_sec >= 0.2:
                self._publish_zero_pwm()
                self._last_idle_zero_sec = now_sec
            self._publish_goal_status(
                target_position_world=None,
                target_orientation_world=None,
                error_body=None,
                reached=False,
            )
            return

        if self._active_command.mode == "position":
            if self._active_command.target_position_world is None:
                self.get_logger().error("position command is missing target_position_world")
                self._publish_zero_pwm()
                return
            target_world = self._active_command.target_position_world
            target_orientation_world = self._active_command.target_orientation_world
            error_world = (target_world - state.position_world).astype(np.float32)
            error_body = self._estimator.world_error_to_body(error_world)
            reached, orientation_error_deg = self._goal_is_reached(
                error_world,
                state.linear_velocity_body,
                state.orientation_world_body,
                target_orientation_world,
            )

            self._publish_goal_status(
                target_position_world=target_world,
                target_orientation_world=target_orientation_world,
                error_body=error_body,
                reached=reached,
            )
            if reached:
                if not self._goal_reached_latched:
                    orientation_suffix = (
                        f", orientation_error_deg={orientation_error_deg:.2f}"
                        if orientation_error_deg is not None
                        else ""
                    )
                    self.get_logger().info(
                        "position command reached: "
                        f"error_world_norm={float(np.linalg.norm(error_world)):.4f}, "
                        f"speed_norm={float(np.linalg.norm(state.linear_velocity_body)):.4f}{orientation_suffix}"
                    )
                self._goal_reached_latched = True
                self._publish_zero_pwm()
                if self._stop_on_goal_reached:
                    self._active_command = None
                return

            if self._backend.observation_mode == "pose20":
                observation = build_pose20_observation(state, target_world, target_orientation_world)
            elif self._backend.observation_mode == "velocity_normalized_body":
                observation, _, _ = build_velocity_normalized_observation(
                    state,
                    target_position_world=target_world,
                    linear_velocity_scale=self._backend.linear_velocity_scale,
                    angular_velocity_scale=self._backend.angular_velocity_scale,
                    outer_loop_kp=self._outer_loop_kp,
                    max_body_velocity=np.minimum(
                        self._max_body_velocity,
                        np.asarray(self._backend.reference_velocity_limit, dtype=np.float32),
                    ),
                )
            else:
                self.get_logger().error(f"unknown observation mode `{self._backend.observation_mode}`")
                self._publish_zero_pwm()
                return
        elif self._active_command.mode == "velocity":
            desired_linear = self._active_command.desired_linear_velocity_body
            desired_angular = self._active_command.desired_angular_velocity_ypr
            if desired_linear is None:
                self.get_logger().error("velocity command is missing desired_linear_velocity_body")
                self._publish_zero_pwm()
                return
            self._publish_goal_status(
                target_position_world=None,
                target_orientation_world=None,
                error_body=None,
                reached=False,
            )
            if self._backend.observation_mode != "velocity_normalized_body":
                self.get_logger().error(
                    f"backend `{self._backend.name}` cannot run direct velocity mode with observation "
                    f"`{self._backend.observation_mode}`"
                )
                self._publish_zero_pwm()
                return
            observation, _, _ = build_velocity_normalized_observation(
                state,
                target_position_world=None,
                linear_velocity_scale=self._backend.linear_velocity_scale,
                angular_velocity_scale=self._backend.angular_velocity_scale,
                max_body_velocity=np.minimum(
                    self._max_body_velocity,
                    np.asarray(self._backend.reference_velocity_limit, dtype=np.float32),
                ),
                desired_linear_velocity_body=desired_linear,
                desired_angular_velocity_ypr=desired_angular,
            )
        else:
            self.get_logger().error(f"unknown command mode `{self._active_command.mode}`")
            self._publish_zero_pwm()
            return

        action = self._backend.predict_action(observation)
        if action.shape[0] < 8:
            action = np.pad(action, (0, 8 - action.shape[0]), constant_values=0.0)
        elif action.shape[0] > 8:
            action = action[:8]
        action = np.clip(action.astype(np.float32, copy=False), -1.0, 1.0)

        pwm_msg = Float32MultiArray()
        pwm_msg.data = [float(v) for v in action]
        self._pwm_pub.publish(pwm_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = MotionControllerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except ExternalShutdownException:
        pass
    finally:
        node.destroy_node()


if __name__ == "__main__":
    main()
