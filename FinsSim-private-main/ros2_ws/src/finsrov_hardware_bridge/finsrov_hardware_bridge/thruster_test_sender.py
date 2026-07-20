from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from typing import Dict, Iterable, List


THRUSTER_COUNT = 8
DEFAULT_TOPIC = "/finsrov/thrusters_out"


@dataclass(frozen=True)
class ThrusterPattern:
    name: str
    values: List[float]
    description: str


def _zeros() -> List[float]:
    return [0.0] * THRUSTER_COUNT


def _clamp(value: float, limit: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"value must be finite, got {value!r}")
    limit = abs(float(limit))
    return max(-limit, min(limit, float(value)))


def make_thruster_pattern(mode: str, amplitude: float, *, turn_limit: float = 0.1, index: int | None = None) -> ThrusterPattern:
    """Return Unity-canonical thruster values for hardware mapping tests.

    Canonical order:
      [V_LF, V_LB, V_RB, V_RF, H_LF, H_RF, H_RB, H_LB]

    The aggregate modes follow ControlForPosition.Heuristic:
      vertical: indices 0..3 same sign
      forward/backward: indices 4,5 same sign and 6,7 opposite sign
      turn: indices 4..7 same sign, clamped by turn_limit
    """

    mode = mode.strip().lower().replace("-", "_")
    amp = _clamp(amplitude, 1.0)
    values = _zeros()

    if mode == "stop":
        return ThrusterPattern(mode, values, "all thrusters zero")

    if mode == "index":
        if index is None:
            raise ValueError("--index is required when mode is index")
        if index < 0 or index >= THRUSTER_COUNT:
            raise ValueError(f"--index must be in [0, {THRUSTER_COUNT - 1}], got {index}")
        values[index] = amp
        return ThrusterPattern(mode, values, f"single canonical thruster index {index}")

    if mode in ("up", "ascend"):
        for i in range(4):
            values[i] = amp
        return ThrusterPattern("up", values, "vertical thrusters same positive sign")

    if mode in ("down", "descend", "dive"):
        for i in range(4):
            values[i] = -amp
        return ThrusterPattern("down", values, "vertical thrusters same negative sign")

    if mode in ("forward", "ahead"):
        values[4] = amp
        values[5] = amp
        values[6] = -amp
        values[7] = -amp
        return ThrusterPattern("forward", values, "ControlForPosition positive throttle pattern")

    if mode in ("backward", "back", "reverse"):
        values[4] = -amp
        values[5] = -amp
        values[6] = amp
        values[7] = amp
        return ThrusterPattern("backward", values, "ControlForPosition negative throttle pattern")

    turn_amp = _clamp(amp, turn_limit)
    if mode in ("turn_left", "left", "yaw_left"):
        for i in range(4, 8):
            values[i] = turn_amp
        return ThrusterPattern("turn_left", values, "ControlForPosition positive steering pattern")

    if mode in ("turn_right", "right", "yaw_right"):
        for i in range(4, 8):
            values[i] = -turn_amp
        return ThrusterPattern("turn_right", values, "ControlForPosition negative steering pattern")

    valid = ", ".join(pattern_names())
    raise ValueError(f"unknown mode {mode!r}; valid modes: {valid}")


def pattern_names() -> Iterable[str]:
    return (
        "stop",
        "forward",
        "backward",
        "turn_left",
        "turn_right",
        "up",
        "down",
        "index",
    )


def pattern_table(amplitude: float, *, turn_limit: float = 0.1) -> Dict[str, List[float]]:
    return {
        name: make_thruster_pattern(name, amplitude, turn_limit=turn_limit, index=0 if name == "index" else None).values
        for name in pattern_names()
    }


def create_thruster_test_node(
    *,
    topic: str,
    mode: str,
    amplitude: float,
    rate_hz: float,
    duration_sec: float,
    turn_limit: float,
    index: int | None,
    send_stop_on_exit: bool,
):
    import rclpy
    from rclpy.node import Node
    from std_msgs.msg import Float32MultiArray

    class ThrusterTestSender(Node):
        def __init__(self) -> None:
            super().__init__("send_thruster_test")
            if rate_hz <= 0.0:
                raise ValueError("--rate must be > 0")
            if duration_sec < 0.0:
                raise ValueError("--duration must be >= 0")

            self._pub = self.create_publisher(Float32MultiArray, topic, 10)
            self._pattern = make_thruster_pattern(mode, amplitude, turn_limit=turn_limit, index=index)
            self._rate_hz = float(rate_hz)
            self._duration_sec = float(duration_sec)
            self._send_stop_on_exit = bool(send_stop_on_exit)
            self._start_time = self.get_clock().now()
            self._count = 0
            self._timer = self.create_timer(1.0 / self._rate_hz, self._on_timer)

            self.get_logger().warn(
                "publishing thruster test pattern: "
                f"topic={topic}, mode={self._pattern.name}, rate={self._rate_hz:.1f}Hz, "
                f"duration={self._duration_sec:.2f}s, values={self._pattern.values}, "
                f"description={self._pattern.description}"
            )

        def _on_timer(self) -> None:
            elapsed = (self.get_clock().now() - self._start_time).nanoseconds * 1e-9
            if self._duration_sec > 0.0 and elapsed >= self._duration_sec:
                if self._send_stop_on_exit:
                    self.publish_values(_zeros())
                self.get_logger().info(f"thruster test finished after {elapsed:.2f}s, published {self._count} frames")
                rclpy.shutdown()
                return

            self.publish_values(self._pattern.values)

        def publish_values(self, values: List[float]) -> None:
            msg = Float32MultiArray()
            msg.data = list(values)
            self._pub.publish(msg)
            self._count += 1

    return ThrusterTestSender()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Publish Unity-canonical FinsROV thruster test patterns to /finsrov/thrusters_out. "
            "Use together with hardware_bridge debug echo to verify motor_order and motor_signs."
        )
    )
    parser.add_argument("mode", choices=tuple(pattern_names()), help="test pattern to publish")
    parser.add_argument("--topic", default=DEFAULT_TOPIC, help=f"output topic, default: {DEFAULT_TOPIC}")
    parser.add_argument("--amplitude", type=float, default=0.2, help="test amplitude in [-1, 1], default: 0.2")
    parser.add_argument("--rate", type=float, default=20.0, help="publish rate in Hz, default: 20")
    parser.add_argument("--duration", type=float, default=3.0, help="duration in seconds; 0 means run until Ctrl-C")
    parser.add_argument("--turn-limit", type=float, default=0.1, help="turn mode clamp, matching Unity heuristic default: 0.1")
    parser.add_argument("--index", type=int, default=None, help="canonical thruster index for mode=index")
    parser.add_argument("--no-stop-on-exit", action="store_true", help="do not publish a final all-zero frame")
    parser.add_argument("--print-only", action="store_true", help="print the pattern and exit without ROS publishing")
    return parser


def main() -> None:
    import rclpy

    parser = _build_parser()
    args = parser.parse_args()

    try:
        pattern = make_thruster_pattern(args.mode, args.amplitude, turn_limit=args.turn_limit, index=args.index)
    except ValueError as exc:
        parser.error(str(exc))

    if args.print_only:
        print(f"{pattern.name}: {pattern.values}")
        return

    rclpy.init()
    node = create_thruster_test_node(
        topic=args.topic,
        mode=args.mode,
        amplitude=args.amplitude,
        rate_hz=args.rate,
        duration_sec=args.duration,
        turn_limit=args.turn_limit,
        index=args.index,
        send_stop_on_exit=not args.no_stop_on_exit,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        if not args.no_stop_on_exit:
            node.publish_values(_zeros())
        node.get_logger().info("thruster test interrupted")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
