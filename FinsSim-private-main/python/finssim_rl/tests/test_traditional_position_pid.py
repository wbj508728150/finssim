import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from finssim_rl.models.pid_controller import PIDController  # noqa: E402
from finssim_rl.models.traditional_position_pid import TraditionalPositionPIDModel  # noqa: E402


def _build_pose20_obs() -> np.ndarray:
    obs = np.zeros(20, dtype=np.float32)
    obs[0:3] = np.array([1.0, -2.0, 0.5], dtype=np.float32)
    obs[3:7] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    obs[7:10] = np.array([0.2, -1.0, -0.1], dtype=np.float32)
    obs[10:14] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return obs


def test_disable_logging_suppresses_pid_and_model_prints() -> bool:
    controller = PIDController(
        action_dim=6,
        device="cpu",
        use_thrust_allocator=False,
        debug_print_interval=1,
    )
    model = TraditionalPositionPIDModel(
        controller=controller,
        action_dim=6,
        enable_logging=False,
    )

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        action, _ = model.predict(_build_pose20_obs(), deterministic=True)

    return bool(
        controller.debug_print_interval == 0
        and np.asarray(action).shape == (6,)
        and buffer.getvalue() == ""
    )


def test_enable_logging_keeps_debug_output() -> bool:
    controller = PIDController(
        action_dim=6,
        device="cpu",
        use_thrust_allocator=False,
        debug_print_interval=1,
    )
    model = TraditionalPositionPIDModel(
        controller=controller,
        action_dim=6,
        enable_logging=True,
    )

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        action, _ = model.predict(_build_pose20_obs(), deterministic=True)

    output = buffer.getvalue()
    return bool(
        np.asarray(action).shape == (6,)
        and "[PID Step 1]" in output
        and "[TraditionalPositionPID INFO]" in output
    )


def main() -> bool:
    tests = [
        ("disable logging suppresses pid/model prints", test_disable_logging_suppresses_pid_and_model_prints),
        ("enable logging keeps debug output", test_enable_logging_keeps_debug_output),
    ]

    all_passed = True
    for name, fn in tests:
        passed = bool(fn())
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] {name}")
        all_passed = all_passed and passed
    return all_passed


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
