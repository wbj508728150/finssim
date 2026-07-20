from __future__ import annotations

import time
from typing import Any

import numpy as np
import zmq


class AffordanceClient:
    """ZMQ client for affordance inference used by deployment eval nodes.

    Supports both depth-first and legacy RGB request formats so older servers
    can still be used while newer depth-aware servers are adopted.
    """

    def __init__(self, host: str = "localhost", port: int = 8765, timeout: int = 5000):
        self.host = host
        self.port = port
        self.timeout = timeout

        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.RCVTIMEO, timeout)
        self.socket.setsockopt(zmq.SNDTIMEO, timeout)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.connect(f"tcp://{host}:{port}")

        self._goal_rgb: np.ndarray | None = None
        self._goal_depth: np.ndarray | None = None

    def _request(self, payload: dict[str, Any]) -> Any:
        start = time.monotonic()
        self.socket.send_pyobj(payload)
        response = self.socket.recv_pyobj()
        _ = time.monotonic() - start
        return response

    @staticmethod
    def _to_depth_float(depth: np.ndarray) -> np.ndarray:
        arr = np.asarray(depth)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr[..., 0]
        if arr.ndim != 2:
            raise ValueError(f"Depth array must be 2D or HxWx1, got shape {arr.shape}")
        return arr.astype(np.float32, copy=False)

    @staticmethod
    def _depth_to_rgb_u8(depth: np.ndarray) -> np.ndarray:
        arr = np.asarray(depth, dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
        arr = np.clip(arr, 0.0, 1.0)
        arr_u8 = (arr * 255.0).astype(np.uint8)
        return np.repeat(arr_u8[..., None], 3, axis=-1)

    @staticmethod
    def _ensure_rgb(goal_rgb: np.ndarray) -> np.ndarray:
        arr = np.asarray(goal_rgb)
        if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"RGB image must be HxWx3 or 3xHxW, got shape {arr.shape}")
        return arr

    def set_goal_image(self, goal_rgb: np.ndarray) -> None:
        goal = self._ensure_rgb(goal_rgb)

        # Prefer explicit command name, then fallback to legacy name.
        errors: list[str] = []
        for payload in (
            {"command": "set_goal_image", "goal_rgb": goal},
            {"command": "set_goal", "goal_rgb": goal},
        ):
            try:
                response = self._request(payload)
            except Exception as exc:
                errors.append(str(exc))
                continue

            if isinstance(response, dict) and response.get("error"):
                errors.append(str(response["error"]))
                continue

            self._goal_rgb = goal
            self._goal_depth = None
            return

        raise RuntimeError(
            "Failed to set goal image on affordance server. "
            f"Attempted commands returned: {errors}"
        )

    def set_goal_depth(self, goal_depth: np.ndarray) -> None:
        goal = self._to_depth_float(goal_depth)

        # Preferred depth-native protocol.
        try:
            response = self._request({"command": "set_goal_depth", "goal_depth": goal})
            if isinstance(response, dict) and response.get("error"):
                raise RuntimeError(str(response["error"]))
            self._goal_depth = goal
            return
        except Exception:
            # Fallback for legacy RGB-only servers.
            pseudo_rgb = self._depth_to_rgb_u8(goal)
            self.set_goal_image(pseudo_rgb)
            self._goal_depth = goal

    def get_affordance(self, current_rgb: np.ndarray, goal_rgb: np.ndarray | None = None) -> np.ndarray:
        current = self._ensure_rgb(current_rgb)

        if goal_rgb is not None:
            goal = self._ensure_rgb(goal_rgb)
            payload = {"current_rgb": current, "goal_rgb": goal}
        elif self._goal_rgb is not None:
            payload = {"current_rgb": current, "goal_rgb": self._goal_rgb}
        else:
            payload = {"rgb": current}

        response = self._request(payload)
        if isinstance(response, dict) and response.get("error"):
            raise RuntimeError(f"Affordance server error: {response['error']}")
        if not isinstance(response, np.ndarray):
            raise TypeError(f"Expected numpy array affordance map, got {type(response)}")
        return response.astype(np.float32, copy=False)

    def get_affordance_depth(
        self,
        current_depth: np.ndarray,
        goal_depth: np.ndarray | None = None,
    ) -> np.ndarray:
        current = self._to_depth_float(current_depth)
        goal = self._to_depth_float(goal_depth) if goal_depth is not None else self._goal_depth

        payload: dict[str, Any] = {"current_depth": current}
        if goal is not None:
            payload["goal_depth"] = goal

        # Try depth-native protocol first.
        try:
            response = self._request(payload)
            if isinstance(response, dict) and response.get("error"):
                raise RuntimeError(str(response["error"]))
            if not isinstance(response, np.ndarray):
                raise TypeError(f"Expected numpy array affordance map, got {type(response)}")
            return response.astype(np.float32, copy=False)
        except Exception:
            # Fallback to RGB protocol for legacy servers.
            current_rgb = self._depth_to_rgb_u8(current)
            goal_rgb = self._depth_to_rgb_u8(goal) if goal is not None else None
            return self.get_affordance(current_rgb=current_rgb, goal_rgb=goal_rgb)

    def close(self) -> None:
        self.socket.close()
        self.context.term()

    def __enter__(self) -> "AffordanceClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
