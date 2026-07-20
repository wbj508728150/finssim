from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


UMI_OBS_SHAPES: dict[str, tuple[int, ...]] = {
    "camera": (3, 224, 224),
    "qysea_camera": (3, 224, 224),
    "depth": (1, 224, 224),
    "depth_cam0": (1, 224, 224),
    "affordance_final": (1, 112, 112),
    "status": (3,),
}


def _nearest_resize_chw(array: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    target_c, target_h, target_w = shape
    arr = np.asarray(array)

    if arr.ndim == 2:
        arr = arr[None, :, :]
    elif arr.ndim == 3 and arr.shape[-1] in {1, 3, 4}:
        arr = np.moveaxis(arr[..., :target_c], -1, 0)
    elif arr.ndim != 3:
        raise ValueError(f"Expected HxW, HxWxC, or CxHxW image, got shape {arr.shape}")

    if arr.shape[0] == 1 and target_c == 3:
        arr = np.repeat(arr, 3, axis=0)
    elif arr.shape[0] == 3 and target_c == 1:
        arr = arr.mean(axis=0, keepdims=True)
    elif arr.shape[0] != target_c:
        raise ValueError(f"Expected {target_c} channels, got {arr.shape[0]}")

    _, src_h, src_w = arr.shape
    if (src_h, src_w) != (target_h, target_w):
        y_idx = np.linspace(0, src_h - 1, target_h).round().astype(np.int64)
        x_idx = np.linspace(0, src_w - 1, target_w).round().astype(np.int64)
        arr = arr[:, y_idx][:, :, x_idx]

    arr = arr.astype(np.float32, copy=False)
    if arr.size and arr.max() > 1.5:
        arr = arr / 255.0
    return arr


@dataclass
class UmiObservationAdapter:
    """Build UMI policy observations from simulator frames.

    The adapter maintains the two-step observation history expected by the
    canonical UMI underwater diffusion config.
    """

    horizon: int = 2
    required_keys: tuple[str, ...] = tuple(UMI_OBS_SHAPES)
    fill_missing: bool = True
    _history: dict[str, deque[np.ndarray]] = field(default_factory=dict, init=False)

    def reset(self) -> None:
        self._history.clear()

    def append(self, sim_obs: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        for key in self.required_keys:
            value = sim_obs.get(key)
            if value is None:
                if not self.fill_missing:
                    raise KeyError(f"Missing required UMI observation key: {key}")
                frame = np.zeros(UMI_OBS_SHAPES[key], dtype=np.float32)
            elif key == "status":
                frame = np.asarray(value, dtype=np.float32).reshape(-1)
                if frame.shape != UMI_OBS_SHAPES[key]:
                    raise ValueError(f"status must have shape {UMI_OBS_SHAPES[key]}, got {frame.shape}")
            else:
                frame = _nearest_resize_chw(np.asarray(value), UMI_OBS_SHAPES[key])

            history = self._history.setdefault(key, deque(maxlen=self.horizon))
            history.append(frame)
            while len(history) < self.horizon:
                history.appendleft(frame.copy())

        return self.as_policy_obs()

    def as_policy_obs(self) -> dict[str, np.ndarray]:
        policy_obs: dict[str, np.ndarray] = {}
        for key in self.required_keys:
            history = self._history.get(key)
            if not history:
                if not self.fill_missing:
                    raise RuntimeError(f"No history available for observation key: {key}")
                frame = np.zeros(UMI_OBS_SHAPES[key], dtype=np.float32)
                history = deque([frame.copy() for _ in range(self.horizon)], maxlen=self.horizon)
                self._history[key] = history
            policy_obs[key] = np.stack(list(history), axis=0).astype(np.float32, copy=False)
        return policy_obs
