from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class UmiActionMapper:
    """Map UMI's 6D policy action to FinsSim canonical thrusters.

    The UMI underwater diffusion policy outputs a 6D action per step. In the
    reference deployment (``umi_aquatic/deployment/eval_node.py`` +
    ``controller_subprocess_deploy.py``) those 6 values are written into a
    14-element QYSEA ROV command at indices ``[0, 1, 2, 3, 5, 6]``, which the
    ROV controller interprets as joystick channels:

    - ``action[0]`` -> left joystick left/right  -> **strafe / lateral**
    - ``action[1]`` -> left joystick up/down     -> **vertical / depth** (up is positive)
    - ``action[2]`` -> right joystick left/right  -> **yaw**
    - ``action[3]`` -> right joystick up/down     -> **forward / backward**
    - ``action[4]`` -> gripper *close* trigger (>0.40)
    - ``action[5]`` -> gripper *open* trigger (>0.40)

    FinsSim thrusters use the Unity canonical order:
    ``[V_LF, V_LB, V_RB, V_RF, H_LF, H_RF, H_RB, H_LB]`` where the four ``V_*``
    are vertical (heave) thrusters and the four ``H_*`` are horizontal
    (surge/sway/yaw) thrusters. The FinsSim vehicle has no gripper, so the two
    gripper channels are dropped when producing thrusters.
    """

    horizontal_scale: float = 1.0
    vertical_scale: float = 1.0
    yaw_scale: float = 0.5
    max_abs: float = 1.0

    def movement6_to_thrusters8(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32).reshape(-1)
        if action.size < 4:
            raise ValueError(
                f"UMI action must have at least 4 movement values, got {action.size}"
            )

        strafe = float(action[0])   # left joystick L/R
        vertical = float(action[1])  # left joystick U/D (up positive)
        yaw = float(action[2])       # right joystick L/R
        forward = float(action[3])   # right joystick U/D
        # action[4] = gripper close, action[5] = gripper open -> no thruster on FinsSim.

        vertical_cmd = self.vertical_scale * vertical
        horizontal_forward = self.horizontal_scale * forward
        horizontal_strafe = self.horizontal_scale * strafe
        yaw_cmd = self.yaw_scale * yaw

        thrusters = np.array(
            [
                vertical_cmd,
                vertical_cmd,
                vertical_cmd,
                vertical_cmd,
                horizontal_forward + horizontal_strafe - yaw_cmd,
                horizontal_forward - horizontal_strafe + yaw_cmd,
                horizontal_forward + horizontal_strafe + yaw_cmd,
                horizontal_forward - horizontal_strafe - yaw_cmd,
            ],
            dtype=np.float32,
        )
        return np.clip(thrusters, -self.max_abs, self.max_abs)

    def select_executable_actions(
        self,
        policy_action: np.ndarray,
        steps_per_inference: int = 8,
        output: str = "thrusters8",
    ) -> np.ndarray:
        actions = np.asarray(policy_action, dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]

        selected = actions[:steps_per_inference]
        if output == "movement6":
            return selected
        if output == "thrusters8":
            return np.stack([self.movement6_to_thrusters8(row) for row in selected], axis=0)
        raise ValueError("output must be 'movement6' or 'thrusters8'")