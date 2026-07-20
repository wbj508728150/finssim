from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field, fields
from typing import Any, Dict, Optional


@dataclass
class UmiEnvironmentConfig:
    """Unity/Gym environment settings for UMI rollout."""

    env_path: Optional[str] = None
    env_base_port: int = 5005
    port_offset: int = 0
    time_scale: float = 1.0
    no_graphics: bool = True
    flatten_branched: bool = True
    allow_multiple_obs: bool = True
    uint8_visual: bool = False
    # Maps each UMI observation key (camera, qysea_camera, depth, depth_cam0,
    # affordance_final, status) to its index in the Unity multi-observation list.
    # Required when the env returns a list instead of a named dict.
    obs_key_map: Optional[Dict[str, int]] = None


@dataclass
class UmiPolicyConfig:
    """Detached UMI policy inference server settings."""

    host: str = "localhost"
    port: int = 8766
    timeout_ms: int = 5000
    steps_per_inference: int = 8
    action_output: str = "thrusters8"


@dataclass
class UmiRolloutConfig:
    """Main rollout configuration used by scripts/rollout.py."""

    name: str = "umi_underwater"
    description: str = "UMI underwater imitation policy rollout in FinsSim."
    env_config: UmiEnvironmentConfig = field(default_factory=UmiEnvironmentConfig)
    policy_config: UmiPolicyConfig = field(default_factory=UmiPolicyConfig)
    max_steps: int = 1000
    seed: int = 42


_CONFIGS: Dict[str, UmiRolloutConfig] = {
    "umi_underwater": UmiRolloutConfig(),
}


def get_config(config_name: str) -> UmiRolloutConfig:
    if config_name not in _CONFIGS:
        raise ValueError(
            f"Unknown config: {config_name}. Available configs: {', '.join(list_configs())}"
        )
    return dataclasses.replace(
        _CONFIGS[config_name],
        env_config=dataclasses.replace(_CONFIGS[config_name].env_config),
        policy_config=dataclasses.replace(_CONFIGS[config_name].policy_config),
    )


def list_configs() -> list[str]:
    return sorted(_CONFIGS)


def merge_args_with_config(args: Any, config: UmiRolloutConfig) -> UmiRolloutConfig:
    env_updates = _matching_arg_values(args, config.env_config)
    policy_updates = {
        "host": getattr(args, "policy_host", None),
        "port": getattr(args, "policy_port", None),
        "timeout_ms": getattr(args, "policy_timeout_ms", None),
        "steps_per_inference": getattr(args, "steps_per_inference", None),
        "action_output": getattr(args, "action_output", None),
    }
    rollout_updates = {
        "max_steps": getattr(args, "max_steps", None),
    }

    if getattr(args, "show_graphics", False):
        env_updates["no_graphics"] = False

    env_config = dataclasses.replace(
        config.env_config,
        **{key: value for key, value in env_updates.items() if value is not None},
    )
    policy_config = dataclasses.replace(
        config.policy_config,
        **{key: value for key, value in policy_updates.items() if value is not None},
    )
    return dataclasses.replace(
        config,
        env_config=env_config,
        policy_config=policy_config,
        **{key: value for key, value in rollout_updates.items() if value is not None},
    )


def _matching_arg_values(args: Any, target: Any) -> dict[str, Any]:
    target_fields = {item.name for item in fields(target)}
    values: dict[str, Any] = {}
    for item in fields(args):
        if item.name in target_fields:
            values[item.name] = getattr(args, item.name)
    return values


__all__ = [
    "UmiEnvironmentConfig",
    "UmiPolicyConfig",
    "UmiRolloutConfig",
    "get_config",
    "list_configs",
    "merge_args_with_config",
]
