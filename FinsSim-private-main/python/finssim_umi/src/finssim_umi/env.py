"""Self-contained Unity environment factory for UMI rollout.

finssim_umi previously reused ``finssim_rl.models.make_unity_env``, which pulled
the entire single-agent RL stack (torch, ray, stable-baselines3, mlagents) and
pinned Python to 3.10.12. UMI rollout only needs the thin ``mlagents-envs`` gym
wrapper, so this module provides an equivalent factory with no finssim_rl
dependency. ``mlagents_envs`` is imported lazily inside the factory so the rest
of finssim_umi (config, adapters, smoke tests) stays importable without it.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    from finssim_umi.training.config import UmiEnvironmentConfig


def _print_obs_space_structure(obs_space, prefix: str = "obs") -> None:
    """Recursively print an observation space so the Unity obs layout is visible.

    UMI rollout needs to know which entry of the Unity multi-observation list is
    the camera image and which is the status vector, so it can be mapped via
    ``env_config.obs_key_map``. Printing the structure at connect time makes that
    mapping obvious instead of guesswork.
    """
    from gymnasium import spaces

    if isinstance(obs_space, spaces.Box):
        print(f"[ObsSpace] {prefix}: Box shape={obs_space.shape}, dtype={obs_space.dtype}")
        return
    if isinstance(obs_space, spaces.Tuple):
        print(f"[ObsSpace] {prefix}: Tuple branches={len(obs_space.spaces)}")
        for i, sub in enumerate(obs_space.spaces):
            _print_obs_space_structure(sub, prefix=f"{prefix}[{i}]")
        return
    if isinstance(obs_space, spaces.Dict):
        print(f"[ObsSpace] {prefix}: Dict keys={list(obs_space.spaces.keys())}")
        for key, sub in obs_space.spaces.items():
            _print_obs_space_structure(sub, prefix=f"{prefix}.{key}")
        return
    print(f"[ObsSpace] {prefix}: Unsupported space type={type(obs_space).__name__}")


def make_unity_env(
    env_path: str,
    rank: int,
    env_config: "UmiEnvironmentConfig",
) -> Callable:
    """Create a factory that builds a single Gym-wrapped Unity environment.

    Args:
        env_path: Path to the Unity environment executable (binary build).
        rank: Environment index, added to ``port_offset`` to keep worker ids unique.
        env_config: UMI environment settings (ports, graphics, obs flags, time scale).

    Returns:
        A zero-arg callable that constructs and returns the wrapped env. Matches
        the ``finssim_rl.models.make_unity_env`` contract so callers are drop-in.
    """

    def _init():
        try:
            from mlagents_envs.environment import UnityEnvironment
            from mlagents_envs.envs.unity_gym_env import UnityToGymWrapper
            from mlagents_envs.side_channel.engine_configuration_channel import (
                EngineConfigurationChannel,
            )
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise ImportError(
                "Running a UMI rollout against Unity requires mlagents-envs. "
                "Install it with:  pip install 'finssim-umi[unity]'  (or  pip install "
                "mlagents-envs==1.1.0 )."
            ) from exc

        channel = EngineConfigurationChannel()

        # Each parallel env needs a unique worker_id.
        unity_env = UnityEnvironment(
            file_name=env_path,
            side_channels=[channel],
            no_graphics=env_config.no_graphics,
            worker_id=env_config.port_offset + rank,
            base_port=env_config.env_base_port,
        )

        env = UnityToGymWrapper(
            unity_env,
            uint8_visual=env_config.uint8_visual,
            flatten_branched=env_config.flatten_branched,
            allow_multiple_obs=env_config.allow_multiple_obs,
        )

        if rank == 0:
            print(
                f"[UnityEnv] allow_multiple_obs={env_config.allow_multiple_obs}, "
                f"flatten_branched={env_config.flatten_branched}, "
                f"uint8_visual={env_config.uint8_visual}, "
                f"base_port={env_config.env_base_port}, "
                f"worker_id={env_config.port_offset + rank}"
            )
            _print_obs_space_structure(env.observation_space)

        channel.set_configuration_parameters(time_scale=env_config.time_scale)

        return env

    return _init


__all__ = ["make_unity_env"]