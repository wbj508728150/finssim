"""
环境创建和管理
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Callable
from gymnasium import spaces

if TYPE_CHECKING:
    from finssim_rl.training.config import BaseEnvironmentConfig


def _print_obs_space_structure(obs_space, prefix: str = "obs") -> None:
    """递归打印观测空间结构，便于核对 Unity 观测维度。"""
    if isinstance(obs_space, spaces.Box):
        print(f"[ObsSpace] {prefix}: Box shape={obs_space.shape}, dtype={obs_space.dtype}")
        return
    if isinstance(obs_space, spaces.Tuple):
        print(f"[ObsSpace] {prefix}: Tuple branches={len(obs_space.spaces)}")
        for i, sub in enumerate(obs_space.spaces):
            _print_obs_space_structure(sub, prefix=f"{prefix}[{i}]")
        return
    if isinstance(obs_space, spaces.Dict):
        keys = list(obs_space.spaces.keys())
        print(f"[ObsSpace] {prefix}: Dict keys={keys}")
        for key, sub in obs_space.spaces.items():
            _print_obs_space_structure(sub, prefix=f"{prefix}.{key}")
        return

    print(f"[ObsSpace] {prefix}: Unsupported space type={type(obs_space).__name__}")


def make_unity_env(
    env_path: str,
    rank: int,
    env_config: BaseEnvironmentConfig,
) -> Callable:
    """
    创建单个 Unity 环境的工厂函数
    
    Args:
        env_path: Unity 环境可执行文件路径
        rank: 环境索引（用于区分 worker_id）
        env_config: 环境配置
    
    Returns:
        返回一个初始化函数，用于 SubprocVecEnv
    """

    def _init():
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.envs.unity_gym_env import UnityToGymWrapper
        from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

        channel = EngineConfigurationChannel()
        
        # 创建 Unity 环境（每个进程的 worker_id 必须唯一）
        unity_env = UnityEnvironment(
            file_name=env_path,
            side_channels=[channel],
            no_graphics=env_config.no_graphics,
            worker_id=env_config.port_offset + rank,
            base_port=env_config.env_base_port,
            # base_port=5005,  # 可选：指定基础端口，确保不同实验之间不冲突
        )
        
        # 转换为 Gym 环境
        env = UnityToGymWrapper(
            unity_env,
            uint8_visual=env_config.uint8_visual,
            flatten_branched=env_config.flatten_branched,
            allow_multiple_obs=env_config.allow_multiple_obs,
        )

        # 只在第一个并行环境打印，避免多进程日志刷屏。
        if rank == 0:
            print(
                f"[UnityEnv] allow_multiple_obs={env_config.allow_multiple_obs}, "
                f"flatten_branched={env_config.flatten_branched}, uint8_visual={env_config.uint8_visual}"
            )
            _print_obs_space_structure(env.observation_space)
        
        # 设置时间缩放
        channel.set_configuration_parameters(time_scale=env_config.time_scale)
        
        return env

    return _init

def make_unity_env_for_eval(
    env_path: str, 
    env_config: BaseEnvironmentConfig,
    no_graphics: bool = True,
    time_scale: float = 1.0,
    worker_id: int | None = None,
    base_port: int | None = None,
    window_width: int | None = None,
    window_height: int | None = None,
) -> Callable:
    """
    创建用于评估的 Unity 环境工厂函数（单环境，实时速度）
    
    Args:
        env_path: Unity 环境可执行文件路径
        env_config: 环境配置
    
    Returns:
        返回一个初始化函数，用于创建评估环境
    """

    def _init():
        from mlagents_envs.environment import UnityEnvironment
        from mlagents_envs.envs.unity_gym_env import UnityToGymWrapper
        from mlagents_envs.side_channel.engine_configuration_channel import EngineConfigurationChannel

        channel = EngineConfigurationChannel()
        additional_args = None
        if not no_graphics and window_width is not None and window_height is not None:
            additional_args = [
                "-screen-width",
                str(int(window_width)),
                "-screen-height",
                str(int(window_height)),
            ]
        
        # 创建 Unity 环境
        unity_env = UnityEnvironment(
            file_name=env_path,
            side_channels=[channel],
            no_graphics=no_graphics,
            worker_id=env_config.port_offset if worker_id is None else worker_id,
            base_port=env_config.env_base_port if base_port is None else base_port,
            additional_args=additional_args,
        )
        
        # 转换为 Gym 环境
        env = UnityToGymWrapper(
            unity_env,
            uint8_visual=env_config.uint8_visual,
            flatten_branched=env_config.flatten_branched,
            allow_multiple_obs=env_config.allow_multiple_obs,
        )

        print(
            f"[UnityEvalEnv] allow_multiple_obs={env_config.allow_multiple_obs}, "
            f"flatten_branched={env_config.flatten_branched}, uint8_visual={env_config.uint8_visual}, "
            f"base_port={env_config.env_base_port if base_port is None else base_port}, "
            f"worker_id={env_config.port_offset if worker_id is None else worker_id}, "
            f"window={window_width}x{window_height if not no_graphics else 'headless'}"
        )
        _print_obs_space_structure(env.observation_space)
        
        # 设置时间缩放为 1.0（评估时使用实时速度）
        channel.set_configuration_parameters(time_scale=time_scale)
        
        return env

    return _init
