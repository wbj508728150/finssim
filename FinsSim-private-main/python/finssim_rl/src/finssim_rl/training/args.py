"""
命令行参数和通用配置
"""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TrainArgs:
    """通用训练参数"""
    
    # 实验配置
    config: str = field(
        metadata={"help": "Configuration name (e.g., ppo_chase, sac_default)"}
    )
    exp_name: str = field(
        default="",
        metadata={"help": "Experiment name for logging"}
    )
    
    # 恢复和覆盖选项
    resume: bool = field(
        default=False,
        metadata={"help": "Resume training from the last checkpoint"}
    )
    overwrite: bool = field(
        default=False,
        metadata={"help": "Overwrite existing experiment directory"}
    )
    debug: bool = field(
        default=False,
        metadata={"help": "Wait for a debugpy debugger to attach before training"}
    )
    
    # 路径配置
    env_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to Unity environment executable"}
    )
    log_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Log directory (auto-generated if not specified)"}
    )
    checkpoint_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint directory (auto-generated if not specified)"}
    )
    tensorboard_dir: Optional[str] = field(
        default=None,
        metadata={"help": "TensorBoard directory (auto-generated if not specified)"}
    )
    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "FinsSim artifact run directory"}
    )
    resolved_config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to the resolved FinsSim config YAML"}
    )
    
    # 并行处理
    num_envs: Optional[int] = field(
        default=None,
        metadata={"help": "Number of parallel environments"}
    )
    time_scale: Optional[float] = field(
        default=None,
        metadata={"help": "Unity simulation time scale"}
    )
    show_graphics: bool = field(
        default=False,
        metadata={"help": "Show the Unity graphics window during training"}
    )
    
    # 设备配置
    device: str = field(
        default="cuda",
        metadata={"help": "Device to use (cuda or cpu)"}
    )

    # unity端口偏移
    port_offset: Optional[int] = field(
        default=None,
        metadata={"help": "Port offset for Unity environments"}
    )
    
    env_base_port: Optional[int] = field(
        default=None,
        metadata={"help": "Base port for Unity environments"}
    )
    
    def __post_init__(self):
        """Paths are resolved in scripts.train after exp_name is finalized."""


Args = TrainArgs
