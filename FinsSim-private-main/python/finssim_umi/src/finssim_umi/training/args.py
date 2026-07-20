from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class RolloutArgs:
    """CLI arguments for UMI rollout scripts."""

    config: str = field(
        default="umi_underwater",
        metadata={"help": "Configuration name, e.g. umi_underwater."},
    )
    exp_name: str = field(
        default="",
        metadata={"help": "Experiment name for artifacts."},
    )

    output_dir: Optional[str] = field(
        default=None,
        metadata={"help": "FinsSim artifact run directory."},
    )
    log_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Log directory."},
    )
    checkpoint_dir: Optional[str] = field(
        default=None,
        metadata={"help": "Checkpoint directory."},
    )
    tensorboard_dir: Optional[str] = field(
        default=None,
        metadata={"help": "TensorBoard directory."},
    )
    resolved_config: Optional[str] = field(
        default=None,
        metadata={"help": "Path to resolved FinsSim config YAML."},
    )

    env_path: Optional[str] = field(
        default=None,
        metadata={"help": "Path to Unity environment executable."},
    )
    env_base_port: Optional[int] = field(
        default=None,
        metadata={"help": "Unity base port."},
    )
    port_offset: Optional[int] = field(
        default=None,
        metadata={"help": "Unity worker/port offset."},
    )
    time_scale: Optional[float] = field(
        default=None,
        metadata={"help": "Unity simulation time scale."},
    )
    show_graphics: bool = field(
        default=False,
        metadata={"help": "Show Unity graphics window."},
    )

    policy_host: Optional[str] = field(
        default=None,
        metadata={"help": "Detached UMI policy server host."},
    )
    policy_port: Optional[int] = field(
        default=None,
        metadata={"help": "Detached UMI policy server port."},
    )
    policy_timeout_ms: Optional[int] = field(
        default=None,
        metadata={"help": "Policy server timeout in milliseconds."},
    )
    steps_per_inference: Optional[int] = field(
        default=None,
        metadata={"help": "Number of predicted actions to execute per inference."},
    )
    action_output: Optional[str] = field(
        default=None,
        metadata={"help": "Action output mode: thrusters8 or movement6."},
    )
    max_steps: Optional[int] = field(
        default=None,
        metadata={"help": "Maximum simulator steps for one rollout."},
    )
    smoke_no_env: bool = field(
        default=False,
        metadata={"help": "Validate config without creating Unity/FinsSim env."},
    )
    debug: bool = field(
        default=False,
        metadata={"help": "Wait for debugpy attach before rollout."},
    )


Args = RolloutArgs
