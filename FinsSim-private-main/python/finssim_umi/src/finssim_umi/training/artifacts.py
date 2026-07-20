from __future__ import annotations

from pathlib import Path
from typing import Any


def resolve_rollout_output_paths(args: Any, backend: str = "umi") -> Path:
    """Resolve standard output paths on an args-like object."""
    exp_name = getattr(args, "exp_name", "") or getattr(args, "config", "default")
    output_dir = (
        Path(args.output_dir)
        if getattr(args, "output_dir", None)
        else Path("artifacts") / "runs" / backend / exp_name
    )
    args.output_dir = str(output_dir)

    if getattr(args, "log_dir", None) is None:
        args.log_dir = str(output_dir / "logs")
    if getattr(args, "checkpoint_dir", None) is None:
        args.checkpoint_dir = str(output_dir / "checkpoints")
    if getattr(args, "tensorboard_dir", None) is None:
        args.tensorboard_dir = str(output_dir / "tensorboard")

    return output_dir
