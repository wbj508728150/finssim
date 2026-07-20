from __future__ import annotations

import os
import sys
import argparse
import dataclasses
from pathlib import Path

try:
    import tyro
except ImportError:  # pragma: no cover - exercised in lightweight local envs
    tyro = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from finssim_umi.rollout import UmiRolloutRunner
from finssim_umi.training.args import RolloutArgs
from finssim_umi.training.artifacts import resolve_rollout_output_paths
from finssim_umi.training.config import get_config, list_configs, merge_args_with_config


def _maybe_make_env(args: RolloutArgs, config):
    if args.smoke_no_env:
        return None
    if not config.env_config.env_path:
        raise ValueError("No Unity environment path specified. Use --env-path or set it in config.")

    try:
        from finssim_rl.models import make_unity_env
    except Exception as exc:
        raise ImportError(
            "UMI rollout currently reuses finssim_rl.models.make_unity_env. "
            "Install or expose finssim_rl before running against Unity."
        ) from exc

    return make_unity_env(config.env_config.env_path, 0, config.env_config)()


def main(args: RolloutArgs) -> None:
    try:
        config = get_config(args.config)
    except ValueError as exc:
        print(f"Error: {exc}")
        print(f"\nAvailable configs: {', '.join(list_configs())}")
        return

    if args.exp_name == "":
        args.exp_name = args.config
    resolve_rollout_output_paths(args)
    config = merge_args_with_config(args, config)

    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.tensorboard_dir, exist_ok=True)

    print(f"\n{'=' * 60}")
    print(f"Configuration: {config.name}")
    print(f"Experiment Name: {args.exp_name}")
    print(f"Unity Env Path: {config.env_config.env_path}")
    print(f"Unity Graphics: {'shown' if not config.env_config.no_graphics else 'hidden'}")
    print(f"Policy Endpoint: {config.policy_config.host}:{config.policy_config.port}")
    print(f"Steps per Inference: {config.policy_config.steps_per_inference}")
    print(f"Action Output: {config.policy_config.action_output}")
    print(f"Output Directory: {args.output_dir}")
    if args.resolved_config:
        print(f"Resolved FinsSim Config: {args.resolved_config}")
    print(f"{'=' * 60}\n")

    env = _maybe_make_env(args, config)
    try:
        steps = UmiRolloutRunner(config, env=env, require_env=not args.smoke_no_env).run()
        print(f"UMI rollout completed: {steps} simulator steps")
    finally:
        if env is not None and hasattr(env, "close"):
            env.close()


def _argparse_cli() -> RolloutArgs:
    parser = argparse.ArgumentParser(description="Run UMI rollout in FinsSim.")
    defaults = RolloutArgs()
    bool_fields = {"smoke_no_env", "show_graphics", "debug"}
    int_fields = {"env_base_port", "port_offset", "policy_port", "policy_timeout_ms", "steps_per_inference", "max_steps"}
    float_fields = {"time_scale"}
    for item in dataclasses.fields(RolloutArgs):
        flag = "--" + item.name.replace("_", "-")
        default = getattr(defaults, item.name)
        if item.name in bool_fields:
            parser.add_argument(flag, action="store_true", default=default)
        else:
            if item.name in int_fields:
                value_type = int
            elif item.name in float_fields:
                value_type = float
            else:
                value_type = type(default) if default is not None else str
            parser.add_argument(flag, default=default, type=value_type)
    namespace = parser.parse_args()
    return RolloutArgs(**vars(namespace))


if __name__ == "__main__":
    args = tyro.cli(RolloutArgs) if tyro is not None else _argparse_cli()
    if args.debug:
        import debugpy

        debugpy.listen(("0.0.0.0", 10094))
        print("Waiting for debugger attach on port 10094...")
        debugpy.wait_for_client()
    main(args)
