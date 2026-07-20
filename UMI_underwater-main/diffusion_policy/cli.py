from __future__ import annotations

import argparse
from pathlib import Path

from diffusion_policy.tools.schema import inspect_diffusion_zarr, print_report
from diffusion_policy.train import resolve_default_config, run_training


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m diffusion_policy.cli",
        description="Diffusion-policy launcher and dataset schema inspector.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    train = subparsers.add_parser("train", help="Run diffusion-policy training launcher.")
    train.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to explicit training config yaml (default: canonical diffusion config).",
    )
    train.add_argument(
        "--local-overrides",
        type=Path,
        default=None,
        help="Optional local override yaml with machine-specific paths.",
    )
    train.add_argument(
        "--upstream-root",
        type=Path,
        default=None,
        help="Path to upstream universal_manipulation_interface root containing train.py.",
    )
    train.add_argument("--dry-run", action="store_true", help="Print merged config only.")
    train.add_argument("--print-config", action="store_true", help="Print merged config before launch.")

    inspect_cmd = subparsers.add_parser("inspect-zarr", help="Validate diffusion zarr schema.")
    inspect_cmd.add_argument("zarr_path", type=Path, help="Path to zarr dataset.")

    return parser


def main() -> int:
    parser = _build_parser()
    args = parser.parse_args()

    if args.command == "train":
        config_path = args.config or resolve_default_config()
        return run_training(
            config_path=config_path,
            local_override_path=args.local_overrides,
            upstream_root=args.upstream_root,
            dry_run=args.dry_run,
            print_config=args.print_config,
        )

    if args.command == "inspect-zarr":
        report = inspect_diffusion_zarr(args.zarr_path)
        print_report(report)
        return 0 if report.ok else 2

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
