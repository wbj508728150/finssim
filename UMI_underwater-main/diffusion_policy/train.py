from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Dict, List

import yaml


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _resolve_local_defaults(config_path: Path, cfg: Dict[str, Any]) -> Dict[str, Any]:
    defaults = cfg.get("defaults", [])
    if not isinstance(defaults, list):
        return cfg

    merged_defaults: Dict[str, Any] = {}
    for entry in defaults:
        if entry == "_self_":
            continue
        if isinstance(entry, dict):
            for group, name in entry.items():
                if group == "_self_":
                    continue
                group_file = config_path.parent / group / f"{name}.yaml"
                if group_file.exists():
                    merged_defaults[group] = _load_yaml(group_file)

    cfg_wo_defaults = {k: v for k, v in cfg.items() if k != "defaults"}
    return _deep_merge(merged_defaults, cfg_wo_defaults)


def validate_training_config(cfg: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    for key in ["_target_", "policy", "dataloader", "training", "task"]:
        if key not in cfg:
            errors.append(f"Missing key: {key}")
    task = cfg.get("task", {})
    for task_key in ["dataset_path", "shape_meta"]:
        if task_key not in task:
            errors.append(f"Missing task key: task.{task_key}")
    return errors


def resolve_default_config() -> Path:
    base = Path(__file__).resolve().parent / "configs"
    return base / "train_diffusion_underwater.yaml"


def resolve_profile_config(profile: str | None = None) -> Path:
    """Backward-compatible alias for older internal callers."""
    if profile not in (None, "underwater"):
        raise ValueError(
            f"Unknown profile: {profile}. This release exposes one canonical config via resolve_default_config()."
        )
    return resolve_default_config()


def load_training_config(
    config_path: Path,
    local_override_path: Path | None = None,
) -> Dict[str, Any]:
    cfg = _resolve_local_defaults(config_path, _load_yaml(config_path))
    if local_override_path is not None:
        cfg = _deep_merge(cfg, _load_yaml(local_override_path))
    return cfg


def run_training(
    config_path: Path,
    local_override_path: Path | None = None,
    upstream_root: Path | None = None,
    dry_run: bool = False,
    print_config: bool = False,
) -> int:
    cfg = load_training_config(config_path, local_override_path)
    errors = validate_training_config(cfg)
    if errors:
        for error in errors:
            print("ERROR:", error)
        return 2

    if print_config or dry_run:
        print(yaml.safe_dump(cfg, sort_keys=False))

    if dry_run:
        return 0

    if upstream_root is None:
        env_root = os.environ.get("UMI_UPSTREAM_ROOT")
        if env_root:
            upstream_root = Path(env_root)

    if upstream_root is None:
        print("ERROR: upstream root not provided. Use --upstream-root or UMI_UPSTREAM_ROOT.")
        return 2

    train_script = upstream_root / "train.py"
    if not train_script.exists():
        print(f"ERROR: upstream train.py not found: {train_script}")
        return 2

    with tempfile.TemporaryDirectory(prefix="umi_underwater_dp_cfg_") as tmp_dir:
        cfg_dir = Path(tmp_dir)
        cfg_name = "train_diffusion_generated"
        cfg_path = cfg_dir / f"{cfg_name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

        cmd = [
            sys.executable,
            str(train_script),
            "--config-path",
            str(cfg_dir),
            "--config-name",
            cfg_name,
        ]

        env = os.environ.copy()
        old_pp = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            os.pathsep.join([str(upstream_root), old_pp]) if old_pp else str(upstream_root)
        )

        result = subprocess.run(
            cmd,
            cwd=str(upstream_root),
            env=env,
            check=False,
        )
        return result.returncode
