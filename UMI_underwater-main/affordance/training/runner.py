from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import List

import yaml

from affordance.training.config import load_and_normalize_training_config


LEGACY_ROOT = Path(__file__).resolve().parent / "legacy"
LEGACY_SCRIPT = LEGACY_ROOT / "umi_day" / "train_network" / "train_multi_primitive_affordance.py"


def run_affordance_training(
    config_path: Path,
    local_override_path: Path | None = None,
    dry_run: bool = False,
    print_config: bool = False,
) -> int:
    config, notes = load_and_normalize_training_config(
        config_path=config_path,
        local_override_path=local_override_path,
    )

    for note in notes:
        print("NOTE:", note)

    if print_config or dry_run:
        print(yaml.safe_dump(config, sort_keys=False))

    if dry_run:
        return 0

    if not LEGACY_SCRIPT.exists():
        raise FileNotFoundError(f"Legacy affordance trainer not found: {LEGACY_SCRIPT}")

    with tempfile.TemporaryDirectory(prefix="umi_underwater_aff_cfg_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        config_name = "train_multi_primitive_affordance_generated"
        config_file = tmp_path / f"{config_name}.yaml"
        config_file.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        cmd: List[str] = [
            sys.executable,
            str(LEGACY_SCRIPT),
            "--config-path",
            str(tmp_path),
            "--config-name",
            config_name,
        ]

        env = os.environ.copy()
        existing = env.get("PYTHONPATH")
        if existing:
            env["PYTHONPATH"] = os.pathsep.join([str(LEGACY_ROOT), existing])
        else:
            env["PYTHONPATH"] = str(LEGACY_ROOT)

        result = subprocess.run(
            cmd,
            cwd=str(LEGACY_SCRIPT.parent),
            env=env,
            check=False,
        )
        return result.returncode

