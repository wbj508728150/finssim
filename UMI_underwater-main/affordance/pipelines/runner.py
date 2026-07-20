from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable


PIPELINE_ROOT = Path(__file__).resolve().parent / "legacy"


def run_legacy_pipeline(script_name: str, script_args: Iterable[str], dry_run: bool = False) -> int:
    script_path = PIPELINE_ROOT / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"Legacy script not found: {script_path}")

    cmd = [sys.executable, str(script_path), *script_args]
    if dry_run:
        print("DRY RUN:", " ".join(cmd))
        return 0

    env = os.environ.copy()
    pythonpath_parts = [str(PIPELINE_ROOT)]
    existing = env.get("PYTHONPATH")
    if existing:
        pythonpath_parts.append(existing)
    env["PYTHONPATH"] = os.pathsep.join(pythonpath_parts)

    result = subprocess.run(
        cmd,
        cwd=str(PIPELINE_ROOT),
        env=env,
        check=False,
    )
    return result.returncode

