from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    repo_root = Path(__file__).resolve().parents[2].resolve()

    old_pp = env.get('PYTHONPATH', '')
    filtered: list[str] = []
    for item in old_pp.split(os.pathsep) if old_pp else []:
        if not item:
            continue
        try:
            if Path(item).resolve() == repo_root:
                # Avoid shadowing detached-umi-policy's diffusion_policy package.
                continue
        except Exception:
            pass
        filtered.append(item)

    env['PYTHONPATH'] = os.pathsep.join(filtered)
    return env


def main() -> int:
    worker = Path(__file__).with_name('detached_policy_inference_worker.py')
    if not worker.exists():
        print(f'ERROR: worker script missing: {worker}')
        return 2

    cmd = [sys.executable, str(worker), *sys.argv[1:]]
    result = subprocess.run(cmd, env=_build_env(), check=False)
    return int(result.returncode)


if __name__ == '__main__':
    raise SystemExit(main())
