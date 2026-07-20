import subprocess
import sys
from pathlib import Path


def test_cli_help_commands():
    repo = Path(__file__).resolve().parents[1]
    commands = [
        [sys.executable, "-m", "affordance.cli", "--help"],
        [sys.executable, "-m", "affordance.cli", "preprocess", "--help"],
        [sys.executable, "-m", "affordance.cli", "track-zarr", "--help"],
        [sys.executable, "-m", "affordance.cli", "depth-add", "--help"],
        [sys.executable, "-m", "affordance.cli", "build-dataset", "--help"],
        [sys.executable, "-m", "affordance.cli", "train", "--help"],
        [sys.executable, "-m", "affordance.cli", "inspect-zarr", "--help"],
        [sys.executable, "-m", "affordance.cli", "inspect-filter", "--help"],
        [sys.executable, "-m", "affordance.cli", "prune-empty-frames", "--help"],
        [sys.executable, "-m", "affordance.cli", "calibrate-intrinsics", "--help"],
        [sys.executable, "-m", "diffusion_policy.cli", "--help"],
        [sys.executable, "-m", "diffusion_policy.cli", "train", "--help"],
        [sys.executable, "-m", "diffusion_policy.cli", "inspect-zarr", "--help"],
    ]
    for cmd in commands:
        result = subprocess.run(cmd, cwd=repo, check=False, capture_output=True, text=True)
        assert result.returncode == 0, f"failed command: {' '.join(cmd)}\n{result.stderr}"
