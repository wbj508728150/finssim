import os
from pathlib import Path
from typing import Optional

import pytest

from affordance.tools.schema import inspect_affordance_zarr
from diffusion_policy.tools.schema import inspect_diffusion_zarr
from diffusion_policy.train import resolve_default_config, run_training


def _path_from_env(var_name: str) -> Optional[Path]:
    value = os.environ.get(var_name, "").strip()
    if not value:
        return None
    return Path(value)


def test_missing_path_reports_error():
    report = inspect_affordance_zarr(Path("/tmp/does_not_exist_umi_underwater.zarr"))
    assert not report.ok
    assert any("does not exist" in e for e in report.errors)


def test_affordance_schema_on_local_sample_if_available():
    sample_path = _path_from_env("UMI_AFFORDANCE_SAMPLE_ZARR")
    if sample_path is None or not sample_path.exists():
        pytest.skip("set UMI_AFFORDANCE_SAMPLE_ZARR to run local affordance schema check")
    report = inspect_affordance_zarr(sample_path)
    assert report.ok


def test_diffusion_schema_on_private_sample_if_available():
    private_path = _path_from_env("UMI_DIFFUSION_SAMPLE_ZARR")
    if private_path is None or not private_path.exists():
        pytest.skip("set UMI_DIFFUSION_SAMPLE_ZARR to run local diffusion schema check")
    report = inspect_diffusion_zarr(private_path)
    assert report.ok


def test_diffusion_train_path_handling():
    cfg = resolve_default_config()
    assert run_training(config_path=cfg, dry_run=True) == 0
    assert run_training(config_path=cfg, dry_run=False, upstream_root=Path("/tmp/nonexistent_upstream")) == 2
