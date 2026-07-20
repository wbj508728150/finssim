from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


@dataclass
class DiffusionZarrReport:
    path: str
    arrays: Dict[str, Dict[str, object]]
    warnings: List[str]
    errors: List[str]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _read_arrays_from_zmetadata(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    zmeta = zarr_path / ".zmetadata"
    if not zmeta.exists():
        return {}
    payload = json.loads(zmeta.read_text(encoding="utf-8"))
    arrays: Dict[str, Dict[str, object]] = {}
    for key, value in payload.get("metadata", {}).items():
        if key.endswith("/.zarray"):
            arr_key = key[: -len("/.zarray")]
            arrays[arr_key] = {
                "shape": value.get("shape"),
                "dtype": value.get("dtype"),
            }
    return arrays


def _read_arrays_from_zarray_files(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    arrays: Dict[str, Dict[str, object]] = {}
    for zarray_file in zarr_path.rglob(".zarray"):
        arr_key = zarray_file.parent.relative_to(zarr_path).as_posix()
        value = json.loads(zarray_file.read_text(encoding="utf-8"))
        arrays[arr_key] = {
            "shape": value.get("shape"),
            "dtype": value.get("dtype"),
        }
    return arrays


def collect_arrays(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    arrays = _read_arrays_from_zmetadata(zarr_path)
    if arrays:
        return arrays
    return _read_arrays_from_zarray_files(zarr_path)


def inspect_diffusion_zarr(zarr_path: Path) -> DiffusionZarrReport:
    if not zarr_path.exists():
        return DiffusionZarrReport(
            path=str(zarr_path),
            arrays={},
            warnings=[],
            errors=[f"Path does not exist: {zarr_path}"],
        )

    arrays = collect_arrays(zarr_path)
    if not arrays:
        return DiffusionZarrReport(
            path=str(zarr_path),
            arrays={},
            warnings=[],
            errors=["No zarr arrays found (.zmetadata or .zarray entries missing)."],
        )

    required_meta = [
        "meta/episode_ends",
    ]
    required_data = [
        "data/camera",
        "data/qysea_camera",
        "data/depth",
        "data/depth_cam0",
        "data/action",
        "data/status",
    ]

    errors: List[str] = []
    warnings: List[str] = []
    for key in required_meta + required_data:
        if key not in arrays:
            errors.append(f"Missing required array: {key}")

    optional_meta = ["meta/grasp_success", "meta/episode_type"]
    for key in optional_meta:
        if key not in arrays:
            warnings.append(f"Optional metadata not found: {key}")

    if "data/affordance_final" not in arrays:
        warnings.append(
            "Optional array not found: data/affordance_final "
            "(required by canonical underwater training config)."
        )

    action_shape = arrays.get("data/action", {}).get("shape")
    if isinstance(action_shape, list) and len(action_shape) == 2:
        if action_shape[1] < 6:
            errors.append(f"Unexpected action width {action_shape[1]} (expected >= 6).")

    return DiffusionZarrReport(
        path=str(zarr_path),
        arrays=arrays,
        warnings=warnings,
        errors=errors,
    )


def print_report(report: DiffusionZarrReport) -> None:
    print(f"zarr_path: {report.path}")
    print(f"arrays: {len(report.arrays)}")
    for key in sorted(report.arrays):
        arr = report.arrays[key]
        print(f"- {key}: shape={arr.get('shape')}, dtype={arr.get('dtype')}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    print("status:", "PASS" if report.ok else "FAIL")
