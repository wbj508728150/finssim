from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple


@dataclass
class ZarrSchemaReport:
    path: str
    arrays: Dict[str, Dict[str, object]]
    warnings: List[str]
    errors: List[str]

    @property
    def ok(self) -> bool:
        return len(self.errors) == 0


def _normalize_array_key(raw_key: str) -> str:
    if raw_key.endswith("/.zarray"):
        return raw_key[: -len("/.zarray")]
    return raw_key


def _load_arrays_from_zmetadata(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    zmeta_path = zarr_path / ".zmetadata"
    if not zmeta_path.exists():
        return {}
    payload = json.loads(zmeta_path.read_text(encoding="utf-8"))
    metadata = payload.get("metadata", {})
    arrays: Dict[str, Dict[str, object]] = {}
    for key, value in metadata.items():
        if key.endswith("/.zarray"):
            arr_key = _normalize_array_key(key)
            arrays[arr_key] = {
                "shape": value.get("shape"),
                "dtype": value.get("dtype"),
            }
    return arrays


def _load_arrays_from_zarray_files(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    arrays: Dict[str, Dict[str, object]] = {}
    for zarray_file in zarr_path.rglob(".zarray"):
        rel = zarray_file.parent.relative_to(zarr_path).as_posix()
        payload = json.loads(zarray_file.read_text(encoding="utf-8"))
        arrays[rel] = {
            "shape": payload.get("shape"),
            "dtype": payload.get("dtype"),
        }
    return arrays


def collect_zarr_arrays(zarr_path: Path) -> Dict[str, Dict[str, object]]:
    arrays = _load_arrays_from_zmetadata(zarr_path)
    if arrays:
        return arrays
    return _load_arrays_from_zarray_files(zarr_path)


def validate_affordance_schema(arrays: Dict[str, Dict[str, object]]) -> Tuple[List[str], List[str]]:
    warnings: List[str] = []
    errors: List[str] = []

    if "meta/episode_ends" not in arrays:
        errors.append("Missing required array: meta/episode_ends")

    camera_keys = [k for k in arrays if k.startswith("data/") and ("camera" in k or "rgb" in k)]
    if not camera_keys:
        errors.append("Missing camera-like observation key under data/*")

    depth_keys = [k for k in arrays if k.startswith("data/") and "depth" in k]
    if not depth_keys:
        warnings.append("No depth key found under data/*")

    affordance_keys = [k for k in arrays if k.startswith("data/") and ("affordance" in k or "keypoint" in k)]
    if not affordance_keys:
        warnings.append("No affordance/keypoint key found under data/*")

    return warnings, errors


def inspect_affordance_zarr(zarr_path: Path) -> ZarrSchemaReport:
    warnings: List[str] = []
    errors: List[str] = []

    if not zarr_path.exists():
        return ZarrSchemaReport(
            path=str(zarr_path),
            arrays={},
            warnings=[],
            errors=[f"Path does not exist: {zarr_path}"],
        )

    arrays = collect_zarr_arrays(zarr_path)
    if not arrays:
        errors.append("No zarr arrays found (.zmetadata or .zarray entries missing).")
        return ZarrSchemaReport(
            path=str(zarr_path),
            arrays={},
            warnings=warnings,
            errors=errors,
        )

    schema_warnings, schema_errors = validate_affordance_schema(arrays)
    warnings.extend(schema_warnings)
    errors.extend(schema_errors)

    return ZarrSchemaReport(
        path=str(zarr_path),
        arrays=arrays,
        warnings=warnings,
        errors=errors,
    )


def print_report(report: ZarrSchemaReport) -> None:
    print(f"zarr_path: {report.path}")
    print(f"arrays: {len(report.arrays)}")
    for key in sorted(report.arrays.keys()):
        shape = report.arrays[key].get("shape")
        dtype = report.arrays[key].get("dtype")
        print(f"- {key}: shape={shape}, dtype={dtype}")
    for warning in report.warnings:
        print(f"WARNING: {warning}")
    for error in report.errors:
        print(f"ERROR: {error}")
    print("status:", "PASS" if report.ok else "FAIL")

