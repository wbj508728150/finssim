from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml


def _deep_merge_dict(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge_dict(out[key], value)
        else:
            out[key] = value
    return out


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def normalize_training_config(
    cfg: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[str]]:
    notes: List[str] = []
    out = deepcopy(cfg)

    dataset_paths = out.get("dataset_paths")
    dataset_path = out.get("dataset_path")

    if dataset_paths is None and dataset_path:
        dataset_paths = [dataset_path]
        notes.append("Normalized legacy `dataset_path` into canonical `dataset_paths` list.")

    if isinstance(dataset_paths, str):
        dataset_paths = [dataset_paths]
        notes.append("Wrapped string `dataset_paths` into a list.")

    if dataset_paths is None or not isinstance(dataset_paths, list) or len(dataset_paths) == 0:
        raise ValueError("Config must define `dataset_paths` (preferred) or `dataset_path`.")

    out["dataset_paths"] = dataset_paths
    out["dataset_path"] = dataset_paths[0]
    if len(dataset_paths) > 1:
        notes.append("Multiple `dataset_paths` provided; `dataset_path` compatibility key set to first path.")

    model_type = out.get("model_type")
    if model_type is None:
        out["model_type"] = "simple"
        notes.append("Defaulted `model_type` to `simple` (U-Net paper path).")
    elif model_type != "simple":
        raise ValueError(
            f"Unsupported model_type `{model_type}` in release affordance pipeline. "
            "Only `simple` is supported."
        )

    num_primitives = out.get("num_primitives")
    if num_primitives is None:
        out["num_primitives"] = 1
        notes.append("Defaulted `num_primitives` to 1 (paper setting).")
    else:
        try:
            normalized_num_primitives = int(num_primitives)
        except (TypeError, ValueError) as exc:
            raise ValueError("`num_primitives` must be an integer.") from exc
        if normalized_num_primitives <= 0:
            raise ValueError("`num_primitives` must be >= 1.")
        out["num_primitives"] = normalized_num_primitives

    return out, notes


def load_and_normalize_training_config(
    config_path: Path,
    local_override_path: Path | None = None,
) -> Tuple[Dict[str, Any], List[str]]:
    cfg = _load_yaml(config_path)
    notes: List[str] = []

    if local_override_path is not None:
        local_cfg = _load_yaml(local_override_path)
        cfg = _deep_merge_dict(cfg, local_cfg)
        notes.append(f"Applied local override file: {local_override_path}")

    normalized, normalize_notes = normalize_training_config(cfg)
    notes.extend(normalize_notes)
    return normalized, notes
