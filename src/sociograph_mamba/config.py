from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from .utils import load_yaml


def _to_plain(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {key: _to_plain(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [_to_plain(item) for item in obj]
    return obj


def _merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge_dict(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    data = load_yaml(config_path)
    base_ref = data.pop("base_config", None)
    if base_ref:
        base_path = (config_path.parent / base_ref).resolve()
        base_config = load_config(base_path)
        data = _merge_dict(base_config, data)
    data = _to_plain(data)
    data.setdefault("project", {})
    data["project"].setdefault("root", str(config_path.resolve().parent.parent))
    data["project"].setdefault("config_path", str(config_path.resolve()))
    return data


def merge_overrides(config: dict[str, Any], overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    if not overrides:
        return config
    return _merge_dict(config, overrides)
