from __future__ import annotations

import hashlib
import json
import logging
import os
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml


LOGGER = logging.getLogger("sociograph_mamba")


def project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def ensure_dir(path: os.PathLike[str] | str) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def load_yaml(path: os.PathLike[str] | str) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML file {path} must decode to a mapping.")
    return data


def dump_yaml(path: os.PathLike[str] | str, data: dict[str, Any]) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, allow_unicode=True, sort_keys=False)


def load_json(path: os.PathLike[str] | str) -> Any:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def dump_json(path: os.PathLike[str] | str, data: Any) -> None:
    target = Path(path)
    ensure_dir(target.parent)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(batch: Any, device: torch.device) -> Any:
    if torch.is_tensor(batch):
        return batch.to(device)
    if isinstance(batch, dict):
        return {key: to_device(value, device) for key, value in batch.items()}
    if isinstance(batch, list):
        return [to_device(item, device) for item in batch]
    if isinstance(batch, tuple):
        return tuple(to_device(item, device) for item in batch)
    return batch


def existing_path(candidates: Iterable[os.PathLike[str] | str]) -> Path | None:
    for candidate in candidates:
        path = Path(candidate).expanduser()
        if path.exists():
            return path
    return None


def resolve_env_path(*env_names: str) -> Path | None:
    for env_name in env_names:
        value = os.getenv(env_name)
        if not value:
            continue
        path = Path(value).expanduser()
        if path.exists():
            return path
    return None


def workspace_data_root() -> Path:
    explicit = resolve_env_path("WORKSPACE_DATA_ROOT", "DATA_ROOT", "SOCIOGRAPH_DATA_ROOT")
    if explicit is not None:
        return explicit

    root = project_root()
    for candidate in (
        root / "datasets",
        root / "data_raw",
        root / "data_assets",
        root.parent / "資料集",
        root.parent / "資料集" / "社交互動力實作",
        root.parent / "datasets",
        root.parent / "data_raw",
        root.parent / "data_assets",
    ):
        if candidate.exists():
            return candidate

    for child in root.iterdir():
        if not child.is_dir():
            continue
        if any(
            (child / marker).exists()
            for marker in ("CAD dataset", "JRDB", "CAViT", "social_cad", "jrdb", "cavit")
        ):
            return child
    return root


def resolve_local_asset(*relative_candidates: str) -> Path | None:
    candidates: list[Path] = []
    data_root = workspace_data_root()
    for candidate in relative_candidates:
        candidate_path = Path(candidate).expanduser()
        if candidate_path.is_absolute():
            candidates.append(candidate_path)
            continue
        candidates.append(project_root() / candidate_path)
        candidates.append(data_root / candidate_path)
    return existing_path(candidates)


def flatten_nested_dict(data: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    items: dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            items.update(flatten_nested_dict(value, prefix=full_key))
        else:
            items[full_key] = value
    return items


def checksum_sha256(path: os.PathLike[str] | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


__all__ = [
    "LOGGER",
    "checksum_sha256",
    "dump_json",
    "dump_yaml",
    "ensure_dir",
    "existing_path",
    "flatten_nested_dict",
    "load_json",
    "load_yaml",
    "project_root",
    "resolve_env_path",
    "resolve_local_asset",
    "seed_everything",
    "to_device",
    "workspace_data_root",
]
