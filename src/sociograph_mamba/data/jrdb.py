from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..utils import dump_json, ensure_dir, resolve_env_path, resolve_local_asset


def resolve_jrdb_root(data_root: str | Path | None = None) -> Path:
    if data_root is not None:
        explicit = Path(data_root)
        if explicit.exists():
            return explicit

    env_root = resolve_env_path("JRDB_ROOT")
    if env_root is not None:
        return env_root

    resolved = resolve_local_asset(
        "datasets/jrdb",
        "data_raw/jrdb",
        "JRDB",
        "社交互動力實作/JRDB",
    )
    if resolved is not None:
        return resolved
    raise FileNotFoundError("Unable to locate JRDB dataset root.")


def _weighted_top_label(label_map: dict[str, float | int] | None, default: str = "unknown") -> str:
    if not label_map:
        return default
    return max(label_map.items(), key=lambda item: float(item[1]))[0]


def convert_jrdb_label_file(path: str | Path) -> list[dict[str, Any]]:
    json_path = Path(path)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for frame_name, instances in data.get("labels", {}).items():
        for instance in instances:
            pair_edges = []
            for interaction in instance.get("H-interaction", []):
                pair_edges.append(
                    {
                        "pair": interaction.get("pair", ""),
                        "pair_type": _weighted_top_label(interaction.get("inter_labels"), default="none"),
                    }
                )
            records.append(
                {
                    "source_file": json_path.name,
                    "frame_name": frame_name,
                    "file_id": instance.get("file_id", frame_name),
                    "track_id": instance.get("label_id", ""),
                    "frames_path": [],
                    "bbox_seq": [instance.get("box", [0.0, 0.0, 0.0, 0.0])],
                    "pose_seq": [[[0.0, 0.0, 0.0] for _ in range(17)]],
                    "mask": [1],
                    "act_label": _weighted_top_label(instance.get("action_label")),
                    "group_label": _weighted_top_label(instance.get("social_activity")),
                    "group_id": int(instance.get("social_group", {}).get("cluster_ID", -1)),
                    "cluster_state": int(instance.get("social_group", {}).get("cluster_stat", -1)),
                    "pair_edges": pair_edges,
                    "pair_count_label": 0 if not pair_edges else 1 if len(pair_edges) == 1 else 2,
                    "no_eval": bool(instance.get("attributes", {}).get("no_eval", False)),
                }
            )
    return records


def build_jrdb_adapter_manifest(
    data_root: str | Path | None,
    output_dir: str | Path,
    max_files: int | None = 8,
) -> Path:
    root = resolve_jrdb_root(data_root)
    labels_dir = root / "labels" / "labels_2d_activity_social"
    output_root = ensure_dir(output_dir)

    files = sorted(labels_dir.glob("*.json"))
    if max_files is not None:
        files = files[: max(1, max_files)]

    converted_files: list[dict[str, Any]] = []
    total_records = 0
    for json_path in files:
        records = convert_jrdb_label_file(json_path)
        total_records += len(records)
        converted_files.append(
            {
                "source_file": json_path.name,
                "num_records": len(records),
                "records": records,
            }
        )

    manifest = {
        "dataset": "jrdb",
        "task": "adapter_only",
        "num_files": len(converted_files),
        "num_records": total_records,
        "files": converted_files,
    }
    manifest_path = output_root / "jrdb_adapter_manifest.json"
    dump_json(manifest_path, manifest)
    return manifest_path
