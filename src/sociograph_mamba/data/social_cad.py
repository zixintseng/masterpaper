from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Any, Callable, Iterable, List

import torch

from ..utils import dump_json, ensure_dir, load_json, project_root, resolve_env_path, resolve_local_asset


PoseProvider = Callable[[Path, List[float]], List[List[float]]]


@dataclass
class SocialCadAnnotation:
    frame_id: int
    bbox_xyxy: list[float]
    act_label: int
    group_label: int
    track_id: int | None
    group_id: int | None


def resolve_social_cad_root(data_root: str | Path | None = None) -> Path:
    if data_root is not None:
        explicit = Path(data_root)
        if explicit.exists():
            return explicit

    env_root = resolve_env_path("SOCIAL_CAD_ROOT")
    if env_root is not None:
        return env_root

    resolved = resolve_local_asset(
        "datasets/social_cad",
        "data_raw/social_cad",
        "CAD dataset",
        "社交互動力實作/CAD dataset",
    )
    if resolved is not None:
        return resolved
    raise FileNotFoundError("Unable to locate Social-CAD dataset root.")


def discover_social_cad_sequences(data_root: str | Path | None = None) -> list[Path]:
    root = resolve_social_cad_root(data_root)
    return sorted(path for path in root.iterdir() if path.is_dir() and path.name.lower().startswith("seq"))


def _parse_parts(line: str) -> list[str]:
    normalized = line.replace(",", " ").replace("\t", " ")
    return [part for part in normalized.split(" ") if part]


def _safe_int(value: str) -> int:
    return int(float(value))


def parse_social_cad_annotation_file(path: str | Path) -> list[SocialCadAnnotation]:
    rows: list[SocialCadAnnotation] = []
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = _parse_parts(line)
        if len(parts) == 9:
            frame_id, x1, y1, x2, y2, social_activity, individual_action, track_id, group_id = (_safe_int(part) for part in parts)
            rows.append(
                SocialCadAnnotation(
                    frame_id=frame_id,
                    bbox_xyxy=[float(x1), float(y1), float(x2), float(y2)],
                    act_label=int(individual_action),
                    group_label=int(social_activity),
                    track_id=int(track_id),
                    group_id=int(group_id),
                )
            )
            continue
        if len(parts) == 7:
            frame_id, x, y, w, h, social_activity, group_id = (_safe_int(part) for part in parts)
            rows.append(
                SocialCadAnnotation(
                    frame_id=frame_id,
                    bbox_xyxy=[float(x), float(y), float(x + max(1, w)), float(y + max(1, h))],
                    act_label=int(social_activity),
                    group_label=int(social_activity),
                    track_id=None,
                    group_id=int(group_id),
                )
            )
            continue
        raise ValueError(f"Unsupported Social-CAD annotation width {len(parts)} in {path}.")
    return rows


def _resolve_annotation_file(sequence_dir: Path) -> Path:
    converted_candidates = sorted(sequence_dir.glob("*_annotations.txt"))
    if converted_candidates:
        return converted_candidates[0]
    text_path = sequence_dir / "annotations.txt"
    if text_path.exists():
        return text_path
    raise FileNotFoundError(f"No Social-CAD annotation file found in {sequence_dir}.")


def _bbox_iou(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def assign_track_ids(rows: list[SocialCadAnnotation], iou_threshold: float = 0.5) -> list[SocialCadAnnotation]:
    if not rows:
        return rows
    if all(row.track_id is not None for row in rows):
        return rows

    next_track_id = 1
    active_tracks: dict[int, list[float]] = {}
    rows_by_frame: dict[int, list[SocialCadAnnotation]] = defaultdict(list)
    for row in rows:
        rows_by_frame[row.frame_id].append(row)

    assigned: list[SocialCadAnnotation] = []
    for frame_id in sorted(rows_by_frame):
        frame_rows = rows_by_frame[frame_id]
        used_tracks: set[int] = set()
        for row in frame_rows:
            best_track = None
            best_iou = -1.0
            for track_id, prev_bbox in active_tracks.items():
                if track_id in used_tracks:
                    continue
                score = _bbox_iou(prev_bbox, row.bbox_xyxy)
                if score > best_iou:
                    best_iou = score
                    best_track = track_id
            track_id = best_track if best_track is not None and best_iou >= iou_threshold else next_track_id
            if track_id == next_track_id:
                next_track_id += 1
            active_tracks[track_id] = row.bbox_xyxy
            used_tracks.add(track_id)
            assigned.append(
                SocialCadAnnotation(
                    frame_id=row.frame_id,
                    bbox_xyxy=row.bbox_xyxy,
                    act_label=row.act_label,
                    group_label=row.group_label,
                    track_id=track_id,
                    group_id=row.group_id,
                )
            )
        active_tracks = {track_id: bbox for track_id, bbox in active_tracks.items() if track_id in used_tracks}
    return assigned


def _majority(values: Iterable[int | None], default: int = 0) -> int:
    filtered = [value for value in values if value is not None]
    if not filtered:
        return default
    return Counter(filtered).most_common(1)[0][0]


def build_label_mapping(values: Iterable[int | None]) -> dict[int, int]:
    unique = sorted({int(value) for value in values if value is not None})
    return {value: index for index, value in enumerate(unique)}


def build_sequence_level_split(data_root: str | Path | None = None) -> dict[str, list[str]]:
    buckets: dict[int, list[str]] = defaultdict(list)
    for sequence_dir in discover_social_cad_sequences(data_root):
        rows = assign_track_ids(parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir)))
        dominant_label = _majority((row.group_label for row in rows), default=0)
        buckets[dominant_label].append(sequence_dir.name)

    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for label in sorted(buckets):
        sequence_ids = sorted(buckets[label])
        if len(sequence_ids) == 1:
            train.extend(sequence_ids)
            continue
        train_count = max(1, int(len(sequence_ids) * (2.0 / 3.0)))
        if train_count >= len(sequence_ids):
            train_count = len(sequence_ids) - 1
        train_pool = sequence_ids[:train_count]
        if len(train_pool) >= 3:
            val_count = max(1, int(round(len(train_pool) * 0.2)))
            if val_count >= len(train_pool):
                val_count = 1
            train.extend(train_pool[:-val_count])
            val.extend(train_pool[-val_count:])
        else:
            train.extend(train_pool)
        test.extend(sequence_ids[train_count:])
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def build_window_starts(frame_ids: list[int], window_len: int, stride: int) -> list[int]:
    if not frame_ids:
        return []
    start = min(frame_ids)
    end = max(frame_ids)
    total_frames = end - start + 1
    if total_frames <= window_len:
        return [start]
    starts = list(range(start, end - window_len + 2, stride))
    last_valid = end - window_len + 1
    if starts[-1] != last_valid:
        starts.append(last_valid)
    return starts


def select_sequence_dirs_for_cache(
    sequence_dirs: list[Path],
    splits: dict[str, list[str]],
    max_sequences: int | None,
) -> list[Path]:
    if max_sequences is None or max_sequences <= 0:
        return sequence_dirs

    train_ids = set(splits.get("train", []))
    val_ids = set(splits.get("val", []))
    test_ids = set(splits.get("test", []))
    train_dirs = [sequence_dir for sequence_dir in sequence_dirs if sequence_dir.name in train_ids]
    val_dirs = [sequence_dir for sequence_dir in sequence_dirs if sequence_dir.name in val_ids]
    test_dirs = [sequence_dir for sequence_dir in sequence_dirs if sequence_dir.name in test_ids]

    selected: list[Path] = []
    minimum_required = sum(1 for group in (train_dirs, val_dirs, test_dirs) if group)
    target_count = max(max_sequences, minimum_required)
    if train_dirs:
        selected.append(train_dirs.pop(0))
    if len(selected) < target_count and val_dirs:
        selected.append(val_dirs.pop(0))
    if len(selected) < target_count and test_dirs:
        selected.append(test_dirs.pop(0))

    for sequence_dir in train_dirs + val_dirs + test_dirs:
        if len(selected) >= target_count:
            break
        selected.append(sequence_dir)
    return selected


def _default_pose_provider(_: Path, __: list[float]) -> list[list[float]]:
    return [[0.0, 0.0, 0.0] for _ in range(17)]


def _group_size_from_instances(instances: list[dict[str, Any]]) -> dict[int, int]:
    counts: Counter[int] = Counter()
    for instance in instances:
        group_id = int(instance["group_id"])
        if group_id >= 0:
            counts[group_id] += 1
    return dict(counts)


def build_social_cad_sequence_cache(
    sequence_dir: Path,
    split: str,
    window_len: int,
    stride: int,
    pose_provider: PoseProvider | None = None,
    act_label_mapping: dict[int, int] | None = None,
    group_label_mapping: dict[int, int] | None = None,
    iou_track_threshold: float = 0.5,
) -> dict[str, Any]:
    pose_provider = pose_provider or _default_pose_provider
    act_label_mapping = act_label_mapping or {}
    group_label_mapping = group_label_mapping or {}
    rows = assign_track_ids(parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir)), iou_threshold=iou_track_threshold)

    rows_by_track: dict[int, list[SocialCadAnnotation]] = defaultdict(list)
    frame_ids = sorted({row.frame_id for row in rows})
    for row in rows:
        rows_by_track[int(row.track_id or -1)].append(row)

    windows: list[dict[str, Any]] = []
    for window_id, start_frame in enumerate(build_window_starts(frame_ids, window_len=window_len, stride=stride)):
        end_frame = start_frame + window_len - 1
        frame_paths = [str(sequence_dir / f"frame{frame_id:04d}.jpg") for frame_id in range(start_frame, end_frame + 1)]
        instances: list[dict[str, Any]] = []
        for track_id, track_rows in sorted(rows_by_track.items()):
            ordered = [row for row in track_rows if start_frame <= row.frame_id <= end_frame]
            if not ordered:
                continue
            by_frame = {row.frame_id: row for row in ordered}
            bbox_seq: list[list[float]] = []
            pose_seq: list[list[list[float]]] = []
            mask: list[int] = []
            for frame_id in range(start_frame, end_frame + 1):
                frame_path = sequence_dir / f"frame{frame_id:04d}.jpg"
                row = by_frame.get(frame_id)
                if row is None:
                    bbox_seq.append([0.0, 0.0, 0.0, 0.0])
                    pose_seq.append(_default_pose_provider(frame_path, [0.0, 0.0, 0.0, 0.0]))
                    mask.append(0)
                    continue
                bbox_seq.append([float(value) for value in row.bbox_xyxy])
                pose_seq.append(pose_provider(frame_path, row.bbox_xyxy))
                mask.append(1)

            instances.append(
                {
                    "frames_path": frame_paths,
                    "track_id": int(track_id),
                    "group_id": _majority((row.group_id for row in ordered), default=-1),
                    "act_label": act_label_mapping.get(_majority((row.act_label for row in ordered), default=0), 0),
                    "group_label": group_label_mapping.get(_majority((row.group_label for row in ordered), default=0), 0),
                    "pair_count_label": 0,
                    "bbox_seq": bbox_seq,
                    "pose_seq": pose_seq,
                    "window_id": window_id,
                    "mask": mask,
                }
            )

        group_sizes = _group_size_from_instances(instances)
        pair_count = [[0 for _ in instances] for _ in instances]
        pair_type = [[-1 for _ in instances] for _ in instances]
        for left_idx, left_instance in enumerate(instances):
            for right_idx, right_instance in enumerate(instances):
                if left_idx == right_idx:
                    continue
                same_group = (
                    int(left_instance["group_id"]) >= 0
                    and int(left_instance["group_id"]) == int(right_instance["group_id"])
                )
                if same_group:
                    group_size = group_sizes.get(int(left_instance["group_id"]), 1)
                    pair_count[left_idx][right_idx] = 1 if group_size == 2 else 2 if group_size >= 3 else 0
                left_instance["pair_count_label"] = max(left_instance["pair_count_label"], pair_count[left_idx][right_idx])

        if instances:
            windows.append(
                {
                    "window_id": window_id,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "frame_paths": frame_paths,
                    "scene_group_label": _majority((instance["group_label"] for instance in instances), default=0),
                    "instances": instances,
                    "pair_count": pair_count,
                    "pair_type": pair_type,
                }
            )

    return {
        "dataset": "social_cad",
        "sequence_id": sequence_dir.name,
        "sequence_dir": str(sequence_dir),
        "split": split,
        "window_len": window_len,
        "window_stride": stride,
        "windows": windows,
    }


def build_social_cad_cache(
    data_root: str | Path | None,
    output_dir: str | Path,
    split_path: str | Path | None = None,
    window_len: int = 50,
    stride: int = 25,
    pose_provider: PoseProvider | None = None,
    build_metadata: dict[str, Any] | None = None,
    iou_track_threshold: float = 0.5,
    max_sequences: int | None = None,
    overwrite_split: bool = True,
) -> dict[str, Path]:
    root = resolve_social_cad_root(data_root)
    output_root = ensure_dir(output_dir)
    sequence_root = ensure_dir(output_root / "sequences")

    resolved_split_path = Path(split_path) if split_path is not None else output_root / "social_cad_eccv2020.json"
    if resolved_split_path.exists() and not overwrite_split:
        splits = load_json(resolved_split_path)
    else:
        splits = build_sequence_level_split(root)
        dump_json(resolved_split_path, splits)

    sequence_dirs = discover_social_cad_sequences(root)
    sequence_dirs = select_sequence_dirs_for_cache(sequence_dirs, splits, max_sequences)

    act_label_mapping = build_label_mapping(
        row.act_label
        for sequence_dir in sequence_dirs
        for row in parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir))
    )
    group_label_mapping = build_label_mapping(
        row.group_label
        for sequence_dir in sequence_dirs
        for row in parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir))
    )

    train_ids = set(splits.get("train", []))
    val_ids = set(splits.get("val", []))
    sequence_entries: list[dict[str, Any]] = []
    for sequence_dir in sequence_dirs:
        if sequence_dir.name in train_ids:
            split = "train"
        elif sequence_dir.name in val_ids:
            split = "val"
        else:
            split = "test"
        cache = build_social_cad_sequence_cache(
            sequence_dir=sequence_dir,
            split=split,
            window_len=window_len,
            stride=stride,
            pose_provider=pose_provider,
            act_label_mapping=act_label_mapping,
            group_label_mapping=group_label_mapping,
            iou_track_threshold=iou_track_threshold,
        )
        cache_path = sequence_root / f"{sequence_dir.name}.pt"
        torch.save(cache, cache_path)
        sequence_entries.append(
            {
                "sequence_id": sequence_dir.name,
                "split": split,
                "cache_path": str(cache_path),
                "num_windows": len(cache["windows"]),
            }
        )

    manifest = {
        "dataset": "social_cad",
        "data_root": str(root),
        "window_len": window_len,
        "window_stride": stride,
        "build_metadata": build_metadata or {},
        "label_mappings": {
            "act": {str(key): value for key, value in act_label_mapping.items()},
            "group": {str(key): value for key, value in group_label_mapping.items()},
        },
        "label_cardinality": {
            "act": len(act_label_mapping),
            "group": len(group_label_mapping),
        },
        "sample_schema": [
            "frames_path",
            "track_id",
            "group_id",
            "act_label",
            "group_label",
            "pair_count_label",
            "bbox_seq",
            "pose_seq",
            "window_id",
            "mask",
        ],
        "sequences": sequence_entries,
    }
    manifest_path = output_root / "manifest.json"
    dump_json(manifest_path, manifest)
    return {"manifest_path": manifest_path, "split_path": resolved_split_path}


def _discover_frame_paths(sequence_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in sequence_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def _frame_id_from_path(frame_path: Path, fallback_index: int | None = None) -> int:
    match = re.search(r"(\d+)$", frame_path.stem)
    if match:
        return int(match.group(1))
    if fallback_index is not None:
        return fallback_index + 1
    raise ValueError(f"Unable to infer frame id from {frame_path}.")


def _bbox_iou_list(box_a: list[float], box_b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return inter_area / union if union > 0 else 0.0


def _load_annotations_by_frame(sequence_dir: Path) -> dict[int, list[SocialCadAnnotation]]:
    rows = parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir))
    rows = assign_track_ids(rows)
    by_frame: dict[int, list[SocialCadAnnotation]] = defaultdict(list)
    for row in rows:
        by_frame[row.frame_id].append(row)
    return by_frame


def _resolve_detector_weights(detector_weights: str | Path | None) -> Path:
    if detector_weights is not None:
        explicit = Path(detector_weights)
        if explicit.exists():
            return explicit
    env_root = resolve_env_path("YOLOV8L_WEIGHTS", "YOLO_WEIGHTS")
    if env_root is not None:
        return env_root
    candidates = [
        project_root() / "weights" / "yolo" / "yolov8l.pt",
        project_root() / "weights" / "yolov8l.pt",
        project_root() / "yolov8l.pt",
    ]
    resolved = next((candidate for candidate in candidates if candidate.exists()), None)
    if resolved is None:
        raise FileNotFoundError("Unable to locate YOLOv8-L weights for strict preprocessing.")
    return resolved


def _run_yolo_botsort_tracks(
    sequence_dir: Path,
    frame_paths: list[Path],
    detector_weights: str | Path | None,
    device: str,
    tracker_config: str = "botsort.yaml",
    classes: tuple[int, ...] = (0,),
) -> dict[int, dict[int, list[float]]]:
    try:
        from ultralytics import YOLO
    except Exception as exc:
        raise RuntimeError("ultralytics is required for strict Social-CAD preprocessing.") from exc

    weights_path = _resolve_detector_weights(detector_weights)
    model = YOLO(str(weights_path))
    results = model.track(
        source=str(sequence_dir),
        stream=True,
        persist=True,
        tracker=tracker_config,
        classes=list(classes),
        verbose=False,
        device=device,
    )
    tracklets: dict[int, dict[int, list[float]]] = defaultdict(dict)
    for frame_index, result in enumerate(results):
        frame_id = _frame_id_from_path(frame_paths[min(frame_index, len(frame_paths) - 1)], fallback_index=frame_index)
        boxes = getattr(result, "boxes", None)
        if boxes is None or getattr(boxes, "xyxy", None) is None:
            continue
        xyxy = boxes.xyxy.detach().cpu().tolist()
        ids_tensor = getattr(boxes, "id", None)
        if ids_tensor is None:
            ids = list(range(len(xyxy)))
        else:
            ids = [int(value) for value in ids_tensor.int().detach().cpu().tolist()]
        for track_id, bbox in zip(ids, xyxy):
            tracklets[int(track_id)][frame_id] = [float(value) for value in bbox]
    if not tracklets:
        raise RuntimeError("BoT-SORT did not produce any tracked detections.")
    return dict(tracklets)


def _match_tracklets_to_gt(
    tracklets: dict[int, dict[int, list[float]]],
    gt_by_frame: dict[int, list[SocialCadAnnotation]],
    iou_threshold: float,
) -> list[SocialCadAnnotation]:
    matched_rows: list[SocialCadAnnotation] = []
    frame_ids = sorted(set(gt_by_frame) | {frame_id for detections in tracklets.values() for frame_id in detections})
    for frame_id in frame_ids:
        frame_gts = list(gt_by_frame.get(frame_id, []))
        detections = [
            {"track_id": track_id, "bbox": bbox}
            for track_id, detections_by_frame in tracklets.items()
            for current_frame_id, bbox in detections_by_frame.items()
            if current_frame_id == frame_id
        ]
        if not frame_gts or not detections:
            continue
        candidates: list[tuple[float, int, int]] = []
        for det_index, detection in enumerate(detections):
            for gt_index, gt_row in enumerate(frame_gts):
                candidates.append((_bbox_iou_list(detection["bbox"], gt_row.bbox_xyxy), det_index, gt_index))
        candidates.sort(reverse=True, key=lambda item: item[0])
        used_detections: set[int] = set()
        used_gts: set[int] = set()
        for score, det_index, gt_index in candidates:
            if score < iou_threshold or det_index in used_detections or gt_index in used_gts:
                continue
            used_detections.add(det_index)
            used_gts.add(gt_index)
            detection = detections[det_index]
            gt_row = frame_gts[gt_index]
            matched_rows.append(
                SocialCadAnnotation(
                    frame_id=frame_id,
                    bbox_xyxy=[float(value) for value in detection["bbox"]],
                    act_label=gt_row.act_label,
                    group_label=gt_row.group_label,
                    track_id=int(detection["track_id"]),
                    group_id=gt_row.group_id,
                )
            )
    return matched_rows


def build_social_cad_sequence_cache_from_rows(
    sequence_dir: Path,
    split: str,
    rows: list[SocialCadAnnotation],
    window_len: int,
    stride: int,
    pose_provider: PoseProvider | None = None,
    act_label_mapping: dict[int, int] | None = None,
    group_label_mapping: dict[int, int] | None = None,
) -> dict[str, Any]:
    pose_provider = pose_provider or _default_pose_provider
    act_label_mapping = act_label_mapping or {}
    group_label_mapping = group_label_mapping or {}
    if not rows:
        return {
            "dataset": "social_cad",
            "sequence_id": sequence_dir.name,
            "sequence_dir": str(sequence_dir),
            "split": split,
            "window_len": window_len,
            "window_stride": stride,
            "windows": [],
        }

    rows_by_track: dict[int, list[SocialCadAnnotation]] = defaultdict(list)
    frame_ids = sorted({row.frame_id for row in rows})
    for row in rows:
        if row.track_id is None:
            continue
        rows_by_track[int(row.track_id)].append(row)

    windows: list[dict[str, Any]] = []
    for window_id, start_frame in enumerate(build_window_starts(frame_ids, window_len=window_len, stride=stride)):
        end_frame = start_frame + window_len - 1
        frame_paths = [str(sequence_dir / f"frame{frame_id:04d}.jpg") for frame_id in range(start_frame, end_frame + 1)]
        instances: list[dict[str, Any]] = []
        for track_id, track_rows in sorted(rows_by_track.items()):
            ordered = [row for row in track_rows if start_frame <= row.frame_id <= end_frame]
            if not ordered:
                continue
            by_frame = {row.frame_id: row for row in ordered}
            bbox_seq: list[list[float]] = []
            pose_seq: list[list[list[float]]] = []
            mask: list[int] = []
            for frame_id in range(start_frame, end_frame + 1):
                frame_path = sequence_dir / f"frame{frame_id:04d}.jpg"
                row = by_frame.get(frame_id)
                if row is None:
                    bbox_seq.append([0.0, 0.0, 0.0, 0.0])
                    pose_seq.append(_default_pose_provider(frame_path, [0.0, 0.0, 0.0, 0.0]))
                    mask.append(0)
                    continue
                bbox_seq.append([float(value) for value in row.bbox_xyxy])
                pose_seq.append(pose_provider(frame_path, row.bbox_xyxy))
                mask.append(1)

            instances.append(
                {
                    "frames_path": frame_paths,
                    "track_id": int(track_id),
                    "group_id": _majority((row.group_id for row in ordered), default=-1),
                    "act_label": act_label_mapping.get(_majority((row.act_label for row in ordered), default=0), 0),
                    "group_label": group_label_mapping.get(_majority((row.group_label for row in ordered), default=0), 0),
                    "pair_count_label": 0,
                    "bbox_seq": bbox_seq,
                    "pose_seq": pose_seq,
                    "window_id": window_id,
                    "mask": mask,
                }
            )

        group_sizes = _group_size_from_instances(instances)
        pair_count = [[0 for _ in instances] for _ in instances]
        pair_type = [[-1 for _ in instances] for _ in instances]
        for left_idx, left_instance in enumerate(instances):
            for right_idx, right_instance in enumerate(instances):
                if left_idx == right_idx:
                    continue
                same_group = (
                    int(left_instance["group_id"]) >= 0
                    and int(left_instance["group_id"]) == int(right_instance["group_id"])
                )
                if same_group:
                    group_size = group_sizes.get(int(left_instance["group_id"]), 1)
                    pair_count[left_idx][right_idx] = 1 if group_size == 2 else 2 if group_size >= 3 else 0
                left_instance["pair_count_label"] = max(left_instance["pair_count_label"], pair_count[left_idx][right_idx])

        if instances:
            windows.append(
                {
                    "window_id": window_id,
                    "start_frame": start_frame,
                    "end_frame": end_frame,
                    "frame_paths": frame_paths,
                    "scene_group_label": _majority((instance["group_label"] for instance in instances), default=0),
                    "instances": instances,
                    "pair_count": pair_count,
                    "pair_type": pair_type,
                }
            )

    return {
        "dataset": "social_cad",
        "sequence_id": sequence_dir.name,
        "sequence_dir": str(sequence_dir),
        "split": split,
        "window_len": window_len,
        "window_stride": stride,
        "windows": windows,
    }


def build_social_cad_strict_cache(
    data_root: str | Path | None,
    output_dir: str | Path,
    split_path: str | Path | None = None,
    window_len: int = 50,
    stride: int = 25,
    pose_provider: PoseProvider | None = None,
    build_metadata: dict[str, Any] | None = None,
    iou_track_threshold: float = 0.5,
    detector_weights: str | Path | None = None,
    tracker_config: str = "botsort.yaml",
    device: str = "cuda:0",
    max_sequences: int | None = None,
    overwrite_split: bool = True,
) -> dict[str, Path]:
    root = resolve_social_cad_root(data_root)
    output_root = ensure_dir(output_dir)
    sequence_root = ensure_dir(output_root / "sequences")

    resolved_split_path = Path(split_path) if split_path is not None else output_root / "social_cad_eccv2020.json"
    if resolved_split_path.exists() and not overwrite_split:
        splits = load_json(resolved_split_path)
    else:
        splits = build_sequence_level_split(root)
        dump_json(resolved_split_path, splits)

    sequence_dirs = discover_social_cad_sequences(root)
    sequence_dirs = select_sequence_dirs_for_cache(sequence_dirs, splits, max_sequences)

    act_label_mapping = build_label_mapping(
        row.act_label
        for sequence_dir in sequence_dirs
        for row in parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir))
    )
    group_label_mapping = build_label_mapping(
        row.group_label
        for sequence_dir in sequence_dirs
        for row in parse_social_cad_annotation_file(_resolve_annotation_file(sequence_dir))
    )

    train_ids = set(splits.get("train", []))
    val_ids = set(splits.get("val", []))
    sequence_entries: list[dict[str, Any]] = []
    for sequence_dir in sequence_dirs:
        frame_paths = _discover_frame_paths(sequence_dir)
        if not frame_paths:
            continue
        gt_by_frame = _load_annotations_by_frame(sequence_dir)
        tracklets = _run_yolo_botsort_tracks(
            sequence_dir=sequence_dir,
            frame_paths=frame_paths,
            detector_weights=detector_weights,
            device=device,
            tracker_config=tracker_config,
        )
        matched_rows = _match_tracklets_to_gt(tracklets, gt_by_frame, iou_threshold=iou_track_threshold)
        if sequence_dir.name in train_ids:
            split = "train"
        elif sequence_dir.name in val_ids:
            split = "val"
        else:
            split = "test"
        cache = build_social_cad_sequence_cache_from_rows(
            sequence_dir=sequence_dir,
            split=split,
            rows=matched_rows,
            window_len=window_len,
            stride=stride,
            pose_provider=pose_provider,
            act_label_mapping=act_label_mapping,
            group_label_mapping=group_label_mapping,
        )
        cache_path = sequence_root / f"{sequence_dir.name}.pt"
        torch.save(cache, cache_path)
        sequence_entries.append(
            {
                "sequence_id": sequence_dir.name,
                "split": split,
                "cache_path": str(cache_path),
                "num_windows": len(cache["windows"]),
            }
        )

    manifest = {
        "dataset": "social_cad",
        "data_root": str(root),
        "window_len": window_len,
        "window_stride": stride,
        "build_metadata": build_metadata or {},
        "label_mappings": {
            "act": {str(key): value for key, value in act_label_mapping.items()},
            "group": {str(key): value for key, value in group_label_mapping.items()},
        },
        "label_cardinality": {
            "act": len(act_label_mapping),
            "group": len(group_label_mapping),
        },
        "sample_schema": [
            "frames_path",
            "track_id",
            "group_id",
            "act_label",
            "group_label",
            "pair_count_label",
            "bbox_seq",
            "pose_seq",
            "window_id",
            "mask",
        ],
        "sequences": sequence_entries,
    }
    manifest_path = output_root / "manifest.json"
    dump_json(manifest_path, manifest)
    return {"manifest_path": manifest_path, "split_path": resolved_split_path}
