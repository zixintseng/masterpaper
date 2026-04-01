from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..utils import load_json


def _crop_and_resize(image_path: str, bbox_xyxy: list[float], size: tuple[int, int]) -> torch.Tensor:
    path = Path(image_path)
    if not path.exists():
        return torch.zeros(3, size[0], size[1], dtype=torch.float32)
    with Image.open(path).convert("RGB") as image:
        width, height = image.size
        x1, y1, x2, y2 = bbox_xyxy
        x1 = max(0, min(int(round(x1)), max(0, width - 1)))
        y1 = max(0, min(int(round(y1)), max(0, height - 1)))
        x2 = max(x1 + 1, min(int(round(x2)), width))
        y2 = max(y1 + 1, min(int(round(y2)), height))
        cropped = image.crop((x1, y1, x2, y2))
        cropped = cropped.resize((size[1], size[0]))
        array = np.asarray(cropped, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1)


class SocialCadClipDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        split_path: str | Path,
        split: str,
        clip_len: int,
        image_size: tuple[int, int] = (256, 128),
        max_people: int | None = None,
    ) -> None:
        self.manifest = load_json(manifest_path)
        self.splits = load_json(split_path)
        self.split = split
        self.clip_len = clip_len
        self.image_size = image_size
        self.max_people = max_people
        self.cache_store: dict[str, dict[str, Any]] = {}

        allowed_ids = set(self.splits.get(split, []))
        sequence_entries = [entry for entry in self.manifest["sequences"] if entry["sequence_id"] in allowed_ids]
        self.samples: list[dict[str, Any]] = []
        for sequence_entry in sequence_entries:
            cache = self._load_sequence_cache(sequence_entry["cache_path"])
            num_windows = len(cache["windows"])
            if num_windows == 0:
                continue
            if num_windows <= clip_len:
                self.samples.append(
                    {
                        "sequence_id": sequence_entry["sequence_id"],
                        "cache_path": sequence_entry["cache_path"],
                        "start": 0,
                        "stop": num_windows,
                    }
                )
                continue
            for start in range(0, num_windows - clip_len + 1):
                self.samples.append(
                    {
                        "sequence_id": sequence_entry["sequence_id"],
                        "cache_path": sequence_entry["cache_path"],
                        "start": start,
                        "stop": start + clip_len,
                    }
                )

    def _load_sequence_cache(self, cache_path: str) -> dict[str, Any]:
        if cache_path not in self.cache_store:
            self.cache_store[cache_path] = torch.load(cache_path, map_location="cpu")
        return self.cache_store[cache_path]

    def __len__(self) -> int:
        return len(self.samples)

    def _select_track_ids(self, windows: list[dict[str, Any]]) -> list[int]:
        counts: Counter[int] = Counter()
        for window in windows:
            for instance in window["instances"]:
                counts[int(instance["track_id"])] += 1
        track_ids = [track_id for track_id, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
        if self.max_people is not None:
            track_ids = track_ids[: self.max_people]
        return sorted(track_ids)

    def __getitem__(self, index: int) -> dict[str, Any]:
        sample = self.samples[index]
        cache = self._load_sequence_cache(sample["cache_path"])
        selected_windows = cache["windows"][sample["start"]:sample["stop"]]
        track_ids = self._select_track_ids(selected_windows)
        track_to_index = {track_id: position for position, track_id in enumerate(track_ids)}

        clip_len = self.clip_len
        num_people = len(track_ids)
        window_len = cache["window_len"]
        rgb = torch.zeros(clip_len, num_people, window_len, 3, self.image_size[0], self.image_size[1], dtype=torch.float32)
        pose = torch.zeros(clip_len, num_people, window_len, 17, 3, dtype=torch.float32)
        bbox = torch.zeros(clip_len, num_people, window_len, 4, dtype=torch.float32)
        frame_mask = torch.zeros(clip_len, num_people, window_len, dtype=torch.float32)
        person_mask = torch.zeros(clip_len, num_people, dtype=torch.float32)
        group_ids = torch.full((clip_len, num_people), fill_value=-1, dtype=torch.long)
        act_labels = torch.full((clip_len, num_people), fill_value=-1, dtype=torch.long)
        group_labels = torch.full((clip_len, num_people), fill_value=-1, dtype=torch.long)
        scene_group_labels = torch.full((clip_len,), fill_value=-1, dtype=torch.long)
        pair_count = torch.zeros(clip_len, num_people, num_people, dtype=torch.long)
        pair_type = torch.full((clip_len, num_people, num_people), fill_value=-1, dtype=torch.long)
        window_ids = torch.full((clip_len,), fill_value=-1, dtype=torch.long)

        for window_index, window in enumerate(selected_windows):
            window_ids[window_index] = int(window["window_id"])
            scene_group_labels[window_index] = int(window.get("scene_group_label", -1))
            local_index_by_track = {int(instance["track_id"]): idx for idx, instance in enumerate(window["instances"])}
            for instance in window["instances"]:
                track_id = int(instance["track_id"])
                if track_id not in track_to_index:
                    continue
                position = track_to_index[track_id]
                person_mask[window_index, position] = 1.0
                group_ids[window_index, position] = int(instance["group_id"])
                act_labels[window_index, position] = int(instance["act_label"])
                group_labels[window_index, position] = int(instance["group_label"])
                bbox_tensor = torch.tensor(instance["bbox_seq"], dtype=torch.float32)
                pose_tensor = torch.tensor(instance["pose_seq"], dtype=torch.float32)
                mask_tensor = torch.tensor(instance["mask"], dtype=torch.float32)
                bbox[window_index, position] = bbox_tensor
                pose[window_index, position] = pose_tensor
                frame_mask[window_index, position] = mask_tensor
                for frame_offset, frame_path in enumerate(instance["frames_path"]):
                    if mask_tensor[frame_offset] <= 0:
                        continue
                    rgb[window_index, position, frame_offset] = _crop_and_resize(
                        frame_path,
                        bbox_tensor[frame_offset].tolist(),
                        self.image_size,
                    )
            for left_track_id, left_local_index in local_index_by_track.items():
                if left_track_id not in track_to_index:
                    continue
                for right_track_id, right_local_index in local_index_by_track.items():
                    if right_track_id not in track_to_index:
                        continue
                    left_global_index = track_to_index[left_track_id]
                    right_global_index = track_to_index[right_track_id]
                    pair_count[window_index, left_global_index, right_global_index] = int(
                        window["pair_count"][left_local_index][right_local_index]
                    )
                    pair_type[window_index, left_global_index, right_global_index] = int(
                        window["pair_type"][left_local_index][right_local_index]
                    )

        return {
            "sequence_id": sample["sequence_id"],
            "window_ids": window_ids,
            "track_ids": torch.tensor(track_ids, dtype=torch.long),
            "rgb": rgb,
            "pose": pose,
            "bbox": bbox,
            "frame_mask": frame_mask,
            "person_mask": person_mask,
            "group_ids": group_ids,
            "act_labels": act_labels,
            "group_labels": group_labels,
            "scene_group_labels": scene_group_labels,
            "pair_count_labels": pair_count,
            "pair_type_labels": pair_type,
        }


def _pad_tensor(tensor: torch.Tensor, target: int, dim: int, value: float | int = 0) -> torch.Tensor:
    if tensor.shape[dim] >= target:
        return tensor
    pad_shape = list(tensor.shape)
    pad_shape[dim] = target - tensor.shape[dim]
    pad_tensor = torch.full(pad_shape, fill_value=value, dtype=tensor.dtype)
    return torch.cat([tensor, pad_tensor], dim=dim)


def _pad_pair_tensor(tensor: torch.Tensor, target: int, value: int) -> torch.Tensor:
    tensor = _pad_tensor(tensor, target=target, dim=1, value=value)
    tensor = _pad_tensor(tensor, target=target, dim=2, value=value)
    return tensor


def social_cad_collate_fn(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_people = max(item["track_ids"].shape[0] for item in batch)
    return {
        "sequence_id": [item["sequence_id"] for item in batch],
        "window_ids": torch.stack([item["window_ids"] for item in batch], dim=0),
        "track_ids": torch.stack([_pad_tensor(item["track_ids"], max_people, dim=0, value=-1) for item in batch], dim=0),
        "rgb": torch.stack([_pad_tensor(item["rgb"], max_people, dim=1, value=0.0) for item in batch], dim=0),
        "pose": torch.stack([_pad_tensor(item["pose"], max_people, dim=1, value=0.0) for item in batch], dim=0),
        "bbox": torch.stack([_pad_tensor(item["bbox"], max_people, dim=1, value=0.0) for item in batch], dim=0),
        "frame_mask": torch.stack([_pad_tensor(item["frame_mask"], max_people, dim=1, value=0.0) for item in batch], dim=0),
        "person_mask": torch.stack([_pad_tensor(item["person_mask"], max_people, dim=1, value=0.0) for item in batch], dim=0),
        "group_ids": torch.stack([_pad_tensor(item["group_ids"], max_people, dim=1, value=-1) for item in batch], dim=0),
        "act_labels": torch.stack([_pad_tensor(item["act_labels"], max_people, dim=1, value=-1) for item in batch], dim=0),
        "group_labels": torch.stack([_pad_tensor(item["group_labels"], max_people, dim=1, value=-1) for item in batch], dim=0),
        "scene_group_labels": torch.stack([item["scene_group_labels"] for item in batch], dim=0),
        "pair_count_labels": torch.stack([_pad_pair_tensor(item["pair_count_labels"], max_people, value=0) for item in batch], dim=0),
        "pair_type_labels": torch.stack([_pad_pair_tensor(item["pair_type_labels"], max_people, value=-1) for item in batch], dim=0),
    }
