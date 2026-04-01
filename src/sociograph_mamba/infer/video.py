from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from sociograph_mamba.config import load_config
from sociograph_mamba.data.social_cad import build_window_starts
from sociograph_mamba.models import SocioGraphMamba
from sociograph_mamba.preprocess.social_cad import build_pose_provider
from sociograph_mamba.utils import dump_json, ensure_dir, project_root, to_device
from sociograph_mamba.utils.logging import setup_logging


def _resolve_path(path_like: str | Path | None) -> Path | None:
    if path_like is None:
        return None
    path = Path(path_like)
    if path.is_absolute():
        return path
    direct = project_root() / path
    return direct if direct.exists() else path


def _crop_and_resize(image_path: Path, bbox_xyxy: list[float], size: tuple[int, int]) -> torch.Tensor:
    with Image.open(image_path).convert("RGB") as image:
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


def _extract_frames(source: Path, output_dir: Path) -> tuple[Path, list[Path]]:
    if source.is_dir():
        frame_paths = sorted([path for path in source.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        return source, frame_paths
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError("opencv-python is required for video inference on file inputs.") from exc
    frame_dir = ensure_dir(output_dir / f"{source.stem}_frames")
    capture = cv2.VideoCapture(str(source))
    frame_paths: list[Path] = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frame_path = frame_dir / f"frame{frame_index + 1:04d}.jpg"
        cv2.imwrite(str(frame_path), frame)
        frame_paths.append(frame_path)
        frame_index += 1
    capture.release()
    return frame_dir, frame_paths


def _fallback_tracklets(frame_paths: list[Path]) -> dict[int, dict[int, list[float]]]:
    if not frame_paths:
        return {}
    with Image.open(frame_paths[0]).convert("RGB") as image:
        width, height = image.size
    full_box = [0.0, 0.0, float(width), float(height)]
    return {0: {index: full_box for index in range(len(frame_paths))}}


def _run_yolo_botsort(source_dir: Path, frame_paths: list[Path], weights: str, device: str) -> dict[int, dict[int, list[float]]]:
    try:
        from ultralytics import YOLO

        model = YOLO(weights)
        results = model.track(
            source=str(source_dir),
            stream=True,
            persist=True,
            tracker="botsort.yaml",
            classes=[0],
            verbose=False,
            device=device,
        )
        tracklets: dict[int, dict[int, list[float]]] = {}
        for frame_index, result in enumerate(results):
            boxes = getattr(result, "boxes", None)
            if boxes is None or getattr(boxes, "xyxy", None) is None:
                continue
            ids_tensor = getattr(boxes, "id", None)
            xyxy = boxes.xyxy.detach().cpu().tolist()
            if ids_tensor is None:
                ids = list(range(len(xyxy)))
            else:
                ids = [int(value) for value in ids_tensor.int().detach().cpu().tolist()]
            for track_id, bbox in zip(ids, xyxy):
                tracklets.setdefault(track_id, {})[frame_index] = [float(value) for value in bbox]
        return tracklets or _fallback_tracklets(frame_paths)
    except Exception:
        return _fallback_tracklets(frame_paths)


def _build_inference_batches(
    frame_paths: list[Path],
    tracklets: dict[int, dict[int, list[float]]],
    pose_provider: Any,
    image_size: tuple[int, int],
    window_len: int,
    stride: int,
    clip_len: int,
    max_people: int,
) -> list[dict[str, torch.Tensor | list[str]]]:
    if not frame_paths:
        return []
    frame_ids = list(range(1, len(frame_paths) + 1))
    starts = build_window_starts(frame_ids, window_len=window_len, stride=stride)
    windows = [(start - 1, min(start - 1 + window_len, len(frame_paths))) for start in starts]
    if not windows:
        return []

    batches: list[dict[str, torch.Tensor | list[str]]] = []
    for clip_start in range(0, len(windows), clip_len):
        clip_windows = windows[clip_start: clip_start + clip_len]
        present_counts: dict[int, int] = {}
        for start_index, stop_index in clip_windows:
            for track_id, detections in tracklets.items():
                if any(start_index <= frame_index < stop_index for frame_index in detections):
                    present_counts[track_id] = present_counts.get(track_id, 0) + 1
        selected_track_ids = [track_id for track_id, _ in sorted(present_counts.items(), key=lambda item: (-item[1], item[0]))[:max_people]]

        rgb = torch.zeros(1, clip_len, len(selected_track_ids), window_len, 3, image_size[0], image_size[1], dtype=torch.float32)
        pose = torch.zeros(1, clip_len, len(selected_track_ids), window_len, 17, 3, dtype=torch.float32)
        bbox = torch.zeros(1, clip_len, len(selected_track_ids), window_len, 4, dtype=torch.float32)
        frame_mask = torch.zeros(1, clip_len, len(selected_track_ids), window_len, dtype=torch.float32)
        person_mask = torch.zeros(1, clip_len, len(selected_track_ids), dtype=torch.float32)
        group_ids = torch.full((1, clip_len, len(selected_track_ids)), fill_value=-1, dtype=torch.long)
        act_labels = torch.full((1, clip_len, len(selected_track_ids)), fill_value=-1, dtype=torch.long)
        group_labels = torch.full((1, clip_len, len(selected_track_ids)), fill_value=-1, dtype=torch.long)
        scene_group_labels = torch.full((1, clip_len), fill_value=-1, dtype=torch.long)
        pair_count_labels = torch.zeros(1, clip_len, len(selected_track_ids), len(selected_track_ids), dtype=torch.long)
        pair_type_labels = torch.full((1, clip_len, len(selected_track_ids), len(selected_track_ids)), fill_value=-1, dtype=torch.long)
        window_ids = torch.full((1, clip_len), fill_value=-1, dtype=torch.long)

        for local_window_index, (start_index, stop_index) in enumerate(clip_windows):
            window_ids[0, local_window_index] = clip_start + local_window_index
            for person_index, track_id in enumerate(selected_track_ids):
                detections = tracklets.get(track_id, {})
                has_detection = False
                for frame_offset in range(window_len):
                    frame_index = start_index + frame_offset
                    if frame_index >= len(frame_paths):
                        continue
                    frame_path = frame_paths[frame_index]
                    bbox_xyxy = detections.get(frame_index)
                    if bbox_xyxy is None:
                        continue
                    has_detection = True
                    bbox[0, local_window_index, person_index, frame_offset] = torch.tensor(bbox_xyxy, dtype=torch.float32)
                    pose[0, local_window_index, person_index, frame_offset] = torch.tensor(
                        pose_provider(frame_path, bbox_xyxy),
                        dtype=torch.float32,
                    )
                    frame_mask[0, local_window_index, person_index, frame_offset] = 1.0
                    rgb[0, local_window_index, person_index, frame_offset] = _crop_and_resize(frame_path, bbox_xyxy, image_size)
                if has_detection:
                    person_mask[0, local_window_index, person_index] = 1.0

        batches.append(
            {
                "sequence_id": [str(frame_paths[0].parent)],
                "window_ids": window_ids,
                "track_ids": torch.tensor([selected_track_ids], dtype=torch.long),
                "rgb": rgb,
                "pose": pose,
                "bbox": bbox,
                "frame_mask": frame_mask,
                "person_mask": person_mask,
                "group_ids": group_ids,
                "act_labels": act_labels,
                "group_labels": group_labels,
                "scene_group_labels": scene_group_labels,
                "pair_count_labels": pair_count_labels,
                "pair_type_labels": pair_type_labels,
            }
        )
    return batches


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run SocioGraph-Mamba on a video or frame directory.")
    parser.add_argument("--video", required=True, help="Path to a video file or frame directory.")
    parser.add_argument("--config", default="configs/social_cad_stgcn.yaml")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--output", default="outputs/infer_video_predictions.json")
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    logger = setup_logging()
    args = build_arg_parser().parse_args()
    config = load_config(args.config)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    checkpoint = torch.load(args.ckpt, map_location="cpu")
    checkpoint_config = checkpoint.get("config") or {}
    if checkpoint_config.get("model"):
        config["model"] = checkpoint_config["model"]
    if checkpoint_config.get("data"):
        config["data"] = {**checkpoint_config["data"], **config.get("data", {})}
    if checkpoint_config.get("inference"):
        config["inference"] = {**checkpoint_config["inference"], **config.get("inference", {})}

    model = SocioGraphMamba(config["model"]).to(device)
    model.load_state_dict(checkpoint["model"], strict=False)
    model.eval()

    source = Path(args.video)
    output_path = _resolve_path(args.output) or Path(args.output)
    output_dir = ensure_dir(output_path.parent)
    source_dir, frame_paths = _extract_frames(source, output_dir)
    if not frame_paths:
        raise RuntimeError("No frames available for inference.")

    pose_provider, _ = build_pose_provider(
        name=config.get("inference", {}).get("pose_backend", "auto"),
        vitpose_config=None,
        vitpose_checkpoint=None,
        device=device_name,
    )
    tracklets = _run_yolo_botsort(
        source_dir=source_dir,
        frame_paths=frame_paths,
        weights=str(config.get("inference", {}).get("yolo_weights", "yolov8l.pt")),
        device=device_name,
    )
    batches = _build_inference_batches(
        frame_paths=frame_paths,
        tracklets=tracklets,
        pose_provider=pose_provider,
        image_size=tuple(config["data"].get("image_size", [256, 128])),
        window_len=int(config["data"].get("window_len", 50)),
        stride=int(config["data"].get("window_stride", 25)),
        clip_len=int(config["data"].get("clip_len", 4)),
        max_people=int(config.get("inference", {}).get("max_people", 32)),
    )

    predictions: list[dict[str, Any]] = []
    with torch.no_grad():
        for clip_index, batch in enumerate(batches):
            batch = to_device(batch, device)
            outputs = model(batch)
            predictions.append(
                {
                    "clip_index": clip_index,
                    "window_ids": batch["window_ids"].detach().cpu().tolist(),
                    "track_ids": batch["track_ids"].detach().cpu().tolist(),
                    "act_predictions": outputs["act_logits"].argmax(dim=-1).detach().cpu().tolist(),
                    "group_activity_predictions": outputs["group_logits"].argmax(dim=-1).detach().cpu().tolist(),
                    "group_confidence": outputs["group_confidence"].detach().cpu().tolist(),
                    "predicted_groups": outputs["predicted_groups"],
                }
            )

    dump_json(output_path, predictions)
    logger.info("Saved inference predictions to %s", output_path)


if __name__ == "__main__":
    main()
