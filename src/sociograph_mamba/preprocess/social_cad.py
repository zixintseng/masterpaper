from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import Any

from sociograph_mamba.data.jrdb import build_jrdb_adapter_manifest
from sociograph_mamba.data.social_cad import build_social_cad_cache, build_social_cad_strict_cache
from sociograph_mamba.utils import LOGGER, resolve_local_asset
from sociograph_mamba.utils.logging import setup_logging


def zero_pose_provider(_: Path, __: list[float]) -> list[list[float]]:
    return [[0.0, 0.0, 0.0] for _ in range(17)]


class VitPoseProvider:
    def __init__(self, config_path: str | Path, checkpoint_path: str | Path, device: str = "cuda:0") -> None:
        from mmpose.apis import inference_topdown, init_model

        self.model = init_model(str(config_path), str(checkpoint_path), device=device)
        self._inference_topdown = inference_topdown

    @staticmethod
    def _extract_keypoints(result: Any) -> list[list[float]]:
        pred_instances = getattr(result, "pred_instances", None)
        if pred_instances is None:
            return zero_pose_provider(Path("."), [0.0, 0.0, 0.0, 0.0])
        keypoints = getattr(pred_instances, "keypoints", None)
        scores = getattr(pred_instances, "keypoint_scores", None)
        if keypoints is None:
            return zero_pose_provider(Path("."), [0.0, 0.0, 0.0, 0.0])
        keypoints = keypoints[0]
        if scores is None:
            return [[float(x), float(y), 1.0] for x, y in keypoints.tolist()]
        return [[float(x), float(y), float(score)] for (x, y), score in zip(keypoints.tolist(), scores[0].tolist())]

    @lru_cache(maxsize=4096)
    def __call__(self, frame_path: Path, bbox_xyxy_key: tuple[float, float, float, float]) -> list[list[float]]:
        bbox_xyxy = list(bbox_xyxy_key)
        results = self._inference_topdown(self.model, str(frame_path), bboxes=[bbox_xyxy])
        if not results:
            return zero_pose_provider(frame_path, bbox_xyxy)
        return self._extract_keypoints(results[0])


def build_pose_provider(name: str, vitpose_config: str | None, vitpose_checkpoint: str | None, device: str) -> tuple[Any, dict[str, Any]]:
    if name == "zeros":
        return zero_pose_provider, {"requested_backend": name, "resolved_backend": "zeros", "fallback_used": False}
    if name in {"auto", "vitpose"}:
        try:
            config_path = vitpose_config or resolve_local_asset(
                "weights/vitpose/vitpose-b-coco.py",
                "weights/vitpose/vitpose_b_coco.py",
            )
            checkpoint_path = vitpose_checkpoint or resolve_local_asset(
                "weights/vitpose/vitpose-b-coco.pth",
                "weights/vitpose/vitpose_b_coco.pth",
            )
            if config_path is None or checkpoint_path is None:
                raise FileNotFoundError("Missing ViTPose config/checkpoint.")
            provider = VitPoseProvider(config_path=config_path, checkpoint_path=checkpoint_path, device=device)
            return (
                lambda frame_path, bbox: provider(frame_path, tuple(float(v) for v in bbox)),
                {
                    "requested_backend": name,
                    "resolved_backend": "vitpose",
                    "fallback_used": False,
                    "config_path": str(config_path),
                    "checkpoint_path": str(checkpoint_path),
                },
            )
        except Exception as exc:
            if name == "vitpose":
                raise RuntimeError(f"Unable to initialize ViTPose provider: {exc}") from exc
            LOGGER.warning("Falling back to zero poses because ViTPose is unavailable: %s", exc)
            return (
                zero_pose_provider,
                {
                    "requested_backend": name,
                    "resolved_backend": "zeros",
                    "fallback_used": True,
                    "fallback_reason": str(exc),
                },
            )
    raise ValueError(f"Unsupported pose backend: {name}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build Social-CAD cache and optional JRDB adapter.")
    parser.add_argument("--data-root", required=True, help="Path to Social-CAD root.")
    parser.add_argument("--out", required=True, help="Output cache directory.")
    parser.add_argument("--split-path", default="configs/social_cad_eccv2020.json")
    parser.add_argument("--window-len", type=int, default=50)
    parser.add_argument("--stride", type=int, default=25)
    parser.add_argument("--pose-backend", choices=["auto", "zeros", "vitpose"], default="auto")
    parser.add_argument("--vitpose-config", default=None)
    parser.add_argument("--vitpose-checkpoint", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--iou-track-threshold", type=float, default=0.5)
    parser.add_argument("--max-sequences", type=int, default=None)
    parser.add_argument("--overwrite-split", action="store_true")
    parser.add_argument("--preprocess-mode", choices=["smoke", "strict"], default="smoke")
    parser.add_argument("--detector-weights", default="weights/yolo/yolov8l.pt")
    parser.add_argument("--tracker-config", default="botsort.yaml")
    parser.add_argument("--build-jrdb-adapter", action="store_true")
    parser.add_argument("--jrdb-root", default=None)
    parser.add_argument("--jrdb-out", default="data/jrdb_adapter")
    return parser


def main() -> None:
    logger = setup_logging()
    args = build_arg_parser().parse_args()
    if args.preprocess_mode == "strict" and args.pose_backend != "vitpose":
        raise RuntimeError("Strict preprocessing requires --pose-backend vitpose.")
    pose_provider, pose_backend_info = build_pose_provider(
        name=args.pose_backend,
        vitpose_config=args.vitpose_config,
        vitpose_checkpoint=args.vitpose_checkpoint,
        device=args.device,
    )
    build_metadata = {
        "pose_backend": pose_backend_info,
        "device": args.device,
        "data_root": str(Path(args.data_root)),
        "preprocess_mode": args.preprocess_mode,
    }
    if args.preprocess_mode == "strict":
        build_metadata.update(
            {
                "detector_weights": str(Path(args.detector_weights)),
                "tracker_config": args.tracker_config,
                "match_iou_threshold": args.iou_track_threshold,
            }
        )
        outputs = build_social_cad_strict_cache(
            data_root=Path(args.data_root),
            output_dir=Path(args.out),
            split_path=Path(args.split_path),
            window_len=args.window_len,
            stride=args.stride,
            pose_provider=pose_provider,
            build_metadata=build_metadata,
            iou_track_threshold=args.iou_track_threshold,
            detector_weights=args.detector_weights,
            tracker_config=args.tracker_config,
            device=args.device,
            max_sequences=args.max_sequences,
            overwrite_split=args.overwrite_split,
        )
    else:
        outputs = build_social_cad_cache(
            data_root=Path(args.data_root),
            output_dir=Path(args.out),
            split_path=Path(args.split_path),
            window_len=args.window_len,
            stride=args.stride,
            pose_provider=pose_provider,
            build_metadata=build_metadata,
            iou_track_threshold=args.iou_track_threshold,
            max_sequences=args.max_sequences,
            overwrite_split=args.overwrite_split,
        )
    logger.info("Saved Social-CAD manifest to %s", outputs["manifest_path"])
    logger.info("Saved split file to %s", outputs["split_path"])
    logger.info("Pose backend metadata: %s", pose_backend_info)
    if args.build_jrdb_adapter:
        jrdb_manifest = build_jrdb_adapter_manifest(args.jrdb_root, args.jrdb_out)
        logger.info("Saved JRDB adapter manifest to %s", jrdb_manifest)


if __name__ == "__main__":
    main()
