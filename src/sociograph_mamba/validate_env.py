from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from .config import load_config
from .models import (
    AppearanceBackbone,
    TemporalSSMWrapper,
    build_pose_backbone,
    resolve_cavit_config,
    resolve_cavit_repo,
    resolve_cavit_weights,
    resolve_efficientgcn_weights,
    resolve_stgcn_weights,
)
from .utils import dump_json


def _module_status(name: str) -> dict[str, Any]:
    try:
        module = importlib.import_module(name)
        return {"available": True, "version": getattr(module, "__version__", None)}
    except Exception as exc:
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}


def _gpu_query() -> list[str]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
        )
        return [line.strip() for line in result.stdout.splitlines() if line.strip()]
    except Exception as exc:
        return [f"nvidia-smi unavailable: {type(exc).__name__}: {exc}"]


def collect_environment_report(config: dict[str, Any] | None = None) -> dict[str, Any]:
    appearance = AppearanceBackbone(embed_dim=512, preferred="cavit")
    temporal = TemporalSSMWrapper(person_dim=512, state_dim=128, use_external_mamba=True)

    pose_cfg = (config or {}).get("model", {}).get("pose_backbone", {})
    pose_name = pose_cfg.get("name", "stgcn")
    pose_weights = Path(pose_cfg["weights"]) if pose_cfg.get("weights") else None
    if pose_weights is None or not pose_weights.exists():
        pose_weights = resolve_stgcn_weights() if pose_name == "stgcn" else resolve_efficientgcn_weights()
    pose_backbone = build_pose_backbone(pose_name, embed_dim=512)
    pose_load_result = pose_backbone.load_pretrained(pose_weights) if hasattr(pose_backbone, "load_pretrained") else None

    report = {
        "python": sys.version,
        "torch": {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device_count": torch.cuda.device_count(),
            "device_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "nvidia_smi": _gpu_query(),
        "modules": {
            "mamba_ssm": _module_status("mamba_ssm"),
            "mmengine": _module_status("mmengine"),
            "mmpose": _module_status("mmpose"),
        },
        "assets": {
            "cavit_repo": str(resolve_cavit_repo()) if resolve_cavit_repo() else None,
            "cavit_config": str(resolve_cavit_config()) if resolve_cavit_config() else None,
            "cavit_weights": str(resolve_cavit_weights()) if resolve_cavit_weights() else None,
            "stgcn_weights": str(resolve_stgcn_weights()) if resolve_stgcn_weights() else None,
            "efficientgcn_weights": str(resolve_efficientgcn_weights()) if resolve_efficientgcn_weights() else None,
            "vitpose_config_exists": Path("weights/vitpose/vitpose-b-coco.py").exists() or Path("weights/vitpose/vitpose_b_coco.py").exists(),
            "vitpose_checkpoint_exists": Path("weights/vitpose/vitpose-b-coco.pth").exists() or Path("weights/vitpose/vitpose_b_coco.pth").exists(),
        },
        "runtime": {
            "appearance_backend": appearance.backend_name,
            "external_mamba_active": bool(temporal.use_external_mamba),
        },
        "pose_pretrained": {
            "backend": pose_name,
            "weights": str(pose_weights) if pose_weights is not None else None,
            "load_result": pose_load_result,
        },
    }

    smoke_blockers: list[str] = []
    smoke_warnings: list[str] = []
    strict_blockers: list[str] = []

    if not report["torch"]["cuda_available"]:
        smoke_blockers.append("CUDA is not available.")
        strict_blockers.append("CUDA is not available.")

    if report["runtime"]["appearance_backend"] != "cavit":
        smoke_blockers.append("CAViT fallback is active.")
        strict_blockers.append("CAViT fallback is active.")

    if report["assets"]["stgcn_weights"] is None:
        smoke_blockers.append("Missing ST-GCN NTU xsub checkpoint.")
        strict_blockers.append("Missing ST-GCN NTU xsub checkpoint.")

    pose_load = report.get("pose_pretrained", {}).get("load_result") or {}
    if pose_load and not bool(pose_load.get("loaded", False)):
        smoke_warnings.append("Pose backbone checkpoint does not fully match the local backbone implementation.")
        strict_blockers.append("Pose backbone checkpoint does not match the local backbone implementation.")

    if not report["modules"]["mamba_ssm"]["available"]:
        strict_blockers.append("mamba-ssm is unavailable.")
    if not report["modules"]["mmpose"]["available"]:
        strict_blockers.append("mmpose is unavailable.")
    if not report["assets"]["vitpose_config_exists"] or not report["assets"]["vitpose_checkpoint_exists"]:
        strict_blockers.append("Missing ViTPose-B COCO config/checkpoint.")

    report["smoke_ready"] = len(smoke_blockers) == 0
    report["smoke_blockers"] = smoke_blockers
    report["smoke_warnings"] = smoke_warnings
    report["strict_ready"] = len(strict_blockers) == 0
    report["strict_blockers"] = strict_blockers
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Validate Windows GPU environment for SocioGraph-Mamba.")
    parser.add_argument("--config", default=None, help="Optional config path to echo alongside the report.")
    parser.add_argument("--output", default="outputs/windows_gpu_env_report.json")
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    config = load_config(args.config) if args.config else None
    report = collect_environment_report(config=config)
    if args.config:
        report["config"] = config
    dump_json(args.output, report)
    print(report)


if __name__ == "__main__":
    main()
