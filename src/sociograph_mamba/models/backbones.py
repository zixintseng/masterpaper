from __future__ import annotations

import collections
import collections.abc as abc
import sys
import types
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..utils import resolve_env_path, resolve_local_asset


def resolve_cavit_repo() -> Path | None:
    env_path = resolve_env_path("CAVIT_REPO")
    if env_path is not None and (env_path / "fastreid").exists():
        return env_path
    for candidate in (
        resolve_local_asset("third_party/CAViT"),
        resolve_local_asset("external/CAViT"),
        resolve_local_asset("社交互動力實作/CAViT"),
        resolve_local_asset("CAViT"),
    ):
        if candidate is not None and (candidate / "fastreid").exists():
            return candidate
    return None


def resolve_cavit_weights() -> Path | None:
    env_path = resolve_env_path("CAVIT_WEIGHTS", "CAVIT_MARS_WEIGHTS")
    if env_path is not None:
        return env_path
    return resolve_local_asset(
        "weights/cavit/mars/model_final.pth",
        "weights/cavit/mars/model_best.pth",
        "CAViT/mars/model_final.pth",
        "CAViT/mars/model_best.pth",
        "社交互動力實作/CAViT/mars/model_final.pth",
        "社交互動力實作/CAViT/mars/model_best.pth",
    )


def resolve_cavit_config() -> Path | None:
    env_path = resolve_env_path("CAVIT_CONFIG")
    if env_path is not None:
        return env_path
    local_config = resolve_local_asset(
        "weights/cavit/mars/config.yaml",
        "CAViT/mars/config.yaml",
        "社交互動力實作/CAViT/mars/config.yaml",
    )
    if local_config is not None:
        return local_config
    return resolve_local_asset(
        "third_party/CAViT/projects/CAViT/configs/cavit_mars_lr.yml",
        "external/CAViT/projects/CAViT/configs/cavit_mars_lr.yml",
        "CAViT/projects/CAViT/configs/cavit_mars_lr.yml",
        "社交互動力實作/CAViT/projects/CAViT/configs/cavit_mars_lr.yml",
    )


def resolve_efficientgcn_weights() -> Path | None:
    env_path = resolve_env_path("EFFICIENTGCN_WEIGHTS")
    if env_path is not None:
        return env_path
    return resolve_local_asset(
        "weights/efficientgcn/EfficientGCN-B0_ntu-xsub120.pth.tar",
        "weights/efficientgcn/2003_EfficientGCN-B0_ntu-xsub120.pth.tar",
        "efficientgcn/2003_EfficientGCN-B0_ntu-xsub120.pth.tar",
    )


def resolve_stgcn_weights() -> Path | None:
    env_path = resolve_env_path("STGCN_WEIGHTS")
    if env_path is not None:
        return env_path
    return resolve_local_asset(
        "weights/stgcn/ntu_xsub.pt",
        "weights/stgcn/st_gcn.ntu-xsub-300b57d4.pth",
        "weights/stgcn/st_gcn.ntu-xsub.pt",
    )


def patch_cavit_compatibility() -> None:
    for name in ("Mapping", "MutableMapping", "Sequence"):
        if not hasattr(collections, name):
            setattr(collections, name, getattr(abc, name))

    six_module = types.ModuleType("torch._six")
    six_module.container_abcs = abc
    six_module.string_classes = (str, bytes)
    six_module.int_classes = (int,)
    sys.modules["torch._six"] = six_module

    try:
        from mmengine.runner import load_checkpoint as mmengine_load_checkpoint

        mmcv_module = sys.modules.get("mmcv", types.ModuleType("mmcv"))
        mmcv_runner = types.ModuleType("mmcv.runner")
        mmcv_runner.load_checkpoint = mmengine_load_checkpoint
        mmcv_module.runner = mmcv_runner
        sys.modules["mmcv"] = mmcv_module
        sys.modules["mmcv.runner"] = mmcv_runner
    except Exception:
        pass


class TinyTemporalConv(nn.Module):
    def __init__(self, in_channels: int, out_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.project = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        people, timesteps, channels, height, width = x.shape
        x = x.reshape(people * timesteps, channels, height, width)
        features = self.encoder(x).flatten(1)
        features = self.project(features).view(people, timesteps, -1)
        if frame_mask is not None:
            denom = frame_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            return (features * frame_mask.unsqueeze(-1)).sum(dim=1) / denom
        return features.mean(dim=1)


class AppearanceBackbone(nn.Module):
    def __init__(self, embed_dim: int = 512, preferred: str = "cavit") -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.preferred = preferred
        self.backend_name = "fallback"
        self.fallback = TinyTemporalConv(in_channels=3, out_dim=embed_dim)
        self.external_projection = nn.LazyLinear(embed_dim)
        self.external_model: nn.Module | None = None
        self._load_external_if_possible()

    def _load_external_if_possible(self) -> None:
        if self.preferred != "cavit":
            return
        repo = resolve_cavit_repo()
        cfg_path = resolve_cavit_config()
        weight_path = resolve_cavit_weights()
        if repo is None or cfg_path is None or weight_path is None:
            return
        try:
            patch_cavit_compatibility()
            sys.path.insert(0, str(repo))
            sys.path.insert(0, str(repo / "projects" / "CAViT"))
            from fastreid.config import get_cfg
            from fastreid.modeling.meta_arch.build import build_model
            from fastreid.utils.checkpoint import Checkpointer
            from FastVideo import (
                add_cascade_config,
                add_slowfast_config,
                add_swin_config,
                add_temp_config,
                add_vit_config,
            )

            cfg = get_cfg()
            add_temp_config(cfg)
            add_swin_config(cfg)
            add_vit_config(cfg)
            add_cascade_config(cfg)
            add_slowfast_config(cfg)
            cfg.merge_from_file(str(cfg_path))
            cfg.defrost()
            cfg.MODEL.BACKBONE.PRETRAIN = False
            cfg.MODEL.WEIGHTS = str(weight_path)
            cfg.MODEL.DEVICE = "cpu"
            cfg.freeze()
            model = build_model(cfg)
            Checkpointer(model).load(str(weight_path))
            model.eval()
            self.external_model = model
            self.backend_name = "cavit"
        except Exception:
            self.external_model = None
            self.backend_name = "fallback"

    @staticmethod
    def _extract_tensor(outputs: Any) -> torch.Tensor | None:
        if torch.is_tensor(outputs):
            return outputs
        if isinstance(outputs, dict):
            for key in ("features", "pred_features", "embeddings", "global_features"):
                value = outputs.get(key)
                if torch.is_tensor(value):
                    return value
            for value in outputs.values():
                if torch.is_tensor(value):
                    return value
        if isinstance(outputs, (list, tuple)):
            for value in outputs:
                if torch.is_tensor(value):
                    return value
        return None

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.external_model is None:
            return self.fallback(x, frame_mask=frame_mask)
        try:
            people, timesteps, _, _, _ = x.shape
            images = [(x[index] * 255.0) for index in range(people)]
            camids = [torch.zeros((), dtype=torch.long, device=x.device) for _ in range(people)]
            frame_ids = [torch.arange(timesteps, dtype=torch.long, device=x.device) for _ in range(people)]
            outputs = self.external_model({"images": images, "camids": camids, "frame_ids": frame_ids})
            features = self._extract_tensor(outputs)
            if features is None:
                raise RuntimeError("No tensor-like features returned by external CAViT model.")
            if features.ndim > 2:
                features = features.reshape(features.shape[0], -1)
            if features.shape[-1] != self.embed_dim:
                features = self.external_projection(features)
            return features
        except Exception:
            return self.fallback(x, frame_mask=frame_mask)


class GraphTemporalBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, adjacency: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("adjacency", adjacency, persistent=False)
        self.spatial = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        self.temporal = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=(3, 1), padding=(1, 0)),
            nn.BatchNorm2d(out_channels),
        )
        self.residual = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        support = torch.einsum("nctv,vw->nctw", x, self.adjacency)
        out = self.spatial(support)
        out = self.temporal(out)
        return F.gelu(out + self.residual(x))


def coco17_adjacency() -> torch.Tensor:
    edges = [
        (0, 1), (0, 2), (1, 3), (2, 4),
        (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
        (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    ]
    adjacency = torch.eye(17, dtype=torch.float32)
    for left, right in edges:
        adjacency[left, right] = 1.0
        adjacency[right, left] = 1.0
    degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return adjacency / degree


class STGCNBackbone(nn.Module):
    def __init__(self, embed_dim: int = 512, in_channels: int = 3) -> None:
        super().__init__()
        adjacency = coco17_adjacency()
        self.blocks = nn.ModuleList(
            [
                GraphTemporalBlock(in_channels, 64, adjacency),
                GraphTemporalBlock(64, 128, adjacency),
                GraphTemporalBlock(128, 256, adjacency),
            ]
        )
        self.output = nn.Linear(256, embed_dim)
        self.backend_name = "stgcn"

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        people, timesteps, joints, channels = x.shape
        x = x.permute(0, 3, 1, 2)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=-1).transpose(1, 2)
        if frame_mask is not None:
            denom = frame_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            x = (x * frame_mask.unsqueeze(-1)).sum(dim=1) / denom
        else:
            x = x.mean(dim=1)
        return self.output(x)

    def load_pretrained(self, checkpoint_path: str | Path | None) -> dict[str, Any]:
        path = Path(checkpoint_path) if checkpoint_path is not None else None
        if path is None or not path.exists():
            return {"loaded": False, "reason": "missing_checkpoint"}
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        strict_match = len(missing) == 0 and len(unexpected) == 0
        return {
            "loaded": strict_match,
            "partially_loaded": not strict_match,
            "reason": None if strict_match else "state_dict_mismatch",
            "missing": list(missing),
            "unexpected": list(unexpected),
        }


class EfficientGCNCompatBackbone(nn.Module):
    def __init__(self, embed_dim: int = 512) -> None:
        super().__init__()
        self.temporal = nn.GRU(input_size=17 * 3, hidden_size=256, num_layers=2, batch_first=True, bidirectional=True)
        self.project = nn.Linear(512, embed_dim)
        self.backend_name = "efficientgcn_compat"

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        people, timesteps, joints, channels = x.shape
        x = x.reshape(people, timesteps, joints * channels)
        outputs, _ = self.temporal(x)
        if frame_mask is not None:
            denom = frame_mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
            outputs = (outputs * frame_mask.unsqueeze(-1)).sum(dim=1) / denom
        else:
            outputs = outputs.mean(dim=1)
        return self.project(outputs)

    def load_pretrained(self, checkpoint_path: str | Path | None) -> dict[str, Any]:
        path = Path(checkpoint_path) if checkpoint_path is not None else None
        if path is None or not path.exists():
            return {"loaded": False, "reason": "missing_checkpoint"}
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        strict_match = len(missing) == 0 and len(unexpected) == 0
        return {
            "loaded": strict_match,
            "partially_loaded": not strict_match,
            "reason": None if strict_match else "state_dict_mismatch",
            "missing": list(missing),
            "unexpected": list(unexpected),
        }


def build_pose_backbone(name: str, embed_dim: int) -> nn.Module:
    if name == "stgcn":
        return STGCNBackbone(embed_dim=embed_dim)
    if name == "efficientgcn":
        return EfficientGCNCompatBackbone(embed_dim=embed_dim)
    raise ValueError(f"Unsupported pose backbone: {name}")


from .stgcn_official import OfficialSTGCNBackbone as STGCNBackbone
