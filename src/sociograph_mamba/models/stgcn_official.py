from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _normalize_digraph(adjacency: np.ndarray) -> np.ndarray:
    degree = adjacency.sum(axis=0)
    normalized = np.zeros_like(adjacency)
    for index, value in enumerate(degree):
        if value > 0:
            normalized[index, index] = value ** (-1)
    return adjacency @ normalized


def _ntu_rgb_d_edges() -> tuple[int, list[tuple[int, int]], int]:
    num_node = 25
    self_link = [(index, index) for index in range(num_node)]
    inward = [
        (1, 0),
        (2, 1),
        (3, 2),
        (4, 3),
        (5, 4),
        (6, 5),
        (7, 6),
        (8, 7),
        (9, 8),
        (10, 9),
        (11, 10),
        (12, 0),
        (13, 12),
        (14, 13),
        (15, 14),
        (16, 0),
        (17, 16),
        (18, 17),
        (19, 18),
        (20, 0),
        (21, 7),
        (22, 7),
        (23, 11),
        (24, 11),
    ]
    return num_node, self_link + inward + [(dst, src) for src, dst in inward], 20


class Graph:
    def __init__(self, layout: str = "ntu-rgb+d", strategy: str = "spatial") -> None:
        if layout != "ntu-rgb+d":
            raise ValueError(f"Unsupported ST-GCN layout: {layout}")
        if strategy != "spatial":
            raise ValueError(f"Unsupported ST-GCN strategy: {strategy}")

        self.num_node, self.edge, self.center = _ntu_rgb_d_edges()
        adjacency = np.zeros((3, self.num_node, self.num_node), dtype=np.float32)

        for i in range(self.num_node):
            adjacency[0, i, i] = 1.0

        inward = [(src, dst) for src, dst in self.edge if src != dst and src < dst]
        outward = [(dst, src) for src, dst in inward]
        for src, dst in inward:
            adjacency[1, dst, src] = 1.0
        for src, dst in outward:
            adjacency[2, dst, src] = 1.0

        adjacency[0] = _normalize_digraph(adjacency[0])
        adjacency[1] = _normalize_digraph(adjacency[1])
        adjacency[2] = _normalize_digraph(adjacency[2])
        self.A = adjacency


class ConvTemporalGraphical(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.conv = nn.Conv2d(in_channels, out_channels * kernel_size, kernel_size=1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        n, kc, t, v = x.shape
        x = x.view(n, self.kernel_size, kc // self.kernel_size, t, v)
        x = torch.einsum("nkctv,kvw->nctw", x, adjacency)
        return x.contiguous()


class STGCNUnit(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: tuple[int, int], stride: int = 1, residual: bool = True, dropout: float = 0.0) -> None:
        super().__init__()
        temporal_kernel, spatial_kernel = kernel_size
        padding = ((temporal_kernel - 1) // 2, 0)
        self.gcn = ConvTemporalGraphical(in_channels, out_channels, spatial_kernel)
        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=(temporal_kernel, 1), stride=(stride, 1), padding=padding),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=False),
        )
        if not residual:
            self.residual = None
        elif in_channels == out_channels and stride == 1:
            self.residual = nn.Identity()
        else:
            self.residual = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=(stride, 1)),
                nn.BatchNorm2d(out_channels),
            )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        res = 0 if self.residual is None else self.residual(x)
        x = self.gcn(x, adjacency)
        x = self.tcn(x) + res
        return self.relu(x)


class OfficialSTGCNClassifier(nn.Module):
    def __init__(
        self,
        num_class: int = 60,
        num_point: int = 25,
        num_person: int = 1,
        in_channels: int = 3,
        edge_importance_weighting: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.graph = Graph(layout="ntu-rgb+d", strategy="spatial")
        adjacency = torch.tensor(self.graph.A, dtype=torch.float32)
        self.register_buffer("A", adjacency)
        self.data_bn = nn.BatchNorm1d(num_person * in_channels * num_point)
        self.st_gcn_networks = nn.ModuleList(
            [
                STGCNUnit(in_channels, 64, (9, self.A.size(0)), residual=False, dropout=dropout),
                STGCNUnit(64, 64, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(64, 64, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(64, 64, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(64, 128, (9, self.A.size(0)), stride=2, dropout=dropout),
                STGCNUnit(128, 128, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(128, 128, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(128, 256, (9, self.A.size(0)), stride=2, dropout=dropout),
                STGCNUnit(256, 256, (9, self.A.size(0)), dropout=dropout),
                STGCNUnit(256, 256, (9, self.A.size(0)), dropout=dropout),
            ]
        )
        if edge_importance_weighting:
            self.edge_importance = nn.ParameterList(
                [nn.Parameter(torch.ones_like(self.A)) for _ in self.st_gcn_networks]
            )
        else:
            self.edge_importance = nn.ParameterList(
                [nn.Parameter(torch.ones_like(self.A), requires_grad=False) for _ in self.st_gcn_networks]
            )
        self.fcn = nn.Conv2d(256, num_class, kernel_size=1)
        self.num_class = num_class
        self.num_point = num_point
        self.num_person = num_person
        self.in_channels = in_channels

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        n, c, t, v, m = x.shape
        x = x.permute(0, 4, 3, 1, 2).contiguous().view(n, m * v * c, t)
        x = self.data_bn(x)
        x = x.view(n, m, v, c, t).permute(0, 3, 4, 2, 1).contiguous().view(n * m, c, t, v)
        for gcn, importance in zip(self.st_gcn_networks, self.edge_importance):
            x = gcn(x, self.A * importance)
        x = F.avg_pool2d(x, x.size()[2:])
        x = x.view(n, m, -1, 1, 1).mean(dim=1)
        return x.view(n, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(x).unsqueeze(-1).unsqueeze(-1)
        logits = self.fcn(features)
        return logits.squeeze(-1).squeeze(-1)

    def load_pretrained(self, checkpoint_path: str | Path | None) -> dict[str, Any]:
        path = Path(checkpoint_path) if checkpoint_path is not None else None
        if path is None or not path.exists():
            return {"loaded": False, "partially_loaded": False, "reason": "missing_checkpoint"}
        checkpoint = torch.load(path, map_location="cpu")
        state_dict = checkpoint.get("state_dict", checkpoint.get("model", checkpoint)) if isinstance(checkpoint, dict) else checkpoint
        missing, unexpected = self.load_state_dict(state_dict, strict=True)
        return {
            "loaded": len(missing) == 0 and len(unexpected) == 0,
            "partially_loaded": False,
            "reason": None,
            "missing": list(missing),
            "unexpected": list(unexpected),
        }


class OfficialSTGCNBackbone(nn.Module):
    def __init__(self, embed_dim: int = 512, num_class: int = 60) -> None:
        super().__init__()
        self.backend_name = "stgcn"
        self.embed_dim = embed_dim
        self.backbone = OfficialSTGCNClassifier(num_class=num_class)
        self.projection = nn.Linear(256, embed_dim)

    @staticmethod
    def _joint_adapter_17_to_25(x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] == 25:
            return x
        if x.shape[-2] != 17:
            raise ValueError(f"Expected 17 or 25 joints, got {x.shape[-2]}.")

        adapted = x.new_zeros((*x.shape[:-2], 25, x.shape[-1]))
        coco_to_ntu = {
            0: [0],
            1: [3],
            2: [4],
            3: [3, 4],
            4: [3, 4],
            5: [5],
            6: [6],
            7: [7],
            8: [8],
            9: [9],
            10: [10],
            11: [12],
            12: [16],
            13: [13],
            14: [17],
            15: [14],
            16: [18],
        }

        def assign(target_index: int, source_indices: list[int]) -> None:
            coords = x.index_select(dim=-2, index=torch.tensor(source_indices, device=x.device))
            adapted[..., target_index, :] = coords.mean(dim=-2)

        assign(0, [11, 12])
        assign(1, [0, 11, 12])
        assign(2, [5, 6])
        assign(3, [0, 1, 2, 3, 4])
        adapted[..., 4, :] = x[..., 5, :]
        adapted[..., 5, :] = x[..., 7, :]
        adapted[..., 6, :] = x[..., 9, :]
        adapted[..., 7, :] = x[..., 9, :]
        adapted[..., 8, :] = x[..., 6, :]
        adapted[..., 9, :] = x[..., 8, :]
        adapted[..., 10, :] = x[..., 10, :]
        adapted[..., 11, :] = x[..., 10, :]
        adapted[..., 12, :] = x[..., 11, :]
        adapted[..., 13, :] = x[..., 13, :]
        adapted[..., 14, :] = x[..., 15, :]
        adapted[..., 15, :] = x[..., 15, :]
        adapted[..., 16, :] = x[..., 12, :]
        adapted[..., 17, :] = x[..., 14, :]
        adapted[..., 18, :] = x[..., 16, :]
        adapted[..., 19, :] = x[..., 16, :]
        assign(20, [5, 6])
        adapted[..., 21, :] = x[..., 9, :]
        adapted[..., 22, :] = x[..., 9, :]
        adapted[..., 23, :] = x[..., 10, :]
        adapted[..., 24, :] = x[..., 10, :]
        return adapted

    @staticmethod
    def _ensure_official_shape(x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            people, timesteps, joints, channels = x.shape
            if channels != 3:
                raise ValueError(f"Expected 3 pose channels, got {channels}.")
            x = OfficialSTGCNBackbone._joint_adapter_17_to_25(x)
            x = x.permute(0, 3, 1, 2).contiguous().unsqueeze(-1)
            return x
        if x.ndim == 5:
            if x.shape[1] != 3:
                raise ValueError(f"Expected channel dimension at index 1, got shape {tuple(x.shape)}.")
            return x
        raise ValueError(f"Unexpected pose tensor rank: {x.ndim}")

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor | None = None) -> torch.Tensor:
        official = self._ensure_official_shape(x)
        if frame_mask is not None:
            if frame_mask.ndim == 2:
                official = official * frame_mask[:, None, :, None, None]
            elif frame_mask.ndim == 3:
                official = official * frame_mask[:, None, :, None, None]
        features = self.backbone.forward_features(official)
        return self.projection(features)

    def load_pretrained(self, checkpoint_path: str | Path | None) -> dict[str, Any]:
        return self.backbone.load_pretrained(checkpoint_path)
