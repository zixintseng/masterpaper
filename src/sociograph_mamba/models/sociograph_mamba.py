from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .backbones import AppearanceBackbone, build_pose_backbone
from .modules import (
    DenseGATv2Layer,
    DualSSM,
    PoseGatedCrossAttention,
    SoftHypergraphLayer,
    compute_individual_geometry,
    compute_pair_geometry,
    connected_components_from_threshold,
)


class LearnedInteractionGraph(nn.Module):
    def __init__(
        self,
        node_input_dim: int,
        feature_dim: int,
        edge_dim: int,
        gat_layers: int = 2,
        gat_heads: int = 4,
        hypergraph_layers: int = 1,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.node_projection = nn.Linear(node_input_dim, feature_dim)
        self.edge_score = nn.Sequential(
            nn.Linear(node_input_dim * 2 + edge_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 1),
        )
        self.gat_layers = nn.ModuleList(
            [DenseGATv2Layer(feature_dim, feature_dim, edge_dim=edge_dim, heads=gat_heads) for _ in range(gat_layers)]
        )
        self.hypergraph_layers = nn.ModuleList([SoftHypergraphLayer(feature_dim) for _ in range(hypergraph_layers)])
        self.dropout = nn.Dropout(dropout)

    def forward(self, node_inputs: torch.Tensor, pair_geometry: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if node_inputs.shape[0] == 0:
            return node_inputs.new_zeros((0, self.node_projection.out_features)), pair_geometry.new_zeros((0, 0))
        node_features = self.node_projection(node_inputs)
        left = node_inputs.unsqueeze(1).expand(-1, node_inputs.shape[0], -1)
        right = node_inputs.unsqueeze(0).expand(node_inputs.shape[0], -1, -1)
        edge_inputs = torch.cat([left, right, pair_geometry], dim=-1)
        confidence = torch.sigmoid(self.edge_score(edge_inputs).squeeze(-1))
        confidence = 0.5 * (confidence + confidence.transpose(0, 1))
        confidence = confidence * (1.0 - torch.eye(confidence.shape[0], device=confidence.device))
        for layer in self.gat_layers:
            node_features = node_features + self.dropout(layer(node_features, pair_geometry, confidence))
        for layer in self.hypergraph_layers:
            node_features = node_features + self.dropout(layer(node_features, confidence))
        return node_features, confidence


class TemporalSSMWrapper(nn.Module):
    def __init__(self, person_dim: int, state_dim: int = 128, use_external_mamba: bool = True) -> None:
        super().__init__()
        self.use_external_mamba = False
        self.fallback = DualSSM(person_dim=person_dim, graph_dim=person_dim * 2, state_dim=state_dim)
        self.node_mamba: nn.Module | None = None
        self.graph_mamba: nn.Module | None = None
        if use_external_mamba:
            try:
                from mamba_ssm import Mamba

                self.node_mamba = Mamba(d_model=person_dim, d_state=state_dim, d_conv=4, expand=2)
                self.graph_mamba = Mamba(d_model=person_dim * 2, d_state=state_dim, d_conv=4, expand=2)
                self.use_external_mamba = True
            except Exception:
                self.use_external_mamba = False

    def forward(self, person_features: torch.Tensor, person_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.use_external_mamba or self.node_mamba is None or self.graph_mamba is None:
            return self.fallback(person_features, person_mask)

        node_inputs = person_features.permute(1, 0, 2)
        node_outputs = self.node_mamba(node_inputs)
        node_outputs = node_outputs * person_mask.permute(1, 0).unsqueeze(-1)
        node_outputs = node_outputs.permute(1, 0, 2)

        pooled_mean = (person_features * person_mask.unsqueeze(-1)).sum(dim=1) / person_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled_max = person_features.masked_fill(person_mask.unsqueeze(-1) == 0, -1e9).max(dim=1).values
        pooled_max = torch.where(torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max))
        graph_inputs = torch.cat([pooled_mean, pooled_max], dim=-1).unsqueeze(0)
        graph_outputs = self.graph_mamba(graph_inputs).squeeze(0)
        return node_outputs, graph_outputs


class HierarchicalDecoder(nn.Module):
    def __init__(self, feature_dim: int, pair_dim: int, num_actions: int, num_pair_count_classes: int, num_pair_types: int, num_group_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        pair_input_dim = feature_dim * 2 + pair_dim + 1
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_input_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
        )
        self.act_head = nn.Linear(feature_dim, num_actions)
        self.pair_count_head = nn.Linear(feature_dim, num_pair_count_classes)
        self.pair_type_head = nn.Linear(feature_dim, num_pair_types)
        self.group_head = nn.Sequential(
            nn.Linear(feature_dim * 2, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, num_group_classes),
        )

    def forward(self, node_features: torch.Tensor, graph_features: torch.Tensor, pair_geometry: torch.Tensor, group_confidence: torch.Tensor) -> dict[str, torch.Tensor]:
        left = node_features.unsqueeze(3).expand(-1, -1, -1, node_features.shape[2], -1)
        right = node_features.unsqueeze(2).expand(-1, -1, node_features.shape[2], -1, -1)
        pair_inputs = torch.cat([left, right, pair_geometry, group_confidence.unsqueeze(-1)], dim=-1)
        pair_hidden = self.pair_mlp(pair_inputs)
        return {
            "act_logits": self.act_head(node_features),
            "group_logits": self.group_head(graph_features),
            "pair_count_logits": self.pair_count_head(pair_hidden),
            "pair_type_logits": self.pair_type_head(pair_hidden),
        }


class SocioGraphMamba(nn.Module):
    def __init__(self, model_cfg: dict[str, Any]) -> None:
        super().__init__()
        feature_dim = int(model_cfg.get("feature_dim", 512))
        dropout = float(model_cfg.get("dropout", 0.3))
        graph_cfg = model_cfg.get("graph", {})
        temporal_cfg = model_cfg.get("temporal", {})
        pose_backbone_cfg = model_cfg.get("pose_backbone", {})
        appearance_cfg = model_cfg.get("appearance_backbone", {})

        self.feature_dim = feature_dim
        self.node_input_dim = feature_dim + 7
        self.pair_geometry_dim = 11
        self.tau_g = float(model_cfg.get("tau_g", 0.5))
        self.branch_mode = "joint"

        self.appearance_backbone = AppearanceBackbone(embed_dim=feature_dim, preferred=appearance_cfg.get("name", "cavit"))
        self.pose_backbone = build_pose_backbone(pose_backbone_cfg.get("name", "stgcn"), embed_dim=feature_dim)
        self.fusion = PoseGatedCrossAttention(feature_dim)
        self.interaction_graph = LearnedInteractionGraph(
            node_input_dim=self.node_input_dim,
            feature_dim=feature_dim,
            edge_dim=self.pair_geometry_dim,
            gat_layers=int(graph_cfg.get("gat_layers", 2)),
            gat_heads=int(graph_cfg.get("gat_heads", 4)),
            hypergraph_layers=int(graph_cfg.get("hypergraph_layers", 1)),
            dropout=dropout,
        )
        self.temporal_ssm = TemporalSSMWrapper(
            person_dim=feature_dim,
            state_dim=int(temporal_cfg.get("d_state", 128)),
            use_external_mamba=bool(temporal_cfg.get("use_external_mamba", True)),
        )
        self.decoder = HierarchicalDecoder(
            feature_dim=feature_dim,
            pair_dim=self.pair_geometry_dim,
            num_actions=int(model_cfg.get("num_actions", 5)),
            num_pair_count_classes=int(model_cfg.get("num_pair_count_classes", 3)),
            num_pair_types=int(model_cfg.get("num_pair_types", 6)),
            num_group_classes=int(model_cfg.get("num_group_classes", 6)),
            dropout=dropout,
        )

    def set_branch_mode(self, mode: str) -> None:
        if mode not in {"joint", "appearance_only", "pose_only"}:
            raise ValueError(f"Unsupported branch mode: {mode}")
        self.branch_mode = mode

    def _fuse_features(self, appearance_features: torch.Tensor, pose_features: torch.Tensor) -> torch.Tensor:
        if self.branch_mode == "appearance_only":
            return appearance_features
        if self.branch_mode == "pose_only":
            return pose_features
        return self.fusion(appearance_features, pose_features)

    def forward(self, batch: dict[str, torch.Tensor | Any]) -> dict[str, Any]:
        rgb = batch["rgb"]
        pose = batch["pose"]
        bbox = batch["bbox"]
        frame_mask = batch["frame_mask"]
        person_mask = batch["person_mask"]
        track_ids = batch["track_ids"]

        batch_size, clip_len, max_people, _, _, _, _ = rgb.shape
        device = rgb.device

        person_embeddings = torch.zeros(batch_size, clip_len, max_people, self.feature_dim, device=device)
        node_inputs = torch.zeros(batch_size, clip_len, max_people, self.node_input_dim, device=device)
        pair_geometry = torch.zeros(batch_size, clip_len, max_people, max_people, self.pair_geometry_dim, device=device)
        group_confidence = torch.zeros(batch_size, clip_len, max_people, max_people, device=device)
        graph_features = torch.zeros(batch_size, clip_len, max_people, self.feature_dim, device=device)

        for batch_index in range(batch_size):
            for window_index in range(clip_len):
                valid_mask = person_mask[batch_index, window_index] > 0
                valid_indices = valid_mask.nonzero(as_tuple=False).squeeze(-1)
                if valid_indices.numel() == 0:
                    continue
                rgb_scene = rgb[batch_index, window_index, valid_indices]
                pose_scene = pose[batch_index, window_index, valid_indices]
                bbox_scene = bbox[batch_index, window_index, valid_indices]
                frame_mask_scene = frame_mask[batch_index, window_index, valid_indices]

                if self.branch_mode == "pose_only":
                    appearance_features = torch.zeros(valid_indices.numel(), self.feature_dim, device=device)
                else:
                    appearance_features = self.appearance_backbone(rgb_scene, frame_mask_scene)
                if self.branch_mode == "appearance_only":
                    pose_features = torch.zeros(valid_indices.numel(), self.feature_dim, device=device)
                else:
                    pose_features = self.pose_backbone(pose_scene, frame_mask_scene)
                fused_features = self._fuse_features(appearance_features, pose_features)

                geometry_features = torch.stack(
                    [
                        compute_individual_geometry(bbox_scene[idx], pose_scene[idx], frame_mask_scene[idx])
                        for idx in range(valid_indices.numel())
                    ],
                    dim=0,
                )
                node_input_scene = torch.cat([fused_features, geometry_features], dim=-1)
                pair_geometry_scene = torch.zeros(valid_indices.numel(), valid_indices.numel(), self.pair_geometry_dim, device=device)
                for left_idx in range(valid_indices.numel()):
                    for right_idx in range(valid_indices.numel()):
                        if left_idx == right_idx:
                            continue
                        pair_geometry_scene[left_idx, right_idx] = compute_pair_geometry(
                            bbox_scene[left_idx],
                            bbox_scene[right_idx],
                            pose_scene[left_idx],
                            pose_scene[right_idx],
                            frame_mask_scene[left_idx],
                            frame_mask_scene[right_idx],
                        )

                graph_scene, confidence_scene = self.interaction_graph(node_input_scene, pair_geometry_scene)
                person_embeddings[batch_index, window_index, valid_indices] = fused_features
                node_inputs[batch_index, window_index, valid_indices] = node_input_scene
                graph_features[batch_index, window_index, valid_indices] = graph_scene
                pair_geometry[batch_index, window_index][valid_indices.unsqueeze(1), valid_indices.unsqueeze(0)] = pair_geometry_scene
                group_confidence[batch_index, window_index][valid_indices.unsqueeze(1), valid_indices.unsqueeze(0)] = confidence_scene

        node_features = torch.zeros_like(graph_features)
        clip_graph_features = torch.zeros(batch_size, clip_len, self.feature_dim * 2, device=device)
        predicted_groups: list[list[list[int]]] = []
        for batch_index in range(batch_size):
            node_output, graph_output = self.temporal_ssm(graph_features[batch_index], person_mask[batch_index])
            node_features[batch_index] = node_output
            clip_graph_features[batch_index] = graph_output

            clip_groups: list[list[int]] = []
            for window_index in range(clip_len):
                active_indices = (person_mask[batch_index, window_index] > 0).nonzero(as_tuple=False).squeeze(-1)
                if active_indices.numel() == 0:
                    clip_groups.append([])
                    continue
                active_track_ids = track_ids[batch_index, active_indices]
                confidence_scene = group_confidence[batch_index, window_index][active_indices.unsqueeze(1), active_indices.unsqueeze(0)]
                clip_groups.append(
                    connected_components_from_threshold(
                        track_ids=active_track_ids,
                        confidence=confidence_scene,
                        threshold=self.tau_g,
                    )
                )
            predicted_groups.append(clip_groups)

        decoder_outputs = self.decoder(
            node_features=node_features,
            graph_features=clip_graph_features,
            pair_geometry=pair_geometry,
            group_confidence=group_confidence,
        )
        decoder_outputs.update(
            {
                "person_embeddings": person_embeddings,
                "node_inputs": node_inputs,
                "node_features": node_features,
                "group_confidence": group_confidence,
                "pair_geometry": pair_geometry,
                "predicted_groups": predicted_groups,
            }
        )
        return decoder_outputs
