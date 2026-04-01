from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn


class PoseGatedCrossAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.query = nn.Linear(dim, dim)
        self.key = nn.Linear(dim, dim)
        self.value = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, dim)

    def forward(self, appearance: torch.Tensor, pose: torch.Tensor) -> torch.Tensor:
        q = self.query(appearance)
        k = self.key(pose)
        v = self.value(appearance)
        scale = torch.sqrt(torch.tensor(q.shape[-1], dtype=q.dtype, device=q.device))
        attention = torch.sigmoid((q * k).sum(dim=-1, keepdim=True) / scale)
        gate = torch.sigmoid(self.gate(pose))
        return gate * attention * v + (1.0 - gate) * appearance


def _bbox_centers(bbox_seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_center = (bbox_seq[..., 0] + bbox_seq[..., 2]) * 0.5
    y_center = (bbox_seq[..., 1] + bbox_seq[..., 3]) * 0.5
    return x_center, y_center


def compute_individual_geometry(bbox_seq: torch.Tensor, pose_seq: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
    x_center, y_center = _bbox_centers(bbox_seq)
    width = (bbox_seq[..., 2] - bbox_seq[..., 0]).clamp_min(1.0)
    height = (bbox_seq[..., 3] - bbox_seq[..., 1]).clamp_min(1.0)
    vx = torch.diff(x_center, dim=0, prepend=x_center[:1])
    vy = torch.diff(y_center, dim=0, prepend=y_center[:1])
    speed = torch.sqrt(vx.square() + vy.square())
    active = frame_mask.clamp_min(0.0)
    denom = active.sum().clamp_min(1.0)

    shoulders = pose_seq[:, [5, 6], :2]
    wrists = pose_seq[:, [9, 10], :2]
    shoulder_vec = shoulders[:, 1] - shoulders[:, 0]
    openness = torch.linalg.norm(wrists[:, 0] - wrists[:, 1], dim=-1)
    orientation = torch.atan2(shoulder_vec[:, 1], shoulder_vec[:, 0])
    head_pitch = pose_seq[:, 0, 1] - 0.5 * (shoulders[:, 0, 1] + shoulders[:, 1, 1])
    return torch.stack(
        [
            (speed * active).sum() / denom,
            (torch.sqrt((x_center - x_center.mean()).square() + (y_center - y_center.mean()).square()) * active).sum() / denom,
            active.mean(),
            ((width / height) * active).sum() / denom,
            (orientation * active).sum() / denom,
            (openness * active).sum() / denom,
            (head_pitch * active).sum() / denom,
        ],
        dim=0,
    )


def compute_pair_geometry(
    bbox_a: torch.Tensor,
    bbox_b: torch.Tensor,
    pose_a: torch.Tensor,
    pose_b: torch.Tensor,
    mask_a: torch.Tensor,
    mask_b: torch.Tensor,
) -> torch.Tensor:
    visibility = (mask_a * mask_b).clamp_min(0.0)
    denom = visibility.sum().clamp_min(1.0)
    center_ax, center_ay = _bbox_centers(bbox_a)
    center_bx, center_by = _bbox_centers(bbox_b)
    dx = center_ax - center_bx
    dy = center_ay - center_by
    dist = torch.sqrt(dx.square() + dy.square())
    width_a = (bbox_a[:, 2] - bbox_a[:, 0]).clamp_min(1.0)
    height_a = (bbox_a[:, 3] - bbox_a[:, 1]).clamp_min(1.0)
    width_b = (bbox_b[:, 2] - bbox_b[:, 0]).clamp_min(1.0)
    height_b = (bbox_b[:, 3] - bbox_b[:, 1]).clamp_min(1.0)
    inter_x1 = torch.maximum(bbox_a[:, 0], bbox_b[:, 0])
    inter_y1 = torch.maximum(bbox_a[:, 1], bbox_b[:, 1])
    inter_x2 = torch.minimum(bbox_a[:, 2], bbox_b[:, 2])
    inter_y2 = torch.minimum(bbox_a[:, 3], bbox_b[:, 3])
    inter = (inter_x2 - inter_x1).clamp_min(0.0) * (inter_y2 - inter_y1).clamp_min(0.0)
    area_a = width_a * height_a
    area_b = width_b * height_b
    union = (area_a + area_b - inter).clamp_min(1.0)
    iou = inter / union

    shoulder_a = pose_a[:, 6, :2] - pose_a[:, 5, :2]
    shoulder_b = pose_b[:, 6, :2] - pose_b[:, 5, :2]
    orientation_a = torch.atan2(shoulder_a[:, 1], shoulder_a[:, 0])
    orientation_b = torch.atan2(shoulder_b[:, 1], shoulder_b[:, 0])
    orientation_cos = torch.cos(orientation_a - orientation_b)
    hand_distance = torch.minimum(
        torch.linalg.norm(pose_a[:, 9, :2] - pose_b[:, 9, :2], dim=-1),
        torch.linalg.norm(pose_a[:, 10, :2] - pose_b[:, 10, :2], dim=-1),
    )
    return torch.stack(
        [
            (dist * visibility).sum() / denom,
            (dx.abs() * visibility).sum() / denom,
            (dy.abs() * visibility).sum() / denom,
            (iou * visibility).sum() / denom,
            (((width_a / width_b).clamp_max(10.0)) * visibility).sum() / denom,
            (((height_a / height_b).clamp_max(10.0)) * visibility).sum() / denom,
            (orientation_cos * visibility).sum() / denom,
            (hand_distance * visibility).sum() / denom,
            visibility.mean(),
            ((pose_a[:, 0, 0] - pose_b[:, 0, 0]).abs() * visibility).sum() / denom,
            ((pose_a[:, 0, 1] - pose_b[:, 0, 1]).abs() * visibility).sum() / denom,
        ],
        dim=0,
    )


class DenseGATv2Layer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, edge_dim: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.proj = nn.Linear(in_dim, out_dim * heads, bias=False)
        self.attn = nn.Linear(out_dim * 2 + edge_dim + 1, 1, bias=False)
        self.output = nn.Linear(out_dim * heads, out_dim)

    def forward(self, x: torch.Tensor, edge_features: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        nodes = x.shape[0]
        h = self.proj(x).view(nodes, self.heads, self.out_dim)
        left = h.unsqueeze(1).expand(nodes, nodes, self.heads, self.out_dim)
        right = h.unsqueeze(0).expand(nodes, nodes, self.heads, self.out_dim)
        edge = edge_features.unsqueeze(2).expand(nodes, nodes, self.heads, edge_features.shape[-1])
        prior = prior.unsqueeze(-1).unsqueeze(-1).expand(nodes, nodes, self.heads, 1)
        attn_input = torch.cat([left, right, edge, prior], dim=-1)
        scores = F.leaky_relu(self.attn(attn_input).squeeze(-1)).permute(2, 0, 1)
        weights = torch.softmax(scores, dim=-1)
        value = h.permute(1, 0, 2)
        aggregated = torch.einsum("hij,hjd->hid", weights, value).permute(1, 0, 2)
        return F.gelu(self.output(aggregated.reshape(nodes, self.heads * self.out_dim)))


class SoftHypergraphLayer(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.project = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, prior: torch.Tensor) -> torch.Tensor:
        degree = prior.sum(dim=-1, keepdim=True).clamp_min(1.0)
        pooled = torch.matmul(prior / degree, x)
        return F.gelu(self.project(pooled))


class SimpleSelectiveSSM(nn.Module):
    def __init__(self, dim: int, state_dim: int) -> None:
        super().__init__()
        self.to_gate = nn.Linear(dim, state_dim)
        self.to_state = nn.Linear(dim, state_dim)
        self.to_output = nn.Linear(state_dim, dim)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, steps, _ = x.shape
        state = torch.zeros(batch, self.to_gate.out_features, device=x.device, dtype=x.dtype)
        outputs = []
        for step in range(steps):
            gate = torch.sigmoid(self.to_gate(x[:, step]))
            candidate = torch.tanh(self.to_state(x[:, step]))
            state = gate * state + (1.0 - gate) * candidate
            out = self.to_output(state)
            if mask is not None:
                out = out * mask[:, step : step + 1]
            outputs.append(out)
        return torch.stack(outputs, dim=1)


class DualSSM(nn.Module):
    def __init__(self, person_dim: int, graph_dim: int, state_dim: int = 128) -> None:
        super().__init__()
        self.node_ssm = SimpleSelectiveSSM(person_dim, state_dim)
        self.graph_ssm = SimpleSelectiveSSM(graph_dim, state_dim)

    def forward(self, person_features: torch.Tensor, person_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        person_seq = person_features.permute(1, 0, 2)
        mask_seq = person_mask.permute(1, 0)
        node_outputs = self.node_ssm(person_seq, mask=mask_seq).permute(1, 0, 2)
        pooled_mean = (person_features * person_mask.unsqueeze(-1)).sum(dim=1) / person_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled_max = person_features.masked_fill(person_mask.unsqueeze(-1) == 0, -1e9).max(dim=1).values
        pooled_max = torch.where(torch.isfinite(pooled_max), pooled_max, torch.zeros_like(pooled_max))
        graph_inputs = torch.cat([pooled_mean, pooled_max], dim=-1).unsqueeze(0)
        graph_outputs = self.graph_ssm(graph_inputs).squeeze(0)
        return node_outputs, graph_outputs


def connected_components_from_threshold(track_ids: torch.Tensor, confidence: torch.Tensor, threshold: float) -> list[list[int]]:
    active_ids = [int(track_id) for track_id in track_ids.tolist() if int(track_id) >= 0]
    if not active_ids:
        return []
    adjacency: dict[int, set[int]] = defaultdict(set)
    for left_idx, left_track in enumerate(active_ids):
        adjacency[left_track].add(left_track)
        for right_idx, right_track in enumerate(active_ids):
            if left_idx == right_idx:
                continue
            if float(confidence[left_idx, right_idx]) > threshold:
                adjacency[left_track].add(right_track)
                adjacency[right_track].add(left_track)
    visited = set()
    groups = []
    for track_id in active_ids:
        if track_id in visited:
            continue
        stack = [track_id]
        component = []
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            component.append(current)
            stack.extend(sorted(adjacency[current] - visited))
        groups.append(sorted(component))
    return groups
