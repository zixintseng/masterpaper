from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn


def masked_cross_entropy(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -1) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_zeros(())
    logits_flat = logits.reshape(-1, logits.shape[-1])
    targets_flat = targets.reshape(-1)
    valid = targets_flat != ignore_index
    if not valid.any():
        return logits.new_zeros(())
    return F.cross_entropy(logits_flat[valid], targets_flat[valid])


def pairwise_same_group_targets(group_ids: torch.Tensor, person_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    same_group = (group_ids.unsqueeze(-1) == group_ids.unsqueeze(-2)) & (group_ids.unsqueeze(-1) >= 0)
    valid_mask = person_mask.unsqueeze(-1) * person_mask.unsqueeze(-2)
    diagonal = torch.eye(group_ids.shape[-1], device=group_ids.device, dtype=torch.bool).view(1, 1, group_ids.shape[-1], group_ids.shape[-1])
    pair_mask = valid_mask.bool() & (~diagonal)
    return same_group.float(), pair_mask.float()


class AsymmetricBinaryLoss(nn.Module):
    def __init__(self, gamma_pos: float = 1.0, gamma_neg: float = 4.0, eps: float = 1e-8) -> None:
        super().__init__()
        self.gamma_pos = gamma_pos
        self.gamma_neg = gamma_neg
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        probs = torch.sigmoid(logits).clamp(self.eps, 1.0 - self.eps)
        pos_loss = targets * torch.pow(1.0 - probs, self.gamma_pos) * torch.log(probs)
        neg_loss = (1.0 - targets) * torch.pow(probs, self.gamma_neg) * torch.log(1.0 - probs)
        loss = -(pos_loss + neg_loss)
        if mask is not None:
            denom = mask.sum().clamp_min(1.0)
            return (loss * mask).sum() / denom
        return loss.mean()


def supervised_contrastive_loss(
    features: torch.Tensor,
    labels: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float = 0.07,
) -> torch.Tensor:
    flat_mask = valid_mask.reshape(-1) > 0
    flat_labels = labels.reshape(-1)
    if flat_mask.sum() < 2:
        return features.new_zeros(())
    features = features.reshape(-1, features.shape[-1])[flat_mask]
    labels = flat_labels[flat_mask]
    label_mask = labels >= 0
    if label_mask.sum() < 2:
        return features.new_zeros(())
    features = F.normalize(features[label_mask], dim=-1)
    labels = labels[label_mask]
    similarity = torch.matmul(features, features.t()) / temperature
    identity = torch.eye(similarity.shape[0], device=similarity.device, dtype=torch.bool)
    positive_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~identity)
    if positive_mask.sum() == 0:
        return similarity.new_zeros(())
    logits = similarity.masked_fill(identity, -1e9)
    exp_logits = torch.exp(logits - logits.max(dim=-1, keepdim=True).values) * (~identity).float()
    log_prob = logits - torch.log(exp_logits.sum(dim=-1, keepdim=True).clamp_min(1e-12))
    counts = positive_mask.sum(dim=-1)
    anchor_mask = counts > 0
    if not anchor_mask.any():
        return similarity.new_zeros(())
    mean_log_prob_pos = (positive_mask.float() * log_prob).sum(dim=-1) / counts.clamp_min(1).float()
    return torch.clamp(-mean_log_prob_pos[anchor_mask].mean(), min=0.0)


def temporal_smoothness_loss(node_features: torch.Tensor, person_mask: torch.Tensor) -> torch.Tensor:
    if node_features.shape[1] < 2:
        return node_features.new_zeros(())
    diffs = node_features[:, 1:] - node_features[:, :-1]
    valid = person_mask[:, 1:] * person_mask[:, :-1]
    denom = valid.sum().clamp_min(1.0)
    return (diffs.square().mean(dim=-1) * valid).sum() / denom


def hierarchical_consistency_loss(
    pair_count_logits: torch.Tensor,
    group_confidence: torch.Tensor,
    person_mask: torch.Tensor,
) -> torch.Tensor:
    pair_probability = torch.softmax(pair_count_logits, dim=-1)[..., 1:].sum(dim=-1)
    _, pair_mask = pairwise_same_group_targets(
        group_ids=torch.zeros_like(person_mask, dtype=torch.long),
        person_mask=person_mask,
    )
    denom = pair_mask.sum().clamp_min(1.0)
    return ((pair_probability - group_confidence).square() * pair_mask).sum() / denom


def compute_losses(
    outputs: dict[str, torch.Tensor | Any],
    batch: dict[str, torch.Tensor | Any],
    loss_cfg: dict[str, float],
    model_cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    act_loss = masked_cross_entropy(outputs["act_logits"], batch["act_labels"])
    group_activity_loss = masked_cross_entropy(outputs["group_logits"], batch["scene_group_labels"])
    pair_count_loss = masked_cross_entropy(outputs["pair_count_logits"], batch["pair_count_labels"])
    pair_type_loss = masked_cross_entropy(outputs["pair_type_logits"], batch["pair_type_labels"])

    same_group_targets, pair_mask = pairwise_same_group_targets(batch["group_ids"], batch["person_mask"])
    focal_loss = AsymmetricBinaryLoss(
        gamma_pos=float(loss_cfg.get("afl_gamma_pos", 1.0)),
        gamma_neg=float(loss_cfg.get("afl_gamma_neg", 4.0)),
    )(outputs["group_confidence"], same_group_targets, mask=pair_mask)
    scl_loss = supervised_contrastive_loss(
        outputs["person_embeddings"],
        batch["act_labels"],
        batch["person_mask"],
        temperature=float(model_cfg.get("contrastive_temperature", 0.07)),
    )
    temp_loss = temporal_smoothness_loss(outputs["node_features"], batch["person_mask"])
    hier_loss = hierarchical_consistency_loss(outputs["pair_count_logits"], outputs["group_confidence"], batch["person_mask"])

    total = (
        float(loss_cfg.get("act", 1.0)) * act_loss
        + float(loss_cfg.get("group", 1.0)) * group_activity_loss
        + float(loss_cfg.get("pair_count", 1.0)) * pair_count_loss
        + float(loss_cfg.get("pair_type", 0.0)) * pair_type_loss
        + float(loss_cfg.get("scl", 0.1)) * scl_loss
        + float(loss_cfg.get("temp", 0.05)) * temp_loss
        + float(loss_cfg.get("hier", 0.1)) * hier_loss
        + float(model_cfg.get("lambda_alpha", 0.5)) * focal_loss
    )
    metrics = {
        "loss": float(total.detach()),
        "act_loss": float(act_loss.detach()),
        "group_activity_loss": float(group_activity_loss.detach()),
        "pair_count_loss": float(pair_count_loss.detach()),
        "pair_type_loss": float(pair_type_loss.detach()),
        "group_structure_loss": float(focal_loss.detach()),
        "scl_loss": float(scl_loss.detach()),
        "temp_loss": float(temp_loss.detach()),
        "hier_loss": float(hier_loss.detach()),
    }
    return total, metrics
