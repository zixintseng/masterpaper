from __future__ import annotations

from typing import Any

import torch


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _classification_metrics(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = -1) -> dict[str, float]:
    logits = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    valid = targets != ignore_index
    if not valid.any():
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mAP": 0.0}
    logits = logits[valid]
    targets = targets[valid]
    predictions = logits.argmax(dim=-1)
    accuracy = float((predictions == targets).float().mean().item())

    unique_labels = torch.unique(targets)
    precision_sum = 0.0
    recall_sum = 0.0
    f1_sum = 0.0
    ap_sum = 0.0
    probabilities = torch.softmax(logits, dim=-1)
    for label in unique_labels.tolist():
        label = int(label)
        true_positive = float(((predictions == label) & (targets == label)).sum().item())
        false_positive = float(((predictions == label) & (targets != label)).sum().item())
        false_negative = float(((predictions != label) & (targets == label)).sum().item())
        precision = _safe_div(true_positive, true_positive + false_positive)
        recall = _safe_div(true_positive, true_positive + false_negative)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        precision_sum += precision
        recall_sum += recall
        f1_sum += f1

        binary_targets = (targets == label).float()
        binary_scores = probabilities[:, label]
        ranking = torch.argsort(binary_scores, descending=True)
        hits = 0.0
        precision_curve = 0.0
        positives = float(binary_targets.sum().item())
        if positives > 0:
            for rank, index in enumerate(ranking.tolist(), start=1):
                if float(binary_targets[index].item()) > 0:
                    hits += 1.0
                    precision_curve += hits / rank
            ap_sum += precision_curve / positives

    class_count = max(1, len(unique_labels))
    return {
        "accuracy": accuracy,
        "precision": precision_sum / class_count,
        "recall": recall_sum / class_count,
        "f1": f1_sum / class_count,
        "mAP": ap_sum / class_count,
    }


def _binary_average_precision(scores: torch.Tensor, targets: torch.Tensor) -> float:
    positives = float(targets.sum().item())
    if positives <= 0:
        return 0.0
    ranking = torch.argsort(scores, descending=True)
    hits = 0.0
    precision_curve = 0.0
    for rank, index in enumerate(ranking.tolist(), start=1):
        if float(targets[index].item()) > 0:
            hits += 1.0
            precision_curve += hits / rank
    return precision_curve / positives


def _pair_mask_from_people(person_mask: torch.Tensor) -> torch.Tensor:
    pair_mask = person_mask.unsqueeze(-1) * person_mask.unsqueeze(-2)
    diagonal = torch.eye(pair_mask.shape[-1], device=pair_mask.device).view(1, 1, pair_mask.shape[-1], pair_mask.shape[-1])
    return (pair_mask > 0) & (diagonal == 0)


def _binary_metrics(scores: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    if not mask.any():
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mAP": 0.0}
    scores = scores[mask]
    targets = targets[mask].bool()
    return _flat_binary_metrics(scores, targets, threshold=threshold)


def _flat_binary_metrics(scores: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> dict[str, float]:
    if scores.numel() == 0:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mAP": 0.0}
    predictions = scores >= threshold
    accuracy = float((predictions == targets).float().mean().item())
    true_positive = float((predictions & targets).sum().item())
    false_positive = float((predictions & (~targets)).sum().item())
    false_negative = float(((~predictions) & targets).sum().item())
    precision = _safe_div(true_positive, true_positive + false_positive)
    recall = _safe_div(true_positive, true_positive + false_negative)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    ap = _binary_average_precision(scores, targets.float())
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "mAP": ap}


def _pair_metrics(pair_count_logits: torch.Tensor, targets: torch.Tensor, person_mask: torch.Tensor) -> dict[str, float]:
    probabilities = torch.softmax(pair_count_logits, dim=-1)[..., 1:].sum(dim=-1)
    pair_mask = _pair_mask_from_people(person_mask)
    if not pair_mask.any():
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0, "mAP": 0.0}
    return _binary_metrics(probabilities, targets > 0, pair_mask)


def _membership_metrics(group_confidence: torch.Tensor, group_ids: torch.Tensor, person_mask: torch.Tensor) -> dict[str, float]:
    pair_mask = _pair_mask_from_people(person_mask)
    same_group = (group_ids.unsqueeze(-1) == group_ids.unsqueeze(-2)) & (group_ids.unsqueeze(-1) >= 0)
    return _binary_metrics(group_confidence, same_group, pair_mask)


def _grouping_scene_stats(
    predicted_groups: list[list[list[int]]],
    track_ids: torch.Tensor,
    group_ids: torch.Tensor,
    person_mask: torch.Tensor,
) -> tuple[list[float], list[float]]:
    scene_ious: list[float] = []
    gc_accuracies: list[float] = []
    for batch_index, clip_groups in enumerate(predicted_groups):
        for window_index, components in enumerate(clip_groups):
            active_indices = (person_mask[batch_index, window_index] > 0).nonzero(as_tuple=False).squeeze(-1)
            if active_indices.numel() <= 1:
                continue
            active_track_ids = track_ids[batch_index, active_indices].tolist()
            active_group_ids = group_ids[batch_index, window_index, active_indices].tolist()

            pred_membership: dict[int, int] = {}
            for component_index, component in enumerate(components):
                for track_id in component:
                    pred_membership[int(track_id)] = component_index

            n = len(active_track_ids)
            pred_matrix = torch.zeros(n, n, dtype=torch.bool)
            true_matrix = torch.zeros(n, n, dtype=torch.bool)
            for left in range(n):
                for right in range(n):
                    if left == right:
                        continue
                    pred_matrix[left, right] = pred_membership.get(int(active_track_ids[left]), -1) == pred_membership.get(int(active_track_ids[right]), -2)
                    true_matrix[left, right] = active_group_ids[left] >= 0 and active_group_ids[left] == active_group_ids[right]
            union = (pred_matrix | true_matrix).sum().item()
            intersection = (pred_matrix & true_matrix).sum().item()
            iou = _safe_div(float(intersection), float(union)) if union else 1.0
            accuracy = float((pred_matrix == true_matrix).float().mean().item())
            scene_ious.append(iou)
            gc_accuracies.append(accuracy)
    return scene_ious, gc_accuracies


def _grouping_metrics(
    predicted_groups: list[list[list[int]]],
    track_ids: torch.Tensor,
    group_ids: torch.Tensor,
    person_mask: torch.Tensor,
) -> dict[str, float]:
    scene_ious, gc_accuracies = _grouping_scene_stats(predicted_groups, track_ids, group_ids, person_mask)

    if not scene_ious:
        return {"IOU@0.5": 0.0, "IOU@AUC": 0.0, "Mat.IOU": 0.0, "GC-Acc": 0.0, "scene_count": 0}
    thresholds = [index / 10.0 for index in range(1, 10)]
    return {
        "IOU@0.5": sum(1.0 for value in scene_ious if value >= 0.5) / len(scene_ious),
        "IOU@AUC": sum(sum(1.0 for value in scene_ious if value >= threshold) / len(scene_ious) for threshold in thresholds) / len(thresholds),
        "Mat.IOU": sum(scene_ious) / len(scene_ious),
        "GC-Acc": sum(gc_accuracies) / len(gc_accuracies),
        "scene_count": len(scene_ious),
    }


def evaluate_outputs(outputs: dict[str, Any], batch: dict[str, Any]) -> dict[str, float]:
    individual = _classification_metrics(outputs["act_logits"], batch["act_labels"])
    pair = _pair_metrics(outputs["pair_count_logits"], batch["pair_count_labels"], batch["person_mask"])
    membership = _membership_metrics(outputs["group_confidence"], batch["group_ids"], batch["person_mask"])
    group_activity = _classification_metrics(outputs["group_logits"], batch["scene_group_labels"])
    grouping = _grouping_metrics(outputs["predicted_groups"], batch["track_ids"], batch["group_ids"], batch["person_mask"])
    metrics = {
        "individual_accuracy": individual["accuracy"],
        "individual_precision": individual["precision"],
        "individual_recall": individual["recall"],
        "individual_f1": individual["f1"],
        "individual_mAP": individual["mAP"],
        "individual_action_accuracy": individual["accuracy"],
        "individual_action_mAP": individual["mAP"],
        "membership_accuracy": membership["accuracy"],
        "membership_precision": membership["precision"],
        "membership_recall": membership["recall"],
        "membership_f1": membership["f1"],
        "membership_mAP": membership["mAP"],
        "pair_accuracy": pair["accuracy"],
        "pair_precision": pair["precision"],
        "pair_recall": pair["recall"],
        "pair_f1": pair["f1"],
        "pair_mAP": pair["mAP"],
        "group_activity_accuracy": group_activity["accuracy"],
        "group_activity_precision": group_activity["precision"],
        "group_activity_recall": group_activity["recall"],
        "group_activity_f1": group_activity["f1"],
        "group_activity_mAP": group_activity["mAP"],
        "social_activity_accuracy": group_activity["accuracy"],
        "social_activity_mAP": group_activity["mAP"],
        "group_iou_0.5": grouping["IOU@0.5"],
        "group_iou_auc": grouping["IOU@AUC"],
        "group_mat_iou": grouping["Mat.IOU"],
        "group_gc_acc": grouping["GC-Acc"],
    }
    return metrics


def evaluate_epoch_outputs(rows: list[dict[str, Any]]) -> dict[str, float]:
    individual_logits: list[torch.Tensor] = []
    individual_targets: list[torch.Tensor] = []
    group_logits: list[torch.Tensor] = []
    group_targets: list[torch.Tensor] = []
    pair_scores: list[torch.Tensor] = []
    pair_targets: list[torch.Tensor] = []
    membership_scores: list[torch.Tensor] = []
    membership_targets: list[torch.Tensor] = []
    pair_type_logits: list[torch.Tensor] = []
    pair_type_targets: list[torch.Tensor] = []

    scene_ious: list[float] = []
    gc_accuracies: list[float] = []

    for row in rows:
        outputs = row["outputs"]
        batch = row["batch"]

        act_logits = outputs["act_logits"].reshape(-1, outputs["act_logits"].shape[-1])
        act_targets = batch["act_labels"].reshape(-1)
        act_valid = act_targets != -1
        if act_valid.any():
            individual_logits.append(act_logits[act_valid])
            individual_targets.append(act_targets[act_valid])

        current_group_logits = outputs["group_logits"].reshape(-1, outputs["group_logits"].shape[-1])
        current_group_targets = batch["scene_group_labels"].reshape(-1)
        current_group_valid = current_group_targets != -1
        if current_group_valid.any():
            group_logits.append(current_group_logits[current_group_valid])
            group_targets.append(current_group_targets[current_group_valid])

        pair_mask = _pair_mask_from_people(batch["person_mask"])
        current_pair_scores = torch.softmax(outputs["pair_count_logits"], dim=-1)[..., 1:].sum(dim=-1)
        pair_scores.append(current_pair_scores[pair_mask])
        pair_targets.append((batch["pair_count_labels"] > 0)[pair_mask])

        same_group = (batch["group_ids"].unsqueeze(-1) == batch["group_ids"].unsqueeze(-2)) & (batch["group_ids"].unsqueeze(-1) >= 0)
        membership_scores.append(outputs["group_confidence"][pair_mask])
        membership_targets.append(same_group[pair_mask])

        current_pair_type_logits = outputs["pair_type_logits"].reshape(-1, outputs["pair_type_logits"].shape[-1])
        current_pair_type_targets = batch["pair_type_labels"].reshape(-1)
        current_pair_type_valid = current_pair_type_targets != -1
        if current_pair_type_valid.any():
            pair_type_logits.append(current_pair_type_logits[current_pair_type_valid])
            pair_type_targets.append(current_pair_type_targets[current_pair_type_valid])

        current_scene_ious, current_gc_accuracies = _grouping_scene_stats(
            outputs["predicted_groups"],
            batch["track_ids"],
            batch["group_ids"],
            batch["person_mask"],
        )
        scene_ious.extend(current_scene_ious)
        gc_accuracies.extend(current_gc_accuracies)

    individual = _classification_metrics(
        torch.cat(individual_logits, dim=0) if individual_logits else torch.zeros(0, 5),
        torch.cat(individual_targets, dim=0) if individual_targets else torch.zeros(0, dtype=torch.long),
    )
    pair = _flat_binary_metrics(
        torch.cat(pair_scores, dim=0) if pair_scores else torch.zeros(0),
        torch.cat(pair_targets, dim=0) if pair_targets else torch.zeros(0, dtype=torch.bool),
    )
    membership = _flat_binary_metrics(
        torch.cat(membership_scores, dim=0) if membership_scores else torch.zeros(0),
        torch.cat(membership_targets, dim=0) if membership_targets else torch.zeros(0, dtype=torch.bool),
    )
    group_activity = _classification_metrics(
        torch.cat(group_logits, dim=0) if group_logits else torch.zeros(0, 6),
        torch.cat(group_targets, dim=0) if group_targets else torch.zeros(0, dtype=torch.long),
    )
    pair_type = _classification_metrics(
        torch.cat(pair_type_logits, dim=0) if pair_type_logits else torch.zeros(0, 6),
        torch.cat(pair_type_targets, dim=0) if pair_type_targets else torch.zeros(0, dtype=torch.long),
    )

    if scene_ious:
        thresholds = [index / 10.0 for index in range(1, 10)]
        grouping_metrics = {
            "IOU@0.5": sum(1.0 for value in scene_ious if value >= 0.5) / len(scene_ious),
            "IOU@AUC": sum(sum(1.0 for value in scene_ious if value >= threshold) / len(scene_ious) for threshold in thresholds) / len(thresholds),
            "Mat.IOU": sum(scene_ious) / len(scene_ious),
            "GC-Acc": sum(gc_accuracies) / len(gc_accuracies),
        }
    else:
        grouping_metrics = {"IOU@0.5": 0.0, "IOU@AUC": 0.0, "Mat.IOU": 0.0, "GC-Acc": 0.0}

    return {
        "individual_accuracy": individual["accuracy"],
        "individual_precision": individual["precision"],
        "individual_recall": individual["recall"],
        "individual_f1": individual["f1"],
        "individual_mAP": individual["mAP"],
        "individual_action_accuracy": individual["accuracy"],
        "individual_action_mAP": individual["mAP"],
        "membership_accuracy": membership["accuracy"],
        "membership_precision": membership["precision"],
        "membership_recall": membership["recall"],
        "membership_f1": membership["f1"],
        "membership_mAP": membership["mAP"],
        "pair_accuracy": pair["accuracy"],
        "pair_precision": pair["precision"],
        "pair_recall": pair["recall"],
        "pair_f1": pair["f1"],
        "pair_mAP": pair["mAP"],
        "pair_type_accuracy": pair_type["accuracy"],
        "pair_type_precision": pair_type["precision"],
        "pair_type_recall": pair_type["recall"],
        "pair_type_f1": pair_type["f1"],
        "pair_type_mAP": pair_type["mAP"],
        "group_activity_accuracy": group_activity["accuracy"],
        "group_activity_precision": group_activity["precision"],
        "group_activity_recall": group_activity["recall"],
        "group_activity_f1": group_activity["f1"],
        "group_activity_mAP": group_activity["mAP"],
        "social_activity_accuracy": group_activity["accuracy"],
        "social_activity_mAP": group_activity["mAP"],
        "group_iou_0.5": grouping_metrics["IOU@0.5"],
        "group_iou_auc": grouping_metrics["IOU@AUC"],
        "group_mat_iou": grouping_metrics["Mat.IOU"],
        "group_gc_acc": grouping_metrics["GC-Acc"],
    }
