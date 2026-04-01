from __future__ import annotations

import unittest
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.metrics import evaluate_outputs


class MetricsTests(unittest.TestCase):
    def test_metrics_include_thesis_keys(self) -> None:
        outputs = {
            "act_logits": torch.tensor([[[[4.0, 1.0], [1.0, 4.0]]]]),
            "pair_count_logits": torch.tensor([[[[[4.0, 0.0, 0.0], [0.0, 4.0, 0.0]], [[0.0, 4.0, 0.0], [4.0, 0.0, 0.0]]]]]),
            "group_logits": torch.tensor([[[4.0, 1.0]]]),
            "group_confidence": torch.tensor([[[[0.0, 0.9], [0.9, 0.0]]]]),
            "predicted_groups": [[[[1, 2]]]],
        }
        batch = {
            "act_labels": torch.tensor([[[0, 1]]]),
            "pair_count_labels": torch.tensor([[[[0, 1], [1, 0]]]]),
            "scene_group_labels": torch.tensor([[0]]),
            "group_ids": torch.tensor([[[1, 1]]]),
            "track_ids": torch.tensor([[1, 2]]),
            "person_mask": torch.tensor([[[1.0, 1.0]]]),
        }
        metrics = evaluate_outputs(outputs, batch)
        for key in (
            "individual_accuracy",
            "individual_mAP",
            "membership_accuracy",
            "membership_mAP",
            "group_activity_accuracy",
            "group_activity_mAP",
            "group_iou_0.5",
            "group_iou_auc",
            "group_mat_iou",
            "group_gc_acc",
        ):
            self.assertIn(key, metrics)
