from __future__ import annotations

import unittest

import torch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.models import SocioGraphMamba


class ModelForwardTests(unittest.TestCase):
    def test_forward_shapes(self) -> None:
        model = SocioGraphMamba(
            {
                "feature_dim": 128,
                "dropout": 0.1,
                "tau_g": 0.5,
                "num_actions": 5,
                "num_pair_count_classes": 3,
                "num_pair_types": 6,
                "num_group_classes": 4,
                "appearance_backbone": {"name": "fallback"},
                "pose_backbone": {"name": "stgcn"},
                "graph": {"gat_layers": 1, "gat_heads": 2, "hypergraph_layers": 1},
                "temporal": {"d_state": 32, "use_external_mamba": False},
            }
        )
        batch = {
            "rgb": torch.rand(1, 2, 3, 5, 3, 64, 32),
            "pose": torch.rand(1, 2, 3, 5, 17, 3),
            "bbox": torch.rand(1, 2, 3, 5, 4),
            "frame_mask": torch.ones(1, 2, 3, 5),
            "person_mask": torch.tensor([[[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]]]),
            "track_ids": torch.tensor([[1, 2, -1]]),
        }
        outputs = model(batch)
        self.assertEqual(outputs["act_logits"].shape, (1, 2, 3, 5))
        self.assertEqual(outputs["group_logits"].shape, (1, 2, 4))
        self.assertEqual(outputs["pair_count_logits"].shape, (1, 2, 3, 3, 3))


if __name__ == "__main__":
    unittest.main()
