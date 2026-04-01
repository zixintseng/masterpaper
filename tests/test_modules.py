from __future__ import annotations

import unittest

import torch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.models.modules import compute_individual_geometry, compute_pair_geometry, connected_components_from_threshold


class ModuleTests(unittest.TestCase):
    def test_geometry_shapes(self) -> None:
        bbox = torch.tensor([[0.0, 0.0, 10.0, 20.0]] * 5)
        pose = torch.zeros(5, 17, 3)
        mask = torch.ones(5)
        self.assertEqual(compute_individual_geometry(bbox, pose, mask).shape[-1], 7)
        self.assertEqual(compute_pair_geometry(bbox, bbox, pose, pose, mask, mask).shape[-1], 11)

    def test_connected_components(self) -> None:
        track_ids = torch.tensor([1, 2, 3], dtype=torch.long)
        confidence = torch.tensor(
            [
                [0.0, 0.7, 0.1],
                [0.7, 0.0, 0.2],
                [0.1, 0.2, 0.0],
            ]
        )
        groups = connected_components_from_threshold(track_ids, confidence, threshold=0.5)
        self.assertEqual(groups, [[1, 2], [3]])


if __name__ == "__main__":
    unittest.main()
