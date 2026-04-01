from __future__ import annotations

from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.models import build_pose_backbone, resolve_stgcn_weights


class OfficialSTGCNTests(unittest.TestCase):
    def test_checkpoint_loads_fully(self) -> None:
        backbone = build_pose_backbone("stgcn", embed_dim=128)
        report = backbone.load_pretrained(resolve_stgcn_weights())
        self.assertTrue(report["loaded"], report)
        self.assertFalse(report.get("partially_loaded", True), report)
        self.assertEqual(report.get("missing", []), [])
        self.assertEqual(report.get("unexpected", []), [])

    def test_forward_accepts_17_joint_input(self) -> None:
        backbone = build_pose_backbone("stgcn", embed_dim=128)
        backbone.load_pretrained(resolve_stgcn_weights())
        x = torch.rand(2, 12, 17, 3)
        frame_mask = torch.ones(2, 12)
        y = backbone(x, frame_mask=frame_mask)
        self.assertEqual(tuple(y.shape), (2, 128))


if __name__ == "__main__":
    unittest.main()
