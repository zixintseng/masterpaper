from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.data import social_cad as social_cad_module
from sociograph_mamba.data.social_cad import build_label_mapping, build_window_starts, parse_social_cad_annotation_file, select_sequence_dirs_for_cache


class SocialCadParsingTests(unittest.TestCase):
    def test_parse_nine_column_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "1_annotations.txt"
            path.write_text("1 10 20 30 40 5 4 1 2\n", encoding="utf-8")
            rows = parse_social_cad_annotation_file(path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].group_label, 5)
            self.assertEqual(rows[0].act_label, 4)
            self.assertEqual(rows[0].track_id, 1)
            self.assertEqual(rows[0].group_id, 2)

    def test_parse_seven_column_annotation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "annotations.txt"
            path.write_text("1 10 20 30 40 5 2\n", encoding="utf-8")
            rows = parse_social_cad_annotation_file(path)
            self.assertEqual(rows[0].bbox_xyxy, [10.0, 20.0, 40.0, 60.0])
            self.assertEqual(rows[0].group_label, 5)
            self.assertIsNone(rows[0].track_id)

    def test_window_start_generation(self) -> None:
        starts = build_window_starts(list(range(1, 101)), window_len=50, stride=25)
        self.assertEqual(starts, [1, 26, 51])

    def test_label_mapping_is_contiguous(self) -> None:
        mapping = build_label_mapping([5, 1, 6, 5, 2])
        self.assertEqual(mapping, {1: 0, 2: 1, 5: 2, 6: 3})

    def test_select_sequence_dirs_preserves_train_and_test(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sequence_dirs = []
            for name in ("seq01", "seq02", "seq03", "seq04"):
                path = root / name
                path.mkdir()
                sequence_dirs.append(path)
            selected = select_sequence_dirs_for_cache(
                sequence_dirs=sequence_dirs,
                splits={"train": ["seq01", "seq02"], "test": ["seq03", "seq04"]},
                max_sequences=2,
            )
            self.assertEqual([path.name for path in selected], ["seq01", "seq03"])

    def test_strict_preprocess_matches_gt_by_iou(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            seq = root / "seq01"
            seq.mkdir()
            for frame_index in (1, 2):
                (seq / f"frame{frame_index:04d}.jpg").write_bytes(b"")
            (seq / "annotations.txt").write_text(
                "\n".join(
                    [
                        "1 10 10 30 30 5 4 101 2",
                        "1 60 10 80 30 5 1 202 2",
                        "2 10 10 30 30 5 4 101 2",
                        "2 60 10 80 30 5 1 202 2",
                    ]
                ),
                encoding="utf-8",
            )

            tracklets = {
                10: {1: [10.0, 10.0, 30.0, 30.0], 2: [10.0, 10.0, 30.0, 30.0]},
                20: {1: [60.0, 10.0, 80.0, 30.0], 2: [60.0, 10.0, 80.0, 30.0]},
            }

            def fake_tracklets(*args, **kwargs):
                return tracklets

            manifest_dir = root / "cache"
            with patch.object(social_cad_module, "_run_yolo_botsort_tracks", side_effect=fake_tracklets):
                outputs = social_cad_module.build_social_cad_strict_cache(
                    data_root=root,
                    output_dir=manifest_dir,
                    split_path=manifest_dir / "social_cad_eccv2020.json",
                    window_len=2,
                    stride=1,
                    pose_provider=lambda frame_path, bbox: [[0.0, 0.0, 0.0] for _ in range(17)],
                    build_metadata={"preprocess_mode": "strict"},
                    iou_track_threshold=0.5,
                    detector_weights="weights/yolo/yolov8l.pt",
                    tracker_config="botsort.yaml",
                    device="cpu",
                    max_sequences=1,
                    overwrite_split=True,
                )

            self.assertTrue(outputs["manifest_path"].exists())
            manifest = social_cad_module.load_json(outputs["manifest_path"])
            self.assertEqual(manifest["sequences"][0]["sequence_id"], "seq01")
            cache = torch.load(manifest_dir / "sequences" / "seq01.pt", map_location="cpu")
            self.assertEqual(len(cache["windows"]), 1)
            instances = cache["windows"][0]["instances"]
            self.assertEqual({instance["track_id"] for instance in instances}, {10, 20})
            self.assertEqual({instance["group_id"] for instance in instances}, {2})
            self.assertEqual(sorted(instance["act_label"] for instance in instances), [0, 1])
            self.assertEqual(cache["windows"][0]["pair_count"], [[0, 1], [1, 0]])


if __name__ == "__main__":
    unittest.main()
