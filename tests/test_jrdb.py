from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sociograph_mamba.data.jrdb import convert_jrdb_label_file


class JrdbAdapterTests(unittest.TestCase):
    def test_convert_jrdb_label_file(self) -> None:
        payload = {
            "labels": {
                "000000.jpg": [
                    {
                        "label_id": "pedestrian:1",
                        "file_id": "000000.jpg",
                        "box": [1, 2, 3, 4],
                        "action_label": {"standing": 2, "walking": 1},
                        "social_activity": {"standing": 1},
                        "social_group": {"cluster_ID": 3, "cluster_stat": 1},
                        "H-interaction": [{"pair": "pedestrian:2", "inter_labels": {"conversation": 2}}],
                        "attributes": {"no_eval": False},
                    }
                ]
            }
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "sample.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            records = convert_jrdb_label_file(path)
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]["track_id"], "pedestrian:1")
            self.assertEqual(records[0]["pair_count_label"], 1)
            self.assertEqual(records[0]["group_id"], 3)


if __name__ == "__main__":
    unittest.main()
