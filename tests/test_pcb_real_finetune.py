"""Tests for real-camera capture metadata, homography label projection, and dataset assembly."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from PIL import Image

import pcb_real_finetune as rf


class RealFinetuneTests(TestCase):
    def test_resolve_board_spec_for_ok_ng_and_direct_stem(self):
        ok_spec = rf.resolve_board_spec("OK-03")
        self.assertEqual(ok_spec["truth"], "OK")
        self.assertIsNone(ok_spec["source_stem"])

        ok_generic = rf.resolve_board_spec("ok")
        self.assertEqual((ok_generic["board_id"], ok_generic["truth"]), ("OK", "OK"))

        ng_spec = rf.resolve_board_spec("NG-02")
        self.assertEqual(ng_spec["truth"], "NG")
        self.assertEqual(ng_spec["source_stem"], "08_mouse_bite_09")

        direct = rf.resolve_board_spec("07_short_05")
        self.assertEqual((direct["board_id"], direct["truth"], direct["source_stem"]),
                         ("07_short_05", "NG", "07_short_05"))

    def test_transform_yolo_boxes_projects_scale_and_translation(self):
        # 2x downscale + (10, 20) shift: src 1000x800 -> dst 520x440
        matrix = [
            [0.5, 0.0, 10.0],
            [0.0, 0.5, 20.0],
            [0.0, 0.0, 1.0],
        ]
        # Box centered at (500, 400) with size (100, 80) in src -> (260, 220) size (50, 40) in dst
        boxes = [(1, 0.5, 0.5, 0.1, 0.1)]
        out = rf.transform_yolo_boxes(boxes, matrix, (1000, 800), (520, 440))
        self.assertEqual(len(out), 1)
        cls, cx, cy, bw, bh = out[0]
        self.assertEqual(cls, 1)
        self.assertAlmostEqual(cx, 260 / 520, places=5)
        self.assertAlmostEqual(cy, 220 / 440, places=5)
        self.assertAlmostEqual(bw, 50 / 520, places=5)
        self.assertAlmostEqual(bh, 40 / 440, places=5)

    def test_split_real_samples_stratifies_by_truth_and_board(self):
        samples = ([{"truth": "OK", "board_id": "OK-01", "file": f"ok_{i}.jpg"} for i in range(5)] +
                   [{"truth": "NG", "board_id": "NG-02", "file": f"ng_{i}.jpg"} for i in range(5)] +
                   [{"truth": "NG", "board_id": "NG-05", "file": "single.jpg"}])
        train, val = rf.split_real_samples(samples, val_ratio=0.2, seed=42)
        self.assertEqual(len(val), 2)
        self.assertEqual({s["truth"] for s in val}, {"OK", "NG"})
        # Single-shot board stays in train
        self.assertTrue(any(s["board_id"] == "NG-05" for s in train))

    def test_build_dataset_maps_ng_labels_and_keeps_ok_empty(self):
        try:
            import numpy as np  # noqa: F401
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("numpy/pyyaml required for full build_dataset test")

        with TemporaryDirectory() as temp:
            root = Path(temp)
            hripcb = root / "HRIPCB"
            for split in ("train", "val", "test"):
                (hripcb / "images" / split).mkdir(parents=True)
                (hripcb / "labels" / split).mkdir(parents=True)
            (hripcb / "data.yaml").write_text("path: HRIPCB\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 6\nnames:\n  0: missing_hole\n  1: mouse_bite\n  2: open_circuit\n  3: short\n  4: spur\n  5: spurious_copper\n", encoding="utf-8")

            # Seed minimal HRIPCB train/val/test samples
            for split, stem in (("train", "08_mouse_bite_01"), ("val", "08_mouse_bite_02"), ("test", "08_mouse_bite_09")):
                Image.new("RGB", (200, 160), (20, 100, 30)).save(hripcb / "images" / split / f"{stem}.jpg")
                (hripcb / "labels" / split / f"{stem}.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")

            captures = root / "captures"
            for board_id, truth, stem in (("OK-03", "OK", None), ("NG-02", "NG", "08_mouse_bite_09")):
                (captures / board_id).mkdir(parents=True)
                for i in range(3):
                    rel = f"{board_id}/{board_id}_{i}.jpg"
                    Image.new("RGB", (200, 160), (25, 95, 35)).save(captures / rel)
                    rf.append_manifest({"file": rel, "board_id": board_id, "truth": truth, "source_stem": stem}, captures)

            identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            with patch.object(rf, "estimate_homography", return_value=(identity, 50, 60)):
                report = rf.build_dataset(
                    hripcb_dir=hripcb, captures_dir=captures, output_name="PCB_REAL_FT",
                    real_repeat=2, val_ratio=0.33, min_inliers=15, val_mode="real", seed=1, root=root,
                )

            self.assertEqual(report["real_ok"], 3)
            self.assertEqual(report["real_ng"], 3)
            self.assertEqual(report["real_val"], 2)
            self.assertEqual(report["real_train"], 4)
            self.assertEqual(report["skipped_count"], 0)
            out_dir = root / "PCB_REAL_FT"
            self.assertTrue((out_dir / "data.yaml").is_file())
            # 1 hri_ train + 4 real_train * 2 repeats = 9 train images
            self.assertEqual(len(list((out_dir / "images" / "train").glob("*.jpg"))), 9)
            self.assertEqual(len(list((out_dir / "labels" / "train").glob("*.txt"))), 9)
            # Check OK labels are empty and NG labels have 1 box
            ok_lbls = [p.read_text(encoding="utf-8").strip() for p in (out_dir / "labels" / "val").glob("*OK-03*.txt")]
            ng_lbls = [p.read_text(encoding="utf-8").strip() for p in (out_dir / "labels" / "val").glob("*NG-02*.txt")]
            self.assertEqual(ok_lbls, [""])
            self.assertEqual(len(ng_lbls), 1)
            self.assertTrue(ng_lbls[0].startswith("1 0.500000 0.500000"))
            # Check previews generated for all 3 NG captures
            self.assertEqual(len(list((out_dir / "previews").glob("*.jpg"))), 3)
