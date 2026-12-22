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

    def test_simulate_d435i_camera_preserves_rgb_and_scales_down(self):
        import random
        src = Image.new("RGB", (1600, 1000), (35, 110, 45))
        out1 = rf.simulate_d435i_camera(src, random.Random(7), target_long_range=(520, 720))
        out2 = rf.simulate_d435i_camera(src, random.Random(7), target_long_range=(520, 720))
        self.assertEqual(out1.mode, "RGB")
        self.assertEqual(out1.size, out2.size)
        self.assertGreaterEqual(max(out1.size), 520)
        self.assertLessEqual(max(out1.size), 720)
        self.assertAlmostEqual(out1.size[0] / out1.size[1], 1.6, places=1)

    def test_load_golden_templates_reads_repo_golden_boards(self):
        templates = rf.load_golden_templates(rf.GOLDEN_DIR)
        self.assertEqual(len(templates), 10)
        self.assertEqual(templates[0]["board_code"], "01")
        self.assertEqual(len(templates[0]["crop"]), 4)

    def test_build_dataset_zero_captures_with_camera_sim_and_golden_ok(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            hripcb = root / "HRIPCB"
            for split in ("train", "val", "test"):
                (hripcb / "images" / split).mkdir(parents=True)
                (hripcb / "labels" / split).mkdir(parents=True)
            (hripcb / "data.yaml").write_text(
                "path: HRIPCB\ntrain: images/train\nval: images/val\ntest: images/test\nnc: 6\nnames:\n"
                "  0: missing_hole\n  1: mouse_bite\n  2: open_circuit\n  3: short\n  4: spur\n  5: spurious_copper\n",
                encoding="utf-8",
            )
            for split, stem in (("train", "08_mouse_bite_01"), ("val", "08_mouse_bite_02"), ("test", "08_mouse_bite_09")):
                Image.new("RGB", (900, 600), (20, 100, 30)).save(hripcb / "images" / split / f"{stem}.jpg")
                (hripcb / "labels" / split / f"{stem}.txt").write_text("1 0.5 0.5 0.1 0.1\n", encoding="utf-8")

            golden = root / "golden"
            golden.mkdir()
            Image.new("RGB", (900, 600), (25, 110, 35)).save(golden / "07.png")
            (golden / "index.json").write_text(json.dumps({"07": {"file": "07.png", "crop": [10, 10, 890, 590]}}), encoding="utf-8")

            report = rf.build_dataset(
                hripcb_dir=hripcb,
                captures_dir=root / "empty_captures",
                output_name="PCB_SIM_ONLY",
                val_mode="mixed",
                seed=42,
                root=root,
                camera_sim=2,
                camera_sim_val=1,
                golden_dir=golden,
                golden_sim=3,
                golden_val=2,
            )
            self.assertEqual(report["hripcb_train"], 1)
            self.assertEqual(report["camera_sim_train"], 2)
            self.assertEqual(report["golden_ok_train"], 3)
            self.assertEqual(report["golden_ok_val"], 2)
            self.assertEqual(report["camera_sim_val"], 1)
            out_dir = root / "PCB_SIM_ONLY"
            # train: 1 hri + 2 sim_hri + 3 golden_ok = 6
            self.assertEqual(len(list((out_dir / "images" / "train").glob("*.jpg"))), 6)
            self.assertEqual(len(list((out_dir / "labels" / "train").glob("*.txt"))), 6)
            # val: 1 hri + 1 sim_val + 2 golden_val = 4
            self.assertEqual(len(list((out_dir / "images" / "val").glob("*.jpg"))), 4)
            # golden labels must be empty
            for lbl in (out_dir / "labels" / "train").glob("golden_ok_*.txt"):
                self.assertEqual(lbl.read_text(encoding="utf-8"), "")
            # load_eval_items picks sim_val + golden_val automatically when no real_val exists
            items, kind = rf.load_eval_items("val", dataset="PCB_SIM_ONLY", root=root)
            self.assertEqual(kind, "sim_val")
            self.assertEqual(sum(i["truth"] == "OK" for i in items), 2)
            self.assertEqual(sum(i["truth"] == "NG" for i in items), 1)

    def test_load_eval_items_from_ok_ng_folder(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "OK").mkdir()
            (root / "NG").mkdir()
            Image.new("RGB", (64, 64), (10, 80, 20)).save(root / "OK" / "ok1.png")
            Image.new("RGB", (64, 64), (10, 80, 20)).save(root / "NG" / "ng1.jpg")
            items, kind = rf.load_eval_items(str(root))
            self.assertEqual(kind, f"folder:{root.name}")
            self.assertEqual([(i["truth"], i["name"]) for i in items], [("NG", "NG/ng1.jpg"), ("OK", "OK/ok1.png")])

    def test_summarize_ok_ng_picks_separating_threshold_and_class_fps(self):
        entries = [
            {"name": "ok_1.jpg", "truth": "OK", "top_conf": 0.12, "boxes": [{"class_id": 1, "confidence": 0.12}]},
            {"name": "ok_2.jpg", "truth": "OK", "top_conf": 0.28, "boxes": [{"class_id": 1, "confidence": 0.28}]},
            {"name": "ng_1.jpg", "truth": "NG", "top_conf": 0.62, "boxes": [{"class_id": 1, "confidence": 0.62}]},
            {"name": "ng_2.jpg", "truth": "NG", "top_conf": 0.48, "boxes": [{"class_id": 4, "confidence": 0.48}]},
        ]
        summary = rf.summarize_ok_ng(entries)
        self.assertEqual(summary["recommended"]["conf"], 0.30)
        self.assertEqual(summary["recommended"]["f1"], 1.0)
        self.assertEqual(summary["recommended"]["balanced_acc"], 1.0)
        self.assertEqual(summary["fp_by_class_at_025"], {"mouse_bite": 1})
        self.assertEqual(summary["fp_by_class_at_recommended"], {})
        self.assertEqual(summary["worst_ok"][0]["name"], "ok_2.jpg")
        self.assertEqual(summary["weakest_ng"][0]["name"], "ng_2.jpg")
