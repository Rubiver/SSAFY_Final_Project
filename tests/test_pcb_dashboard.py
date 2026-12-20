"""Standard-library tests: python -m unittest discover -s tests -v"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import urlopen
import json
import pcb_dashboard as dashboard


class DashboardTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"fixture checkpoint")
        self.data = dict(dataset="HRIPCB", weights=self.weights, split="test",
                         evaluation={"imgsz": 640, "conf": 0.001},
                         overall=dict(zip(dashboard.METRICS, [0.92, 0.74, 0.82, 0.41])),
                         classes=[{"id": 2, "name": "open_circuit", "instances": 7,
                                   **dict(zip(dashboard.METRICS, [0.86, 0.73, 0.8, 0.37]))}],
                         root=self.root)

    def tearDown(self):
        self.temp.cleanup()

    def test_same_weights_pair_splits_but_changed_checkpoint_or_settings_do_not(self):
        paths = [dashboard.save_record(**self.data),
                 dashboard.save_record(**{**self.data, "split": "val"}),
                 dashboard.save_record(**{**self.data, "evaluation": {"imgsz": 960}})]
        self.weights.write_bytes(b"new checkpoint, same filename")
        paths.append(dashboard.save_record(**self.data))
        groups = [json.loads(path.read_text())["group_id"] for path in paths]
        self.assertEqual(groups[0], groups[1])
        self.assertNotEqual(groups[0], groups[2])
        self.assertNotEqual(groups[0], groups[3])

    def test_atomic_parallel_records_import_idempotence_and_bad_json(self):
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(lambda _: dashboard.save_record(**self.data), range(8)))
        before = dashboard.read_records(self.root)
        self.assertEqual(len(before["records"]), 8)
        path = dashboard.save_record(**self.data, record_id="imported-log", source="console_import")
        dashboard.save_record(**self.data, record_id="imported-log", source="console_import")
        (path.parent / "half-written.tmp").write_text("{")
        (path.parent / "broken.json").write_text("{")
        after = dashboard.read_records(self.root)
        self.assertEqual(len(after["records"]), 9)
        self.assertNotEqual(before["revision"], after["revision"])
        self.assertEqual(len(after["warnings"]), 1)
        self.assertIsNone(next(r for r in after["records"] if r["id"] == "imported-log")["measured_at"])

    def test_reject_nan_and_path_traversal(self):
        with self.assertRaises(ValueError):
            dashboard.save_record(**{**self.data, "overall": {**self.data["overall"], "recall": float("nan")}})
        with self.assertRaises(ValueError):
            dashboard.save_record(**{**self.data, "dataset": "../outside"})

    def test_serialization_uses_class_index_not_id_and_preserves_missing(self):
        metrics = SimpleNamespace(
            names={0: "missing", 2: "open_circuit"}, nt_per_class=[0, 0, 7], nt_per_image=[0, 0, 4],
            box=SimpleNamespace(ap_class_index=[2], class_result=lambda index: (0.81, 0.73, 0.8, 0.37)
                                if index == 0 else self.fail("Used class ID as array index"),
                                mp=0.81, mr=0.73, map50=0.8, map=0.37),
            save_dir=self.root, speed={"inference": 12.3})
        real_save = dashboard.save_record
        with patch.object(dashboard, "save_record", side_effect=lambda **kw: real_save(**kw, root=self.root)):
            path = dashboard.publish_evaluation(metrics, dataset="HRIPCB", split="val", weights=self.weights,
                                                evaluation={"imgsz": 640}, image_count=4)
        record = json.loads(path.read_text())
        self.assertIsNone(record["classes"][0]["recall"])
        self.assertEqual(record["classes"][1]["precision"], 0.81)
        self.assertEqual(record["classes"][1]["instances"], 7)

    def test_server_observes_new_record_without_restart_and_blocks_files(self):
        server = dashboard.make_server(0, self.root)
        with self.assertRaises(OSError):
            dashboard.make_server(server.server_port, self.root)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        def get(path):
            with urlopen(base + path, timeout=3) as response:
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                return response.read()
        try:
            self.assertEqual(json.loads(get("/api/evaluations"))["records"], [])
            dashboard.save_record(**self.data)
            self.assertEqual(len(json.loads(get("/api/evaluations"))["records"]), 1)
            self.assertIn(b"Chart", get("/"))
            with self.assertRaises(HTTPError) as error:
                get("/../pcb_config.json")
            self.assertEqual(error.exception.code, 404)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)


if __name__ == "__main__":
    main()
