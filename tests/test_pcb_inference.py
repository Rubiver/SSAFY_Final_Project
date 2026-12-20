from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError
from PIL import Image
import base64
import io
import json

from pcb_dashboard import make_server
from pcb_inference import PredictionService, InferenceError, MAX_REQUEST_BYTES


class InferenceTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        weights = self.root / "runs/pcb/HRIPCB/finetune/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"test-only checkpoint")
        config = self.root / ".pcb_lab/HRIPCB/finetune.json"
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({"weights": weights.relative_to(self.root).as_posix()}))
        self.service = PredictionService(self.root)
        buffer = io.BytesIO()
        Image.new("RGB", (40, 30), "green").save(buffer, format="PNG")
        self.payload = {"model_id": self.service.models()[0]["id"], "request_id": "a" * 32,
                        "conf": .25, "imgsz": 640, "filename": "../한글.png",
                        "image_base64": base64.b64encode(buffer.getvalue()).decode()}
        box = SimpleNamespace(cls=[SimpleNamespace(item=lambda: 0)],
                              conf=[SimpleNamespace(item=lambda: .8)],
                              xyxy=[SimpleNamespace(tolist=lambda: [2, 3, 20, 25])])
        self.result = SimpleNamespace(boxes=[box], names={0: "spur"}, speed={"inference": 8.2},
                                      plot=lambda: MagicMock())

    def tearDown(self):
        self.temp.cleanup()

    def test_success_persists_boxes_images_and_duplicate_does_not_count_twice(self):
        with patch.object(self.service, "run_model", return_value=(self.result, "cpu")) as run:
            with patch("PIL.Image.fromarray", return_value=Image.new("RGB", (40, 30))):
                first = self.service.predict(self.payload)
                duplicate = self.service.predict(self.payload)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(first, duplicate)
        self.assertEqual(first["filename"], "한글.png")
        self.assertEqual(first["class_counts"], {"spur": 1})
        self.assertEqual(first["mean_confidence"], .8)
        self.assertEqual(len(self.service.history()["records"]), 1)
        self.assertTrue(self.service.image_path(first["annotated_url"]).is_file())
        self.assertNotIn("map50", first)
        with self.assertRaises(InferenceError):
            self.service.predict({**self.payload, "conf": .5})

    def test_bad_image_configuration_and_busy_do_not_create_history(self):
        for changed in ({"image_base64": "not-base64"}, {"image_base64": base64.b64encode(b"fake image").decode()},
                        {"conf": float("nan")}, {"imgsz": 12}, {"request_id": "../bad"}, {"model_id": "missing"}):
            with self.assertRaises(InferenceError):
                self.service.predict({**self.payload, **changed})
        self.service.lock.acquire()
        try:
            with self.assertRaises(InferenceError) as error:
                self.service.predict(self.payload)
            self.assertEqual(error.exception.status, 429)
        finally:
            self.service.lock.release()
        self.assertEqual(self.service.history()["records"], [])

    def test_zero_detections_saved_without_fake_confidence(self):
        self.result.boxes = []
        with patch.object(self.service, "run_model", return_value=(self.result, "cpu")):
            with patch("PIL.Image.fromarray", return_value=Image.new("RGB", (40, 30))):
                record = self.service.predict(self.payload)
        self.assertEqual(record["detection_count"], 0)
        self.assertIsNone(record["mean_confidence"])

    def test_image_routes_and_weight_paths_cannot_escape_workspace(self):
        self.assertIsNone(self.service.image_path("/uploads/../" + "a" * 32 + "/result.jpg"))
        config = self.root / ".pcb_lab/HRIPCB/finetune.json"
        config.write_text(json.dumps({"weights": "../outside.pt"}))
        self.assertEqual(self.service.models(), [])

    def test_http_upload_rejects_cross_origin_and_invalid_json(self):
        server = make_server(0, self.root)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/api/predict"
        try:
            for headers, body, expected in [
                ({"Content-Type": "application/json", "Origin": "https://example.com"}, b"{}", 403),
                ({"Content-Type": "text/plain"}, b"{}", 415),
                ({"Content-Type": "application/json"}, b"{", 400),
                ({"Content-Type": "application/json", "Content-Length": str(MAX_REQUEST_BYTES+1)}, b"{}", 413),
            ]:
                with self.assertRaises(HTTPError) as error:
                    urlopen(Request(url, data=body, headers=headers), timeout=3)
                self.assertEqual(error.exception.code, expected)
            self.assertEqual(server.predictions.history()["records"], [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(3)
