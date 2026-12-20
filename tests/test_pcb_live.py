from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import base64
import io
import json
import time
from PIL import Image
from pcb_inference import PredictionService, InferenceError
from pcb_evaluation_jobs import EvaluationJobs


class LiveTests(TestCase):
    def setUp(self):
        self.temp=TemporaryDirectory()
        self.root=Path(self.temp.name)
        weights=self.root/"runs/pcb/HRIPCB/train/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fixture")
        pointer=self.root/".pcb_lab/HRIPCB/improved.json"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(json.dumps({"weights":str(weights)}))
        (self.root/"HRIPCB").mkdir()
        (self.root/"HRIPCB/data.yaml").write_text("names: [spur]")
        self.service=PredictionService(self.root)
        self.jobs=EvaluationJobs(self.service)
        self.model=self.service.models()[0]

    def tearDown(self):
        self.temp.cleanup()

    def test_live_frames_are_fresh_and_do_not_persist_uploads_or_metrics(self):
        buffer=io.BytesIO()
        Image.new("RGB", (32,24)).save(buffer,format="JPEG")
        result=SimpleNamespace(boxes=[],names={0:"spur"},speed={"inference":1.})
        payload={"model_id":self.model["id"],"request_id":"a"*32,
                 "image_base64":base64.b64encode(buffer.getvalue()).decode()}
        with patch.object(self.service,"run_model",return_value=(result,"cpu")) as run:
            first=self.service.predict(payload,persist=False)
            self.service.predict(payload,persist=False)
        self.assertEqual(run.call_count,2)
        self.assertEqual(first["detection_count"],0)
        self.assertNotIn("annotated_url",first)
        self.assertNotIn("map50",first)
        self.assertEqual(self.service.history()["records"],[])
        self.assertFalse(list(self.root.glob("runs/pcb/*/uploads")))

    def test_evaluation_serializes_with_inference_and_reports_failure(self):
        entered,finish=Event(),Event()
        def process(*args,**kwargs):
            entered.set();finish.wait(3);return SimpleNamespace(returncode=1)
        with patch("pcb_evaluation_jobs.subprocess.run",side_effect=process):
            job=self.jobs.start({"model_id":self.model["id"],"split":"both","imgsz":960})
            self.assertTrue(entered.wait(3))
            self.assertEqual(job["state"],"running")
            with self.assertRaises(InferenceError) as error:
                self.jobs.start({"model_id":self.model["id"]})
            self.assertEqual(error.exception.status,429)
            finish.set()
            for _ in range(100):
                if self.jobs.status()["state"] != "running":break
                time.sleep(.01)
        self.assertEqual(self.jobs.status()["state"],"failed")
        self.assertFalse(self.service.lock.locked())
        self.assertFalse(list(self.root.glob("runs/pcb/*/evaluations/*.json")))

    def test_evaluation_rejects_changed_model_and_invalid_settings(self):
        for payload in ({"model_id":"stale"},{"model_id":self.model["id"],"split":"train"},
                        {"model_id":self.model["id"],"imgsz":1}):
            with self.assertRaises(InferenceError):self.jobs.start(payload)

    def test_changed_weights_during_validation_are_not_published(self):
        from pcb_training import evaluate_weights
        weights=self.root/self.model['path']
        def changed(**kwargs):
            weights.write_bytes(b'replaced checkpoint')
            return SimpleNamespace()
        fake=SimpleNamespace(val=changed)
        with patch('ultralytics.YOLO',return_value=fake), \
             patch('pcb_utils.assert_pcb_model'), \
             patch('pcb_utils.prepare_data_yaml',return_value=self.root/'HRIPCB/data.yaml'), \
             patch('pcb_dashboard.publish_evaluation') as publish:
            with self.assertRaisesRegex(RuntimeError,'가중치 파일이 변경'):
                evaluate_weights(weights)
            publish.assert_not_called()
