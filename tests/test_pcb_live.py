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

    def _frame_payload(self, board=True, zoom=True, center=(1300,500)):
        import cv2, numpy as np
        frame=np.full((1080,1920,3),30,np.uint8)
        if board:
            # A tilted green board, smaller than a third of the frame, as seen from far away.
            corners=cv2.boxPoints((center,(520,400),12)).astype(np.int32)
            cv2.fillPoly(frame,[corners],(30,120,60))
        buffer=io.BytesIO()
        Image.fromarray(frame).save(buffer,format="PNG")
        return {"model_id":self.model["id"],"request_id":"b"*32,"zoom":zoom,
                "image_base64":base64.b64encode(buffer.getvalue()).decode()}

    def test_board_zoom_judges_the_board_at_camera_resolution(self):
        import numpy as np
        result=SimpleNamespace(boxes=[],names={0:"spur"},speed={"inference":1.})
        with patch.object(self.service,"run_model",return_value=(result,"cpu")) as run:
            record=self.service.predict(self._frame_payload(),persist=False)
        judged=run.call_args[0][0]
        # Cut out, not resized: the crop keeps the board's size in camera pixels.
        self.assertEqual(record["zoom"]["size"],[judged.width,judged.height])
        self.assertAlmostEqual(max(judged.size),520*1.03,delta=12)
        matrix=np.vstack([record["zoom"]["matrix"],[0,0,1]])
        center=matrix@[1300,500,1]
        self.assertAlmostEqual(center[0],judged.width/2,delta=3)
        self.assertAlmostEqual(center[1],judged.height/2,delta=3)
        self.assertEqual((record["width"],record["height"]),(1920,1080))

    def test_board_zoom_holds_its_cut_while_the_board_stays(self):
        result=SimpleNamespace(boxes=[],names={0:"spur"},speed={"inference":1.})
        with patch.object(self.service,"run_model",return_value=(result,"cpu")):
            first=self.service.predict(self._frame_payload(),persist=False)["zoom"]
            self.assertFalse(first["held"])
            board=first["board"]
            # The outline wavers by a few pixels: the same cut is used again, to the pixel.
            wobble={**board,"center":[board["center"][0]+4,board["center"][1]-3],"angle":board["angle"]+0.8}
            again=self.service.predict(self._frame_payload(zoom=wobble),persist=False)["zoom"]
            self.assertTrue(again["held"])
            self.assertEqual(again["board"],wobble)
            self.assertEqual(again["size"],first["size"])
            # The board moved on: the cut follows it.
            moved=self.service.predict(self._frame_payload(zoom=board,center=(1000,520)),persist=False)["zoom"]
            self.assertFalse(moved["held"])
            self.assertAlmostEqual(moved["board"]["center"][0],1000,delta=3)
            for bad in ({"center":[1,2]},{**board,"size":[0,10]},{**board,"angle":"x"},[1,2]):
                with self.assertRaises(InferenceError):
                    self.service.predict(self._frame_payload(zoom=bad),persist=False)

    def test_board_zoom_without_board_falls_back_and_says_so(self):
        result=SimpleNamespace(boxes=[],names={0:"spur"},speed={"inference":1.})
        with patch.object(self.service,"run_model",return_value=(result,"cpu")) as run:
            missing=self.service.predict(self._frame_payload(board=False),persist=False)
            plain=self.service.predict(self._frame_payload(zoom=False),persist=False)
        self.assertIsNone(missing["zoom"])
        self.assertNotIn("zoom",plain)
        self.assertEqual(run.call_args_list[0][0][0].size,(1920,1080))
        self.assertEqual(run.call_args_list[1][0][0].size,(1920,1080))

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
