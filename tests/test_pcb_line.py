"""Line controller, geometry and /inspect. Weights and dataset are not required."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import io
import json
import math
import time

import numpy as np
from PIL import Image

from pcb_dashboard import make_server
from pcb_inference import InferenceError, PredictionService
from pcb_line import LineController, choose_threshold, summarize
from pcb_line_sim import (BELT_Z, CAMERA_AIM, REJECT_BIN, START_Y, Dobot, Scene, SideCamera, SoArm, SimulatedCell, camera_matrix, dobot_fk, dobot_ik, photograph_print, project, render,
                          simulated_calibration)
from pcb_line_vision import (Calibration, Inspector, fuse, locate_board, locate_on_belt, transform, verdict,
                             verdict_settings)


def yolo_result(*confidences):
    boxes = [SimpleNamespace(cls=[SimpleNamespace(item=lambda: 3)],
                             conf=[SimpleNamespace(item=lambda c=c: c)],
                             xyxy=[SimpleNamespace(tolist=lambda i=i: [50 + 90 * i, 40, 80 + 90 * i, 70])])
             for i, c in enumerate(confidences)]
    return SimpleNamespace(boxes=boxes, names={3: "short"})


class Boards:
    """Plain boards: the patched model decides by colour brightness."""
    def queue(self, ok, ng, rng):
        return [("NG", "ng")] * ng + [("OK", "ok")] * ok

    def image(self, truth, name):
        return np.full((300, 400, 3), (20, 120, 30) if truth == "OK" else (30, 190, 40), np.uint8)


def fake_model(image, model, conf, imgsz):
    bright = np.asarray(image)[image.height // 2, image.width // 2, 1] > 155
    return yolo_result(0.9) if bright else yolo_result(), "cpu"


class GeometryTests(TestCase):
    def test_board_center_and_angle_survive_projection_and_crop_mapping(self):
        rng = np.random.default_rng(0)
        for pose in ((230, 0, 0), (228, 20, 9), (232, -24, -10)):
            board = locate_board(render(Boards().image("OK", "ok"), pose, rng))
            self.assertLess(math.dist(board.center, project(camera_matrix(), pose[:2])), 4)
            self.assertAlmostEqual(board.angle, pose[2] + 1.2, delta=0.5)

    def test_empty_belt_is_not_judged(self):
        with self.assertRaises(InferenceError) as error:
            locate_board(np.full((480, 640, 3), 60, np.uint8))
        self.assertEqual(error.exception.status, 422)

    def test_calibration_is_within_target_and_rejects_bad_markers(self):
        calibration = simulated_calibration(np.random.default_rng(5))
        for x in (190, 230, 270):
            for y in (-80, 0, 80):
                self.assertLess(math.dist(calibration.to_mm(project(camera_matrix(), (x, y))), (x, y)), 3)
        line = [(i, i) for i in range(5)]
        for pixels, mm in ((line, line), (line[:3], line[:3]), ([(float("nan"), 0)] * 4, line[:4])):
            with self.assertRaises(ValueError):
                Calibration.fit(pixels, mm)

    def test_inverse_kinematics_matches_forward_and_refuses_unreachable(self):
        for point in ((230, 25, -20), (200, -40, 10), (60, -230, -20)):
            np.testing.assert_allclose(dobot_fk(*dobot_ik(*point)), point, atol=1e-6)
        for point in ((400, 0, 0), (30, 0, 0), (-200, 10, 0)):
            with self.assertRaises(ValueError):
                dobot_ik(*point)

    def test_verdict_threshold(self):
        self.assertEqual(verdict([{"confidence": .34}], .34), "NG")
        self.assertEqual(verdict([{"confidence": .33}], .34), "OK")

    def test_fuse_keeps_steady_boxes_and_dilutes_flashes(self):
        box = lambda p, x=0, c=3: {"class_id": c, "confidence": p, "xyxy": [x, 0, x + 10, 10]}
        fused = fuse([[box(.3), box(.9, 50)], [box(.3, 2)], [box(.3, 1, 4), box(.2, 3)], [box(.3)]])
        self.assertEqual([(b["class_id"], b["shots"]) for b in fused], [(3, 4), (3, 1)])
        np.testing.assert_allclose([b["confidence"] for b in fused], [.3, .225])
        # One shot: two boxes on one defect are one defect.
        self.assertEqual([b["confidence"] for b in fuse([[box(.7), box(.8, 1), box(.6, 30)]])], [.8, .6])
        self.assertEqual(fuse([[], []]), [])

    def test_print_photo_shows_one_still_board(self):
        shots = photograph_print(Boards().image("OK", "ok"), np.random.default_rng(3), 3)
        centers = [locate_board(shot).center for shot in shots]
        self.assertFalse(np.array_equal(shots[0], shots[1]))
        self.assertLess(max(math.dist(centers[0], c) for c in centers), 2)

    def test_threshold_is_the_lowest_one_with_one_percent_false_alarms(self):
        row = lambda truth, scene, value: {"truth": truth, "scene": scene, "size": 960,
                                           "burst": [value], "single": [value, 0]}
        rows = [row("NG", s, v) for s in ("belt", "print") for v in (.5, .3)]
        rows += [row("OK", "belt", .1)] * 100 + [row("OK", "print", .2)] * 98 + [row("OK", "print", .4)] * 2
        # Two flagged boards out of 200 are allowed, the 98 at .2 are not.
        self.assertEqual(choose_threshold(rows, 960, "burst"), (4, .21))
        self.assertEqual(choose_threshold(rows + [row("OK", "belt", .4)], 960, "burst"), (2, .41))

    def test_saved_thresholds_apply_only_to_their_weights(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / ".pcb_lab/line/verdict.json"
            path.parent.mkdir(parents=True)
            saved = {"model_sha256": "a", "conf": .25, "single_conf": .3, "shots": 5, "imgsz": 960}
            path.write_text(json.dumps(saved), encoding="utf-8")
            self.assertEqual(verdict_settings(folder, {"sha256": "a"}),
                             {"conf": .25, "single_conf": .3, "shots": 5, "imgsz": 960, "tuned": True})
            self.assertFalse(verdict_settings(folder, {"sha256": "b"})["tuned"])
            # A file from before the multi-shot rule must not be reused.
            path.write_text(json.dumps({k: saved[k] for k in ("model_sha256", "conf", "imgsz")}), encoding="utf-8")
            self.assertFalse(verdict_settings(folder, {"sha256": "a"})["tuned"])

    def test_board_moving_between_shots_is_not_judged(self):
        shot = lambda y: render(Boards().image("OK", "ok"), (230, y, 0), np.random.default_rng(0))
        inspector = Inspector(SimpleNamespace(root=Path("missing")))
        with self.assertRaisesRegex(InferenceError, "움직였습니다") as error:
            inspector.inspect([shot(0), shot(0), shot(8)], pcb_id="x", model={"sha256": "", "label": ""})
        self.assertEqual(error.exception.status, 422)


class SideCameraTests(TestCase):
    """Dobot, belt and camera as in the drawing: the camera looks at the belt from the side."""

    def cell(self, **options):
        cell = SimulatedCell(Boards(), ok=0, ng=1, seed=2, wait=lambda seconds: None, **options)
        cell.next_board()
        return cell

    def test_tilted_view_gives_the_true_centre_and_angle(self):
        rng = np.random.default_rng(0)
        scene, camera = Scene(rng), SideCamera()
        calibration = simulated_calibration(rng, matrix=camera.plane(), center=CAMERA_AIM)
        naive = []
        for pose in ((230, -22, 0), (227, 20, 10), (233, -60, -10)):
            frame = scene.draw(Boards().image("OK", "ok"), pose).astype(np.uint8)
            found = locate_on_belt(frame, calibration)
            self.assertLess(math.dist((found["x_mm"], found["y_mm"]), pose[:2]), 1.5)
            self.assertAlmostEqual(90 - found["angle_deg"], pose[2], delta=1)
            self.assertLess(math.dist(found["center_px"], transform(camera.plane(), pose[:2])), 8)
            naive.append(math.dist(calibration.to_mm(locate_board(frame).center), pose[:2]))
        self.assertGreater(max(naive), 3)              # the reason for the corrected view

    def test_defect_in_the_tilted_view_is_mapped_back_to_the_picture(self):
        rng = np.random.default_rng(0)
        calibration = simulated_calibration(rng, matrix=SideCamera().plane(), center=CAMERA_AIM)
        frame = Scene(rng).draw(Boards().image("NG", "ng"), (230, -22, 5)).astype(np.uint8)
        crops = []

        def model(image, *args):
            crops.append(image)
            w, h = image.size
            box = SimpleNamespace(cls=[SimpleNamespace(item=lambda: 3)], conf=[SimpleNamespace(item=lambda: .9)],
                                  xyxy=[SimpleNamespace(tolist=lambda: [w / 2 - 5, h / 2 - 5, w / 2 + 5, h / 2 + 5])])
            return SimpleNamespace(boxes=[box], names={3: "short"}), "cpu"
        predictions = SimpleNamespace(root=Path("missing"), lock=Lock(), run_model=model)
        message = Inspector(predictions).inspect([frame], pcb_id="x", model={"sha256": "", "label": ""}, calibration=calibration)
        self.assertLess(math.dist(message["defects"][0]["center_px"], message["center_px"]), 4)
        self.assertAlmostEqual(crops[0].width / crops[0].height, 4 / 3, delta=.06)      # square again, no trapezoid
        self.assertGreater(np.asarray(crops[0])[12, 12, 1], 120)                        # the corner is board, not belt

    def test_belt_stops_by_the_video_and_the_arm_takes_the_board_to_the_bin(self):
        for speed in (1, 1000):
            cell = self.cell(speed=speed)
            self.assertEqual(cell.pose[1], START_Y)
            cell.conveyor.feed()
            self.assertLess(abs(cell.pose[1] - CAMERA_AIM[1]), 22)
            target = cell.camera.locate()
            trace = []
            original = cell.glide
            cell.glide = lambda seconds, place: original(seconds, lambda part: (place(part), trace.append((cell.tool, cell.pose, cell.held))))
            with patch.object(Dobot, "failure_rate", 0):
                self.assertTrue(cell.dobot.sort(target["x_mm"], target["y_mm"], target["angle_deg"]))
            lowest = min((tool for tool, _, held in trace if not held), key=lambda tool: tool[2])
            self.assertLess(math.dist(lowest[:2], (target["x_mm"], target["y_mm"])), .01)
            self.assertAlmostEqual(lowest[2], BELT_Z)
            carried = [math.dist(tool[:2], pose[:2]) for tool, pose, held in trace if held]
            self.assertLess(max(carried), 1.5)                  # the board hangs on the cup all the way
            last = [pose for _, pose, held in trace if held][-1]
            self.assertLess(math.dist(last[:2], REJECT_BIN), 1.5)
            self.assertIsNone(cell.board)
            json.dumps(cell.scene(), allow_nan=False)

    def test_failed_pick_leaves_the_board_and_frees_the_view(self):
        cell = self.cell()
        cell.conveyor.feed()
        before = cell.pose
        cell.faults = ["pick"]
        self.assertFalse(cell.dobot.sort(*before[:2], 90))
        self.assertEqual((cell.pose, cell.held, cell.suction), (before, False, False))
        found = cell.camera.locate()                            # the arm is out of the picture again
        self.assertLess(math.dist((found["x_mm"], found["y_mm"]), before[:2]), 1.5)

    def test_bin_is_outside_the_picture(self):
        cell = self.cell()
        cell.pose = (*REJECT_BIN, 0)
        self.assertIsNone(cell.camera.look())


class LineTests(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        weights = self.root / "runs/pcb/HRIPCB/finetune/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fixture")
        pointer = self.root / ".pcb_lab/HRIPCB/finetune.json"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(json.dumps({"weights": weights.relative_to(self.root).as_posix()}))
        self.predictions = PredictionService(self.root)
        self.line = LineController(self.root, self.predictions, judge_timeout=1.0,
                                   cell_factory=lambda **o: SimulatedCell(Boards(), **o))
        for patcher in (patch.object(Dobot, "failure_rate", 0), patch.object(SoArm, "failure_rate", 0),
                        patch.object(self.predictions, "run_model", side_effect=fake_model)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def tearDown(self):
        self.line.estop()
        if self.line.thread:
            self.line.thread.join(5)
        self.temp.cleanup()

    def start(self, **options):
        self.line.start({"ok": 0, "ng": 0, "speed": 1000, "seed": 1, **options})

    def test_evaluation_and_line_cannot_run_together(self):
        with self.predictions.lock:
            with self.assertRaisesRegex(InferenceError, "진행 중"):
                self.start(ok=1)
        self.assertEqual(self.line.state, "IDLE")
        server = make_server(0, self.root)
        server.line.state = "FEED"
        Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        try:
            for route in ("/api/predict", "/api/frame", "/api/evaluate"):
                request = Request(f"http://127.0.0.1:{server.server_port}{route}", b"{}",
                                  {"Content-Type": "application/json"})
                with self.assertRaises(HTTPError) as error:
                    urlopen(request, timeout=5)
                self.assertEqual(error.exception.code, 409)
                self.assertIn("라인", json.load(error.exception)["error"])
        finally:
            server.shutdown()
            server.server_close()

    def finish(self):
        self.line.thread.join(30)
        self.assertFalse(self.line.thread.is_alive())

    def wait_for(self, *states):
        limit = time.time() + 10
        while self.line.state not in states:
            self.assertLess(time.time(), limit, self.line.state)
            time.sleep(.002)

    def test_good_and_defective_boards_take_their_own_route(self):
        self.start(ok=6, ng=2)
        self.finish()
        self.assertEqual(self.line.state, "IDLE")
        self.assertEqual([c["route"] for c in self.line.cycles], ["불량함"] * 2 + ["TurtleBot3"] * 6)
        summary = summarize(self.line.cycles)
        self.assertEqual((summary["judge_accuracy"], summary["handling_success"]), (1, 1))
        self.assertLess(summary["position_error_mm"]["max"], 3)
        self.assertEqual((self.line.cell.agv.trips, self.line.cell.agv.loaded), (1, 1))
        saved = self.line._directory()
        self.assertEqual(len((saved / "cycles.jsonl").read_text(encoding="utf-8").splitlines()), 8)
        self.assertTrue(self.line.frame_path(self.line.cycles[0]["image_url"]).is_file())
        self.assertIsNone(self.line.frame_path("/line/frames/../../1.jpg"))
        json.dumps(self.line.snapshot(), allow_nan=False)

    def test_arm_goes_where_the_board_is_now_and_halts_if_it_is_gone(self):
        original = Dobot.sort

        def nudge(dobot, x, y, angle):
            self.assertLess(math.dist((x, y), dobot.world.pose[:2]), 1.5)
            done = original(dobot, x, y, angle)
            if not done:
                px, py, degrees = dobot.world.pose
                dobot.world.pose = (px + 4, py - 20, degrees)   # the failed attempt pushed the board
                dobot.world.faults = []
            return done
        with patch.object(SimulatedCell, "next_board", autospec=True, side_effect=SimulatedCell.next_board) as boards:
            def first(cell):
                cell.faults = ["pick"]
                return place(cell)
            place, boards.side_effect = boards.side_effect, first
            with patch.object(Dobot, "sort", nudge):
                self.start(ng=1)
                self.finish()
        self.assertEqual((self.line.state, self.line.cycles[0]["route"]), ("IDLE", "불량함"))
        self.assertEqual(self.line.cycles[0]["retries"]["pick"], 1)

        def lose(dobot, *target):
            dobot.world.board = None
            return False
        with patch.object(Dobot, "sort", lose):
            self.start(ng=1)
            self.finish()
        self.assertEqual(self.line.state, "ERROR")
        self.assertIn("찾지 못했습니다", self.line.message)

    def test_scene_and_video_for_the_dashboard(self):
        self.assertIsNone(self.line.scene()["state"])
        self.assertIsNone(self.line.live_image())
        self.start(ng=1, speed=1)
        self.wait_for("FEED")
        while not (self.line.scene()["state"] or {}).get("board"):
            time.sleep(.01)
        with Image.open(io.BytesIO(self.line.live_image())) as video:
            self.assertEqual(video.size, (960, 540))
        json.dumps(self.line.scene(), allow_nan=False)

    def test_one_flash_passes_but_a_steady_defect_is_rejected(self):
        shots = {"n": 0}

        def model(flash):
            def run(*args):
                shots["n"] += 1
                # The warm-up call comes first, then one burst.
                return yolo_result(*([.9] if not flash or shots["n"] == 3 else [])), "cpu"
            return run
        for flash, expected in ((True, "OK"), (False, "NG")):
            shots["n"] = 0
            self.predictions.run_model.side_effect = model(flash)
            self.start(ok=1)
            self.finish()
            self.assertEqual(self.line.cycles[0]["result"], expected)
            self.assertEqual(shots["n"], 1 + self.line.run["shots"])

    def test_each_single_fault_is_retried_once(self):
        with patch.object(SimulatedCell, "next_board", autospec=True, side_effect=SimulatedCell.next_board) as boards:
            def first(cell):
                if not boards.call_count > 1:
                    cell.faults = ["timeout", "pick", "grip"]
                return original(cell)
            original = boards.side_effect
            boards.side_effect = first
            self.start(ok=1, ng=1)
            self.finish()
        self.assertEqual(summarize(self.line.cycles)["retries"], {"judge": 1, "pick": 1, "grip": 1})
        self.assertTrue(all(c["route"] for c in self.line.cycles))
        self.assertEqual([e["kind"] for e in self.line.events], ["판정 실패"])      # logged, then went on

    def test_an_unjudged_board_goes_the_defective_way_and_endless_failures_stop_the_line(self):
        self.start(ok=3)
        self.wait_for("FEED", "CAPTURE")
        release = Event()
        self.predictions.run_model.side_effect = lambda *a: (release.wait(10), fake_model(*a))[1]
        self.finish()
        release.set()
        first = self.line.cycles[0]
        # Three shots failed: logged, and it went the defective way, never on as good.
        self.assertEqual((first["result"], first["note"], first["route"]), (None, "미판정", "불량함"))
        # The page shows the picture that could not be judged, and why.
        self.assertEqual(first["reason"], "시간 초과")
        self.assertTrue(self.line.frame_path(first["image_url"]).is_file())
        self.assertEqual(self.line.snapshot()["cycles"][0]["reason"], "시간 초과")
        self.assertEqual([e["kind"] for e in self.line.events[:3]], ["판정 실패", "판정 실패", "미판정"])
        # The next board failed the same way: past five recoveries in a row the line stops.
        self.assertEqual(self.line.state, "ERROR")
        self.assertIn("자동 복구를 5번 넘게 연속으로", self.line.message)
        self.assertIsNone(self.line.cycles[-1]["route"])
        logged = (self.root / "runs/line" / self.line.run["id"] / "events.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(logged), len(self.line.events))
        self.assertEqual(self.line.snapshot()["events"][0], self.line.events[-1])      # newest first on the page
        with self.assertRaises(InferenceError):
            self.start(ok=1)

    def test_use_model_puts_other_weights_and_threshold_on_the_line(self):
        import io
        from contextlib import redirect_stdout
        import pcb_line
        from pcb_line_vision import Inspector, verdict_settings
        weights = self.root / "runs/pcb/PCB_REAL_FT/finetune/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"new weights")
        pointer = self.root / ".pcb_lab/PCB_REAL_FT/finetune.json"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(json.dumps({"weights": weights.relative_to(self.root).as_posix()}))
        inspector = Inspector(PredictionService(self.root))
        self.assertEqual(inspector.model()["dataset"], "HRIPCB")        # before: the HRIPCB weights
        old = self.root / ".pcb_lab/line/verdict.json"
        old.parent.mkdir(parents=True, exist_ok=True)
        old.write_text(json.dumps({"model_sha256": "old", "conf": 0.32}))
        args = SimpleNamespace(model="PCB_REAL_FT", conf=0.25, single_conf=None, shots=5, imgsz=960)
        with patch.object(pcb_line, "ROOT", self.root), redirect_stdout(io.StringIO()) as output:
            pcb_line.use_model(args)
        chosen = inspector.model()
        self.assertEqual(chosen["dataset"], "PCB_REAL_FT")
        self.assertEqual(verdict_settings(self.root, chosen),
                         {"conf": 0.25, "single_conf": 0.25, "shots": 5, "imgsz": 960, "tuned": True})
        self.assertEqual(json.loads((old.parent / "verdict.previous.json").read_text())["conf"], 0.32)
        self.assertIn("라인 판정 모델: PCB_REAL_FT · finetune", output.getvalue())
        # Retrained: a new hash. The line keeps to PCB_REAL_FT (its newest weights), not HRIPCB,
        # and the threshold chosen for the old weights no longer holds.
        weights.write_bytes(b"retrained weights, another size")
        retrained = inspector.model()
        self.assertEqual(retrained["dataset"], "PCB_REAL_FT")
        self.assertNotEqual(retrained["sha256"], chosen["sha256"])
        self.assertEqual(verdict_settings(self.root, retrained)["tuned"], False)
        with patch.object(pcb_line, "ROOT", self.root), self.assertRaisesRegex(SystemExit, "없습니다"):
            pcb_line.use_model(SimpleNamespace(model="NOPE", conf=0.25, single_conf=None, shots=5, imgsz=960))

    def test_a_threshold_typed_on_the_page_holds_for_that_run_only(self):
        self.assertEqual(self.line.snapshot()["saved_conf"], 0.25)
        for wrong in (0.01, 1.2, "0.3", True):
            with self.assertRaisesRegex(InferenceError, "0.05~0.95"):
                self.start(ok=1, conf=wrong)
        self.start(ok=1, conf=0.4)
        self.finish()
        self.assertEqual((self.line.run["conf"], self.line.run["conf_source"]), (0.4, "이번 실행에 직접 입력"))
        self.assertEqual(self.line.cycles[0]["inspection"]["settings"]["conf"], 0.4)     # judged with it
        self.start(ok=1)                                                 # nothing typed: the saved value
        self.finish()
        self.assertEqual(self.line.run["conf"], 0.25)
        self.assertNotIn("conf_source", self.line.run)
        self.assertEqual(self.line.cycles[0]["inspection"]["settings"]["conf"], 0.25)

    def test_a_calibration_that_no_longer_fits_is_not_used_for_inspection(self):
        import cv2
        import numpy as np
        from pcb_line_vision import BeltView, Calibration, Inspector
        frame = np.full((1080, 1920, 3), 20, np.uint8)
        cv2.fillPoly(frame, [np.int32([[760, 300], [1160, 310], [1150, 640], [750, 630]])], (40, 120, 50))
        mm = np.float32([(260, 60), (260, -60), (180, -60), (180, 60)])
        fits = Calibration(cv2.getPerspectiveTransform(np.float32([(700, 250), (1200, 250), (1200, 700), (700, 700)]), mm))
        moved = Calibration(cv2.getPerspectiveTransform(np.float32([(100, 900), (400, 880), (380, 1000), (120, 1060)]), mm))
        self.assertTrue(BeltView(frame, fits).agrees(frame))
        self.assertFalse(BeltView(frame, moved).agrees(frame))
        inspector = Inspector(self.predictions)
        model = inspector.model()
        for calibration, used in ((fits, True), (moved, False)):
            message = inspector.inspect([frame] * 2, pcb_id="PCB-0001", model=model, calibration=calibration)
            self.assertEqual((message["settings"]["belt_view"], message["settings"]["calibration_mismatch"]),
                             (used, not used))
            self.assertEqual(message["robot"] is not None, used)
            corners = np.array(message["corners_px"])           # the outline stays on the board either way
            self.assertTrue(np.all(corners[:, 0] > 700) and np.all(corners[:, 0] < 1210))
            self.assertTrue(np.all(corners[:, 1] > 250) and np.all(corners[:, 1] < 690))

    def test_feeding_recovers_from_late_lost_and_passing_boards(self):
        from pcb_line import LineHalt
        from pcb_line_devices import BoardLost, BoardPassed, FeedTimeout
        outcomes, passes = iter([FeedTimeout("보드 없음"), BoardPassed("지나감"), BoardLost("놓침"), None]), []

        def feed():
            outcome = next(outcomes)
            if outcome:
                raise outcome
        self.line.cell = SimpleNamespace(conveyor=SimpleNamespace(feed=feed, pass_on=lambda: passes.append(True)),
                                         devices=[], calibration=None)
        self.line.run = {"id": "20261222-000000-abcdef"}
        self.line._feed({"pcb_id": "PCB-0001"})
        self.assertEqual([e["kind"] for e in self.line.events], ["보드 대기", "보드 지나감", "보드 놓침"])
        self.assertEqual(passes, [True])                                # the passing board was carried out of sight
        self.assertEqual(self.line.recoveries, 2)                       # waiting for a board is no recovery
        self.line.recoveries, outcomes = 5, iter([BoardLost("또 놓침")])
        with self.assertRaisesRegex(LineHalt, "또 놓침"):
            self.line._feed({"pcb_id": "PCB-0002"})

    def test_repeated_pick_failure_halts_until_reset(self):
        with patch.object(Dobot, "failure_rate", 1):
            self.start(ng=3)
            self.finish()
        self.assertEqual(self.line.state, "ERROR")
        self.assertEqual(len(self.line.cycles), 1)
        self.assertEqual({d.state for d in self.line.cell.devices}, {"정지 · 점검 필요"})
        self.assertEqual(self.line.reset()["state"], "IDLE")
        self.start(ng=1)
        self.finish()
        self.assertEqual(self.line.state, "IDLE")

    def test_emergency_stop_interrupts_motion_and_immediate_reset_recovers(self):
        self.start(ng=2, speed=1)
        self.wait_for("DOBOT")
        began = time.perf_counter()
        self.assertEqual(self.line.estop()["state"], "ESTOP")
        self.assertEqual({d.state for d in self.line.cell.devices}, {"비상정지"})
        self.assertEqual(self.line.reset()["state"], "IDLE")
        self.assertLess(time.perf_counter() - began, .5)
        self.assertEqual(self.line.cycles[-1]["error"], "비상정지")
        self.assertIsNone(self.line.cycles[-1]["route"])

    def test_invalid_start_and_fault_requests(self):
        for changed in ({"ok": 0}, {"ok": -1, "ng": 5}, {"ok": 101}, {"ok": 1.5}, {"ok": True}, {"ok": 1, "speed": 3},
                        {"ok": 1, "seed": -1}, {"ok": 1, "model_id": "missing"}):
            with self.assertRaises(InferenceError):
                self.start(**changed)
        with self.assertRaises(InferenceError):
            self.line.inject("pick")

    def test_inspect_endpoint(self):
        server = make_server(0, self.root)
        Thread(target=server.serve_forever, daemon=True).start()
        buffer = io.BytesIO()
        Image.fromarray(render(Boards().image("NG", "ng"), (230, 10, 5), np.random.default_rng(2))).save(buffer, "JPEG")
        url = f"http://127.0.0.1:{server.server_port}/inspect"
        send = lambda body, kind, **h: urlopen(Request(url, data=body, headers={"Content-Type": kind, **h}), timeout=20)
        try:
            with patch.object(server.predictions, "run_model", side_effect=fake_model):
                message = json.load(send(buffer.getvalue(), "image/jpeg"))
                self.assertEqual(message["result"], "NG")
                self.assertIsNone(message["robot"])
                simulated_calibration(np.random.default_rng(1)).save(self.root / ".pcb_lab/line/calibration.json")
                robot = json.load(send(buffer.getvalue(), "image/jpeg"))["robot"]
                self.assertLess(math.dist((robot["x_mm"], robot["y_mm"]), (230, 10)), 3)
                for body, kind, headers, expected in ((b"junk", "image/jpeg", {}, 400), (b"[]", "application/json", {}, 400),
                                                      (b"{}", "application/json", {}, 400), (b"x", "text/plain", {}, 415),
                                                      (buffer.getvalue(), "image/jpeg", {"Origin": "http://evil.test"}, 403)):
                    with self.assertRaises(HTTPError) as error:
                        send(body, kind, **headers)
                    self.assertEqual(error.exception.code, expected)
            log = (self.root / "runs/line/inspections.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(log), 2)
        finally:
            server.shutdown()
            server.server_close()
