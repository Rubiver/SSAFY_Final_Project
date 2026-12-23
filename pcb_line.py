"""Integrated controller for the PCB sorting line.

wait -> feed/stop -> capture -> judge -> (NG) Dobot to the reject bin
                                      -> (OK) conveyor -> SO-ARM101 -> TurtleBot3

Run:
  python pcb_line.py tune                      # confirm the OK/NG threshold
  python pcb_line.py e2e --ok 10 --ng 10       # unattended cycles and metrics
  python pcb_line.py calibrate markers.csv     # real camera-to-Dobot transform
  python pcb_line.py use-model PCB_REAL_FT --conf 0.25   # judge on the line with other weights
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from datetime import datetime
from pathlib import Path
from threading import Event, RLock, Thread
import argparse
import json
import re
import time
import uuid

from pcb_inference import MAX_IMAGE_BYTES, InferenceError, PredictionService
from pcb_line_vision import (DEFAULT_CONF, DEFAULT_SHOTS, RAW_CONF, BoardNotFound, Calibration, Inspector, annotate, draw_detection, fuse, state_dir,
                             verdict_settings)

ROOT = Path(__file__).resolve().parent
JUDGE_TIMEOUT = 5.0
JUDGE_ATTEMPTS = 3         # shots of one board before it goes the defective way unjudged
MAX_RECOVERIES = 5         # automatic recoveries in a row, without one board judged, before the line stops
MAX_BOARDS = 100
SPEEDS = (1, 5, 20, 1000)
FAULTS = {"timeout": "판정 타임아웃", "pick": "Dobot 흡착 실패", "grip": "SO-ARM101 파지 실패"}
RUNNING = {"PREPARE", "FEED", "CAPTURE", "JUDGE", "DOBOT", "PALLET", "RELEASE", "ARM", "LOAD"}


class EmergencyStop(Exception):
    pass


class OperatorStop(Exception):
    """Stop was pressed while the belt was still waiting for a board."""


class LineHalt(Exception):
    """A retry was not enough: keep the board where it is and call the operator."""


def summarize(cycles):
    """Metrics over finished cycles. Accuracy needs ground truth, so it is simulation only."""
    judged = [c for c in cycles if c["result"]]
    done = [c for c in cycles if c["route"]]
    count = lambda truth, result: sum(c["truth"] == truth and c["result"] == result for c in judged)
    errors = [c["position_error_mm"] for c in cycles if c["position_error_mm"] is not None]
    ratio = lambda a, b: a / b if b else None
    correct = count("OK", "OK") + count("NG", "NG")
    known = sum(c["truth"] is not None for c in judged)
    return {
        "cycles": len(cycles), "ok": sum(c["result"] == "OK" for c in judged),
        "ng": sum(c["result"] == "NG" for c in judged),
        "judge_accuracy": ratio(correct, known),
        "missed_defective": count("NG", "OK"), "false_reject": count("OK", "NG"),
        "handling_success": ratio(len(done), len(cycles)),
        "first_try_success": ratio(sum(not sum(c["retries"].values()) for c in done), len(cycles)),
        "retries": {k: sum(c["retries"][k] for c in cycles) for k in ("judge", "pick", "grip")},
        "cycle_s": ratio(sum(c["cycle_s"] for c in done), len(done)),
        "inference_ms": ratio(sum(c["inspection"]["timing_ms"]["total"] for c in judged), len(judged)),
        "position_error_mm": {"mean": ratio(sum(errors), len(errors)), "max": max(errors, default=None)},
        "defects": dict(Counter(d["class_name"] for c in judged for d in c["inspection"]["defects"])),
    }


class LineController:
    def __init__(self, root, predictions, cell_factory=None, judge_timeout=JUDGE_TIMEOUT):
        self.root = Path(root).resolve()
        self.inspector = Inspector(predictions)
        self.cell_factory = cell_factory or self._simulated_cell
        self.hardware_factory = self._hardware_cell
        self.judge_timeout = judge_timeout
        self.guard = RLock()
        self.estop_event, self.stop_event = Event(), Event()
        self.state, self.message = "IDLE", "시작을 누르면 사이클을 실행합니다."
        self.cell = self.thread = self.run = self.current = None
        self.cycles = []
        self.events, self.recoveries = [], 0       # automatic recoveries, shown on the page and kept on disk
        self.source = None
        self.clock, self.speed = 0.0, 1

    def _simulated_cell(self, **options):
        from pcb_line_sim import BoardSource, SimulatedCell
        if self.source is None:
            self.source = BoardSource(self.root, progress=lambda text: self._set("PREPARE", text))
        return SimulatedCell(self.source, speed=self.speed, **options)

    def _hardware_cell(self, *, ok, ng, seed, wait):
        from pcb_line_devices import HardwareCell
        return HardwareCell(self.root, ok + ng, wait, self.stop_event.is_set)

    def hardware_problem(self):
        """Why the real devices cannot start yet, or None."""
        from pcb_line_devices import HAND_REMOVAL_KEYS, load_config
        try:
            config = load_config(self.root, optional=HAND_REMOVAL_KEYS)
        except InferenceError as error:
            return str(error)
        if (config["dobot"].get("enabled", True) and not config["dobot"].get("pick_mm")
                and not (state_dir(self.root) / "calibration.json").is_file()):
            return "카메라-Dobot 캘리브레이션이 필요합니다."
        return None

    # --- defective-board pallet, handed to the transport (SO-ARM) ------------------------

    def _saved_conf(self):
        """The threshold use-model or tune saved: what the line takes when none is typed."""
        try:
            return float(json.loads((state_dir(self.root) / "verdict.json").read_text(encoding="utf-8"))["conf"])
        except (OSError, ValueError, KeyError, TypeError):
            return DEFAULT_CONF

    def _pallet_file(self):
        return state_dir(self.root) / "pallet.json"

    def pallet(self):
        """How many defective boards lie on the pallet: what GET /api/pallet answers."""
        from pcb_line_devices import CONFIG_NAME
        arm = getattr(self.cell, "dobot", None)
        if arm is not None and hasattr(arm, "pallet_count"):
            count, capacity, enabled = arm.pallet_count, arm.pallet_capacity, bool(arm.config.get("pallet_mm"))
        else:
            try:
                dobot = json.loads((self.root / CONFIG_NAME).read_text(encoding="utf-8"))["dobot"]
            except (OSError, ValueError, KeyError, TypeError):
                dobot = {}
            try:
                count = int(json.loads(self._pallet_file().read_text(encoding="utf-8"))["count"])
            except (OSError, ValueError, KeyError, TypeError):
                count = 0
            capacity, enabled = int(dobot.get("pallet_capacity", 5)), bool(dobot.get("pallet_mm"))
        try:
            updated = datetime.fromtimestamp(self._pallet_file().stat().st_mtime).isoformat(timespec="seconds")
        except OSError:
            updated = None
        # full starts the transport's robot. The fifth board counts while the Dobot is still above the
        # pallet, so full comes only once it is back at rest, and never in an error or while homing.
        state = self.state
        full = enabled and count >= capacity and state not in {"DOBOT", "PREPARE", "ERROR", "ESTOP"}
        return {"enabled": enabled, "count": count, "capacity": capacity, "full": full,
                "waiting": state == "PALLET", "line_state": state, "updated_at": updated}

    def empty_pallet(self):
        """The transport took the stack away (POST /api/pallet/empty): count from zero again."""
        if self.state == "DOBOT":
            raise InferenceError("Dobot이 불량품을 팔레트로 옮기는 중입니다. full이 true가 된 뒤 비우세요.", 409)
        before = self.pallet()["count"]
        arm = getattr(self.cell, "dobot", None)
        if arm is not None and hasattr(arm, "pallet_count"):
            arm.pallet_count = 0                   # the waiting line sees it and goes on
            arm._save_pallet()
        else:
            self._pallet_file().parent.mkdir(parents=True, exist_ok=True)
            self._pallet_file().write_text(json.dumps({"count": 0}), encoding="utf-8")
        print(f"[팔레트] {datetime.now().isoformat(timespec='seconds')} 비움 ({before}장 반출)", flush=True)
        return {**self.pallet(), "emptied": before}

    def fill_pallet(self):
        """Test aid (POST /api/pallet/fill): call the pallet full without stacking five boards, to try
        the wait and the hand-over. A belt waiting for a board stops at once. The real pallet stays empty, so the Dobot cannot run into a stack."""
        if self.state == "DOBOT":
            raise InferenceError("Dobot이 불량품을 팔레트로 옮기는 중입니다. 끝난 뒤 다시 시도하세요.", 409)
        before = self.pallet()
        if not before["enabled"]:
            raise InferenceError("pcb_line_devices.json에 dobot.pallet_mm이 없어 팔레트를 쓰지 않습니다.", 409)
        capacity = before["capacity"]
        arm = getattr(self.cell, "dobot", None)
        if arm is not None and hasattr(arm, "pallet_count"):
            arm.pallet_count = capacity            # a feed pauses at once, any other step ends first
            arm._save_pallet()
        else:
            self._pallet_file().parent.mkdir(parents=True, exist_ok=True)
            self._pallet_file().write_text(json.dumps({"count": capacity}), encoding="utf-8")
        print(f"[팔레트] {datetime.now().isoformat(timespec='seconds')} 시험용 가득 채우기 "
              f"({before['count']} → {capacity}장, 실제 보드 없음)", flush=True)
        return {**self.pallet(), "filled_from": before["count"]}

    def _await_pallet(self, record):
        """A full pallet: keep the belt and the Dobot still until the transport empties it."""
        arm = self.cell.dobot
        if not getattr(arm, "pallet_full", False):
            return
        self._event("팔레트 가득", f"불량 PCB {arm.pallet_count}장이 쌓였습니다.",
                    "SO-ARM이 팔레트를 비울 때까지 기다립니다", record, label="공정")
        self._set("PALLET", f"팔레트 {arm.pallet_count}/{arm.pallet_capacity} · 불량품 반출 대기 "
                            "(반출 후 /pcb_line/pallet_emptied 토픽, POST /api/pallet/empty 또는 '팔레트 비움')")
        while arm.pallet_full:
            if self.stop_event.is_set():
                raise OperatorStop()
            self._wait(0.2)
        self._event("팔레트 비움", "불량품이 반출되었습니다.", "라인을 이어서 진행합니다", record, label="공정")

    # --- operator commands ---------------------------------------------------------------

    def start(self, payload):
        if not isinstance(payload, dict):
            raise InferenceError("JSON 객체가 필요합니다.")
        real = payload.get("mode", "simulation") == "hardware"
        if payload.get("mode", "simulation") not in {"simulation", "hardware"}:
            raise InferenceError("실행 모드를 확인하세요.")
        if real:
            if payload.get("area_clear") is not True:
                raise InferenceError("작업 반경이 비어 있는지 확인하고 체크하세요.")
            problem = self.hardware_problem()
            if problem:
                raise InferenceError(problem, 409)
            # Real robots have one speed, and nobody knows in advance which boards are good.
            payload = {**payload, "speed": 1, "ok": payload.get("count", 10), "ng": 0}
        ok, ng = payload.get("ok", 10), payload.get("ng", 10)
        speed, seed = payload.get("speed", 5), payload.get("seed")
        whole = lambda v: isinstance(v, int) and not isinstance(v, bool)
        if not (whole(ok) and whole(ng) and ok >= 0 and ng >= 0 and 1 <= ok + ng <= MAX_BOARDS):
            raise InferenceError(f"양품과 불량 수량의 합은 1~{MAX_BOARDS}장이어야 합니다.")
        if speed not in SPEEDS or not (seed is None or whole(seed) and 0 <= seed < 2 ** 32):
            raise InferenceError("재생 배속 또는 시드를 확인하세요.")
        with self.guard:
            if self.thread and self.thread.is_alive():
                raise InferenceError("라인이 이미 동작 중입니다.", 409)
            # A single image is done within a second; an evaluation holds the lock for minutes.
            if not self.inspector.predictions.lock.acquire(timeout=1):
                raise InferenceError("모델 평가 또는 추론이 진행 중입니다. 끝난 뒤 시작하세요.", 409)
            self.inspector.predictions.lock.release()
            if self.state in {"ESTOP", "ERROR"}:
                raise InferenceError("원인을 확인하고 복구를 누른 뒤 다시 시작하세요.", 409)
            model = self.inspector.model(payload.get("model_id"))
            settings = verdict_settings(self.root, model)
            conf = payload.get("conf")
            if conf is not None:
                # A threshold typed on the line page holds for this run only; use-model keeps one.
                if type(conf) not in (int, float) or not 0.05 <= conf <= 0.95:
                    raise InferenceError("판정 기준 conf는 0.05~0.95 사이 숫자여야 합니다.")
                settings = {**settings, "conf": round(float(conf), 3), "conf_source": "이번 실행에 직접 입력"}
            seed = int(time.time()) if seed is None else seed
            self.estop_event.clear()
            self.stop_event.clear()
            self.cycles, self.current, self.cell = [], None, None
            self.events, self.recoveries = [], 0
            self.clock, self.speed = 0.0, speed
            self.run = {"id": f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}", "total": ok + ng,
                        "mode": "hardware" if real else "simulation",
                        "speed": speed, "seed": seed, "model": model["label"], **settings}
            self._set("PREPARE", "모델과 보드를 준비하는 중입니다.")
            self.thread = Thread(target=self._loop, args=(model, dict(ok=ok, ng=ng, seed=seed)), daemon=True)
            self.started = time.perf_counter()
            self.thread.start()
        return self.snapshot()

    def running(self):
        return self.state in RUNNING

    def stop(self):
        with self.guard:
            if self.state in RUNNING:
                self.stop_event.set()
                self.message = "현재 사이클을 마치고 정지합니다."
        return self.snapshot()

    def estop(self):
        """Latch immediately; only an explicit reset clears it."""
        self.estop_event.set()
        failed = self._halt_devices()
        with self.guard:
            self.state = "ESTOP"
            self.message = (f"정지 명령이 실패했습니다. 지금 전원을 끄세요: {', '.join(failed)}" if failed else
                            "비상정지: 전 장비를 멈췄습니다. 안전을 확인한 뒤 복구하세요.")
        return self.snapshot()

    def reset(self):
        if self.state in {"ESTOP", "ERROR"} and self.thread:
            # Wait without the guard: the cycle thread needs it to finish.
            self.thread.join(self.judge_timeout)
        with self.guard:
            if self.state in RUNNING:
                raise InferenceError("라인이 동작 중입니다. 먼저 정지하세요.", 409)
            if self.thread and self.thread.is_alive():
                raise InferenceError("아직 정지하는 중입니다. 잠시 후 다시 시도하세요.", 409)
            for device in self._devices():
                try:
                    device.ready()
                except Exception as error:
                    raise InferenceError(f"{device.name} 복구 실패: {error}", 503) from error
            self._close_cell()
            self.estop_event.clear()
            self.state, self.message = "IDLE", "복구했습니다. 벨트 위 보드를 치운 뒤 다시 시작하세요."
        return self.snapshot()

    def inject(self, kind):
        with self.guard:
            if kind not in FAULTS:
                raise InferenceError("지원하지 않는 예외 종류입니다.")
            if self.state not in RUNNING or not getattr(self.cell, "simulated", False):
                raise InferenceError("시뮬레이션 동작 중에만 예외를 넣을 수 있습니다.", 409)
            self.cell.faults.append(kind)
            self.message = f"다음 차례에 {FAULTS[kind]} 예외를 발생시킵니다."
        return self.snapshot()

    # --- cycle ---------------------------------------------------------------------------

    def _set(self, state, message):
        with self.guard:
            if not self.estop_event.is_set():
                self.state, self.message = state, message

    def _devices(self):
        """Devices that are still connected."""
        return self.cell.devices if self.cell and not getattr(self.cell, "closed", False) else []

    def _halt_devices(self):
        """Stop all devices in parallel; one dead device must not delay the others."""
        reason = "비상정지" if self.estop_event.is_set() else "정지 · 점검 필요"
        devices, failed = self._devices(), []

        def halt(device):
            try:
                device.halt(reason)
            except Exception as error:
                device.state = "정지 실패 · 전원을 끄세요"
                failed.append(device.name)
                print(f"{device.name} 정지 실패: {error}", flush=True)
        threads = [Thread(target=halt, args=(d,), daemon=True) for d in devices]
        for thread in threads:
            thread.start()
        limit = time.monotonic() + 2
        for thread, device in zip(threads, devices):
            thread.join(max(0, limit - time.monotonic()))
            if thread.is_alive():
                device.state = "정지 응답 없음 · 전원을 끄세요"
                failed.append(device.name)
        return failed

    def _close_cell(self):
        """Release ports so the maintenance commands can use them."""
        if hasattr(self.cell, "close") and not getattr(self.cell, "closed", False):
            self.cell.closed = True
            self.cell.close()

    def shutdown(self):
        """The server is exiting: a belt or robot must not keep moving without it."""
        if self.thread and self.thread.is_alive():
            self.estop()
            self.thread.join(self.judge_timeout)

    def _wait(self, seconds):
        """Line time passes at the chosen speed; an emergency stop interrupts any wait."""
        if self.run["mode"] == "simulation":
            self.clock += seconds
        else:
            self.clock = time.perf_counter() - self.started
        if self.estop_event.wait(seconds / self.speed):
            raise EmergencyStop()

    def _judge(self, pool, frames, pcb_id, model):
        if self.cell.take_fault("timeout"):
            self._wait(self.judge_timeout)
            raise FutureTimeout()
        began = time.perf_counter()
        try:
            typed = self.run["conf"] if self.run.get("conf_source") else None     # typed on the page
            return pool.submit(self.inspector.inspect, frames, pcb_id=pcb_id, model=model, conf=typed,
                               calibration=self.cell.calibration,
                               lock_timeout=self.judge_timeout).result(self.judge_timeout)
        finally:
            if self.run["mode"] == "simulation":
                self.clock += time.perf_counter() - began
            if self.estop_event.is_set():
                raise EmergencyStop()

    def _event(self, kind, message, action, record=None, label="자동 복구"):
        """Note what went wrong and what the line does about it: on the page and in events.jsonl."""
        entry = {"time": datetime.now().isoformat(timespec="seconds"), "pcb_id": record and record["pcb_id"],
                 "kind": kind, "message": message, "action": action}
        with self.guard:
            self.events = (self.events + [entry])[-50:]
            self.message = f"{label} · {kind}: {action}"
        print(f"[{label}] {entry['time']} {entry['pcb_id'] or ''} {kind}: {message} → {action}", flush=True)
        try:
            with (self._directory() / "events.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def _recover(self, kind, message, action, record):
        """Log and go on, unless recoveries keep piling up with no board judged in between."""
        self.recoveries += 1
        self._event(kind, message, action, record)
        if self.recoveries > MAX_RECOVERIES:
            raise LineHalt(f"자동 복구를 {MAX_RECOVERIES}번 넘게 연속으로 했지만 판정한 보드가 없습니다. "
                           f"마지막 문제: {kind} · {message}")

    def _feed(self, record, settle=False):
        """Bring a board to the stop, recovering from what the camera can get wrong on the way.
        settle: put the board that is already there back at the stop (no motion if it still rests there)."""
        from pcb_line_devices import BoardLost, BoardPassed, FeedPaused, FeedTimeout
        cell = self.cell
        while True:
            if self.stop_event.is_set():
                raise OperatorStop()
            self._set("FEED", f"{record['pcb_id']} {'다시 세우기' if settle else '투입'}")
            try:
                if (cell.conveyor.settle() if settle else cell.conveyor.feed()) is False:
                    raise OperatorStop()
                return
            except FeedPaused:
                self._await_pallet(record)         # filled while the belt was waiting for a board
            except FeedTimeout as error:
                self._event("보드 대기", str(error), "벨트를 다시 돌리며 보드를 계속 기다립니다", record)
            except BoardPassed as error:
                self._recover("보드 지나감", str(error),
                              "판정하지 못한 보드를 카메라 밖으로 보내고 다음 보드를 받습니다 (확인 필요)", record)
                cell.conveyor.pass_on()
            except BoardLost as error:
                self._recover("보드 놓침", str(error), "다시 투입합니다", record)

    def _cycle(self, pool, model, record):
        cell, retries = self.cell, record["retries"]
        self._await_pallet(record)                 # started with a full pallet: the belt stays still
        self._feed(record)
        message = None
        for attempt in range(JUDGE_ATTEMPTS):
            self._set("CAPTURE", "촬영" if not attempt else "다시 촬영")
            frames = cell.camera.burst(self.run["shots"])
            self._set("JUDGE", "YOLO 판정")
            try:
                message = self._judge(pool, frames, record["pcb_id"], model)
                break
            except (FutureTimeout, BoardNotFound, InferenceError) as error:
                if isinstance(error, InferenceError) and error.status not in {422, 429}:
                    raise
                reason = "시간 초과" if isinstance(error, FutureTimeout) else str(error)
                retries["judge"] += 1
                if attempt + 1 < JUDGE_ATTEMPTS:
                    self._recover("판정 실패", reason, "보드가 멈추길 기다렸다가 다시 세우고 다시 찍습니다", record)
                    self._wait(0.5)
                    if hasattr(cell.conveyor, "settle"):
                        self._feed(record, settle=True)    # no motion if the board still rests at the stop
                else:
                    # An unjudged board must never continue as good: it goes the defective way.
                    self._recover("미판정", reason, "양품으로 넘기지 않고 불량 경로로 보냅니다", record)
        if message is None:
            record.update(note="미판정", reason=reason)
            self._write_frame(record, frames[0])   # nothing to box, but it shows what the camera saw
        else:
            record.update(result=message["result"], inspection=message)
            self._save_frame(record, frames[0], message, model)
            self.recoveries = 0                    # a board judged: the line is fine
        with self.guard:
            self.current = record
        verdict = message["result"] if message else "NG"
        if verdict == "NG" and getattr(cell.dobot, "manual", False):
            self._set("DOBOT", "불량 · 작업자가 보드를 치울 때까지 기다립니다")
            cell.dobot.remove("불량")
            record["route"] = "작업자 (불량)"
            return
        if verdict == "NG":
            if hasattr(cell.dobot, "pallet_full"):
                self._await_pallet(record)         # filled since the board was fed
            for attempt in (0, 1):
                self._set("DOBOT", "불량 · Dobot 흡착 분류" if not attempt else "흡착 재시도")
                fixed = getattr(cell.dobot, "fixed_pick", None)
                try:
                    # Look again every time: a failed attempt may have pushed the board. A fixed pick
                    # position needs no coordinates from the camera.
                    target = ({"x_mm": fixed[0], "y_mm": fixed[1], "angle_deg": 0.0} if fixed
                              else cell.camera.locate())
                except BoardNotFound as error:
                    raise LineHalt("흡착할 보드를 카메라 영상에서 찾지 못했습니다. 벨트 위를 확인하세요.") from error
                record["target"] = {key: target[key] for key in ("x_mm", "y_mm", "angle_deg")}
                success = cell.dobot.sort(target["x_mm"], target["y_mm"], target["angle_deg"])
                record["position_error_mm"] = (cell.dobot.last or {}).get("error_mm")
                if success:
                    pallet = getattr(cell.dobot, "config", {}).get("pallet_mm")
                    record["route"] = (f"팔레트 {cell.dobot.pallet_count}/{cell.dobot.pallet_capacity}" if pallet
                                       else "불량함")
                    return                         # a full pallet is waited out after the record is kept
                retries["pick"] += 1 - attempt
            raise LineHalt("Dobot 흡착을 두 번 실패했습니다. 보드 위치를 확인하세요.")
        self._set("RELEASE", "양품 · 컨베이어로 넘김")
        cell.conveyor.release()
        for attempt in (0, 1):
            self._set("ARM", "SO-ARM101 이송" if not attempt else "파지 재시도")
            if cell.arm.transfer():
                break
            if attempt:
                raise LineHalt("SO-ARM101 파지를 두 번 실패했습니다. 끝단 정렬을 확인하세요.")
            retries["grip"] += 1
        self._set("LOAD", "TurtleBot3 적재 확인")
        cell.agv.confirm_load()
        record["route"] = getattr(cell.agv, "destination", "TurtleBot3")

    def _loop(self, model, options):
        pool = ThreadPoolExecutor(max_workers=1)
        final = ("IDLE", "모든 사이클을 완료했습니다.")
        try:
            factory = self.hardware_factory if self.run["mode"] == "hardware" else self.cell_factory
            self.cell = factory(**options, wait=self._wait)
            self._warm_up(model)
            self._wait(0)                            # an emergency stop during loading still counts
            if hasattr(self.cell, "prepare"):
                self._set("PREPARE", "장비를 시작 위치로 옮기는 중입니다. Dobot은 먼저 원점 복귀를 하며 크게 회전합니다.")
                self.cell.prepare()
            number = 0
            while board := self.cell.next_board():
                if self.estop_event.is_set():
                    raise EmergencyStop()
                if self.stop_event.is_set():
                    final = ("IDLE", "작업자가 정지했습니다.")
                    break
                number += 1
                record = {"number": number, "pcb_id": f"PCB-{number:04d}", **board, "result": None,
                          "route": None, "retries": {"judge": 0, "pick": 0, "grip": 0},
                          "cycle_s": 0.0, "position_error_mm": None, "image_url": None, "original_url": None, "target": None,
                          "inspection": None, "error": None, "note": None, "reason": None}
                began = self.clock
                try:
                    self._cycle(pool, model, record)
                except OperatorStop:
                    final = ("IDLE", "작업자가 정지했습니다.")
                    break
                except Exception as error:
                    record["error"] = str(error) or "비상정지"
                    raise
                finally:
                    if self.run["mode"] == "hardware":
                        self.clock = time.perf_counter() - self.started
                    record["cycle_s"] = self.clock - began
                    if record["result"] or record["error"] or record["route"]:   # an unjudged board has a route
                        self._save_cycle(record)
                # The delivery trip and the pallet change are not part of one board's cycle time.
                if hasattr(self.cell.dobot, "pallet_full"):
                    try:
                        self._await_pallet(record)     # the belt stays still until the transport empties it
                    except OperatorStop:
                        final = ("IDLE", "작업자가 정지했습니다. 팔레트를 비운 뒤 다시 시작하세요.")
                        break
                self.cell.agv.deliver_if_full()
        except EmergencyStop:
            final = None
        except LineHalt as error:
            final = ("ERROR", str(error))
        except Exception as error:
            import traceback
            traceback.print_exc()
            final = ("ERROR", str(error) if isinstance(error, (InferenceError, FileNotFoundError, ValueError))
                     else "예상하지 못한 오류입니다. 서버 로그를 확인하세요.")
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            if final is None or self.estop_event.is_set() or final[0] == "ERROR":
                failed = self._halt_devices()
                if failed and final:
                    final = ("ERROR", f"{final[1]} 정지 명령도 실패했으니 전원을 끄세요: {', '.join(failed)}")
            else:
                self._close_cell()
            if final:
                self._set(*final)
            self._save_summary()

    def _warm_up(self, model):
        """Loading the weights takes seconds and must not count as a judgement timeout."""
        from PIL import Image
        with self.inspector.predictions.lock:
            self.inspector.predictions.run_model(Image.new("RGB", (640, 480), "green"), model,
                                                 self.run["conf"], self.run["imgsz"])

    # --- inspection API ------------------------------------------------------------------

    def inspect_upload(self, payload):
        """POST /inspect: judge one camera image for an external controller."""
        import base64
        import binascii
        import numpy as np
        raw = payload.get("image")
        if not isinstance(raw, bytes):
            try:
                raw = base64.b64decode(payload["image_base64"], validate=True)
            except (KeyError, TypeError, ValueError, binascii.Error) as error:
                raise InferenceError("image_base64에 이미지를 넣거나 image/jpeg 본문으로 보내세요.") from error
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise InferenceError("이미지는 12MB 이하여야 합니다.", 413)
        pcb_id = payload.get("pcb_id") or f"API-{uuid.uuid4().hex[:8]}"
        if not isinstance(pcb_id, str) or len(pcb_id) > 64:
            raise InferenceError("pcb_id는 64자 이하 문자열이어야 합니다.")
        conf = payload.get("conf")
        if conf is not None and not (type(conf) in (int, float) and 0.01 <= conf <= 0.99):
            raise InferenceError("conf는 0.01~0.99 범위여야 합니다.")
        frame = np.array(self.inspector.predictions.decode_image(raw))
        path = state_dir(self.root) / "calibration.json"
        message = self.inspector.inspect(
            [frame], pcb_id=pcb_id, conf=conf, model=self.inspector.model(payload.get("model_id")),
            calibration=Calibration.load(path) if path.is_file() else None)
        log = self.root / "runs" / "line" / "inspections.jsonl"
        log.parent.mkdir(parents=True, exist_ok=True)
        with self.guard, log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(message, ensure_ascii=False) + "\n")
        return message

    # --- storage -------------------------------------------------------------------------

    def _directory(self):
        path = self.root / "runs" / "line" / self.run["id"]
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _save_frame(self, record, frame, message, model):
        annotated = annotate(frame, message)
        if self.run["mode"] == "hardware":
            # Simulated pictures stay out of the history of real inspections.
            record["original_url"] = self.inspector.predictions.register(
                frame, annotated, message, model)["original_url"]
        self._write_frame(record, annotated)

    def _write_frame(self, record, picture):
        from PIL import Image
        Image.fromarray(picture).save(self._directory() / f"{record['number']}.jpg", quality=88)
        record["image_url"] = f"/line/frames/{self.run['id']}/{record['number']}.jpg"

    def _save_cycle(self, record):
        with self.guard:
            self.cycles.append(record)
        with (self._directory() / "cycles.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _save_summary(self):
        report = {"run": self.run, "state": self.state, "message": self.message,
                  "simulated": getattr(self.cell, "simulated", None), "summary": summarize(self.cycles)}
        (self._directory() / "summary.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def frame_path(self, url):
        match = re.fullmatch(r"/line/frames/(\d{8}-\d{6}-[0-9a-f]{6})/(\d{1,4})\.jpg", url)
        path = self.root / "runs" / "line" / match[1] / f"{match[2]}.jpg" if match else None
        return path if path and path.is_file() else None

    def scene(self):
        """Positions in the virtual cell for the drawing; state is None until a simulation ran."""
        from pcb_line_sim import layout
        cell = self.cell
        return {"layout": layout(), "running": self.running(), "state": cell.scene() if hasattr(cell, "scene") else None}

    def live_image(self):
        """JPEG of the camera's video with the current detection, or None: the virtual camera, or the
        last frame the real D435i delivered to the line (the page never reads the camera itself)."""
        import io
        from PIL import Image
        cell = self.cell
        if hasattr(cell, "scene"):
            frame, found = cell.camera.live()
            picture = draw_detection(frame, found)
        else:
            camera = getattr(cell, "camera", None)
            frame = getattr(camera, "latest", None)
            if frame is None:
                return None
            from pcb_line_devices import watch_picture
            board, whole = camera.find_board(frame)
            picture = watch_picture(frame, board, whole, camera.config["roi"], camera.config.get("belt_axis"))[..., ::-1]
        image = Image.fromarray(picture)
        if image.width > 960:
            image = image.resize((960, round(960 * image.height / image.width)))
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=80)
        return buffer.getvalue()

    def snapshot(self):
        with self.guard:
            cell = self.cell
            pallet = self.pallet()
            brief = [{k: c.get(k) for k in ("number", "pcb_id", "truth", "source", "result", "route", "retries",
                                            "cycle_s", "position_error_mm", "image_url", "original_url", "error", "note", "reason")}
                     | {"defects": [d["class_name"] for d in (c["inspection"] or {}).get("defects", [])]}
                     for c in self.cycles]
            return {
                "state": self.state, "message": self.message, "running": self.state in RUNNING,
                "simulated": getattr(cell, "simulated", True), "hardware_problem": self.hardware_problem(), "run": self.run, "line_time_s": self.clock,
                "devices": [{"name": d.name, "state": d.state} for d in self._devices()],
                "calibration": cell.calibration.as_dict() if cell and cell.calibration else None,
                "current": self.current, "cycles": brief, "summary": summarize(self.cycles),
                "events": list(reversed(self.events[-20:])), "pallet": pallet, "saved_conf": self._saved_conf(),
            }


# --- command line --------------------------------------------------------------------------

def score_split(inspector, model, split, ok_repeats, seed, sizes):
    """Highest defect confidence per board: {"single": one value per shot, "burst": [fused value]}."""
    import numpy as np
    from pcb_line_sim import BoardSource, photograph_print, random_pose, render_burst
    source, rng = BoardSource(ROOT, split, progress=print), np.random.default_rng(seed)
    boards = [("NG", p.stem) for p in source.defective]
    boards += [("OK", name) for name in sorted(source.golden) for _ in range(ok_repeats)]
    top = lambda shots: max((box["confidence"] for box in fuse(shots)), default=0.0)
    rows = []
    for number, (truth, name) in enumerate(boards, 1):
        board = source.image(truth, name)
        for scene, frames in (("belt", render_burst(board, random_pose(rng), rng, DEFAULT_SHOTS)),
                              ("print", photograph_print(board, rng, DEFAULT_SHOTS))):
            for size in sizes:
                shots = inspector.detect(frames, model, size)[2]
                rows.append({"truth": truth, "scene": scene, "size": size,
                             "single": [top([shot]) for shot in shots], "burst": [top(shots)]})
        if number % 50 == 0:
            print(f"{split}: {number}/{len(boards)}", flush=True)
    return rows


def score_threshold(rows, size, kind, conf):
    """Share of boards judged NG. "single" averages over the shots, so it can be fractional."""
    result, parts = {}, []
    for scene in ("belt", "print"):
        values = {truth: [sum(v >= conf for v in r[kind]) / len(r[kind]) for r in rows
                          if (r["truth"], r["scene"], r["size"]) == (truth, scene, size)] for truth in ("NG", "OK")}
        ng, ok = values["NG"], values["OK"]
        result[scene] = {"ng_caught": round(sum(ng), 1), "ng_total": len(ng),
                         "ok_passed": round(len(ok) - sum(ok), 1), "ok_total": len(ok)}
        parts += [sum(ng) / len(ng), 1 - sum(ok) / len(ok)]
    return {**result, "balanced_accuracy": sum(parts) / len(parts)}


def choose_threshold(rows, size, kind):
    """Lowest threshold that rejects at most 1 % of the good boards: (share of defects caught, conf)."""
    for conf in (round(RAW_CONF + 0.01 * i, 2) for i in range(90)):
        score = score_threshold(rows, size, kind, conf)
        caught, passed, good = (sum(score[scene][key] for scene in ("belt", "print"))
                                for key in ("ng_caught", "ok_passed", "ok_total"))
        if passed >= 0.99 * good:
            return caught, conf
    raise SystemExit("정상 오탐 1% 이하인 기준값이 없습니다.")


def tune(args):
    """Choose input size and thresholds on val, then report test once."""
    inspector = Inspector(PredictionService(ROOT))
    model = inspector.model()
    sizes = (640, 960)                               # 1280 only enlarges the board crop: more false boxes
    rows = score_split(inspector, model, "val", args.ok_repeats, 1, sizes)
    chosen = {size: choose_threshold(rows, size, "burst") for size in sizes}
    for size, (_, conf) in chosen.items():
        print(f"val {size}px conf={conf:.2f}", score_threshold(rows, size, "burst", conf))
    size = max(sizes, key=lambda s: chosen[s][0])
    conf, single = chosen[size][1], choose_threshold(rows, size, "single")[1]
    report = lambda r: {"burst": score_threshold(r, size, "burst", conf),
                        "single": score_threshold(r, size, "single", single)}
    result = {"model_sha256": model["sha256"], "model": model["label"], "conf": conf, "single_conf": single,
              "shots": DEFAULT_SHOTS, "imgsz": size,
              "rule": "같은 자리의 평균 신뢰도가 conf 이상인 결함이 1개라도 있으면 NG (사진 1장이면 single_conf). "
                      "Val 정상 오탐 1% 이하에서 불량을 가장 많이 잡는 값",
              "data": "HRIPCB 실제 결함 사진 + 중앙값으로 합성한 양품, 가상 벨트(belt)와 인쇄물 촬영(print)으로 렌더링",
              "val": report(rows),
              "test": report(score_split(inspector, model, "test", args.ok_repeats, 2, (size,)))}
    path = state_dir(ROOT) / "verdict.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


def e2e(args):
    line = LineController(ROOT, PredictionService(ROOT))
    line.start({"ok": args.ok, "ng": args.ng, "speed": args.speed, "seed": args.seed})
    while line.thread.is_alive():
        line.thread.join(1)
        print(f"\r{line.state:8} {len(line.cycles)}/{line.run['total']}", end="", flush=True)
    print(f"\n{line.state}: {line.message}")
    print(json.dumps(summarize(line.cycles), ensure_ascii=False, indent=2))
    print(f"기록: {line._directory()}")


def calibrate(args):
    """CSV without header: pixel_x, pixel_y, robot_x_mm, robot_y_mm."""
    import csv
    with open(args.points, newline="", encoding="utf-8-sig") as handle:
        rows = [[float(v) for v in row] for row in csv.reader(handle) if row]
    if any(len(row) != 4 for row in rows):
        raise SystemExit("각 줄은 pixel_x,pixel_y,robot_x_mm,robot_y_mm 네 값이어야 합니다.")
    result = Calibration.fit([r[:2] for r in rows], [r[2:] for r in rows])
    path = state_dir(ROOT) / "calibration.json"
    result.save(path)
    print(f"저장: {path}\n마커 {result.points}점 · 재투영 오차 RMSE {result.rmse_mm:.2f} mm (목표 ±3 mm)")
    if result.points == 4:
        print("4점은 항상 오차 0으로 맞으므로, 정확도를 확인하려면 마커를 5점 이상 사용하세요.")


def use_model(args):
    """Judge on the line with given weights and threshold: the line and /inspect use them from now on."""
    inspector = Inspector(PredictionService(ROOT))
    models = inspector.predictions.models()
    if not models:
        raise SystemExit("학습 모델이 없습니다. .pcb_lab/<데이터셋>/finetune.json 이 가리키는 가중치를 확인하세요.")
    if not args.model:
        current = inspector.model()
        print("사용할 수 있는 모델 (* 지금 라인이 쓰는 모델):")
        for m in models:
            print(f" {'*' if m['id'] == current['id'] else ' '} {m['label']:40s} {m['path']}")
        print("\n예: python pcb_line.py use-model PCB_REAL_FT --conf 0.25")
        return
    wanted = args.model.lower()
    found = [m for m in models if wanted in (m["dataset"].lower(), m["id"], m["sha256"][:8], m["label"].lower())
             or m["label"].lower().startswith(wanted)]
    if len(found) != 1:
        names = ", ".join(m["label"] for m in (found or models))
        raise SystemExit(f"'{args.model}'에 맞는 모델이 {'여럿' if found else '없'}습니다: {names}")
    model = found[0]
    for name in ("conf", "single_conf"):
        value = getattr(args, name)
        if value is not None and not 0.01 <= value <= 0.99:
            raise SystemExit(f"--{name.replace('_', '-')}는 0.01~0.99여야 합니다.")
    path = state_dir(ROOT) / "verdict.json"
    if path.is_file():
        path.replace(path.with_name("verdict.previous.json"))     # the old choice, to go back to
    path.parent.mkdir(parents=True, exist_ok=True)
    result = {"model_sha256": model["sha256"], "model": model["label"], "dataset": model["dataset"],
              "stage": model["stage"], "conf": args.conf,
              "single_conf": args.single_conf if args.single_conf is not None else args.conf,
              "shots": args.shots, "imgsz": args.imgsz,
              "rule": f"직접 지정 (pcb_line.py use-model): {args.shots}장 평균 신뢰도가 conf 이상인 결함이 1개라도 있으면 NG",
              "chosen_at": datetime.now().isoformat(timespec="seconds")}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"라인 판정 모델: {model['label']} ({model['path']})\n"
          f"판정 기준: 사진 {args.shots}장 평균 신뢰도 {args.conf} 이상이면 NG (사진 1장 검사 {result['single_conf']}), 입력 {args.imgsz}px\n"
          f"저장: {path} (이전 설정은 verdict.previous.json). 서버를 다시 켜지 않아도 다음 판정부터 적용됩니다.\n"
          f"{model['dataset']}을 다시 학습하면 새 가중치를 따라가지만, 판정 기준은 기본값(0.25)으로 돌아가니 "
          f"그때 이 명령을 다시 실행하세요.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    item = commands.add_parser("tune")
    item.add_argument("--ok-repeats", type=int, default=10, help="양품 보드별 렌더링 횟수")
    item.set_defaults(run=tune)
    item = commands.add_parser("e2e")
    item.add_argument("--ok", type=int, default=10)
    item.add_argument("--ng", type=int, default=10)
    item.add_argument("--speed", type=int, default=1000, choices=SPEEDS)
    item.add_argument("--seed", type=int)
    item.set_defaults(run=e2e)
    item = commands.add_parser("calibrate")
    item.add_argument("points")
    item.set_defaults(run=calibrate)
    item = commands.add_parser("use-model", help="라인이 판정에 쓸 모델과 기준값 지정")
    item.add_argument("model", nargs="?", help="데이터셋 이름(예: PCB_REAL_FT), 모델 id 또는 가중치 해시 앞 8자리. 없으면 목록")
    item.add_argument("--conf", type=float, default=0.25, help="사진 여러 장 평균 신뢰도 기준 (기본 0.25)")
    item.add_argument("--single-conf", type=float, help="사진 1장 검사(/inspect)의 기준. 기본은 --conf와 같음")
    item.add_argument("--shots", type=int, default=5, choices=range(1, 11), metavar="1-10", help="한 보드에 찍는 장수 (기본 5)")
    item.add_argument("--imgsz", type=int, default=960, choices=(640, 960, 1280), help="모델 입력 크기 (기본 960)")
    item.set_defaults(run=use_model)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
