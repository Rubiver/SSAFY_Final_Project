"""Persist YOLO evaluation results and serve the local Chart.js dashboard.

Upload inference requires the training environment (Ultralytics/PyTorch).
Run: python pcb_dashboard.py serve
"""
from datetime import datetime, timezone
from functools import partial
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.request import urlopen
from urllib.parse import urlsplit
import argparse
import json
import math
import re
import signal
import sys
import tempfile
import uuid
import socket
import ipaddress
from pcb_inference import PredictionService, InferenceError, MAX_REQUEST_BYTES
from pcb_evaluation_jobs import EvaluationJobs
from pcb_line import LineController

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "pcb_dashboard"
METRICS = ("precision", "recall", "map50", "map50_95")
_servers = {}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _score(value):
    if value is None:
        return None
    result = float(value)
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"평가 지표는 0~1 범위여야 합니다: {value}")
    return result


def _safe_name(name):
    if not re.fullmatch(r"[A-Za-z0-9_+.-]+", name) or name in {".", ".."}:
        raise ValueError(f"잘못된 데이터셋/기록 이름: {name}")
    return name


def save_record(*, dataset, split, weights, overall, classes, evaluation,
                save_dir=None, speed=None, image_count=None, source="ultralytics",
                measured_at=None, record_id=None, root=ROOT):
    """Write one complete evaluation atomically; no shared history file to corrupt."""
    root = Path(root).resolve()
    _safe_name(dataset)
    if split not in {"val", "test"}:
        raise ValueError("split은 val 또는 test여야 합니다.")
    weights = Path(weights).resolve()
    if not weights.is_file():
        raise FileNotFoundError(weights)
    digest = sha256(weights.read_bytes()).hexdigest()
    rows = []
    for entry in classes:
        row = {"id": int(entry["id"]), "name": str(entry["name"]),
               **{key: _score(entry.get(key)) for key in METRICS}}
        for key in ("images", "instances"):
            row[key] = None if entry.get(key) is None else int(entry[key])
        rows.append(row)
    rows.sort(key=lambda row: row["id"])
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("중복된 클래스 ID입니다.")
    # Only compare val/test from the same checkpoint AND evaluation settings.
    identity = {"dataset": dataset, "sha256": digest, "evaluation": evaluation,
                "names": [(r["id"], r["name"]) for r in rows]}
    group_id = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
    try:
        model_path = weights.relative_to(root).as_posix()
    except ValueError:
        model_path = str(weights)
    recorded_at = _now()
    record_id = _safe_name(record_id or uuid.uuid4().hex)
    record = {
        "schema_version": 1, "id": record_id, "group_id": group_id,
        "dataset": dataset, "split": split, "recorded_at": recorded_at,
        "measured_at": measured_at or (recorded_at if source == "ultralytics" else None),
        "source": source, "model": {"path": model_path, "sha256": digest},
        "evaluation": evaluation, "save_dir": str(save_dir) if save_dir else None,
        "overall": {key: _score(overall[key]) for key in METRICS},
        "classes": rows, "image_count": image_count,
        "instance_count": sum(r["instances"] or 0 for r in rows),
        "speed_ms": {k: float(v) for k, v in (speed or {}).items() if v is not None},
    }
    destination = root / "runs" / "pcb" / dataset / "evaluations"
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{record_id}.json"
    # Imported records have a stable ID, so importing again does not duplicate history.
    if target.exists():
        return target
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile("w", dir=destination, suffix=".tmp", delete=False,
                                     encoding="utf-8") as handle:
        temporary = Path(handle.name)
        handle.write(payload)
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


def publish_evaluation(metrics, *, dataset, split, weights, evaluation, image_count=None):
    """Convert actual DetMetrics tensors/NumPy scalars to JSON without rounding."""
    names = metrics.names
    if not isinstance(names, dict):
        names = dict(enumerate(names))
    indices = {int(cls): index for index, cls in enumerate(metrics.box.ap_class_index)}
    counts = getattr(metrics, "nt_per_class", None)
    image_counts = getattr(metrics, "nt_per_image", None)
    classes = []
    for cls, name in names.items():
        cls = int(cls)
        # A class absent from the evaluated split is unavailable, not a made-up zero.
        scores = metrics.box.class_result(indices[cls]) if cls in indices else (None,) * 4
        classes.append({"id": cls, "name": name, **dict(zip(METRICS, scores)),
                        "instances": int(counts[cls]) if counts is not None else None,
                        "images": int(image_counts[cls]) if image_counts is not None else None})
    result = save_record(
        dataset=dataset, split=split, weights=weights, evaluation=evaluation,
        overall=dict(zip(METRICS, (metrics.box.mp, metrics.box.mr, metrics.box.map50, metrics.box.map))),
        classes=classes, save_dir=metrics.save_dir, speed=metrics.speed,
        image_count=image_count,
    )
    print(f"Chart.js 평가 결과 저장: {result}")
    return result


def read_records(root=ROOT):
    records, warnings = [], []
    for path in (Path(root) / "runs" / "pcb").glob("*/evaluations/*.json"):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if record["schema_version"] != 1 or record["split"] not in {"val", "test"}:
                raise ValueError("unsupported record")
            for field in ("id", "group_id", "dataset", "recorded_at", "model", "evaluation", "classes"):
                record[field]
            for key in METRICS:
                _score(record["overall"][key])
            records.append(record)
        except (ValueError, KeyError, TypeError, OSError) as error:
            warnings.append(f"{path.name}: {error}")
    records.sort(key=lambda r: (r["recorded_at"], r["id"]))
    revision = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return {"schema_version": 1, "revision": revision, "records": records, "warnings": warnings}


def _project_id(root):
    return sha256(str(Path(root).resolve()).encode()).hexdigest()[:16]


class DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, *args, root=ROOT, **kwargs):
        self.root = Path(root)
        super().__init__(*args, **kwargs)

    def log_message(self, *args):
        pass

    # Other computers (e.g. the transport team's SO-ARM) may only read, fill (a test) and empty the pallet;
    # starting the line or an emergency stop stays on the laptop itself.
    REMOTE_ROUTES = {"/api/pallet", "/api/pallet/empty", "/api/pallet/fill"}

    def _remote_refused(self, path):
        try:
            local = ipaddress.ip_address(self.client_address[0]).is_loopback
        except ValueError:
            local = False
        if local or path in self.REMOTE_ROUTES:
            return False
        self.send_error(403, "Only /api/pallet, /api/pallet/empty and /api/pallet/fill are served to other computers")
        return True

    def do_GET(self):
        path = urlsplit(self.path).path
        if self._remote_refused(path):
            return
        if path == "/api/pallet":
            self.respond(json.dumps(self.server.line.pallet(), ensure_ascii=False).encode(),
                         "application/json; charset=utf-8")
        elif path == "/api/health":
            payload = {"app": "pcb-chart-dashboard", "project": _project_id(self.root), "api_version": 4}
            self.respond(json.dumps(payload).encode(), "application/json; charset=utf-8")
        elif path == "/api/evaluations":
            self.respond(json.dumps(read_records(self.root), ensure_ascii=False, allow_nan=False).encode(),
                         "application/json; charset=utf-8")
        elif path == "/api/jobs":
            self.respond(json.dumps({"job": self.server.jobs.status(), "models": self.server.predictions.models()}, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        elif path == "/api/uploads":
            self.respond(json.dumps(self.server.predictions.status(), ensure_ascii=False).encode(),
                         "application/json; charset=utf-8")
        elif path == "/api/line":
            self.respond(json.dumps(self.server.line.snapshot(), ensure_ascii=False).encode(),
                         "application/json; charset=utf-8")
        elif path == "/api/line/scene":
            self.respond(json.dumps(self.server.line.scene(), ensure_ascii=False).encode(),
                         "application/json; charset=utf-8")
        elif path == "/line/live.jpg":
            image = self.server.line.live_image()
            if image is None:
                self.send_error(404)
            else:
                self.respond(image, "image/jpeg")
        elif path.startswith(("/uploads/", "/line/frames/")):
            image_path = (self.server.predictions.image_path(path) if path.startswith("/uploads/")
                          else self.server.line.frame_path(path))
            if image_path is None:
                self.send_error(404)
            else:
                self.respond(image_path.read_bytes(), "image/jpeg")
        else:
            allowed = {"/": ("index.html", "text/html; charset=utf-8"),
                       "/index.html": ("index.html", "text/html; charset=utf-8"),
                       "/line": ("line.html", "text/html; charset=utf-8"),
                       "/line.js": ("line.js", "application/javascript; charset=utf-8"),
                       "/cell.js": ("cell.js", "application/javascript; charset=utf-8"),
                       "/line.css": ("line.css", "text/css; charset=utf-8"),
                       "/app.js": ("app.js", "application/javascript; charset=utf-8"),
                       "/upload.js": ("upload.js", "application/javascript; charset=utf-8"),
                       "/live.js": ("live.js", "application/javascript; charset=utf-8"),
                       "/live_filter.js": ("live_filter.js", "application/javascript; charset=utf-8"),
                       "/styles.css": ("styles.css", "text/css; charset=utf-8"),
                       "/vendor/chart.umd.min.js": ("vendor/chart.umd.min.js", "application/javascript"),
                       "/vendor/LICENSE.Chart.js.md": ("vendor/LICENSE.Chart.js.md", "text/plain")}
            asset = allowed.get(path)
            if asset is None or not (ASSETS / asset[0]).is_file():
                self.send_error(404)
                return
            self.respond((ASSETS / asset[0]).read_bytes(), asset[1])

    def do_POST(self):
        route = urlsplit(self.path).path
        if self._remote_refused(route):
            return
        line_commands = {"/api/pallet/empty": lambda payload: self.server.line.empty_pallet(),
                         "/api/pallet/fill": lambda payload: self.server.line.fill_pallet(),
                         "/api/line/start": self.server.line.start,
                         "/api/line/stop": lambda payload: self.server.line.stop(),
                         "/api/line/estop": lambda payload: self.server.line.estop(),
                         "/api/line/reset": lambda payload: self.server.line.reset(),
                         "/api/line/fault": lambda payload: self.server.line.inject(payload.get("kind"))}
        if route not in {"/api/predict", "/api/frame", "/api/evaluate", "/inspect", *line_commands}:
            self.send_error(404)
            return
        try:
            # Read first: closing with unread data resets the connection and loses the answer.
            length = int(self.headers.get("Content-Length", "0"))
            if route in {"/api/pallet/empty", "/api/pallet/fill"} and length == 0:
                origin = self.headers.get("Origin")       # another web page may not empty it
                if origin and origin != "http://" + self.headers.get("Host", ""):
                    raise InferenceError("같은 대시보드 페이지에서 요청하세요.", 403)
                answer = line_commands[route]({})
                self.respond(json.dumps(answer, ensure_ascii=False).encode(),
                             "application/json; charset=utf-8")
                return
            if not 0 < length <= MAX_REQUEST_BYTES:
                raise InferenceError("요청이 비어 있거나 이미지 용량이 너무 큽니다.", 413)
            self.connection.settimeout(60)
            body = self.rfile.read(length)
            origin = self.headers.get("Origin")
            if origin and origin != "http://" + self.headers.get("Host", ""):
                raise InferenceError("같은 대시보드 페이지에서 업로드하세요.", 403)
            content_type = self.headers.get_content_type()
            # Controllers may post the captured file itself; a web page cannot do that cross-origin.
            raw_image = route == "/inspect" and content_type in {"image/jpeg", "image/png"}
            if content_type != "application/json" and not raw_image:
                raise InferenceError("JSON 형식으로 업로드하세요.", 415)
            payload = {"image": body} if raw_image else json.loads(body)
            if not isinstance(payload, dict):
                raise InferenceError("JSON 객체가 필요합니다.")
            if route in {"/api/predict", "/api/frame", "/api/evaluate"} and self.server.line.running():
                # They share one inference lock with the line; waiting for it would halt the line.
                raise InferenceError("분류 라인이 동작 중입니다. 라인을 정지한 뒤 실행하세요.", 409)
            if route in line_commands:
                record = line_commands[route](payload)
            elif route == "/inspect":
                record = self.server.line.inspect_upload(payload)
            elif route == "/api/evaluate":
                record = self.server.jobs.start(payload)
            else:
                record = self.server.predictions.predict(payload, persist=route == "/api/predict")
            self.respond(json.dumps(record, ensure_ascii=False).encode(), "application/json; charset=utf-8")
        except InferenceError as error:
            self.json_error(str(error), error.status)
        except (ValueError, TypeError, TimeoutError):
            self.json_error("업로드 데이터를 읽을 수 없습니다.", 400)
        except Exception as error:
            import traceback
            traceback.print_exc()
            self.json_error("추론에 실패했습니다. 서버 로그와 모델/메모리 상태를 확인하세요.", 500)

    def json_error(self, message, status):
        self.respond(json.dumps({"error": message}, ensure_ascii=False).encode(),
                     "application/json; charset=utf-8", status)

    def respond(self, body, content_type, status=200):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


class LocalDashboardServer(ThreadingHTTPServer):
    # On Windows reuse would let two servers share the port, serving stale code. On Linux it only
    # skips the wait after a shutdown, so the line can be restarted at once.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def make_server(port=8765, root=ROOT, host="127.0.0.1"):
    server = LocalDashboardServer((host, port), partial(DashboardHandler, root=root))
    server.daemon_threads = True
    server.predictions = PredictionService(root)
    server.jobs = EvaluationJobs(server.predictions)
    server.line = LineController(root, server.predictions)
    return server


def start_dashboard(port=8765):
    """Start a non-blocking notebook server, or reuse this project's running server."""
    url = f"http://127.0.0.1:{port}"
    if port in _servers and _servers[port][1].is_alive():
        return url
    try:
        server = make_server(port)
    except OSError as error:
        try:
            with urlopen(url + "/api/health", timeout=2) as response:
                health = json.load(response)
            if health == {"app": "pcb-chart-dashboard", "project": _project_id(ROOT), "api_version": 4}:
                return url
        except (OSError, ValueError):
            pass
        raise RuntimeError(f"포트 {port}를 사용할 수 없습니다. start_dashboard(port={port + 1})로 바꾸세요.") from error
    thread = Thread(target=server.serve_forever, daemon=True, name="pcb-dashboard")
    thread.start()
    _servers[port] = (server, thread)
    return url


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["serve"])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--host", default="127.0.0.1",
                        help="0.0.0.0: 다른 컴퓨터가 /api/pallet, /api/pallet/empty, /api/pallet/fill 을 쓸 수 있음 (그 밖의 API는 이 노트북에서만)")
    parser.add_argument("--ros", action="store_true",
                        help="ROS 2 토픽으로 팔레트 상태 발행 (/pcb_line/pallet_*). 먼저 ROS 2를 source 하세요")
    args = parser.parse_args()
    server = make_server(args.port, host=args.host)
    topics = None
    if args.ros:
        from pcb_line_ros import PalletTopics
        try:
            topics = PalletTopics(server.line).start()
        except RuntimeError as error:
            server.server_close()
            sys.exit(str(error))
    # Closing the terminal must stop the robots too, not only Ctrl+C.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))
    print(f"PCB dashboard: http://127.0.0.1:{server.server_port} (Ctrl+C to stop)", flush=True)
    if args.host != "127.0.0.1":
        print(f"다른 컴퓨터: http://<이 노트북 IP>:{server.server_port}/api/pallet (GET), /api/pallet/empty, /api/pallet/fill (POST)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.line.shutdown()
        if topics:
            topics.close()
        server.server_close()


if __name__ == "__main__":
    main()
