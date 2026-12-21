"""Local image inference and persistent upload history for the PCB dashboard."""
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from urllib.parse import quote
import base64
import binascii
import importlib.util
import io
import json
import math
import re
import tempfile
import uuid
import warnings

MAX_IMAGE_BYTES = 12 * 1024 * 1024
MAX_REQUEST_BYTES = 17 * 1024 * 1024
MAX_PIXELS = 30_000_000


ZOOM_HOLD = 0.03          # live zoom keeps its cut while the board moves less than this share
ZOOM_HOLD_DEG = 2.0       # of its longer side and turns less than this


def steady(hold, board):
    """True if a located board is still where the held cut was taken."""
    side = max(hold["size"])
    return (math.dist(hold["center"], board.center) <= ZOOM_HOLD * side
            and abs(hold["angle"] - board.angle) <= ZOOM_HOLD_DEG
            and all(abs(a - b) <= ZOOM_HOLD * side for a, b in zip(hold["size"], board.size)))


class InferenceError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.status = status


@lru_cache(maxsize=32)
def _fingerprint(path, modified, size):
    return sha256(Path(path).read_bytes()).hexdigest()


class PredictionService:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.lock = Lock()
        self.model = None
        self.model_hash = None

    def models(self):
        items = []
        for record in sorted((self.root / ".pcb_lab").glob("*/*.json")):
            if record.stem not in {"finetune", "quick", "improved"}:
                continue
            dataset = record.parent.name
            if not re.fullmatch(r"[A-Za-z0-9_+.-]+", dataset):
                continue
            try:
                weights = (self.root / json.loads(record.read_text(encoding="utf-8"))["weights"]).resolve()
                if not weights.is_relative_to(self.root / "runs" / "pcb") or weights.suffix != ".pt":
                    continue
                stat = weights.stat()
                digest = _fingerprint(str(weights), stat.st_mtime_ns, stat.st_size)
                key = sha256(f"{dataset}:{record.stem}:{digest}".encode()).hexdigest()[:24]
                items.append({"id": key, "dataset": dataset, "stage": record.stem,
                              "sha256": digest, "path": weights.relative_to(self.root).as_posix(),
                              "modified": stat.st_mtime_ns,
                              "label": f"{dataset} · {record.stem} · {digest[:8]}"})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return sorted(items, key=lambda item: item["modified"], reverse=True)

    def history(self):
        records, errors = [], []
        for path in (self.root / "runs" / "pcb").glob("*/uploads/*/record.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["schema_version"] != 1:
                    raise ValueError("지원하지 않는 기록 형식")
                records.append(record)
            except (OSError, ValueError, KeyError) as error:
                errors.append(f"{path.parent.name}: {error}")
        records.sort(key=lambda r: (r["created_at"], r["id"]))
        revision = sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
        return {"records": records, "revision": revision, "warnings": errors}

    def status(self):
        ready = importlib.util.find_spec("ultralytics") is not None
        return {"models": self.models(), "inference_available": ready,
                "message": "" if ready else "업로드 추론에는 학습용 가상환경으로 서버를 실행하세요: .\\.venv\\Scripts\\python.exe pcb_dashboard.py serve",
                "max_image_bytes": MAX_IMAGE_BYTES, **self.history()}

    def predict(self, payload, *, persist=True):
        if not isinstance(payload, dict):
            raise InferenceError("JSON 객체가 필요합니다.")
        request_id = payload.get("request_id", "")
        if not isinstance(request_id, str) or not re.fullmatch(r"[0-9a-f]{32}", request_id):
            raise InferenceError("올바른 요청 ID가 필요합니다.")
        try:
            conf = float(payload.get("conf", 0.25))
            imgsz = int(payload.get("imgsz", 640))
        except (TypeError, ValueError, OverflowError) as error:
            raise InferenceError("추론 설정을 확인하세요.") from error
        if not math.isfinite(conf) or not 0.01 <= conf <= 0.99 or imgsz not in {640, 960, 1280}:
            raise InferenceError("conf는 0.01~0.99, 입력 크기는 640/960/1280을 사용하세요.")
        model_info = next((item for item in self.models() if item["id"] == payload.get("model_id")), None)
        if model_info is None:
            raise InferenceError("선택한 학습 모델이 없거나 변경되었습니다. 모델 목록을 새로고침하세요.", 409)
        encoded = payload.get("image_base64")
        if not isinstance(encoded, str) or len(encoded) > MAX_REQUEST_BYTES:
            raise InferenceError("이미지 데이터가 없거나 너무 큽니다.", 413)
        try:
            raw = base64.b64decode(encoded, validate=True)
        except (ValueError, binascii.Error) as error:
            raise InferenceError("이미지 인코딩이 올바르지 않습니다.") from error
        if not raw or len(raw) > MAX_IMAGE_BYTES:
            raise InferenceError("이미지는 파일당 12MB 이하여야 합니다.", 413)
        # Live frames only: judge the board cut from the full-resolution frame, as the line does.
        # The page may send back the board of its last answer, to keep the same cut while it holds.
        zoom = payload.get("zoom", False)
        if zoom is not True and zoom is not False and not isinstance(zoom, dict):
            raise InferenceError("zoom은 true, false 또는 직전 응답의 board여야 합니다.")
        hold = self.zoom_hold(zoom) if isinstance(zoom, dict) else None
        zoom = zoom is not False and not persist
        signature = sha256(raw + json.dumps([model_info["id"], conf, imgsz]).encode()).hexdigest()
        destination = self.root / "runs" / "pcb" / model_info["dataset"] / "uploads" / request_id
        if not self.lock.acquire(blocking=False):
            raise InferenceError("다른 이미지 추론이 진행 중입니다. 완료 후 다시 실행하세요.", 429)
        try:
            if persist and (destination / "record.json").exists():
                record = json.loads((destination / "record.json").read_text(encoding="utf-8"))
                if record["request_signature"] != signature:
                    raise InferenceError("같은 요청 ID에 다른 이미지 또는 설정이 사용되었습니다.", 409)
                return record
            image = self.decode_image(raw)
            board = self.board_crop(image, hold) if zoom else None
            result, device = self.run_model(board["image"] if board else image, model_info, conf, imgsz)
            boxes = []
            for box in result.boxes:
                cls = int(box.cls[0].item())
                boxes.append({"class_id": cls, "class_name": result.names[cls],
                              "confidence": float(box.conf[0].item()),
                              "xyxy": [float(v) for v in box.xyxy[0].tolist()]})
            counts = Counter(box["class_name"] for box in boxes)
            filename = str(payload.get("filename", "image"))[:200].replace("\\", "/").rsplit("/", 1)[-1]
            prefix = f"/uploads/{quote(model_info['dataset'], safe='')}/{request_id}"
            record = {
                "schema_version": 1, "id": request_id, "request_signature": signature,
                "created_at": datetime.now(timezone.utc).isoformat(), "filename": filename,
                "dataset": model_info["dataset"], "model": model_info,
                "settings": {"conf": conf, "imgsz": imgsz}, "device": str(device),
                "width": image.width, "height": image.height, "boxes": boxes,
                "detection_count": len(boxes), "class_counts": dict(counts),
                "names": list(result.names.values()),
                "mean_confidence": sum(b["confidence"] for b in boxes) / len(boxes) if boxes else None,
                "speed_ms": {k: float(v) for k, v in result.speed.items()},
                "original_url": prefix + "/original.jpg", "annotated_url": prefix + "/result.jpg",
            }
            if not persist:
                # Live frames must not inflate upload history or fill the disk.
                record.pop("original_url")
                record.pop("annotated_url")
                if zoom:
                    # With a board the boxes are in crop pixels; None means the whole frame was judged.
                    record["zoom"] = board and {k: board[k] for k in ("matrix", "size", "corners_px", "board", "held")}
                return record
            from PIL import Image
            self._store(destination, record, image, Image.fromarray(result.plot()[..., ::-1]))
            return record
        finally:
            self.lock.release()

    @staticmethod
    def _store(destination, record, original, annotated):
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Only a completed directory is visible to the history/API.
        with tempfile.TemporaryDirectory(prefix=".pending-", dir=destination.parent) as temp:
            stage = Path(temp) / destination.name
            stage.mkdir()
            original.save(stage / "original.jpg", quality=95, subsampling=0)
            annotated.save(stage / "result.jpg", quality=95)
            (stage / "record.json").write_text(json.dumps(record, ensure_ascii=False, allow_nan=False), encoding="utf-8")
            stage.replace(destination)

    def register(self, frame, annotated, message, model_info):
        """Add a photo the line has already judged to the upload history, at full resolution."""
        from PIL import Image
        record_id = uuid.uuid4().hex
        boxes = []
        for defect in message["defects"]:
            xs, ys = zip(*defect["polygon_px"])
            boxes.append({"class_id": defect["class_id"], "class_name": defect["class_name"],
                          "confidence": defect["confidence"], "xyxy": [min(xs), min(ys), max(xs), max(ys)]})
        prefix = f"/uploads/{quote(model_info['dataset'], safe='')}/{record_id}"
        record = {
            "schema_version": 1, "id": record_id, "source": "line", "verdict": message["result"],
            "created_at": datetime.now(timezone.utc).isoformat(),
            "filename": f"{message['pcb_id']}_{message['result']}.jpg",
            "dataset": model_info["dataset"], "model": model_info, "settings": message["settings"],
            "device": message["device"], "width": frame.shape[1], "height": frame.shape[0], "boxes": boxes,
            "detection_count": len(boxes), "class_counts": dict(Counter(b["class_name"] for b in boxes)),
            "names": message["class_names"],
            "mean_confidence": sum(b["confidence"] for b in boxes) / len(boxes) if boxes else None,
            "speed_ms": {"inference": message["timing_ms"]["infer"]},
            "original_url": prefix + "/original.jpg", "annotated_url": prefix + "/result.jpg",
        }
        self._store(self.root / "runs" / "pcb" / model_info["dataset"] / "uploads" / record_id, record,
                    Image.fromarray(frame), Image.fromarray(annotated))
        return record

    @staticmethod
    def zoom_hold(value):
        """The board of the previous live answer: {"center": [x, y], "angle": deg, "size": [w, h]}."""
        try:
            numbers = [float(v) for v in (*value["center"], value["angle"], *value["size"])]
        except (KeyError, TypeError, ValueError) as error:
            raise InferenceError("zoom.board 값이 올바르지 않습니다.") from error
        if len(numbers) != 5 or not all(math.isfinite(v) for v in numbers) or min(numbers[3:]) <= 0:
            raise InferenceError("zoom.board 값이 올바르지 않습니다.")
        return {"center": numbers[:2], "angle": numbers[2], "size": numbers[3:]}

    @staticmethod
    def board_crop(image, hold=None):
        """The upright board cut from the frame without scaling, or None if no board is visible.

        Cropping adds no detail, but the model then sees the board at the full resolution of the
        camera and filling its input, as in training, instead of a small board in a shrunken frame.
        Its outline wavers by a few pixels between frames (noise, glare on the edge); while the board
        stays within ZOOM_HOLD of `hold`, the same cut is used again, so the picture and the boxes
        stand still. matrix maps frame pixels to crop pixels (2 x 3 affine).
        """
        import numpy as np
        from PIL import Image
        from pcb_line_vision import Board, BoardNotFound, locate_board
        frame = np.asarray(image)
        try:
            board = locate_board(frame)
        except BoardNotFound:
            return None
        held = bool(hold) and steady(hold, board)
        if held:
            import cv2
            corners = cv2.boxPoints((tuple(hold["center"]), tuple(hold["size"]), hold["angle"]))
            board = Board(tuple(hold["center"]), hold["angle"], tuple(hold["size"]),
                          [[float(x), float(y)] for x, y in corners])
        crop, to_frame = board.crop(frame)
        return {"image": Image.fromarray(crop), "matrix": np.linalg.inv(to_frame)[:2].tolist(),
                "size": [crop.shape[1], crop.shape[0]], "corners_px": board.corners, "held": held,
                "board": {"center": list(board.center), "angle": board.angle, "size": list(board.size)}}

    @staticmethod
    def decode_image(raw):
        from PIL import Image, ImageOps, UnidentifiedImageError
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as source:
                    if source.format not in {"JPEG", "PNG", "WEBP", "BMP"}:
                        raise InferenceError("JPG, PNG, WEBP, BMP 이미지를 선택하세요.")
                    if source.width * source.height > MAX_PIXELS:
                        raise InferenceError("이미지는 3,000만 픽셀 이하여야 합니다.", 413)
                    source.load()
                    return ImageOps.exif_transpose(source).convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
            raise InferenceError("이미지를 읽을 수 없습니다. 손상되지 않은 이미지 파일을 선택하세요.") from error

    def run_model(self, image, model_info, conf, imgsz):
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as error:
            raise InferenceError("학습용 가상환경의 Python으로 서버를 실행하세요.", 503) from error
        if self.model_hash != model_info["sha256"]:
            self.model = YOLO(str(self.root / model_info["path"]))
            self.model_hash = model_info["sha256"]
        device = 0 if torch.cuda.is_available() else "cpu"
        result = self.model.predict(image, conf=conf, imgsz=imgsz, device=device,
                                    verbose=False, save=False)[0]
        return result, device

    def image_path(self, url):
        from urllib.parse import unquote
        match = re.fullmatch(r"/uploads/([^/]+)/([0-9a-f]{32})/(original|result)\.jpg", url)
        if not match:
            return None
        dataset, request_id, kind = match.groups()
        dataset = unquote(dataset)
        if not re.fullmatch(r"[A-Za-z0-9_+.-]+", dataset) or dataset in {".", ".."}:
            return None
        path = self.root / "runs" / "pcb" / dataset / "uploads" / request_id / f"{kind}.jpg"
        return path if path.is_file() and path.resolve().is_relative_to(self.root / "runs" / "pcb") else None
