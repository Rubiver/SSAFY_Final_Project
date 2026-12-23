"""PCB localisation, OK/NG verdict and pixel-to-robot coordinates for the sorting line.

Frame (fixed overhead camera) -> find the board -> deskewed crop -> YOLO -> verdict.
All returned pixel coordinates refer to the original frame.
"""
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import time

from pcb_inference import InferenceError

DEFAULT_CONF = 0.25
DEFAULT_IMGSZ = 960
DEFAULT_SHOTS = 5
RAW_CONF = 0.1             # boxes below this never count, not even as weak evidence
MAX_DRIFT = 0.015          # board movement between shots, as a fraction of its longer side
MIN_BOARD_AREA = 0.02      # fraction of the frame
CHROMA_THRESHOLD = 30      # solder mask is coloured; belt, shadows and glare are grey
BELT_DISTANCE = 70         # RGB distance from the belt's colour below which a pixel is belt, however coloured
CROP_MARGIN = 0.015
_belt = None               # the camera's belt colour, set by the device that sees it


def set_belt_colour(rgb):
    """Pixels this close to rgb are belt, not board. A black belt can look blue to a camera (some
    fabrics reflect infrared), and coloured enough to pass for a board. None: no belt colour."""
    global _belt
    _belt = None if rgb is None else tuple(float(v) for v in rgb)


class BoardNotFound(InferenceError):
    def __init__(self):
        super().__init__("이미지에서 PCB를 찾지 못했습니다. 조명과 카메라 위치를 확인하세요.", 422)


@dataclass
class Board:
    center: tuple          # (x, y) frame pixels
    angle: float           # degrees in [-45, 45), image axes (clockwise positive)
    size: tuple            # (width, height) frame pixels
    corners: list          # four (x, y) frame pixels

    def crop(self, frame, to_plane=None):
        """Return the upright board and the 3x3 matrix mapping crop -> frame.

        to_plane is the BeltView matrix if the board was located in such a view. The crop is cut
        from the original frame in one step, so the small defects are not resampled twice.
        """
        import cv2
        import numpy as np
        pad = CROP_MARGIN * max(self.size)
        width, height = (max(8, round(v + 2 * pad)) for v in self.size)
        to_crop = np.vstack([cv2.getRotationMatrix2D(self.center, self.angle, 1.0), [0, 0, 1]])
        to_crop[:2, 2] += np.array([width / 2, height / 2]) - np.array(self.center)
        if to_plane is not None:
            to_crop = to_crop @ to_plane
        image = cv2.warpPerspective(frame, to_crop, (width, height), flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_REPLICATE)
        return image, np.linalg.inv(to_crop)


def board_mask(frame):
    """Pixels taken for the board (255) in a frame shrunk to at most 960 px, and that scale.

    Coloured, and unlike the belt if its colour is known (set_belt_colour).
    """
    import cv2
    import numpy as np
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
    small = cv2.medianBlur(small, 5)
    red, green, blue = cv2.split(small)
    chroma = cv2.subtract(cv2.max(cv2.max(red, green), blue), cv2.min(cv2.min(red, green), blue))
    mask = chroma > CHROMA_THRESHOLD
    if _belt is not None:
        distance = np.linalg.norm(small.astype(np.float32) - np.array(_belt, np.float32), axis=2)
        mask &= distance > BELT_DISTANCE
    mask = mask.astype(np.uint8) * 255
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), scale


def locate_board(frame):
    """Find the largest coloured region of an RGB frame and fit a rotated rectangle."""
    boards = locate_boards(frame)
    if not boards:
        raise BoardNotFound()
    return boards[0]


def locate_boards(frame, min_area=MIN_BOARD_AREA):
    """Every coloured region of at least min_area (fraction of the frame), largest first."""
    import cv2
    mask, scale = board_mask(frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = [c for c in contours if cv2.contourArea(c) >= min_area * mask.size]
    return [_fit_board(c, scale) for c in sorted(found, key=cv2.contourArea, reverse=True)]


def _fit_board(contour, scale):
    import cv2
    (cx, cy), (w, h), angle = cv2.minAreaRect(contour)
    # minAreaRect may swap the sides; keep the orientation nearest to upright.
    while angle >= 45:
        angle, w, h = angle - 90, h, w
    while angle < -45:
        angle, w, h = angle + 90, h, w
    corners = cv2.boxPoints(((cx, cy), (w, h), angle)) / scale
    return Board((cx / scale, cy / scale), float(angle), (w / scale, h / scale),
                 [[float(x), float(y)] for x, y in corners])


def verdict(defects, conf):
    """Project rule: one defect at or above the confirmed threshold makes the board NG."""
    return "NG" if any(d["confidence"] >= conf for d in defects) else "OK"


def fuse(shots):
    """Average the confidence at each spot over several shots of the same still board.

    Camera noise makes a false box flash in one shot; a real defect shows up again and again. A shot
    without the box counts as 0. This is the same rule as pcb_dashboard/live_filter.js. One shot
    also goes through here, because YOLO26 runs without NMS and may box one defect twice.
    """
    tracks = []
    for number, boxes in enumerate(shots):
        for box in sorted(boxes, key=lambda b: -b["confidence"]):
            track = next((t for t in tracks if same_spot(t[max(t)]["xyxy"], box["xyxy"])), None)
            if track is None:
                tracks.append(track := {})
            track.setdefault(number, box)            # strongest box only: no double evidence
    fused = []
    for track in tracks:
        votes = {}
        for box in track.values():
            votes[box["class_id"]] = votes.get(box["class_id"], 0) + box["confidence"]
        fused.append({"class_id": max(votes, key=votes.get), "xyxy": track[max(track)]["xyxy"],
                      "confidence": sum(votes.values()) / len(shots), "shots": len(track)})
    return sorted(fused, key=lambda b: -b["confidence"])


def same_spot(a, b):
    distance = math.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    return distance <= max(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])


class Calibration:
    """Plane homography from camera pixels to robot XY in millimetres."""

    def __init__(self, matrix, rmse_mm=None, points=0, source="manual", pairs=None):
        import numpy as np
        self.matrix = np.asarray(matrix, dtype=float).reshape(3, 3)
        self.rmse_mm, self.points, self.source = rmse_mm, points, source
        self.pairs = pairs                         # [[pixel_x, pixel_y, robot_x, robot_y], ...] the fit used

    @classmethod
    def fit(cls, pixels, millimetres, source="manual"):
        import cv2
        import numpy as np
        px, mm = np.asarray(pixels, dtype=float), np.asarray(millimetres, dtype=float)
        if px.shape != mm.shape or px.ndim != 2 or px.shape[1] != 2 or len(px) < 4:
            raise ValueError("픽셀과 로봇 좌표가 짝지어진 마커 4점 이상이 필요합니다.")
        if not (np.isfinite(px).all() and np.isfinite(mm).all()):
            raise ValueError("마커 좌표에 숫자가 아닌 값이 있습니다.")
        for points in (px, mm):
            # Every fit needs area: four collinear markers leave the plane undetermined.
            spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
            if spread[1] < 0.02 * spread[0] or spread[0] == 0:
                raise ValueError("마커가 거의 한 직선 위에 있습니다. 넓게 펼쳐 배치하세요.")
        matrix, _ = cv2.findHomography(px, mm, 0)
        if matrix is None:
            raise ValueError("변환 행렬을 계산할 수 없습니다. 마커 위치를 확인하세요.")
        result = cls(matrix, points=len(px), source=source, pairs=np.hstack([px, mm]).tolist())
        error = np.array([result.to_mm(p) for p in px]) - mm
        result.rmse_mm = float(np.sqrt((error ** 2).sum(axis=1).mean()))
        return result

    def to_mm(self, point):
        return tuple(transform(self.matrix, point))

    def as_dict(self):
        data = {"matrix": self.matrix.tolist(), "rmse_mm": self.rmse_mm,
                "points": self.points, "source": self.source}
        if self.pairs:
            data["pairs"] = self.pairs
        return data

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["matrix"], data["rmse_mm"], data["points"], data["source"], data.get("pairs"))


class BeltView:
    """The belt around a board as seen from straight above.

    A camera that looks at the belt from the side sees a board as a trapezoid: the middle of a
    rectangle around it is not the middle of the board. The calibration removes that distortion.
    """
    MARGIN = 1.5                                   # size of the view relative to the board
    MAX_PX = 2000

    def __init__(self, frame, calibration):
        import numpy as np
        corners = np.array([calibration.to_mm(c) for c in locate_board(frame).corners])
        self.middle = corners.mean(axis=0)
        side = self.MARGIN * max(math.dist(corners[i], corners[(i + 1) % 4]) for i in range(4))
        # Keep the orientation of the image, and the pixel density where the image is sharpest.
        to_px = np.linalg.inv(calibration.matrix)
        at = lambda point: transform(to_px, point)
        slope = np.array([np.subtract(at(self.middle + step), at(self.middle - step)) / 2 for step in np.eye(2)]).T
        left, density, right = np.linalg.svd(slope)
        self.scale = min(density[0], self.MAX_PX / side)
        self.turn = left @ right
        self.size = max(8, round(side * self.scale))
        place = np.eye(3)
        place[:2, :2] = self.scale * self.turn
        place[:2, 2] = self.size / 2 - self.scale * self.turn @ self.middle
        self.matrix = place @ calibration.matrix   # frame pixels -> view pixels

    def locate(self, frame):
        import cv2
        return locate_board(cv2.warpPerspective(frame, self.matrix, (self.size, self.size),
                                                flags=cv2.INTER_LINEAR, borderValue=(60, 60, 60)))

    def to_frame(self, point):
        import numpy as np
        return transform(np.linalg.inv(self.matrix), point)

    AGREE = 0.15        # board corners mapped back may be this far (share of the long side) from the image's

    def agrees(self, frame):
        """False if the calibration no longer fits the camera: the board found in the view, mapped
        back, is not where the image itself shows it (the outline collapses or flies off)."""
        plain = locate_board(frame)
        try:
            back = [self.to_frame(c) for c in self.locate(frame).corners]
        except BoardNotFound:
            return False
        limit = self.AGREE * max(plain.size)
        return all(min(math.dist(c, p) for p in plain.corners) <= limit for c in back) and \
            all(min(math.dist(p, c) for c in back) <= limit for p in plain.corners)

    def to_robot(self, board):
        """Board centre and angle in the robot frame."""
        import numpy as np
        x, y = self.middle + self.turn.T @ (np.array(board.center) - self.size / 2) / self.scale
        rad = math.radians(board.angle)
        dx, dy = self.turn.T @ [math.cos(rad), math.sin(rad)]
        return {"x_mm": float(x), "y_mm": float(y), "angle_deg": math.degrees(math.atan2(dy, dx))}


def transform(matrix, point):
    x, y, w = matrix @ [point[0], point[1], 1.0]
    return [float(x / w), float(y / w)]


def locate_on_belt(frame, calibration):
    """Robot coordinates of the board in a frame, plus its centre and corners in frame pixels."""
    view = BeltView(frame, calibration)
    board = view.locate(frame)
    return {**view.to_robot(board), "center_px": view.to_frame(board.center),
            "corners_px": [view.to_frame(c) for c in board.corners]}


def state_dir(root):
    return Path(root) / ".pcb_lab" / "line"


def verdict_settings(root, model):
    """Threshold confirmed by `pcb_line.py tune`, valid only for the weights it was tuned on."""
    try:
        saved = json.loads((state_dir(root) / "verdict.json").read_text(encoding="utf-8"))
        if saved["model_sha256"] == model["sha256"]:
            return {"conf": float(saved["conf"]), "single_conf": float(saved["single_conf"]),
                    "shots": int(saved["shots"]), "imgsz": int(saved["imgsz"]), "tuned": True}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return {"conf": DEFAULT_CONF, "single_conf": DEFAULT_CONF, "shots": DEFAULT_SHOTS,
            "imgsz": DEFAULT_IMGSZ, "tuned": False}


class Inspector:
    """Judge frames with the dashboard's model, sharing its inference lock."""

    def __init__(self, predictions):
        self.predictions = predictions

    def model(self, model_id=None):
        models = self.predictions.models()
        if model_id:
            found = next((m for m in models if m["id"] == model_id), None)
            if found is None:
                raise InferenceError("선택한 학습 모델이 없거나 변경되었습니다. 모델 목록을 새로고침하세요.", 409)
            return found
        if not models:
            raise InferenceError("학습 모델이 없습니다. 먼저 PCB 모델을 학습하세요.", 409)
        # The weights chosen for the line (pcb_line.py use-model or tune) come first; then HRIPCB,
        # which the line samples are drawn from.
        try:
            saved = json.loads((state_dir(self.predictions.root) / "verdict.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            saved = {}
        saved = saved if isinstance(saved, dict) else {}
        # Retraining a dataset changes its weights' hash: keep to the chosen dataset's newest weights
        # rather than falling back to another dataset unnoticed.
        return (next((m for m in models if m["sha256"] == saved.get("model_sha256")), None)
                or next((m for m in models if saved.get("dataset") and m["dataset"] == saved["dataset"]
                         and m["stage"] == saved.get("stage", m["stage"])), None)
                or next((m for m in models if m["dataset"] == "HRIPCB"), models[0]))

    def inspect(self, frames, *, pcb_id, model=None, conf=None, imgsz=None, calibration=None,
                lock_timeout=10.0):
        """Return the /inspect message for shots of one still board (RGB arrays, H x W x 3)."""
        model = model or self.model()
        settings = verdict_settings(self.predictions.root, model)
        if conf is None:
            conf = settings["conf" if len(frames) > 1 else "single_conf"]
        imgsz = settings["imgsz"] if imgsz is None else imgsz
        began = time.perf_counter()
        board, to_frame, shots, names, device, located, view = self.detect(
            frames, model, imgsz, min(conf, RAW_CONF), lock_timeout, calibration)
        in_frame = view.to_frame if view else list
        defects = []
        for box in fuse(shots):
            if box["confidence"] < conf:
                break
            x1, y1, x2, y2 = box.pop("xyxy")
            polygon = [transform(to_frame, point) for point in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
            defects.append({**box, "class_name": names[box["class_id"]], "polygon_px": polygon,
                            "center_px": [sum(p[i] for p in polygon) / 4 for i in (0, 1)]})
        finished = time.perf_counter()
        message = {
            "pcb_id": pcb_id, "result": verdict(defects, conf), "defects": defects,
            "center_px": in_frame(board.center), "angle_deg": board.angle,
            "board_px": list(board.size), "corners_px": [in_frame(c) for c in board.corners], "robot": None,
            "inspected_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "model": model["label"], "device": str(device), "class_names": list(names.values()),
            "settings": {"conf": conf, "imgsz": imgsz, "shots": len(frames),
                         "belt_view": view is not None, "calibration_mismatch": calibration is not None and view is None},
            "timing_ms": {"locate": (located - began) * 1000, "infer": (finished - located) * 1000,
                          "total": (finished - began) * 1000},
        }
        if view is not None:
            message["robot"] = {**view.to_robot(board), "calibration": calibration.source}
        return message

    def detect(self, frames, model, imgsz, conf=RAW_CONF, lock_timeout=10.0, calibration=None):
        """Find the board and return the raw boxes of every shot, in crop pixels.

        With a calibration the board is located in the BeltView, which is returned last.
        """
        from PIL import Image
        view = BeltView(frames[0], calibration) if calibration else None
        if view is not None and not view.agrees(frames[0]):
            # A calibration that no longer fits would warp the board, its outline and the crop the
            # model sees; the board is cut straight from the image instead.
            print("경고: 캘리브레이션이 카메라와 맞지 않아 검사에 쓰지 않았습니다. "
                  "python pcb_line_devices.py calibrate 로 다시 맞추세요.", flush=True)
            view = None
        locate = view.locate if view else locate_board
        board = locate(frames[0])
        for frame in frames[1:]:
            # A moving board would smear the evidence and could pass as good.
            if math.dist(locate(frame).center, board.center) > MAX_DRIFT * max(board.size):
                raise InferenceError("촬영하는 동안 보드가 움직였습니다.", 422)
        cut = [board.crop(frame, view.matrix if view else None) for frame in frames]
        crops, to_frame = [image for image, _ in cut], cut[0][1]
        located = time.perf_counter()
        if not self.predictions.lock.acquire(timeout=lock_timeout):
            raise InferenceError("다른 추론 또는 평가가 진행 중입니다. 완료 후 다시 실행하세요.", 429)
        try:
            results = [self.predictions.run_model(Image.fromarray(crop), model, conf, imgsz)
                       for crop in crops]
        finally:
            self.predictions.lock.release()
        names, device = results[0][0].names, results[0][1]
        shots = [[{"class_id": int(box.cls[0].item()), "confidence": float(box.conf[0].item()),
                   "xyxy": [float(v) for v in box.xyxy[0].tolist()]} for box in result.boxes]
                 for result, _ in results]
        return board, to_frame, shots, names, device, located, view


def annotate(frame, message):
    """Draw the verdict on a copy of the RGB frame."""
    import cv2
    import numpy as np
    image = frame.copy()
    thickness = max(2, round(max(image.shape[:2]) / 700))
    colour = (235, 94, 70) if message["result"] == "NG" else (90, 225, 170)
    cv2.polylines(image, [np.int32(message["corners_px"])], True, colour, thickness, cv2.LINE_AA)
    center = tuple(int(v) for v in message["center_px"])
    cv2.drawMarker(image, center, (255, 255, 255), cv2.MARKER_CROSS, 18 * thickness, thickness + 2)
    cv2.drawMarker(image, center, colour, cv2.MARKER_CROSS, 18 * thickness, thickness)
    for defect in message["defects"]:
        points = np.array(defect["polygon_px"])
        # Defects are tiny, so grow the outline to keep it visible around them.
        points = points + (points - points.mean(axis=0)) * 0.6
        cv2.polylines(image, [np.int32(points)], True, (255, 214, 64), thickness, cv2.LINE_AA)
        text = f"{defect['class_name']} {defect['confidence']:.2f}"
        x, y = int(points[:, 0].min()), int(points[:, 1].min()) - 6
        size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.28 * thickness, 1)
        x = min(max(0, x), image.shape[1] - size[0] - 6)
        y = max(size[1] + 6, y)
        cv2.rectangle(image, (x, y - size[1] - 5), (x + size[0] + 6, y + 5), (24, 43, 59), -1)
        cv2.putText(image, text, (x + 3, y), cv2.FONT_HERSHEY_SIMPLEX, 0.28 * thickness,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return image


def draw_detection(frame, found, full_width=1920):
    """Live picture with the stop line at the centre and the board found in it."""
    import cv2
    import numpy as np
    image = frame.copy()
    height, width = image.shape[:2]
    scale = width / full_width
    cv2.line(image, (width // 2, 0), (width // 2, height), (255, 214, 64), 1, cv2.LINE_AA)
    if found:
        cv2.polylines(image, [np.int32(np.array(found["corners_px"]) * scale)], True, (90, 225, 170), 2, cv2.LINE_AA)
        x, y = (int(v * scale) for v in found["center_px"])
        cv2.drawMarker(image, (x, y), (255, 255, 255), cv2.MARKER_CROSS, 26, 2)
        text = f"X {found['x_mm']:.1f}  Y {found['y_mm']:.1f} mm  {90 - found['angle_deg']:+.1f} deg"
        cv2.rectangle(image, (8, height - 34), (350, height - 8), (24, 43, 59), -1)
        cv2.putText(image, text, (16, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return image
