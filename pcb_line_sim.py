"""Simulated work cell: real dataset boards on a virtual conveyor, camera and robots.

The controller in pcb_line.py only uses the methods of these classes, so each one can be
replaced by a hardware driver with the same methods. Durations, failure rates, board size and
robot poses below are assumptions for the demo, not measurements of the real equipment.

All positions are millimetres in the Dobot base frame: X away from the robot, Y along the belt.
"""
from pathlib import Path
from threading import Lock
import json
import math
import re

import numpy as np

from pcb_line_vision import BoardNotFound, Calibration, locate_board, locate_on_belt, state_dir, transform

FRAME_SIZE = (1920, 1080)          # D435i colour stream
PX_PER_MM = 9.0
CAMERA_XY = (230.0, 0.0)           # belt point under the overhead camera used by `tune`
BOARD_LONG_SIDE_MM = 95.0
BELT_Z, APPROACH_MM = -20.0, 30.0
REJECT_BIN = (10.0, -240.0)        # outside the camera picture
SUCTION_TOLERANCE_MM = 8.0         # beyond this the cup misses the flat centre area
GOLDEN_STACK = 25                  # photos per board used for the median


# --- Dobot Magician geometry -------------------------------------------------------------

REAR_ARM, FOREARM, TOOL_OFFSET = 135.0, 147.0, 59.7
JOINT_LIMITS = ((-135, 135), (0, 85), (-10, 90))      # the real base turned to -91.6 deg for the pallet


def dobot_ik(x, y, z):
    """Joint angles (base, rear arm, forearm) in degrees; ValueError if out of reach."""
    reach = math.hypot(x, y) - TOOL_OFFSET
    distance = math.hypot(reach, z)
    if reach <= 0 or not abs(REAR_ARM - FOREARM) < distance < REAR_ARM + FOREARM:
        raise ValueError(f"Dobot 작업 반경 밖입니다: x={x:.1f}, y={y:.1f}, z={z:.1f}")
    shoulder = math.acos((REAR_ARM ** 2 + distance ** 2 - FOREARM ** 2) / (2 * REAR_ARM * distance))
    rear = math.pi / 2 - (math.atan2(z, reach) + shoulder)
    fore = math.atan2(REAR_ARM * math.cos(rear) - z, reach - REAR_ARM * math.sin(rear))
    joints = tuple(math.degrees(v) for v in (math.atan2(y, x), rear, fore))
    for value, (low, high) in zip(joints, JOINT_LIMITS):
        if not low <= value <= high:
            raise ValueError(f"Dobot 관절 한계 초과: {tuple(round(j, 1) for j in joints)}")
    return joints


def dobot_fk(base, rear, fore):
    base, rear, fore = (math.radians(v) for v in (base, rear, fore))
    reach = REAR_ARM * math.sin(rear) + FOREARM * math.cos(fore) + TOOL_OFFSET
    return (reach * math.cos(base), reach * math.sin(base),
            REAR_ARM * math.cos(rear) - FOREARM * math.sin(fore))


# --- Boards from the dataset -------------------------------------------------------------

def _photos(root):
    """Untilted HRIPCB photos by board number; repeats of a board are pixel aligned."""
    groups = {}
    for path in sorted((Path(root) / "HRIPCB" / "images").rglob("*.jpg")):
        if re.match(r"\d\d_", path.name):
            groups.setdefault(path.name[:2], []).append(path)
    if not groups:
        raise FileNotFoundError("HRIPCB 이미지가 없어 시뮬레이션 샘플을 만들 수 없습니다.")
    return groups


def build_golden(root, progress=lambda text: None):
    """Create one defect-free image per board.

    The dataset has no good boards. Each photo of a board carries defects in different places,
    so the per-pixel median over many photos of the same board removes them.
    """
    import cv2
    output = state_dir(root) / "golden"
    index_path = output / "index.json"
    if index_path.is_file():
        return json.loads(index_path.read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    index = {}
    groups = _photos(root)
    for number, (board, paths) in enumerate(groups.items(), 1):
        progress(f"양품 기준 이미지 생성 {number}/{len(groups)}")
        stack = np.stack([cv2.imread(str(p)) for p in paths[:GOLDEN_STACK]])
        golden = np.empty(stack.shape[1:], np.uint8)
        for top in range(0, len(golden), 128):
            golden[top:top + 128] = np.median(stack[:, top:top + 128], axis=0)
        # Cut away the photo background so only the board lies on the virtual belt.
        corners = np.array(locate_board(golden[..., ::-1]).corners)
        (x0, y0), (x1, y1) = np.maximum(corners.min(axis=0), 0), corners.max(axis=0)
        cv2.imwrite(str(output / f"{board}.png"), golden)
        index[board] = {"file": f"{board}.png", "photos": len(stack),
                        "crop": [int(x0), int(y0), int(x1), int(y1)]}
    index_path.write_text(json.dumps(index, indent=2), encoding="utf-8")
    return index


class BoardSource:
    """Pick good boards from the medians and defective boards from one dataset split."""

    def __init__(self, root, split="test", progress=lambda text: None):
        self.root = Path(root)
        self.golden = build_golden(root, progress)
        self.defective = [p for paths in _photos(root).values() for p in paths if p.parent.name == split]

    def queue(self, ok, ng, rng):
        boards = [("OK", str(rng.choice(sorted(self.golden)))) for _ in range(ok)]
        picks = rng.choice(len(self.defective), size=ng, replace=ng > len(self.defective)) if ng else []
        boards += [("NG", self.defective[i].stem) for i in picks]
        return [boards[i] for i in rng.permutation(len(boards))]

    def image(self, truth, name):
        import cv2
        entry = self.golden[name[:2]]
        path = (state_dir(self.root) / "golden" / entry["file"] if truth == "OK" else
                next(p for p in self.defective if p.stem == name))
        x0, y0, x1, y1 = entry["crop"]
        return cv2.cvtColor(cv2.imread(str(path))[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)


# --- Cell layout (seen from above: Dobot, belt, camera on the far side) --------------------

BELT_X = 230.0                     # middle of the belt, straight in front of the Dobot
BELT_HALF, RAIL_HALF = 72.0, 112.0
BELT_Y = (-205.0, 390.0)           # boards travel towards +Y, left to right in the drawing
BELT_SPEED = 60.0
STOP_DELAY_S = 0.1                 # Wi-Fi and motor: the belt runs on after the stop order
START_Y, END_Y = -155.0, 340.0
CAMERA = (377.0, -22.0, BELT_Z + 180.0)      # beside the belt, 180 mm above it
CAMERA_AIM = (BELT_X, -22.0)       # belt point under the image centre
FOCAL_PX = 1386.0                  # D435i colour: 69 degrees over 1920 px
BASE_HALF = 79.0
CENTER = 0.03                      # the same stop rule as Conveyor in pcb_line_devices.py


class SideCamera:
    """Pinhole camera beside the belt, tilted down towards the point in front of the Dobot."""

    def __init__(self, scale=1.0):
        self.size = tuple(round(v * scale) for v in FRAME_SIZE)
        position, aim = np.array(CAMERA), np.array([*CAMERA_AIM, BELT_Z])
        forward = (aim - position) / math.dist(aim, position)
        right = np.cross(forward, [0, 0, 1])
        right /= np.linalg.norm(right)
        roll = math.radians(0.8)                   # nobody mounts a camera perfectly level
        down = np.cross(forward, right)
        right, down = (math.cos(roll) * right + math.sin(roll) * down, math.cos(roll) * down - math.sin(roll) * right)
        turn = np.array([right, down, forward])
        lens = np.array([[FOCAL_PX * scale, 0, self.size[0] / 2], [0, FOCAL_PX * scale, self.size[1] / 2], [0, 0, 1]])
        self.matrix = lens @ np.column_stack([turn, -turn @ position])

    def plane(self, z=BELT_Z):
        """Robot X, Y at height z -> pixels."""
        return np.column_stack([self.matrix[:, 0], self.matrix[:, 1], self.matrix[:, 2] * z + self.matrix[:, 3]])

    def point(self, x, y, z):
        u, v, w = self.matrix @ [x, y, z, 1.0]
        return int(round(u / w)), int(round(v / w))


class Scene:
    """Pictures of the cell as the side camera sees it, at one image scale."""

    def __init__(self, rng, scale=1.0):
        import cv2
        self.camera, self.scale = SideCamera(scale), scale
        width, height = self.camera.size
        at = lambda *corners: np.array([self.camera.point(*c) for c in corners], np.int32)
        strip = lambda half: at(*((BELT_X + a * half, y, BELT_Z) for a, y in
                                  ((-1, BELT_Y[0]), (1, BELT_Y[0]), (1, BELT_Y[1]), (-1, BELT_Y[1]))))
        image = np.full((height, width, 3), 104, np.uint8)
        base = at(*((x, y, z) for x in (-BASE_HALF, BASE_HALF) for y in (-BASE_HALF, BASE_HALF) for z in (-138, -40)))
        cv2.fillConvexPoly(image, cv2.convexHull(base), (196, 198, 200))
        cv2.fillConvexPoly(image, strip(RAIL_HALF), (132, 134, 136))
        belt = np.zeros((height, width), np.uint8)
        cv2.fillConvexPoly(belt, strip(BELT_HALF), 1)
        texture = 62 + cv2.GaussianBlur(rng.normal(0, 30, (height, width)).astype(np.float32), (0, 0), 3 * scale)
        image[belt > 0] = np.clip(texture, 0, 255).astype(np.uint8)[belt > 0][:, None]
        self.background = image
        self.texture = None, None

    def draw(self, board=None, pose=None, z=BELT_Z, tool=None):
        """board: RGB image, pose: x, y, degrees, tool: position of the suction cup."""
        import cv2
        frame = self.background.astype(np.float32)
        if board is not None:
            if self.texture[0] is not board:
                small = BOARD_LONG_SIDE_MM * 6.5 * self.scale / max(board.shape[:2])
                self.texture = board, cv2.resize(board, None, fx=small, fy=small, interpolation=cv2.INTER_AREA)
            image = self.texture[1]
            h, w = image.shape[:2]
            to_frame = self.camera.plane(z) @ board_to_robot(w, h, pose)
            size = self.camera.size
            mask = cv2.warpPerspective(np.ones((h, w), np.float32), to_frame, size)
            shift = (round(7 * self.scale), round(9 * self.scale))
            shadow = cv2.GaussianBlur(np.roll(mask, shift, axis=(0, 1)), (0, 0), 8 * self.scale)
            placed = cv2.warpPerspective(image, to_frame, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            frame *= ((1 - 0.55 * shadow) * (1 - mask))[..., None]
            frame += placed * mask[..., None]
        if tool is not None:
            self._arm(frame, tool)
        return frame

    def _arm(self, frame, tool):
        import cv2
        points = [self.camera.point(*p) for p in arm_points(*tool)]
        for start, end, grey, width in zip(points, points[1:], (186, 206, 176), (40, 32, 24)):
            cv2.line(frame, start, end, (grey,) * 3, max(1, round(width * self.scale)), cv2.LINE_AA)
        cv2.circle(frame, points[-1], max(2, round(26 * self.scale)), (70, 70, 72), -1, cv2.LINE_AA)


def board_to_robot(width, height, pose):
    """Board image pixels -> robot millimetres."""
    mm, (x, y, degrees) = BOARD_LONG_SIDE_MM / max(width, height), pose
    c, s = mm * math.cos(math.radians(degrees)), mm * math.sin(math.radians(degrees))
    return np.array([[s, c, x - s * width / 2 - c * height / 2], [c, -s, y - c * width / 2 + s * height / 2], [0, 0, 1]])


def arm_points(x, y, z):
    """Shoulder, elbow, wrist and tool of the Dobot in robot millimetres."""
    base, rear, fore = (math.radians(v) for v in dobot_ik(x, y, z))
    elbow = REAR_ARM * math.sin(rear), REAR_ARM * math.cos(rear)
    wrist = elbow[0] + FOREARM * math.cos(fore), elbow[1] - FOREARM * math.sin(fore)
    return [(r * math.cos(base), r * math.sin(base), h)
            for r, h in ((0, 0), elbow, wrist, (wrist[0] + TOOL_OFFSET, wrist[1]))]


def layout():
    """Fixed positions for the drawing on the dashboard."""
    to_belt = np.linalg.inv(SideCamera().plane())
    width, height = FRAME_SIZE
    return {"base_half": BASE_HALF, "belt_x": BELT_X, "belt_half": BELT_HALF, "rail_half": RAIL_HALF, "belt_y": BELT_Y,
            "belt_z": BELT_Z, "camera": CAMERA, "aim": CAMERA_AIM, "bin": REJECT_BIN, "board_mm": BOARD_LONG_SIDE_MM,
            "view": [transform(to_belt, c) for c in ((0, 0), (width, 0), (width, height), (0, height))]}


# --- Overhead scene for the threshold tuning -----------------------------------------------------------------------

def camera_matrix():
    """Robot millimetres -> pixels for a camera mounted slightly crooked above the belt."""
    cx, cy = FRAME_SIZE[0] / 2, FRAME_SIZE[1] / 2
    turn = math.radians(1.2)
    c, s = PX_PER_MM * math.cos(turn), PX_PER_MM * math.sin(turn)
    plane = np.array([[-s, c, 0], [c, s, 0], [4e-5, -3e-5, 1]])
    shift = np.array([[1, 0, -CAMERA_XY[0]], [0, 1, -CAMERA_XY[1]], [0, 0, 1]])
    return np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]]) @ plane @ shift


def project(matrix, point):
    x, y, w = matrix @ [point[0], point[1], 1.0]
    return float(x / w), float(y / w)


def render(board, pose, rng, matrix=None):
    """Photograph a board lying at pose (x_mm, y_mm, degrees) on the belt."""
    return render_burst(board, pose, rng, 1, matrix)[0]


def render_burst(board, pose, rng, count, matrix=None):
    """Several shots of one still scene: only the sensor noise differs."""
    import cv2
    matrix = camera_matrix() if matrix is None else matrix
    width, height = FRAME_SIZE
    scale = BOARD_LONG_SIDE_MM * PX_PER_MM * 1.25 / max(board.shape[:2])
    board = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = board.shape[:2]
    to_frame = matrix @ board_to_robot(w, h, pose)

    belt = np.full((height, width, 3), 62, np.float32)
    belt += cv2.GaussianBlur(rng.normal(0, 30, (height, width, 1)).astype(np.float32), (0, 0), 3)[..., None]
    for edge in (14, height - 14):
        cv2.rectangle(belt, (0, edge - 14), (width, edge + 14), (126, 128, 130), -1)
    mask = cv2.warpPerspective(np.ones((h, w), np.float32), to_frame, (width, height))
    shadow = cv2.GaussianBlur(np.roll(mask, (7, 9), axis=(0, 1)), (0, 0), 8)[..., None]
    placed = cv2.warpPerspective(board.astype(np.float32), to_frame, (width, height),
                                 flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    frame = belt * (1 - 0.55 * shadow) * (1 - mask[..., None]) + placed * mask[..., None]
    frame = cv2.GaussianBlur(frame, (0, 0), 0.6) * rng.uniform(0.88, 1.12)
    return [np.clip(frame + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8) for _ in range(count)]


def photograph_print(board, rng, count):
    """Shots of a small A4 print under a webcam: soft focus, faded colour, glare and more noise.

    Harder than the clean virtual belt, so a threshold tuned on both is not over-optimistic.
    """
    import cv2
    width, height, dots = *FRAME_SIZE, 16                     # 16 dots/mm is about 400 dpi
    scale = min(90 * dots / board.shape[1], 82 * dots / board.shape[0])
    board = cv2.resize(board, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = board.shape[:2]
    paper = np.full((h + 9 * dots, w + 4 * dots, 3), 255, np.uint8)
    paper[2 * dots:2 * dots + h, 2 * dots:2 * dots + w] = board
    paper = cv2.GaussianBlur(paper, (0, 0), 0.07 * dots)                # ink spread
    h, w = paper.shape[:2]
    zoom, turn = rng.uniform(0.7, 0.95) * min(width / w, height / h), math.radians(rng.uniform(-8, 8))
    c, s = zoom * math.cos(turn), zoom * math.sin(turn)
    tilt = np.array([[1, 0, 0], [0, 1, 0], [*rng.uniform(-3e-5, 3e-5, 2), 1]])
    place = np.array([[c, -s, width / 2 - c * w / 2 + s * h / 2], [s, c, height / 2 - s * w / 2 - c * h / 2], [0, 0, 1]])
    image = cv2.warpPerspective(paper, tilt @ place, (width, height), borderValue=(60, 60, 60)).astype(np.float32)
    grey = image.mean(axis=2, keepdims=True)
    image = (grey + (image - grey) * rng.uniform(0.7, 0.95)) * 0.82 + 20
    balance = np.array([rng.uniform(0.94, 1.06), 1, rng.uniform(0.94, 1.06)])
    image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.7, 2.1)) * balance * rng.uniform(0.8, 1.15)
    xx, yy = np.meshgrid(np.linspace(-1, 1, width), np.linspace(-1, 1, height))
    distance = (xx - rng.uniform(-1, 1)) ** 2 + (yy - rng.uniform(-1, 1)) ** 2
    image += (rng.uniform(0, 35) * np.exp(-distance / rng.uniform(0.3, 0.8) ** 2))[..., None]
    noise = rng.uniform(2, 5)
    return [np.clip(image + 1.6 * cv2.GaussianBlur(rng.normal(0, noise, image.shape).astype(np.float32), (0, 0), 0.6),
                    0, 255).astype(np.uint8) for _ in range(count)]


def random_pose(rng):
    return (CAMERA_XY[0] + rng.uniform(-3, 3), CAMERA_XY[1] + rng.uniform(-25, 25), rng.uniform(-10, 10))


def simulated_calibration(rng, noise_px=0.8, matrix=None, center=CAMERA_XY):
    """Repeat the real procedure: touch six markers with the robot and click them in the image."""
    matrix = camera_matrix() if matrix is None else matrix
    markers = [(center[0] + dx, center[1] + dy) for dx in (-45, 45) for dy in (-85, 0, 85)]
    pixels = [np.array(project(matrix, m)) + rng.normal(0, noise_px, 2) for m in markers]
    touched = [np.array(m) + rng.normal(0, 0.3, 2) for m in markers]
    return Calibration.fit(pixels, touched, source="simulation")


# --- Devices -----------------------------------------------------------------------------

class Device:
    """`wait(seconds)` comes from the controller: it scales time and raises on emergency stop."""
    name = ""

    def __init__(self, world):
        self.world, self.state = world, "대기"

    def halt(self, reason):
        self.state = reason

    def ready(self):
        self.state = "대기"


class Conveyor(Device):
    name = "컨베이어"

    def feed(self):
        """Run until the live picture shows the board at the centre, then stop."""
        world = self.world
        self.state = "투입 중"
        step = min(0.2, max(1 / 15, world.speed / 30))       # seconds of line time per picture
        last = None
        while True:
            self._advance(step)
            found = world.camera.look()
            if found:
                offset = found["center_px"][0] / FRAME_SIZE[0] - 0.5
                if abs(offset) <= CENTER or last is not None and last * offset < 0:
                    break
                last = offset
            if world.pose[1] > CAMERA_AIM[1] + BOARD_LONG_SIDE_MM:
                raise BoardNotFound()
        self._advance(STOP_DELAY_S)
        self.state = "정지 · 카메라 확인"
        world.wait(0.4)                  # let the board settle before the exposure

    def _advance(self, seconds):
        x, y, degrees = self.world.pose
        self.world.glide(seconds, lambda part: setattr(
            self.world, "pose", (x, y + BELT_SPEED * seconds * part, degrees)))

    def release(self):
        """Carry a good board to the end stopper."""
        self.state = "배출 중"
        self._advance((END_Y - self.world.pose[1]) / BELT_SPEED)
        self.state = "정지 · 끝단 도착"


class Camera(Device):
    """D435i beside the belt. What it reports is found in the picture, never read from the world."""
    name = "카메라 (D435i)"
    LIVE_SCALE = 0.5

    def __init__(self, world):
        super().__init__(world)
        self.photo, self.video = Scene(world.rng), Scene(world.rng, self.LIVE_SCALE)
        self.noise = np.random.default_rng(0).normal(0, 2, (*self.video.camera.size[::-1], 3)).astype(np.float32)
        self.lock = Lock()               # the video is also drawn for the dashboard

    def _live(self):
        world = self.world
        with self.lock:
            frame = self.video.draw(world.board, world.pose, world.board_z, world.tool)
            self.noise = np.roll(self.noise, 37, axis=1)
            return np.clip(frame + self.noise, 0, 255).astype(np.uint8)

    def _find(self, frame):
        """Board position in a video frame; pixels are those of the full-size picture."""
        scale = self.LIVE_SCALE
        try:
            found = locate_on_belt(frame, Calibration(self.world.calibration.matrix @ np.diag([1 / scale, 1 / scale, 1])))
        except BoardNotFound:
            return None
        return {**found, "center_px": [v / scale for v in found["center_px"]],
                "corners_px": [[v / scale for v in c] for c in found["corners_px"]]}

    def look(self):
        return self._find(self._live())

    def live(self):
        """Current video frame and the detection drawn on it, for the dashboard."""
        frame = self._live()
        # A board in the air is not on the calibrated plane, so its coordinates would be wrong.
        found = None if self.world.held else self._find(frame)
        return frame, found

    def burst(self, count):
        world, rng = self.world, self.world.rng
        self.state = "촬영"
        world.wait(0.1 + count / 30)
        frame = self.photo.draw(world.board, world.pose, world.board_z, world.tool)
        frame = cv2_blur(frame) * rng.uniform(0.88, 1.12)
        frames = [np.clip(frame + rng.normal(0, 2.0, frame.shape), 0, 255).astype(np.uint8) for _ in range(count)]
        self.state = "대기"
        return frames

    def locate(self):
        """Robot coordinates of the board right now, from a fresh full-size picture."""
        return locate_on_belt(self.burst(1)[0], self.world.calibration)


def cv2_blur(frame):
    import cv2
    return cv2.GaussianBlur(frame, (0, 0), 0.6)


class Dobot(Device):
    name = "Dobot Magician"
    failure_rate = 0.04

    def __init__(self, world):
        super().__init__(world)
        self.last = None

    def _line(self, target, seconds):
        start = np.array(self.world.tool)
        self.world.glide(seconds, lambda part: self.world.carry(start + (np.array(target) - start) * part))

    def _swing(self, target, seconds):
        start, end = (np.array(dobot_ik(*p)) for p in (self.world.tool, target))
        self.world.glide(seconds, lambda part: self.world.carry(dobot_fk(*(start + (end - start) * part))))

    def sort(self, x, y, angle):
        """Suck the board at x, y and drop it in the reject bin. False if the pick failed."""
        world, high = self.world, BELT_Z + APPROACH_MM
        above, down, over_bin, bin_ = (x, y, high), (x, y, BELT_Z), (*REJECT_BIN, high), (*REJECT_BIN, BELT_Z)
        joints = [dobot_ik(*point) for point in (above, down, above, over_bin, bin_)]       # refuse before moving
        error = math.dist((x, y), world.pose[:2])
        self.last = {"target_mm": [x, y], "joints_deg": [list(j) for j in joints], "error_mm": error}
        world.target = [x, y]
        self.state = "하강 · 흡착"
        self._swing(above, 1.2)
        self._line(down, 0.6)
        world.suction = True
        world.wait(0.4)
        failed = (world.take_fault("pick") or error > SUCTION_TOLERANCE_MM or world.rng.random() < self.failure_rate)
        world.held = not failed
        self.state = "흡착 실패" if failed else "불량함 이송"
        self._line(above, 0.6)
        self._swing(over_bin, 1.6)
        if failed:
            world.suction, world.target = False, None
            return False
        self._line(bin_, 0.6)
        world.suction = world.held = False
        world.board = world.target = None
        self.state = "복귀"
        self._line(over_bin, 0.6)
        self.state = "대기"
        return True


class SoArm(Device):
    name = "SO-ARM101"
    failure_rate = 0.04

    def transfer(self):
        """Grip the good board at the fixed stopper and place it on the TurtleBot3."""
        self.state = "파지"
        self.world.wait(2.5)
        if self.world.take_fault("grip") or self.world.rng.random() < self.failure_rate:
            self.state = "파지 실패"
            self.world.wait(1.0)
            return False
        self.state = "적재"
        self.world.board = None
        self.world.wait(3.5)
        self.state = "대기"
        return True


class TurtleBot(Device):
    name = "TurtleBot3"
    capacity = 5

    def __init__(self, world):
        super().__init__(world)
        self.loaded, self.trips = 0, 0

    def ready(self):
        self.state = f"적재 {self.loaded}/{self.capacity}"

    def confirm_load(self):
        self.loaded += 1
        self.state = f"적재 {self.loaded}/{self.capacity}"
        self.world.wait(0.3)

    def deliver_if_full(self):
        if self.loaded < self.capacity:
            return
        self.state = "이송 중"
        self.world.wait(8.0)
        self.loaded, self.trips = 0, self.trips + 1
        self.state = f"적재 0/{self.capacity}"


class SimulatedCell:
    """World state shared by the devices, plus the queue of boards to run."""
    simulated = True

    def __init__(self, source, *, ok, ng, seed, wait, speed=1000):
        self.rng = np.random.default_rng(seed)
        self.source, self.wait, self.speed = source, wait, speed
        self.queue = source.queue(ok, ng, self.rng)
        self.faults = []
        self.board = self.pose = self.target = None
        self.tool, self.suction, self.held = (*REJECT_BIN, BELT_Z + APPROACH_MM), False, False
        self.calibration = simulated_calibration(self.rng, matrix=SideCamera().plane(), center=CAMERA_AIM)
        self.conveyor, self.camera, self.dobot = Conveyor(self), Camera(self), Dobot(self)
        self.arm, self.agv = SoArm(self), TurtleBot(self)
        self.devices = [self.conveyor, self.camera, self.dobot, self.arm, self.agv]

    def next_board(self):
        """Place the next board on the belt and return its ground truth, or None at the end."""
        if not self.queue:
            return None
        truth, name = self.queue.pop(0)
        image = self.source.image(truth, name)
        self.pose = (BELT_X + self.rng.uniform(-3, 3), START_Y, self.rng.uniform(-10, 10))
        self.board = image               # last: the dashboard may be drawing at this moment
        return {"truth": truth, "source": name}

    @property
    def board_z(self):
        return self.tool[2] if self.held else BELT_Z

    def glide(self, seconds, place):
        """Move something smoothly: about 20 steps per second of real time."""
        steps = max(1, math.ceil(seconds * 20 / self.speed))
        for step in range(1, steps + 1):
            self.wait(seconds / steps)
            place(step / steps)

    def carry(self, tool):
        """Place the suction cup, and the board hanging on it."""
        if self.held:
            x, y, degrees = self.pose
            self.pose = (x + tool[0] - self.tool[0], y + tool[1] - self.tool[1], degrees)
        self.tool = tuple(float(v) for v in tool)

    def scene(self):
        """Everything the dashboard needs to draw the cell at this moment."""
        board = self.board               # one read: the line thread may take it away meanwhile
        return {"board": None if board is None else
                {"x": self.pose[0], "y": self.pose[1], "deg": self.pose[2], "held": self.held, "z": self.board_z,
                 "ratio": board.shape[0] / board.shape[1]},
                "tool": self.tool, "arm": arm_points(*self.tool), "suction": self.suction, "target": self.target}

    def take_fault(self, kind):
        """Faults requested from the dashboard, each used once."""
        if kind in self.faults:
            self.faults.remove(kind)
            return True
        return False
