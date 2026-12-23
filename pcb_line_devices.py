"""Hardware drivers for the sorting line. Target: Ubuntu 22.04, Python 3.10, ROS 2 Humble.

Each class has the methods of its simulated counterpart in pcb_line_sim.py.

  python pcb_line_devices.py check        # connect and read every device, no motion
  python pcb_line_devices.py snapshot     # save one camera frame
  python pcb_line_devices.py watch        # live view of what the belt stop sees (no motion)
  python pcb_line_devices.py calibrate    # click markers and touch them with the Dobot: camera-to-Dobot transform
  python pcb_line_devices.py lift         # pick the PCB at its centre, raise 50 mm, hold 3 s, put back (moves)
  python pcb_line_devices.py release      # stop the Dobot and turn the suction off
  python pcb_line_devices.py pick-offset  # camera's board centre vs the cup placed by hand: pick_offset_mm
  python pcb_line_devices.py pose         # current Dobot coordinates (for calibration markers)
  python pcb_line_devices.py teach        # record the SO-ARM101 poses by hand
  python pcb_line_devices.py home         # Dobot homing          (moves the robot)
  python pcb_line_devices.py belt|pick|arm --repeat N            (moves the robot)
  python pcb_line_devices.py belt --stop-only     # belt and camera only: stop the board at the centre
  python pcb_line_devices.py belt --stop-only --trace   # ... and print every frame the stop looks at
  python pcb_line_devices.py belt --stop-only --repeat 10 --stop-delay 190   # ... how far a late stop overruns

Protocol sources: Dobot Communication Protocol V1.1.5 (2019-08-05); Feetech STS register table and
packet format from LeRobot v0.4.0 and scservo_sdk. The conveyor motor runs on a Raspberry Pi (pcb_belt_rpi.py). None of this has run on real equipment yet.
"""
from collections import deque
from pathlib import Path
from threading import Event, RLock, Thread
import argparse
import json
import math
import os
import socket
import struct
import tempfile
import time
import uuid

import pcb_belt_rpi as pi
from pcb_belt_rpi import MAX_DATAGRAM, seal, unseal
from pcb_inference import InferenceError
from pcb_line_vision import (CHROMA_THRESHOLD, MIN_BOARD_AREA, BoardNotFound, Calibration, board_mask, locate_board,
                             locate_boards, locate_on_belt, set_belt_colour, state_dir)

ROOT = Path(__file__).resolve().parent
CONFIG_NAME = "pcb_line_devices.json"


class DeviceFault(InferenceError):
    """A device refused, timed out or lost its connection. The controller stops the line."""
    def __init__(self, message):
        super().__init__(message, 503)


class BoardLost(DeviceFault):
    """The camera lost the board while feeding it. Nothing is broken: the line can feed again by itself."""


class BoardPassed(BoardLost):
    """The board went past the stop without being caught: it must be carried out of sight first."""


class FeedTimeout(BoardLost):
    """No board arrived in time; normally there is just none on the belt yet."""


class FeedPaused(DeviceFault):
    """The belt was stopped because the pallet is full. The same feed goes on once it is empty."""


class BeltLapse(DeviceFault):
    """The Pi stopped the belt itself because answers came too late (a Wi-Fi gap)."""
    def __init__(self):
        super().__init__("Wi-Fi 연결이 끊겨 벨트가 스스로 멈췄습니다.")


# --- Configuration -----------------------------------------------------------------------

def _missing(value, path=""):
    if value is None:
        return [path]
    if isinstance(value, dict):
        if value.get("enabled") is False:
            return []
        return [p for k, v in value.items() if not k.startswith("_")
                for p in _missing(v, f"{path}.{k}" if path else k)]
    if isinstance(value, list):
        return [p for i, v in enumerate(value) for p in _missing(v, f"{path}[{i}]")]
    return []


def _camera_setting(value, name):
    if isinstance(value, str) and value.strip().lower() == "auto":
        return "auto"
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0:
        return int(value) if float(value).is_integer() else float(value)
    raise DeviceFault(f'camera.{name}은 "auto" 또는 0보다 큰 숫자여야 합니다.')


def _parse_cli_camera_setting(raw, name):
    text = str(raw).strip()
    if text.lower() == "auto":
        return "auto"
    try:
        value = float(text)
    except ValueError as error:
        raise DeviceFault(f'camera.{name}은 "auto" 또는 0보다 큰 숫자여야 합니다.') from error
    return _camera_setting(value, name)


def _parse_roi(raw, width=None, height=None):
    if raw is None or raw == [] or (isinstance(raw, str) and raw.strip().lower() in {"", "none", "clear", "full"}):
        return []
    if isinstance(raw, str):
        parts = [part.strip() for part in raw.split(",")]
        if len(parts) != 4:
            raise DeviceFault("camera.roi는 빈 목록([]) 또는 [x0, y0, x1, y1] 정수 4개여야 합니다.")
        try:
            x0, y0, x1, y1 = (int(part) for part in parts)
        except ValueError as error:
            raise DeviceFault("camera.roi는 빈 목록([]) 또는 [x0, y0, x1, y1] 정수 4개여야 합니다.") from error
    elif isinstance(raw, (list, tuple)) and len(raw) == 4 and all(type(v) is int for v in raw):
        x0, y0, x1, y1 = raw
    else:
        raise DeviceFault("camera.roi는 빈 목록([]) 또는 [x0, y0, x1, y1] 정수 4개여야 합니다.")
    if x0 < 0 or y0 < 0 or x0 >= x1 or y0 >= y1:
        raise DeviceFault("camera.roi 범위가 올바르지 않습니다. (0 <= x0 < x1 <= width, 0 <= y0 < y1 <= height)")
    if width is not None and x1 > width or height is not None and y1 > height:
        raise DeviceFault("camera.roi 범위가 올바르지 않습니다. (0 <= x0 < x1 <= width, 0 <= y0 < y1 <= height)")
    return [x0, y0, x1, y1]


def load_config(root=ROOT, motion=True, only=None, optional=()):
    """Read the device settings. Motion needs every measured value and an explicit check mark.

    only: the sections one station needs, to try it before the others are measured; the robot
    work area check is then asked only if "dobot" is among them. optional: keys it can do without.
    """
    path = Path(root) / CONFIG_NAME
    if not path.is_file():
        raise DeviceFault(f"{CONFIG_NAME}이 없습니다. pcb_line_devices.example.json을 복사해 값을 채우세요.")
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        for section in ("dobot", "conveyor", "camera", "arm", "agv"):
            config[section]
    except (ValueError, KeyError, TypeError) as error:
        raise DeviceFault(f"{CONFIG_NAME}을 읽을 수 없습니다: {error}") from error
    if not motion:
        return config
    sections = only or ("dobot", "conveyor", "camera", "arm", "agv")
    if config["dobot"].get("pallet_mm"):
        optional = set(optional) | {f"dobot.reject_bin_mm[{i}]" for i in range(3)}      # the pallet replaces it
    missing = [path for path in _missing({key: config[key] for key in sections}) if path not in optional]
    if missing:
        raise DeviceFault(f"{CONFIG_NAME}에서 아직 측정하지 않은 값: {', '.join(missing)}")
    if "dobot" in sections and config["dobot"].get("enabled", True):
        if config.get("workspace_checked") is not True:
            raise DeviceFault(f"좌표와 작업 범위를 실측한 뒤 {CONFIG_NAME}의 workspace_checked를 true로 바꾸세요.")
        dobot = config["dobot"]
        if not dobot["belt_z_mm"] < dobot["travel_z_mm"]:
            raise DeviceFault("dobot.travel_z_mm은 belt_z_mm보다 높아야 합니다.")
    if "camera" in sections:
        if config["camera"]["belt_axis"] not in ("x", "y"):
            raise DeviceFault('camera.belt_axis는 화면에서 보드가 좌우로 움직이면 "x", 위아래로 움직이면 "y"입니다.')
        _camera_setting(config["camera"]["exposure"], "exposure")
        _camera_setting(config["camera"]["white_balance"], "white_balance")
        _parse_roi(config["camera"].get("roi", []), config["camera"].get("width"), config["camera"].get("height"))
    return config


def port_users(port):
    """Other processes that hold the port open, as "name(pid)". Linux only; elsewhere empty.

    exclusive=True cannot stop a program that opened the port before us without a lock, such as
    the Dobot's ROS 2 nodes: it would read our replies and mix its commands with ours.
    """
    proc = Path("/proc")
    if not proc.is_dir():
        return []
    try:
        device = os.path.realpath(port)
    except OSError:
        return []
    users = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if any(os.path.realpath(fd) == device for fd in (entry / "fd").iterdir()):
                name = (entry / "comm").read_text(encoding="utf-8", errors="replace").strip()
                users.append(f"{name}({entry.name})")
        except OSError:
            continue                               # gone, or another user's process
    return sorted(users)


# Without these the conveyor does not carry good boards on: the operator takes them away.
HAND_REMOVAL_KEYS = frozenset({"conveyor.release_mm", "conveyor.speed_mm_s"})


def open_serial(port, baudrate):
    try:
        import serial
    except ImportError as error:
        raise DeviceFault("pyserial이 없습니다. requirements-line-ubuntu.txt를 설치하세요.") from error
    users = port_users(port)
    if users:
        raise DeviceFault(f"다른 프로그램이 {port}를 쓰고 있습니다: {', '.join(users)}. 그 프로그램을 끈 뒤 다시 실행하세요 "
                          "(ROS 노드라면 실행한 launch 터미널에서 Ctrl+C). 함께 쓰면 응답을 빼앗기고 명령이 섞입니다.")
    try:
        # exclusive: a second process on the same port would interleave robot commands.
        return serial.Serial(port, baudrate, timeout=0.3, write_timeout=0.3, exclusive=True)
    except (OSError, ValueError) as error:
        raise DeviceFault(f"시리얼 포트를 열 수 없습니다: {port} ({error})") from error


class Device:
    name = ""

    def __init__(self, wait):
        self.wait, self.state = wait, "대기"

    def halt(self, reason):
        self.state = reason

    def ready(self):
        self.state = "대기"

    def close(self):
        pass


class Disabled(Device):
    """Stands in for a device switched off in the settings; its step always succeeds."""
    destination = "컨베이어 끝단"

    def __init__(self, wait, name):
        super().__init__(wait)
        self.name = name
        self.ready()

    def ready(self):
        self.state = "사용 안 함"

    def transfer(self):
        return True

    def confirm_load(self):
        pass

    deliver_if_full = confirm_load


class Operator(Device):
    """Stands in for a station that is switched off: the operator takes the board away by hand,
    and the camera sees when it is gone. The line then goes on by itself."""
    name = "작업자 (손으로 치우기)"
    manual = True
    last = None

    def __init__(self, wait, camera):
        super().__init__(wait)
        self.camera = camera
        self.ready()

    def ready(self):
        self.state = "대기"

    def remove(self, label):
        """Wait until the camera has seen no board for Conveyor.LOST checks in a row."""
        self.state = f"{label} · 보드를 손으로 치워 주세요"
        gone = 0
        while gone < Conveyor.LOST:
            gone = gone + 1 if not self.camera.board_visible() else 0
            self.wait(0.05)
        self.state = "대기"


# --- How many boards lie on the pallet ---------------------------------------------------

def read_pallet(path, capacity):
    """The saved count; 0 before the first board. An unreadable file counts as a full pallet: the line
    then waits for "pallet emptied" instead of driving the Dobot into boards nobody counted."""
    path = Path(path)
    if not path.is_file():
        return 0
    try:
        count = json.loads(path.read_text(encoding="utf-8"))["count"]
        if type(count) is int and count >= 0:
            return count
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return capacity


def write_pallet(path, count):
    """Replace the file in one step, so a crash or a power cut leaves the old count or the new one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=".pallet-", delete=False, encoding="utf-8") as handle:
        temporary = Path(handle.name)
        handle.write(json.dumps({"count": count}))
        handle.flush()
        os.fsync(handle.fileno())
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


# --- Dobot Magician: arm and suction cup on USB ------------------------------------------

class DobotLink:
    """Frames: AA AA, length, id, ctrl, parameters, checksum. ctrl bit 0 = write, bit 1 = queued."""
    READ, WRITE, QUEUED = 0x00, 0x01, 0x03

    def __init__(self, serial):
        self.serial, self.lock = serial, RLock()

    @staticmethod
    def frame(command, ctrl, params=b""):
        payload = bytes([command, ctrl]) + params
        return b"\xaa\xaa" + bytes([len(payload)]) + payload + bytes([-sum(payload) & 0xFF])

    def _exactly(self, count):
        data = self.serial.read(count)
        if len(data) != count:
            raise DeviceFault("Dobot이 응답하지 않습니다. 전원과 USB 연결, 그리고 같은 포트를 쓰는 다른 프로그램"
                              "(DobotStudio, DobotLab, ROS 드라이버 등)이 꺼져 있는지 확인하세요.")
        return data

    def call(self, command, ctrl=READ, params=b""):
        """Send one frame and return the reply parameters. The lock covers one exchange only,
        so an emergency stop from another thread waits for a single reply at most.

        A read or setting without a reply is sent once more; a queued command never is, because
        a lost reply does not mean a lost command and the robot would make the move twice.
        """
        try:
            return self._call(command, ctrl, params)
        except DeviceFault as error:
            if ctrl == self.QUEUED or "응답하지" not in str(error):
                raise
            return self._call(command, ctrl, params)

    def _call(self, command, ctrl, params):
        with self.lock:
            try:
                self.serial.reset_input_buffer()
                self.serial.write(self.frame(command, ctrl, params))
                for _ in range(64):
                    if self._exactly(1) != b"\xaa":
                        continue
                    if self._exactly(1) != b"\xaa":
                        continue
                    length = self._exactly(1)[0]
                    payload = self._exactly(length)
                    if self._exactly(1)[0] != -sum(payload) & 0xFF:
                        raise DeviceFault("Dobot 응답의 체크섬이 맞지 않습니다.")
                    if payload[:1] == bytes([command]):
                        return payload[2:]
            except OSError as error:               # includes serial.SerialException
                raise DeviceFault(f"Dobot 통신 오류: {error}") from error
            raise DeviceFault("Dobot 응답을 해석할 수 없습니다.")

    def queue(self, command, params):
        return int.from_bytes(self.call(command, self.QUEUED, params)[:8], "little")

    def pose(self):
        """x, y, z, r in millimetres and degrees, then the four joint angles."""
        return struct.unpack("<8f", self.call(10)[:32])

    def alarms(self):
        data = self.call(20)
        return [i * 8 + bit for i, byte in enumerate(data) for bit in range(8) if byte >> bit & 1]

    def clear_alarms(self):
        self.call(21, self.WRITE)

    def start_queue(self):
        self.call(245, self.WRITE)                 # drop anything left from an earlier session
        self.call(240, self.WRITE)

    def force_stop(self):
        self.call(242, self.WRITE)
        self.call(245, self.WRITE)

    def queue_index(self):
        return int.from_bytes(self.call(246)[:8], "little")

    def suction(self, on):
        self.call(62, self.WRITE, bytes([1, bool(on)]))

    def use_suction_cup(self):
        """Make every pose and target the tip of the suction cup, not the end of the forearm.

        The cup sits TOOL_OFFSET mm beyond the forearm. A Dobot without this setting reports the
        forearm's end: then a straight move keeps that point on its line while the cup swings off
        it (4 mm of X over 60 mm of Y), and the reach checks disagree with the robot.
        """
        from pcb_line_sim import TOOL_OFFSET
        self.call(60, self.WRITE, struct.pack("<3f", TOOL_OFFSET, 0.0, 0.0))


def open_dobot(port):
    """Connect to the Dobot with coordinates at the suction cup tip."""
    link = DobotLink(open_serial(port, 115200))
    time.sleep(0.3)                                # let the USB serial settle after opening
    try:
        link.use_suction_cup()
    except DeviceFault:
        link.serial.close()
        raise
    return link


class DobotArm(Device):
    """Dobot Magician over its serial protocol.

    dobot.lock_x_mm (optional): the camera stands just beyond this X, so no target lies beyond it and
    every move is a straight line (MOVL); between points on this side a straight line stays on this
    side, while a joint move (MOVJ) bulges X by up to about 8 mm.

    dobot.pick_offset_mm (optional, [dx, dy] or [dx, dy, dz]): added to the board centre the camera
    gives and to belt_z_mm when picking; measured with the pick-offset command.
    dobot.rest_mm (optional): where the arm goes after laying a board on the pallet, before the belt
    runs again; without it, where the arm stood when the line started (home).

    dobot.pick_mm (optional, [x, y, z]): the conveyor stops every board at the same place, so pick
    there and ignore the camera's coordinates: one straight move (MoveL) from home down onto the
    board, 50 mm straight up, then across. No calibration is needed for it.

    dobot.pallet_mm (optional): defective boards are stacked there instead of the reject bin; it is the
    cup tip touching the empty pallet. pallet_thickness_mm per board, pallet_capacity boards at most.
    """
    name = "Dobot Magician"
    JOINT_MOVE, LINEAR_MOVE = 1, 2
    ARRIVED_MM = 1.5
    HOMING_S = 60.0
    LOCK_SLACK_MM = 0.5                            # rounding allowed on a locked X
    CARRY_MM = 50.0                                # a held board crosses this high above the belt
    RELEASE_GAP_MM = 1.0                           # a board is let go this far above the stack

    def __init__(self, link, config, wait, board_visible, pallet_path=None, before_pick=lambda: None):
        """board_visible: whether the board is still on the belt after a pick. before_pick: called while
        the arm is still out of the camera's view, to note what lies on the belt."""
        super().__init__(wait)
        self.link, self.config, self.board_visible, self.before_pick = link, config, board_visible, before_pick
        self.lock_x = config.get("lock_x_mm")
        self.offset = [float(v) for v in (list(config.get("pick_offset_mm") or []) + [0, 0, 0])[:3]]
        self.rest = tuple(config["rest_mm"]) if config.get("rest_mm") else None
        self.fixed_pick = tuple(float(v) for v in config["pick_mm"]) if config.get("pick_mm") else None
        self.halted = False
        self.last = None
        self.pallet_path = pallet_path
        self.pallet_count = read_pallet(pallet_path, self.pallet_capacity) if pallet_path else 0

    @property
    def pallet_capacity(self):
        return int(self.config.get("pallet_capacity", 5))

    @property
    def pallet_full(self):
        return bool(self.config.get("pallet_mm")) and self.pallet_count >= self.pallet_capacity

    def _save_pallet(self):
        if self.pallet_path:
            write_pallet(self.pallet_path, self.pallet_count)

    def _check(self, x, y, z, box=True):
        """Joint angles for a target, or DeviceFault. box False skips limits_mm, not the X rule."""
        if self.lock_x is not None and x > self.lock_x + self.LOCK_SLACK_MM:
            raise DeviceFault(f"카메라 쪽 X 한계({self.lock_x:.1f} mm)를 넘는 x={x:.1f} 목표로는 갈 수 없습니다.")
        for axis, value in zip("xyz", (x, y, z) if box else ()):
            low, high = self.config["limits_mm"][axis]
            if not low <= value <= high:
                raise DeviceFault(f"Dobot 허용 범위를 벗어난 목표입니다: {axis}={value:.1f} "
                                  f"(dobot.limits_mm.{axis} 허용 {low}~{high} mm)")
        from pcb_line_sim import dobot_ik
        try:
            return dobot_ik(x, y, z)
        except ValueError as error:
            raise DeviceFault(str(error)) from error

    def _move(self, x, y, z, mode, box=True):
        self._check(x, y, z, box=box)
        if self.lock_x is not None:
            mode = self.LINEAR_MOVE                # a straight line keeps X; a joint move would not
        self._travel(x, y, z, mode)

    def _travel(self, x, y, z, mode):
        """Send one checked move and wait until the arm is there."""
        with self.link.lock:
            if self.halted:
                raise DeviceFault("정지 상태에서는 Dobot을 움직일 수 없습니다.")
            index = self.link.queue(84, struct.pack("<B4f", mode, x, y, z, 0.0))
        limit = time.monotonic() + self.config["move_timeout_s"]
        while True:
            self.wait(0.03)
            alarms = self.link.alarms()
            if alarms:
                raise DeviceFault(f"Dobot 알람 발생: 코드 {', '.join(f'0x{a:02X}' for a in alarms)}")
            # The index alone is not trusted: it restarts when the queue is cleared.
            if self.link.queue_index() >= index and math.dist(self.link.pose()[:3], (x, y, z)) < self.ARRIVED_MM:
                return
            if time.monotonic() > limit:
                raise DeviceFault("Dobot이 제시간에 목표에 도착하지 못했습니다.")

    def _retreat(self):
        """Rise straight up first, then cross to the bin, which is outside the camera view."""
        x, y, z = self.link.pose()[:3]
        bin_x, bin_y, _ = self.config["reject_bin_mm"]
        travel = self.config["travel_z_mm"]
        if z < travel - self.ARRIVED_MM:
            self._move(x, y, travel, self.LINEAR_MOVE)
        self._move(bin_x, bin_y, travel, self.JOINT_MOVE)

    def home(self):
        """Homing before a run: the base angle is only right after it, and so is every coordinate.

        An arm left low (an emergency stop at the belt or the pallet) rises straight up first, so that
        the big turn does not sweep boards away. The base angle may be wrong here, which turns X and Y
        but not a vertical move; so the X limit and limits_mm are not asked, only the joints.
        """
        self._no_alarms()
        self._open_queue()
        x, y, z = self.link.pose()[:3]
        travel = self.config["travel_z_mm"]
        if z < travel - self.ARRIVED_MM:
            from pcb_line_sim import dobot_ik
            try:
                for i in range(21):
                    dobot_ik(x, y, z + (travel - z) * i / 20)
            except ValueError as error:
                raise DeviceFault(f"원점 복귀 전에 팔을 z={z:.0f}에서 {travel:.0f} mm까지 수직으로 올릴 수 없습니다({error}). "
                                  "팔을 손으로 들어 올린 뒤 다시 시작하세요.") from error
            self.state = "상승"
            self._travel(x, y, travel, self.LINEAR_MOVE)
        self.homing()

    def homing(self):
        """Dobot's own homing: a big turn. Returns when the arm stands still."""
        self.state = "원점 복귀"
        with self.link.lock:
            if self.halted:
                raise DeviceFault("정지 상태에서는 Dobot을 움직일 수 없습니다.")
            index = self.link.queue(31, bytes(4))
        limit, before = time.monotonic() + self.HOMING_S, None
        while True:
            self.wait(0.2)
            alarms = self.link.alarms()
            if alarms:
                raise DeviceFault(f"원점 복귀 중 Dobot 알람 발생: 코드 {', '.join(f'0x{a:02X}' for a in alarms)}")
            now = self.link.pose()[:3]
            if self.link.queue_index() >= index and before and math.dist(now, before) < 0.5:
                break
            if time.monotonic() > limit:
                raise DeviceFault(f"원점 복귀가 {self.HOMING_S:.0f}초 안에 끝나지 않았습니다.")
            before = now
        self.state = "대기"

    def _no_alarms(self):
        alarms = self.link.alarms()
        if alarms:
            raise DeviceFault(f"Dobot 알람이 남아 있습니다: {alarms}. 원인을 확인하고 복구한 뒤 시작하세요.")

    def start(self):
        """Ready the motion queue at the configured speed, without moving."""
        self._no_alarms()
        if self.lock_x is not None:
            x = self.link.pose()[0]
            if x > self.lock_x + self.ARRIVED_MM:
                raise DeviceFault(f"Dobot이 x={x:.1f} mm로 카메라 쪽 X 한계({self.lock_x:.1f} mm)를 넘어 있어 움직이지 않았습니다. "
                                  "python pcb_line_devices.py home 으로 원점 복귀한 뒤 다시 실행하세요 "
                                  "(원점 복귀 뒤에도 x가 다르면 pose 값으로 dobot.lock_x_mm를 고치세요).")
            if abs(x - self.lock_x) <= self.ARRIVED_MM:
                self.lock_x = x                    # on the line after homing: not even a millimetre along X
        if self.rest is None:
            self.rest = tuple(self.link.pose()[:3])    # home, normally: back here before the belt runs
        self._open_queue()

    def _open_queue(self):
        ratio = float(self.config["speed_percent"])
        self.link.call(83, self.link.WRITE, struct.pack("<2f", ratio, ratio))
        # Arcs have their own speed: 2 mm/s per percent (40 mm/s at 20 %), the same in acceleration.
        arc = max(10.0, 2 * ratio)
        self.link.call(100, self.link.WRITE, struct.pack("<4f", arc, arc, arc, arc))
        self.link.start_queue()

    def _arc(self, through, to):
        """Circular move (Dobot ARC, "MoveC") from here through one point to another. With X locked all
        three points share that X, so the whole arc stays on it."""
        for point in (through, to):
            self._check(*point)
        with self.link.lock:
            if self.halted:
                raise DeviceFault("정지 상태에서는 Dobot을 움직일 수 없습니다.")
            index = self.link.queue(101, struct.pack("<8f", *through, 0.0, *to, 0.0))
        limit = time.monotonic() + self.config["move_timeout_s"]
        while True:
            self.wait(0.03)
            alarms = self.link.alarms()
            if alarms:
                raise DeviceFault(f"Dobot 알람 발생: 코드 {', '.join(f'0x{a:02X}' for a in alarms)}")
            if self.link.queue_index() >= index and math.dist(self.link.pose()[:3], to) < self.ARRIVED_MM:
                return
            if time.monotonic() > limit:
                raise DeviceFault("Dobot이 제시간에 원호 이동을 끝내지 못했습니다.")

    @staticmethod
    def arc_points(x, y, belt, travel, side):
        """Quarter circle onto (x, y, belt) that ends moving straight down, so the cup does not push the
        board: centre at the pick height, radius travel - belt, starting beside the board along Y (side
        +1 or -1) at travel height. Returns (start, through, end)."""
        radius = travel - belt
        centre = y + side * radius
        start = (x, centre, belt + radius)
        through = (x, centre - side * radius * math.sqrt(0.5), belt + radius * math.sqrt(0.5))
        return start, through, (x, y, belt)

    def prepare(self):
        self.start()
        if not self.config.get("pallet_mm"):
            self._retreat()                        # the pallet needs no waiting place: the arm stays put

    def lift(self, x, y, height_mm=50.0, hold_s=3.0, put_back=True, arc=False):
        """Pick the board at x, y, raise it height_mm straight up, hold it hold_s, then put it back
        where it was (or drop it there with put_back False). Every point is checked before moving.

        arc: come down onto the board along a quarter circle (MoveC) instead of straight down; it
        starts beside the board along Y, on the side the arm comes from, and ends moving straight down.
        """
        travel = self.config["travel_z_mm"]
        seen = (x, y)
        x, y, belt = self.fixed_pick or self.pick_point(x, y)    # the line's fixed pick place, if set
        top = belt + height_mm
        here = self.link.pose()[:3]
        points = [(x, y, travel), (x, y, belt), (x, y, top)]
        if arc:
            if not travel - belt >= 10:
                raise DeviceFault("원호로 내려가려면 travel_z_mm이 belt_z_mm보다 10 mm 이상 높아야 합니다.")
            curve = self.arc_points(x, y, belt, travel, 1 if here[1] >= y else -1)
            points += list(curve)
        for point in points:
            self._check(*point)
        self.last = {"target_mm": [x, y], "seen_mm": list(seen), "error_mm": None}
        if here[2] < travel - self.ARRIVED_MM:
            self.state = "상승"
            self._move(*here[:2], travel, self.LINEAR_MOVE)    # never sweep across the belt low
        if arc:
            self.state = "원호 시작점으로 이동"
            self._move(*curve[0], self.JOINT_MOVE)
            self.state = "원호로 하강 · 흡착"
            self._arc(curve[1], curve[2])
        else:
            self.state = "보드 위로 이동"
            self._move(x, y, travel, self.JOINT_MOVE)
            self.state = "하강 · 흡착"
            self._move(x, y, belt, self.LINEAR_MOVE)
        self.last["error_mm"] = math.dist(self.link.pose()[:2], (x, y))
        self.link.suction(True)
        self.wait(self.config["suction_wait_s"])
        self.state = f"{height_mm:.0f} mm 상승"
        self._move(x, y, top, self.LINEAR_MOVE)
        self.state = f"흡착 유지 {hold_s:g}초"
        self.wait(hold_s)
        if put_back:
            self.state = "내려놓기"
            self._move(x, y, belt, self.LINEAR_MOVE)
        self.link.suction(False)
        self.wait(self.config["suction_wait_s"])
        if put_back:
            self._move(x, y, max(travel, top), self.LINEAR_MOVE)
        self.state = "대기"

    def _inside(self, point):
        """True if a point lies within limits_mm (and the other checks)."""
        try:
            self._check(*point)
            return True
        except DeviceFault:
            return False

    def _line_ok(self, start, end, steps=40, box=None):
        """True if every point of the straight line passes the limits, the X rule and the joints.
        A line from outside limits_mm (home lies above it) is held to the X rule and the joints only,
        and so is one with box False (the way back to the rest pose)."""
        if box is None:
            box = self._inside(start)
        for i in range(steps + 1):
            try:
                self._check(*(a + (b - a) * i / steps for a, b in zip(start, end)), box=box)
            except DeviceFault:
                return False
        return True

    def _route(self, start, end, box=None):
        """Straight legs from start to end that the arm can follow all the way, as a list of points.

        A straight line between two far points can pass so close to the base that the rear arm would
        have to lean past its limit halfway (belt to pallet at 50 mm up does). Then go round: one
        waypoint at the larger of the two radii, between their two directions, or as many as it takes.
        """
        if self._line_ok(start, end, box=box):
            return [end]
        radius = max(math.hypot(*start[:2]), math.hypot(*end[:2]))
        first, last = math.atan2(start[1], start[0]), math.atan2(end[1], end[0])
        for share in (0.5, 0.35, 0.65, 0.2, 0.8):
            turn = first + (last - first) * share
            waypoint = (radius * math.cos(turn), radius * math.sin(turn), max(start[2], end[2]))
            if self._line_ok(start, waypoint, box=box) and self._line_ok(waypoint, end, box=box):
                return [waypoint, end]
        route = self._route_round(start, end, radius, first, last, box)
        if route:
            return route
        raise DeviceFault(f"({start[0]:.0f}, {start[1]:.0f}, {start[2]:.0f})에서 ({end[0]:.0f}, {end[1]:.0f}, {end[2]:.0f})까지 "
                          "Dobot이 따라갈 수 있는 경로가 없습니다. 팔레트 위치, 돌아갈 위치(rest_mm 또는 시작 자세)나 "
                          "travel_z_mm을 확인하세요.")

    def _route_round(self, start, end, radius, first, last, box, step_deg=8.0):
        """The way round through several waypoints, fewest legs first and then the shortest; None if
        there is none. Needed for a wide turn, such as from the pallet to a rest pose across the belt.
        Waypoints lie on the arc between the two directions, pulled in where it passes lock_x_mm."""
        count = max(2, math.ceil(abs(math.degrees(last - first)) / step_deg))
        height = max(start[2], end[2])
        points = [start]
        for i in range(1, count):
            turn = first + (last - first) * i / count
            reach = radius
            if self.lock_x is not None and reach * math.cos(turn) > self.lock_x:
                reach = self.lock_x / math.cos(turn)
            points.append((reach * math.cos(turn), reach * math.sin(turn), height))
        points.append(end)
        best = {0: (0, 0.0, [])}                   # point index: legs, length, the way there
        for i in range(len(points) - 1):           # always onwards round the arc, never back
            if i not in best:
                continue
            legs, length, way = best[i]
            for j in range(i + 1, len(points)):
                cost = (legs + 1, length + math.dist(points[i], points[j]))
                if (j not in best or cost < best[j][:2]) and self._line_ok(points[i], points[j], box=box):
                    best[j] = (*cost, way + [points[j]])
        return best[len(points) - 1][2] if len(points) - 1 in best else None

    def pick_point(self, x, y):
        """Where the cup goes for a board whose centre the camera put at x, y: plus pick_offset_mm,
        at belt_z_mm plus its dz. Refused if that lies past the camera-side limit."""
        dx, dy, dz = self.offset
        point = (x + dx, y + dy, self.config["belt_z_mm"] + dz)
        if self.lock_x is not None and point[0] > self.lock_x + self.LOCK_SLACK_MM:
            raise DeviceFault(f"흡착 위치 x={point[0]:.1f} mm(카메라 {x:.1f} + 보정 {dx:+.1f})가 카메라 쪽 한계 "
                              f"lock_x_mm {self.lock_x:.1f}를 넘습니다. 카메라와 부딪히지 않는 범위라면 lock_x_mm를 올리세요.")
        return point

    def stack(self, x, y):
        """Pick the defective board at x, y and lay it on the pallet stack. False if the pick failed.

        Up from the belt to the carry height, straight across to above the pallet, down to just
        above the boards already there. The cup has no vacuum sensor: from above the pallet the
        camera checks that the board left the belt.
        """
        travel = self.config["travel_z_mm"]
        pallet_x, pallet_y, pallet_z = self.config["pallet_mm"]
        thickness = float(self.config.get("pallet_thickness_mm", 4.0))
        if self.pallet_full:
            raise DeviceFault(f"팔레트에 이미 {self.pallet_count}장이 있습니다. 비운 뒤 '팔레트 비움'을 누르세요.")
        if self.fixed_pick:
            seen = None                            # the conveyor puts every board here
            x, y, belt = self.fixed_pick
            carry = belt + self.CARRY_MM
        else:
            seen = (x, y)
            x, y, belt = self.pick_point(x, y)
            carry = self.config["belt_z_mm"] + self.CARRY_MM
        place = pallet_z + (self.pallet_count + 1) * thickness + self.RELEASE_GAP_MM
        approach = (x, y, belt) if self.fixed_pick else (x, y, travel)
        for point in (approach, (x, y, belt), (x, y, carry), (pallet_x, pallet_y, carry),
                      (pallet_x, pallet_y, place)):
            self._check(*point)
        # The whole way is planned and checked before the first motion.
        here = tuple(self.link.pose()[:3])
        rise = here[2] < max(travel, belt) - self.ARRIVED_MM
        start = (here[0], here[1], max(travel, carry)) if rise else here
        to_board = self._route(start, approach)    # fixed pick: straight from home onto the board
        board_box = self._inside(start)            # moved under the same checks it was planned with
        to_pallet = self._route((x, y, carry), (pallet_x, pallet_y, carry))
        rest = self.rest or here
        self._check(*rest, box=False)
        to_rest = self._route((pallet_x, pallet_y, carry), rest, box=False)
        self.last = {"target_mm": [x, y], "seen_mm": list(seen) if seen else None, "error_mm": None,
                     "waypoints": len(to_board) + len(to_pallet) - 2}
        self.before_pick()
        if rise:
            self.state = "상승"
            self._move(*start, self.LINEAR_MOVE)
        self.state = "보드로 하강" if self.fixed_pick else "보드 위로 이동"
        for point in to_board:
            self._move(*point, self.LINEAR_MOVE, box=board_box)
        if not self.fixed_pick:
            self.state = "하강 · 흡착"
            self._move(x, y, belt, self.LINEAR_MOVE)
        self.last["error_mm"] = math.dist(self.link.pose()[:2], (x, y))
        self.link.suction(True)
        self.wait(self.config["suction_wait_s"])
        self._move(x, y, carry, self.LINEAR_MOVE)
        self.state = "팔레트로 이송"
        for point in to_pallet:
            self._move(*point, self.LINEAR_MOVE)
        if self.board_visible():
            self.link.suction(False)
            self.state = "흡착 실패"
            return False
        # Counted before it is let go: after an emergency stop from here on, the board lies on the
        # pallet or drops there on recovery. One too many leaves a gap, one too few hits the stack.
        self.pallet_count += 1
        self._save_pallet()
        self.state = f"팔레트 {self.pallet_count}번째 층에 내려놓기"
        self._move(pallet_x, pallet_y, place, self.LINEAR_MOVE)
        self.link.suction(False)
        self.wait(self.config["suction_wait_s"])
        self._move(pallet_x, pallet_y, carry, self.LINEAR_MOVE)
        # Back to the rest pose (home) before the belt runs again: out of the camera's way.
        self.state = "원위치로 복귀"
        for point in to_rest:
            self._move(*point, self.LINEAR_MOVE, box=False)      # planned the same way, above the box
        self.state = f"팔레트 {self.pallet_count}/{self.pallet_capacity} · 원위치"
        return True

    def sort(self, x, y, angle):
        """Pick the board at x, y. The cup has no vacuum sensor, so the camera confirms the pick."""
        if self.config.get("pallet_mm"):
            return self.stack(x, y)
        travel = self.config["travel_z_mm"]
        x, y, belt = self.pick_point(x, y)
        bin_x, bin_y, bin_z = self.config["reject_bin_mm"]
        joints = [self._check(*p) for p in ((x, y, travel), (x, y, belt), (bin_x, bin_y, travel), (bin_x, bin_y, bin_z))]
        self.last = {"target_mm": [x, y], "joints_deg": [list(j) for j in joints], "error_mm": None}
        self.before_pick()
        self.state = "하강 · 흡착"
        self._move(x, y, travel, self.JOINT_MOVE)
        self._move(x, y, belt, self.LINEAR_MOVE)
        self.link.suction(True)
        self.wait(self.config["suction_wait_s"])
        self._move(x, y, travel, self.LINEAR_MOVE)
        self.state = "불량함 이송"
        self._move(bin_x, bin_y, travel, self.JOINT_MOVE)
        if self.board_visible():
            self.link.suction(False)
            self.state = "흡착 실패"
            return False
        self._move(bin_x, bin_y, bin_z, self.LINEAR_MOVE)
        self.link.suction(False)
        self.wait(self.config["suction_wait_s"])
        self._move(bin_x, bin_y, travel, self.LINEAR_MOVE)
        self.state = "대기"
        return True

    def halt(self, reason):
        """Stop the motion. Suction keeps its state so a held board does not fall."""
        self.halted = True
        self.link.force_stop()
        self.state = reason

    def ready(self):
        """Recovering says nothing about the pallet: only "pallet emptied" sets its count to zero."""
        self.link.force_stop()
        self.link.suction(False)
        self.link.clear_alarms()
        self.halted = False
        super().ready()

    def close(self):
        self.link.serial.close()


# --- Conveyor: motor on a Raspberry Pi, board detection by the camera ----------------------

class BeltServer:
    """The only thing the local network can reach: signed UDP reports from the Pi, each answered
    with the wanted state. Answers go back at once, so the Pi never waits for one to send the next.
    """

    def __init__(self, hub, host, port):
        self.hub, self.closed, self.peer = hub, Event(), None
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            self.socket.bind((host, port))         # no SO_REUSEADDR: two lines must not share the belt
        except OSError:
            self.socket.close()
            raise
        self.socket.settimeout(0.05)
        self.server_port = self.socket.getsockname()[1]
        self.thread = Thread(target=self._serve, daemon=True, name="belt-hub")
        self.thread.start()

    def _serve(self):
        while not self.closed.is_set():
            try:
                datagram, peer = self.socket.recvfrom(MAX_DATAGRAM)
                message = unseal(self.hub.token, datagram)
            except (TimeoutError, ValueError):
                continue
            except OSError:
                if self.closed.is_set():
                    return
                continue                           # Windows reports an unreachable Pi this way
            if message is None:
                self.hub.rejected = True
                continue
            if message.get("kind") != "report":
                continue
            try:
                state = self.hub.exchange(message)
            except (KeyError, TypeError, ValueError):
                continue
            self.peer = peer
            self.send({**state, "kind": "state", "boot": message["boot"], "number": message["number"]}, peer)

    def send(self, message, peer=None):
        peer = peer or self.peer
        if peer is None:
            return
        try:
            self.socket.sendto(seal(self.hub.token, message), peer)
        except OSError:
            pass                                   # the Pi's next report gets the state anyway

    def shutdown(self):
        # A receive still in progress keeps the port bound: wait for it, so the line can restart at once.
        self.closed.set()
        self.thread.join(1)

    def server_close(self):
        self.socket.close()


class BeltHub:
    """The wanted belt state, and what pcb_belt_rpi.py last reported about the real one.

    Each run has a new id and the Pi starts an id only once. So a report of this id that says
    "not running" stays true, however late it arrives.
    """
    FRESH_S = 0.5                                  # "run" is withdrawn unless the controller renews it
    SILENT_S = 1.0                                 # the belt has stopped itself long before this
    CONFIRM_S = 1.5                                # below the 2 s the controller waits for all devices

    def __init__(self, config, host=""):
        token = config["token"]
        if not (isinstance(token, str) and token.isascii() and len(token) >= 16):
            raise DeviceFault("conveyor.token은 영문·숫자 16자 이상이어야 합니다.")
        self.token, self.lock = token.encode(), RLock()
        self.id, self.wanted, self.seconds, self.halted = uuid.uuid4().hex, False, None, False
        self.renewed = self.ordered = 0.0
        self.report, self.reported, self.rejected = None, -math.inf, False
        self.gaps = deque(maxlen=200)              # seconds between reports, for the check command
        self.trips = deque(maxlen=200)             # round trips the Pi measured
        try:
            self.server = BeltServer(self, host, config["port"])
        except OSError as error:
            raise DeviceFault(f"벨트 상태 포트 {config['port']}를 열 수 없습니다. 다른 라인이나 점검 명령이 실행 중인지 "
                              f"확인하세요: {error}") from error

    def close(self):
        with self.lock:
            self.wanted = False
        self.server.shutdown()
        self.server.server_close()

    def _expire(self, now):
        # This server would keep answering "run" even if the loop that watches the camera hung.
        if self.wanted and now - self.renewed > self.FRESH_S:
            self.wanted = False

    def exchange(self, report):
        trip = report.get("trip_s")
        report = {key: report[key] for key in ("id", "running", "finished", "boot", "number")}
        with self.lock:
            now, last = time.monotonic(), self.report
            if not (last and last["boot"] == report["boot"] and report["number"] <= last["number"]):
                self.gaps.append(now - self.reported)
                self.report, self.reported = report, now
                if isinstance(trip, (int, float)) and math.isfinite(trip):
                    self.trips.append(trip)
            self._expire(now)
            return {"id": self.id, "run": self.wanted, "seconds": self.seconds}

    def run(self, seconds=None):
        with self.lock:
            # Checked under the lock so a late start cannot follow an emergency stop.
            if self.halted:
                raise DeviceFault("정지 상태에서는 컨베이어를 움직일 수 없습니다.")
            self.id, self.wanted, self.seconds = uuid.uuid4().hex, True, seconds
            self.renewed = self.ordered = time.monotonic()

    def renew(self):
        """Keep the belt running. True once a timed run has finished."""
        with self.lock:
            now = time.monotonic()
            self._expire(now)
            if not self.wanted:
                raise DeviceFault("정지 상태입니다." if self.halted else
                                  "카메라 확인이 늦어져 벨트를 멈췄습니다. 노트북 부하를 확인하세요.")
            self.renewed = now
            if now - self.reported > self.SILENT_S:
                raise DeviceFault(self._silence())
            if self.report["id"] != self.id:
                if now - self.ordered > self.SILENT_S:
                    raise DeviceFault("라즈베리파이가 벨트를 시작하지 않았습니다.")
            elif self.report["finished"]:
                self.wanted = False
                return True
            elif not self.report["running"]:
                raise BeltLapse()
            return False

    def stop(self, halt=False):
        """Withdraw the run and return only when the Pi reports a belt at rest."""
        with self.lock:
            self.wanted, self.halted = False, self.halted or halt
            began = time.monotonic()
            boot = self.report and self.report["boot"]
        # Push the stop instead of waiting for the next report: one way across the Wi-Fi, not two.
        self.server.send({"kind": "state", "id": self.id, "run": False, "seconds": None, "boot": boot, "number": None})
        while True:
            with self.lock:
                if self.reported > began and self.report["id"] == self.id and not self.report["running"]:
                    return
            if time.monotonic() - began > self.CONFIRM_S:
                raise DeviceFault(self._silence())
            time.sleep(0.005)

    def connect(self, wait, seconds=5):
        """Wait for the first report; the Pi looks for the laptop twice a second."""
        limit = time.monotonic() + seconds
        while self.report is None:
            if time.monotonic() > limit:
                raise DeviceFault(self._silence())
            wait(0.02)

    def _silence(self):
        if self.report is None and self.rejected:
            return "라즈베리파이의 토큰이 conveyor.token과 다릅니다."
        return "라즈베리파이가 응답하지 않습니다. 전원, Wi-Fi, 라즈베리파이에 적은 노트북 IP를 확인하세요."


class Conveyor(Device):
    """There is no sensor on the belt: the camera sees the board arrive.

    The run is renewed from the same loop that looks at the camera. A frozen camera, program or
    network therefore stops the belt too.
    """
    name = "컨베이어 (라즈베리파이)"
    CONFIRM = 2                                    # frames in a row, so one flicker cannot stop the belt
    LOST = 6                                       # frames without a whole board before it counts as gone:
                                                   # an outline touching the roi edge flickers for a frame or two
    LAPSES = 3                                     # Wi-Fi gaps a feed may restart after
    CENTER = 0.03                                  # order the stop this near the centre; the belt runs on a little
    RESTING = 0.15                                 # a board already this near is photographed where it lies

    def __init__(self, hub, camera, config, wait, stopping=lambda: False):
        super().__init__(wait)
        self.hub, self.camera, self.config, self.stopping = hub, camera, config, stopping
        self.direction = None                      # sign of a board's offset change while fed, once seen
        self.paused = lambda: False                # true while the pallet is full: the belt must stand still
        self.stop_delay_s = 0.0                    # belt test only: hold the stop back, as a slower link would
        self.fed = {}                              # how the last feed stopped, for the belt test

    def _renew(self, lapses):
        """Keep the run alive; restart it after a Wi-Fi gap, at most LAPSES times. Returns the count."""
        try:
            self.hub.renew()
        except BeltLapse:
            # The belt stopped by itself during a Wi-Fi gap. This loop and the camera are alive and
            # have just looked again, so a new run is a fresh decision; an emergency stop still refuses it.
            lapses += 1
            if lapses > self.LAPSES:
                raise
            print(f"Wi-Fi가 끊겨 벨트가 멈췄습니다. 카메라를 다시 확인하고 출발합니다 ({lapses}/{self.LAPSES})", flush=True)
            self.hub.run()
        return lapses

    def prepare(self):
        self.hub.connect(self.wait)
        self.hub.stop()

    def feed(self):
        """Run until the board reaches the centre of the image, then stop and let it settle.

        False means the operator asked to stop before a board arrived.
        """
        self.state, self.fed = "투입 중", {}
        self.camera.flush()
        offset = self.camera.board_offset()
        if offset is None or abs(offset) > self.RESTING:
            if self.paused():
                raise FeedPaused("팔레트가 가득 차 벨트를 돌리지 않습니다.")
            limit = time.monotonic() + self.config["feed_timeout_s"]
            self.hub.run()
            seen, lost, last, lapses, first = 0, 0, None, 0, None
            path = deque(maxlen=12)                # (time, offset) of the latest frames
            while seen < self.CONFIRM:
                if self.stopping():
                    self.hub.stop()
                    self.state = "대기"
                    return False
                if self.paused():
                    self.hub.stop()
                    raise FeedPaused("팔레트가 가득 차 벨트를 멈췄습니다.")
                if time.monotonic() > limit:
                    self.hub.stop()
                    raise FeedTimeout(f"{self.config['feed_timeout_s']}초 동안 보드가 화면 중앙에 오지 않았습니다. "
                                      "보드 투입, 카메라 화면(roi), 벨트 움직임을 확인하세요.")
                self.wait(0)
                offset = self.camera.board_offset()
                if offset is None:
                    seen, lost = 0, lost + 1
                    if last is not None and lost >= self.LOST:
                        self.hub.stop()
                        raise BoardPassed("보드가 화면 중앙에서 멈추지 못하고 지나갔습니다. 벨트 속도를 낮추세요.")
                else:
                    lost = 0
                    first = offset if first is None else first
                    if last is not None and last * offset < 0:
                        seen = self.CONFIRM        # crossed the centre between two frames
                    else:
                        seen = seen + 1 if abs(offset) <= self.CENTER else 0
                    last = offset
                    path.append((time.monotonic(), offset))
                lapses = self._renew(lapses)
            ordered = time.monotonic()
            while time.monotonic() - ordered < self.stop_delay_s:
                self.wait(0.005)
                self.hub.renew()                   # a Wi-Fi gap here ends the test run: no restart
            told = time.monotonic()
            self.hub.stop()
            self.fed = {"path": list(path), "lapses": lapses, "confirm_s": time.monotonic() - told}
            if first is not None and last is not None and abs(last - first) > 0.02:
                self.direction = 1 if last > first else -1
        self.state = "정지 · 카메라 확인"
        self.wait(0.4)
        self.camera.flush()
        if all(self.camera.board_offset() is None for _ in range(self.LOST)):
            # A board cut off by the image edge could hide its defect and pass as good.
            raise BoardLost("벨트가 멈춘 뒤 보드가 화면을 벗어났습니다. 벨트 속도를 낮추거나 roi를 넓히세요.")

    def settle(self):
        """Put a board back at the stop after a failed shot: no motion while it still rests there."""
        return self.feed()

    def pass_on(self):
        """Carry a good board past the camera without a measured distance: run until the camera no
        longer sees it, or sees the next board coming in from the side boards arrive from."""
        self.state = "양품 통과"
        limit = time.monotonic() + self.config["feed_timeout_s"]
        self.hub.run()
        lost, lapses = 0, 0
        while lost < self.LOST:
            if time.monotonic() > limit:
                self.hub.stop()
                raise DeviceFault(f"{self.config['feed_timeout_s']}초 동안 양품이 카메라 화면을 벗어나지 않았습니다. "
                                  "벨트 움직임과 roi를 확인하세요.")
            self.wait(0)
            offset = self.camera.board_offset()
            if offset is None:
                lost += 1
            elif self.direction and offset * self.direction < -self.RESTING:
                break                              # the next board, on the way in: it is fed next
            else:
                lost = 0
            lapses = self._renew(lapses)
        self.hub.stop()
        self.state = "대기"

    def release(self):
        """Move a good board from the camera to the end stopper. The Pi ends the run on time.
        Without conveyor.release_mm the board is carried on until the camera no longer sees it."""
        if self.config.get("release_mm") is None:
            return self.pass_on()
        self.state = "배출 중"
        seconds = self.config["release_mm"] / self.config["speed_mm_s"]
        self.hub.run(seconds)
        limit = time.monotonic() + seconds + 2
        while not self.hub.renew():
            if time.monotonic() > limit:
                raise DeviceFault("라즈베리파이가 배출을 제시간에 끝내지 않았습니다.")
            self.wait(0.05)
        self.camera.flush()
        if self.camera.board_offset() is not None:
            # Otherwise the next cycle would judge the same board again.
            raise DeviceFault("배출한 뒤에도 보드가 카메라 아래에 있습니다. 벨트와 release_mm을 확인하세요.")
        self.state = "정지 · 끝단 도착"

    def halt(self, reason):
        self.hub.stop(halt=True)
        self.state = reason

    def ready(self):
        self.hub.stop()
        self.hub.halted = False
        super().ready()

    def close(self):
        self.hub.close()


# --- RealSense D435i ---------------------------------------------------------------------

def stop_point(roi, shape, axis):
    """Pixel along axis (0 = x, 1 = y) where the belt stops a board: the middle of the roi."""
    height, width = shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    return ((x0 + x1) / 2, (y0 + y1) / 2)[axis]

class RealSense(Device):
    name = "카메라 (D435i)"
    EDGE_MARGIN = 0.01                             # fraction of the frame width
    AUTO_WARMUP_FRAMES = 25
    calibration = belt = latest = None
    AT_STOP = 0.2                                  # a board this near the stop point (share of the image) is the one to pick
    neighbours = ()                                # the other boards in view, noted by before_pick
    trace = False                                  # print every frame the belt stop looks at

    def __init__(self, config, wait):
        super().__init__(wait)
        try:
            import pyrealsense2 as rs
        except ImportError as error:
            raise DeviceFault("pyrealsense2가 없습니다. requirements-line-ubuntu.txt를 설치하세요.") from error
        exposure = _camera_setting(config["exposure"], "exposure")
        white_balance = _camera_setting(config["white_balance"], "white_balance")
        _parse_roi(config.get("roi", []), config.get("width"), config.get("height"))
        self.config, self.pipeline = config, rs.pipeline()
        stream = rs.config()
        if config["serial"]:
            stream.enable_device(config["serial"])
        stream.enable_stream(rs.stream.color, config["width"], config["height"], rs.format.rgb8, config["fps"])
        try:
            sensor = self.pipeline.start(stream).get_device().first_color_sensor()
            self.sensor, self.rs = sensor, rs
            self.set_colour(exposure, white_balance)
        except RuntimeError as error:
            try:
                self.pipeline.stop()
            except RuntimeError:
                pass
            raise DeviceFault(f"D435i를 시작할 수 없습니다. USB 3 포트와 해상도를 확인하세요: {error}") from error
        self.belt = None
        self.measure_belt()

    def measure_belt(self):
        """Learn the belt's colour from the dark pixels of the roi, so a bluish black belt is not a board.

        A belt that looks grey changes nothing. Measure again after changing exposure or white balance.
        """
        self.flush()
        colour, strength = belt_colour(self._frame(), self.config["roi"])
        self.belt = colour if colour and strength > CHROMA_THRESHOLD / 2 else None
        set_belt_colour(self.belt)
        return self.belt

    def set_colour(self, exposure, white_balance):
        """Fix exposure and white balance (kelvin), or set "auto". Returns both applied values."""
        exposure = _camera_setting(exposure, "exposure")
        white_balance = _camera_setting(white_balance, "white_balance")
        if exposure == "auto":
            self.sensor.set_option(self.rs.option.enable_auto_exposure, 1)
            result_exposure = "auto"
        else:
            self.sensor.set_option(self.rs.option.enable_auto_exposure, 0)
            limits = self.sensor.get_option_range(self.rs.option.exposure)
            clamped = min(max(round(exposure / limits.step) * limits.step, limits.min), limits.max)
            self.sensor.set_option(self.rs.option.exposure, clamped)
            result_exposure = int(clamped)
        if white_balance == "auto":
            self.sensor.set_option(self.rs.option.enable_auto_white_balance, 1)
            result_wb = "auto"
        else:
            self.sensor.set_option(self.rs.option.enable_auto_white_balance, 0)
            limits = self.sensor.get_option_range(self.rs.option.white_balance)
            clamped = min(max(round(white_balance / limits.step) * limits.step, limits.min), limits.max)
            self.sensor.set_option(self.rs.option.white_balance, clamped)
            result_wb = int(clamped)
        if result_exposure == "auto" or result_wb == "auto":
            for _ in range(self.AUTO_WARMUP_FRAMES):
                self.pipeline.wait_for_frames(2000)
        return [result_exposure, result_wb]

    def capture(self):
        """Return a fresh RGB frame; buffered frames may still show the moving board."""
        return self.burst(1)[0]

    def burst(self, count):
        """Consecutive fresh frames of a board at rest."""
        self.state = "촬영"
        self.flush()
        frames = [self._frame() for _ in range(count)]
        self.state = "대기"
        return frames

    def flush(self):
        for _ in range(4):
            self._frame()

    def _frame(self):
        import numpy as np
        try:
            frames = self.pipeline.wait_for_frames(2000)
        except RuntimeError as error:
            raise DeviceFault(f"D435i에서 프레임을 받지 못했습니다: {error}") from error
        frame = np.asanyarray(frames.get_color_frame().get_data()).copy()
        if self.config["roi"]:
            # Grey out the surroundings but keep the pixel coordinates used by the calibration.
            x0, y0, x1, y1 = self.config["roi"]
            masked = np.full_like(frame, 60)
            masked[y0:y1, x0:x1] = frame[y0:y1, x0:x1]
            frame = masked
        self.latest = frame                        # what the web page shows; no second reader on the camera
        return frame

    def locate(self):
        """Robot coordinates of the board right now, from a fresh frame."""
        self.flush()
        return locate_on_belt(self._frame(), self.calibration)

    def board_visible(self):
        try:
            locate_board(self.capture())
            return True
        except BoardNotFound:
            return False

    def before_pick(self):
        """Note the boards lying beside the one at the stop: they stay when that one is picked."""
        frame = self.capture()
        # Down to half the usual size, so a neighbour just coming into view is not taken for a new board.
        boards = locate_boards(frame, MIN_BOARD_AREA / 2)
        axis = "xy".index(self.config["belt_axis"])
        size = (frame.shape[1], frame.shape[0])[axis]
        away = lambda board: abs(board.center[axis] - stop_point(self.config["roi"], frame.shape, axis))
        target = min(boards, key=away, default=None)
        if target is not None and away(target) > self.AT_STOP * size:
            target = None
        self.neighbours = [board for board in boards if board is not target]

    def pick_missed(self):
        """True if a board is in view that was no neighbour before the pick: the board still lies at the
        stop, or it fell off the cup somewhere else on the belt."""
        return any(not any(math.dist(board.center, old.center) <= max(old.size) / 4 for old in self.neighbours)
                   for board in locate_boards(self.capture()))

    def board_offset(self):
        """Distance of the board from the stop point along the belt, as a fraction of the image.

        The stop point is the middle of the roi (of the image without one): there a whole board
        fits. None unless a whole board is in the next frame, clear of the image and roi edges.
        """
        frame = self._frame()
        board, whole = self.find_board(frame)
        offset = None
        if whole:
            axis = "xy".index(self.config["belt_axis"])
            size = (frame.shape[1], frame.shape[0])[axis]
            offset = (board.center[axis] - stop_point(self.config["roi"], frame.shape, axis)) / size
        if self.trace:
            # Every frame the stop decision sees, as belt --trace prints it.
            center = [None, None] if board is None else [round(v) for v in board.center]
            size = None if board is None else round(max(board.size))
            print(f"[trace] board_x={center[0]} board_y={center[1]} 긴변={size} whole={whole} "
                  f"offset={None if offset is None else round(offset, 3)}", flush=True)
        return offset

    def find_board(self, frame):
        """(board or None, whether all of it lies clear of the image and roi edges)."""
        try:
            board = locate_board(frame)
        except BoardNotFound:
            return None, False
        height, width = frame.shape[:2]
        x0, y0, x1, y1 = self.config["roi"] or (0, 0, width, height)
        margin = self.EDGE_MARGIN * width
        return board, all(x0 + margin <= x <= x1 - margin and y0 + margin <= y <= y1 - margin for x, y in board.corners)

    def close(self):
        set_belt_colour(None)
        self.pipeline.stop()


# --- SO-ARM101 (Feetech STS3215 bus servos) ----------------------------------------------

class ServoBus:
    """Frames: FF FF, id, length, instruction, parameters, inverted sum. Values are little endian."""
    MODEL, HOMING, MODE, TORQUE, GOAL, TORQUE_LIMIT, LOCK, POSITION = 3, 31, 33, 40, 42, 48, 55, 56
    FAULTS = {1: "전압", 2: "각도", 4: "과열", 8: "과전류", 32: "과부하"}

    def __init__(self, serial):
        self.serial, self.lock = serial, RLock()

    @staticmethod
    def frame(servo, instruction, params=b""):
        body = bytes([servo, len(params) + 2, instruction]) + params
        return b"\xff\xff" + body + bytes([~sum(body) & 0xFF])

    def _reply(self, servo, count):
        data = self.serial.read(6 + count)
        if len(data) != 6 + count or data[:3] != bytes([0xFF, 0xFF, servo]) or ~sum(data[2:-1]) & 0xFF != data[-1]:
            return None
        if data[4]:
            names = [name for bit, name in self.FAULTS.items() if data[4] & bit] or [f"코드 {data[4]}"]
            raise DeviceFault(f"SO-ARM101 {servo}번 서보 이상: {', '.join(names)}")
        return data[5:-1]

    def _exchange(self, servo, instruction, params, count):
        with self.lock:
            try:
                for _ in range(3):
                    self.serial.reset_input_buffer()
                    self.serial.write(self.frame(servo, instruction, params))
                    reply = self._reply(servo, count)
                    if reply is not None:
                        return reply
            except OSError as error:
                raise DeviceFault(f"SO-ARM101 통신 오류: {error}") from error
        raise DeviceFault(f"SO-ARM101 {servo}번 서보가 응답하지 않습니다. 전원과 케이블을 확인하세요.")

    def read(self, servo, address, size=2):
        return int.from_bytes(self._exchange(servo, 2, bytes([address, size]), size), "little")

    def write(self, servo, address, value, size=1):
        self._exchange(servo, 3, bytes([address]) + value.to_bytes(size, "little"), 0)

    def position(self, servo):
        raw = self.read(servo, self.POSITION)
        return -(raw & 0x7FFF) if raw & 0x8000 else raw

    def goals(self, targets):
        """Broadcast goal positions so all joints start together. There is no reply."""
        params = bytes([self.GOAL, 2])
        for servo, value in targets.items():
            params += bytes([servo]) + (abs(value) | (0x8000 if value < 0 else 0)).to_bytes(2, "little")
        with self.lock:
            try:
                self.serial.write(self.frame(0xFE, 0x83, params))
            except OSError as error:
                raise DeviceFault(f"SO-ARM101 통신 오류: {error}") from error


class SoArm(Device):
    """Replays taught poses, streaming small goal steps.

    When the stream stops for any reason the servos hold the last small step, so a crash or an
    emergency stop never leaves a far-away goal running.
    """
    name = "SO-ARM101"
    JOINTS = {"shoulder_pan": 1, "shoulder_lift": 2, "elbow_flex": 3, "wrist_flex": 4, "wrist_roll": 5}
    GRIPPER = 6
    POSES = {"home": "대기 자세", "above_pick": "보드 바로 위", "pick": "보드를 잡는 위치",
             "above_drop": "TurtleBot3 적재함 위", "drop": "적재함에 내려놓는 위치"}
    PERIOD, MODEL_STS3215 = 0.02, 777

    def __init__(self, bus, config, wait, taught):
        super().__init__(wait)
        self.bus, self.config, self.taught = bus, config, taught
        self.halted = False
        self.goal = {}

    def verify(self):
        """Taught ticks are only valid on the same servos with the same homing offsets."""
        for servo in (*self.JOINTS.values(), self.GRIPPER):
            if self.bus.read(servo, self.bus.MODEL) != self.MODEL_STS3215:
                raise DeviceFault(f"SO-ARM101 {servo}번이 STS3215 서보가 아닙니다.")
            if self.bus.read(servo, self.bus.MODE, 1) != 0:
                raise DeviceFault(f"SO-ARM101 {servo}번 서보가 위치 제어 모드가 아닙니다.")
            if self.taught and self.bus.read(servo, self.bus.HOMING) != self.taught["homing"][str(servo)]:
                raise DeviceFault("티칭 이후 SO-ARM101 원점이 바뀌었습니다. teach를 다시 실행하세요.")

    def hold(self):
        """Enable torque without a jump: the goal becomes the present position first."""
        with self.bus.lock:
            for servo in (*self.JOINTS.values(), self.GRIPPER):
                self.goal[servo] = self.bus.position(servo)
            self.bus.goals(self.goal)
            for servo in self.goal:
                self.bus.write(servo, self.bus.TORQUE, 1)
                self.bus.write(servo, self.bus.LOCK, 1)
            self.bus.write(self.GRIPPER, self.bus.TORQUE_LIMIT, 500, 2)      # half torque on the board

    def relax(self):
        for servo in (*self.JOINTS.values(), self.GRIPPER):
            self.bus.write(servo, self.bus.TORQUE, 0)
            self.bus.write(servo, self.bus.LOCK, 0)

    def prepare(self):
        if not self.taught:
            raise DeviceFault("SO-ARM101 자세가 없습니다. pcb_line_devices.py teach를 먼저 실행하세요.")
        self.verify()
        self.hold()
        self._grip(self.taught["gripper_open"])
        self._pose("home")

    def _send(self, targets):
        with self.bus.lock:
            if self.halted:
                raise DeviceFault("정지 상태에서는 SO-ARM101을 움직일 수 없습니다.")
            self.bus.goals(targets)
            self.goal.update(targets)

    def _stream(self, targets, stop_when_blocked):
        start = {servo: self.goal[servo] for servo in targets}
        distance = max(abs(targets[s] - start[s]) for s in targets)
        steps = max(1, math.ceil(distance / self.config["speed_ticks_s"] / self.PERIOD))
        for step in range(1, steps + 1):
            blend = (1 - math.cos(math.pi * step / steps)) / 2
            self._send({s: round(start[s] + (targets[s] - start[s]) * blend) for s in targets})
            self.wait(self.PERIOD)
            if step % 5 == 0:
                lag = max(abs(self.bus.position(s) - self.goal[s]) for s in targets)
                if lag > self.config["max_lag_ticks"]:
                    if stop_when_blocked:
                        return
                    raise DeviceFault("SO-ARM101이 경로를 따라가지 못했습니다. 충돌 여부를 확인하세요.")

    def _pose(self, name):
        targets = {servo: self.taught["poses"][name][joint] for joint, servo in self.JOINTS.items()}
        self._stream(targets, stop_when_blocked=False)
        limit = time.monotonic() + 1.5
        while max(abs(self.bus.position(s) - v) for s, v in targets.items()) > self.config["arrive_ticks"]:
            if time.monotonic() > limit:
                raise DeviceFault(f"SO-ARM101이 '{self.POSES[name]}'에 도착하지 못했습니다.")
            self.wait(0.05)

    def _grip(self, target):
        self._stream({self.GRIPPER: target}, stop_when_blocked=True)
        self.wait(0.3)

    def transfer(self):
        """Pick at the stopper and place on the TurtleBot3. False if the gripper closed on nothing."""
        self.state = "파지"
        self._grip(self.taught["gripper_open"])
        self._pose("above_pick")
        self._pose("pick")
        closed = self.taught["gripper_closed"]
        self._grip(closed)
        actual = self.bus.position(self.GRIPPER)
        held = abs(actual - closed) >= self.config["grip_margin_ticks"]
        if held:
            # Squeeze only slightly past the board instead of pushing on towards fully closed.
            squeeze = min(self.config["grip_squeeze_ticks"], abs(closed - actual))
            self._send({self.GRIPPER: actual + int(math.copysign(squeeze, closed - actual))})
        else:
            self._grip(self.taught["gripper_open"])
        self._pose("above_pick")
        if not held:
            self.state = "파지 실패"
            return False
        self.state = "적재"
        self._pose("above_drop")
        self._pose("drop")
        self._grip(self.taught["gripper_open"])
        self._pose("above_drop")
        self._pose("home")
        self.state = "대기"
        return True

    def halt(self, reason):
        """Freeze where the arm is. Torque stays on, otherwise the arm would drop."""
        with self.bus.lock:
            self.halted = True
            self.goal = {s: self.bus.position(s) for s in (*self.JOINTS.values(), self.GRIPPER)}
            self.bus.goals(self.goal)
        self.state = reason

    def ready(self):
        self.halted = False
        super().ready()

    def close(self):
        self.bus.serial.close()


# --- TurtleBot3 (ROS 2 Humble) -----------------------------------------------------------

class RosLink:
    """Thin rclpy wrapper: load counter, Nav2 goals and a velocity stop."""

    def __init__(self):
        try:
            import rclpy
            from rclpy.action import ActionClient
            from rclpy.executors import SingleThreadedExecutor
            from nav2_msgs.action import NavigateToPose
            from std_msgs.msg import Int32
        except ImportError as error:
            raise DeviceFault("ROS 2를 불러올 수 없습니다. 'source /opt/ros/humble/setup.bash' 후 "
                              f"서버를 다시 실행하세요: {error}") from error
        self.Goal, self.Count = NavigateToPose.Goal, Int32
        self.context = rclpy.Context()
        rclpy.init(context=self.context)
        self.node = rclpy.create_node("pcb_line", context=self.context)
        self.counter = self.node.create_publisher(Int32, "/pcb_line/load_count", 10)
        self.navigator = ActionClient(self.node, NavigateToPose, "navigate_to_pose")
        self.velocity = None
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        Thread(target=self.executor.spin, daemon=True, name="ros").start()

    def robot_online(self):
        return self.node.count_subscribers("/cmd_vel") > 0

    def publish_load(self, count):
        self.counter.publish(self.Count(data=count))

    def navigate(self, pose):
        """Send a map-frame goal (x, y, yaw) and return the future of its goal handle."""
        if not self.navigator.wait_for_server(timeout_sec=5.0):
            raise DeviceFault("Nav2가 실행 중이 아닙니다. TurtleBot3 navigation2를 먼저 실행하세요.")
        goal = self.Goal()
        goal.pose.header.frame_id = "map"
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x, goal.pose.pose.position.y = float(pose[0]), float(pose[1])
        goal.pose.pose.orientation.z = math.sin(pose[2] / 2)
        goal.pose.pose.orientation.w = math.cos(pose[2] / 2)
        return self.navigator.send_goal_async(goal)

    def stop_wheels(self):
        """Publish zero velocity with whichever message type the robot subscribes to."""
        if self.velocity is None:
            from geometry_msgs.msg import Twist, TwistStamped
            types = dict(self.node.get_topic_names_and_types()).get("/cmd_vel", [])
            kind = TwistStamped if "geometry_msgs/msg/TwistStamped" in types else Twist
            self.velocity = self.node.create_publisher(kind, "/cmd_vel", 10), kind
        publisher, kind = self.velocity
        publisher.publish(kind())

    def close(self):
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()


class TurtleBot(Device):
    name = "TurtleBot3"
    SUCCEEDED = 4                                  # action_msgs/msg/GoalStatus

    def __init__(self, ros, config, wait):
        super().__init__(wait)
        self.ros, self.config = ros, config
        self.loaded, self.trips = 0, 0
        self.goal = None                           # future of the current goal handle
        self.halted = False
        self._show()

    def _show(self):
        self.state = f"적재 {self.loaded}/{self.config['capacity']}"

    def prepare(self):
        limit = time.monotonic() + 5
        while not self.ros.robot_online():
            if time.monotonic() > limit:
                raise DeviceFault("TurtleBot3를 찾을 수 없습니다. bringup 실행과 ROS_DOMAIN_ID를 확인하세요.")
            self.wait(0.2)
        # Creates the publisher now: a new one needs a moment before the robot hears it.
        self.ros.stop_wheels()

    def confirm_load(self):
        self.loaded += 1
        self.ros.publish_load(self.loaded)
        self._show()

    def deliver_if_full(self):
        if self.loaded < self.config["capacity"]:
            return
        if not self.config["deliver"]:
            raise DeviceFault(f"TurtleBot3 적재함이 찼습니다({self.loaded}장). 비운 뒤 복구하고 다시 시작하세요.")
        self.state = "하역 위치로 이동"
        self._drive(self.config["unload_pose"])
        self.state = "하역 대기"
        self.wait(self.config["unload_wait_s"])
        self.state = "적재 위치로 복귀"
        self._drive(self.config["load_pose"])
        self.loaded, self.trips = 0, self.trips + 1
        self.ros.publish_load(0)
        self._show()

    def _await(self, future, limit):
        while not future.done():
            if time.monotonic() > limit:
                raise DeviceFault("TurtleBot3가 제시간에 도착하지 못했습니다.")
            self.wait(0.1)
        return future.result()

    def _drive(self, pose):
        limit = time.monotonic() + self.config["drive_timeout_s"]
        self.goal = self.ros.navigate(pose)
        # If the line stops before Nav2 answers, the goal must be cancelled once it is accepted.
        self.goal.add_done_callback(lambda f: self.halted and f.result().cancel_goal_async())
        handle = self._await(self.goal, limit)
        if not handle.accepted:
            raise DeviceFault("Nav2가 이동 목표를 거부했습니다. 지도와 초기 위치를 확인하세요.")
        result = self._await(handle.get_result_async(), limit)
        self.goal = None
        if result.status != self.SUCCEEDED:
            raise DeviceFault(f"TurtleBot3 이동 실패 (상태 {result.status}).")

    def halt(self, reason):
        self.halted = True
        goal = self.goal
        if goal and goal.done():
            goal.result().cancel_goal_async()
        self.state = reason

        def brake():
            # Nav2 may send a few more commands while it cancels.
            for _ in range(20):
                self.ros.stop_wheels()
                time.sleep(0.05)
        self.ros.stop_wheels()
        if self.config["deliver"]:
            Thread(target=brake, daemon=True).start()

    def ready(self):
        # A full tray only leaves this state after the operator emptied it.
        if self.loaded >= self.config["capacity"]:
            self.loaded = 0
        self.halted = False
        self._show()

    def close(self):
        self.ros.close()


# --- Cell --------------------------------------------------------------------------------

def taught_path(root):
    return state_dir(root) / "so101_poses.json"


def load_taught(root):
    path = taught_path(root)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


class HardwareCell:
    """The same interface as SimulatedCell, backed by the real devices."""
    simulated = False

    def __init__(self, root, count, wait, stopping=lambda: False, config=None):
        """dobot.enabled false: defective boards are taken away by hand, and the camera sees them go.
        conveyor.release_mm unset: good boards are carried on until the camera no longer sees them."""
        self.config = config or load_config(root, optional=HAND_REMOVAL_KEYS)
        self.remaining, self.devices = count, []
        dobot_on = self.config["dobot"].get("enabled", True)
        path = state_dir(root) / "calibration.json"
        if dobot_on and not self.config["dobot"].get("pick_mm") and not path.is_file():
            raise DeviceFault("카메라-Dobot 캘리브레이션이 없습니다. pcb_line_devices.py calibrate를 먼저 실행하세요.")
        self.calibration = Calibration.load(path) if path.is_file() else None
        try:
            self.camera = self._add(RealSense(self.config["camera"], wait))
            self.camera.calibration = self.calibration
            if dobot_on:
                link = open_dobot(self.config["dobot"]["port"])
                self.dobot = self._add(DobotArm(link, self.config["dobot"], wait, self.camera.pick_missed,
                                                pallet_path=state_dir(root) / "pallet.json",
                                                before_pick=self.camera.before_pick))
            else:
                self.dobot = self._add(Operator(wait, self.camera))
            self.conveyor = self._add(Conveyor(BeltHub(self.config["conveyor"]), self.camera,
                                               self.config["conveyor"], wait, stopping))
            self.conveyor.paused = lambda: getattr(self.dobot, "pallet_full", False)
            self.arm = self._add(
                SoArm(ServoBus(open_serial(self.config["arm"]["port"], 1_000_000)), self.config["arm"], wait,
                      load_taught(root)) if self.config["arm"]["enabled"] else Disabled(wait, SoArm.name))
            self.agv = self._add(TurtleBot(RosLink(), self.config["agv"], wait)
                                 if self.config["agv"]["enabled"] and self.config["arm"]["enabled"]
                                 else Disabled(wait, TurtleBot.name))
        except Exception:
            self.close()
            raise

    def _add(self, device):
        self.devices.append(device)
        return device

    def prepare(self):
        """First motion of a run, one robot at a time; the Dobot is homed first, every time."""
        if isinstance(self.dobot, DobotArm):
            self.dobot.home()
        for device in self.devices:
            if hasattr(device, "prepare"):
                device.prepare()

    def next_board(self):
        if not self.remaining:
            return None
        self.remaining -= 1
        return {"truth": None, "source": "D435i"}

    def take_fault(self, kind):
        return False

    def close(self):
        for device in self.devices:
            try:
                device.close()
            except Exception as error:
                print(f"{device.name} 연결 해제 실패: {error}")


# --- command line ------------------------------------------------------------------------

def _confirm(action):
    print(f"\n{action}\n작업 반경에 사람과 물건이 없고, 물리 비상정지(또는 전원 스위치)에 손이 닿는지 확인하세요.")
    if input("계속하려면 yes 입력: ").strip() != "yes":
        raise SystemExit("취소했습니다.")


def _guarded(devices, action):
    """Run a motion; Ctrl+C or any error stops the devices before the program ends."""
    try:
        action()
    except BaseException as error:
        for device in devices:
            try:
                device.halt("정지")
            except Exception as failure:
                print(f"!! {device.name} 정지 실패, 전원을 끄세요: {failure}")
        if isinstance(error, (KeyboardInterrupt, DeviceFault)):
            raise SystemExit(f"정지: {error or 'Ctrl+C'}")
        raise


def cmd_check(args):
    config, failed = load_config(motion=False), False

    def dobot():
        link = open_dobot(config["dobot"]["port"])
        from pcb_line_sim import dobot_fk
        pose = link.pose()
        error = math.dist(dobot_fk(*pose[4:7]), pose[:3])
        text = (f"x={pose[0]:.1f} y={pose[1]:.1f} z={pose[2]:.1f} mm, 알람 {link.alarms() or '없음'}, "
                f"기구학 모델과 차이 {error:.1f} mm")
        link.serial.close()
        return text

    def belt():
        hub = BeltHub(config["conveyor"])
        try:
            hub.connect(time.sleep)
            hub.stop()
            hub.gaps.clear()
            time.sleep(5)
            gaps, trips = [*hub.gaps, time.monotonic() - hub.reported], list(hub.trips)
            if len(gaps) < 2:
                raise DeviceFault(hub._silence())
            verdict = ("" if trips and max(trips) < pi.LEASE_S - pi.POLL_S else
                       f" · 왕복이 {1000 * (pi.LEASE_S - pi.POLL_S):.0f} ms를 넘으면 벨트가 스스로 멈춥니다")
            trip = f"왕복 평균 {1000 * sum(trips) / len(trips):.0f} ms, 최대 {1000 * max(trips):.0f} ms" if trips else "왕복 측정 없음"
            return (f"라즈베리파이 연결됨 (정지), 보고 간격 평균 {5000 / (len(gaps) - 1):.0f} ms, "
                    f"최대 {1000 * max(gaps):.0f} ms, {trip}{verdict}")
        finally:
            hub.close()

    def camera():
        device = RealSense(config["camera"], time.sleep)
        try:
            frame = device.capture()
        finally:
            device.close()
        try:
            board = locate_board(frame)
            return (f"{frame.shape[1]}x{frame.shape[0]}, PCB 중심 {tuple(round(v) for v in board.center)} px, "
                    f"긴 변 {max(board.size):.0f} px (960 이상 권장)")
        except BoardNotFound:
            return f"{frame.shape[1]}x{frame.shape[0]}, PCB 없음"

    def arm():
        device = SoArm(ServoBus(open_serial(config["arm"]["port"], 1_000_000)), config["arm"], time.sleep, load_taught(ROOT))
        try:
            device.verify()
            return f"서보 위치 {[device.bus.position(s) for s in range(1, 7)]}, 티칭 {'있음' if device.taught else '없음'}"
        finally:
            device.close()

    def agv():
        ros = RosLink()
        try:
            time.sleep(2)
            return "연결됨" if ros.robot_online() else "ROS 2 실행됨, TurtleBot3 bringup을 찾지 못함"
        finally:
            ros.close()

    checks = [("Dobot", dobot, True), ("컨베이어", belt, True), ("D435i", camera, True),
              ("SO-ARM101", arm, config["arm"]["enabled"]), ("TurtleBot3", agv, config["agv"]["enabled"])]
    for name, action, enabled in checks:
        try:
            print(f"[{'확인' if enabled else '제외'}] {name}: {action() if enabled else '사용 안 함'}")
        except Exception as error:
            failed = True
            print(f"[실패] {name}: {error}")
    try:
        load_config()
    except DeviceFault as error:
        print(f"[설정] {error}")
    raise SystemExit(failed)


def belt_colour(frame, roi):
    """Median colour of the dark pixels in the roi (the belt) and its colour strength."""
    import numpy as np
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    pixels = frame[y0:y1:4, x0:x1:4].reshape(-1, 3).astype(int)
    dark = pixels[pixels.max(axis=1) < 110]
    if not len(dark):
        return None, None
    colour = np.median(dark, axis=0).astype(int)
    return [int(v) for v in colour], int(colour.max() - colour.min())


def robot_view(frame, calibration, lock_x=None, offset=None):
    """The board in Dobot coordinates for the picture, or None: (dict, text). No motion.
    offset: pick_offset_mm, to show where the cup would go as well."""
    if calibration is None:
        return None, "no calibration: run calibrate to see Dobot coordinates"
    try:
        found = locate_on_belt(frame, calibration)
    except Exception as error:                     # a wild calibration can fail inside the warp
        return None, f"Dobot coordinates unavailable: {type(error).__name__}"
    dx, dy = (list(offset or []) + [0, 0])[:2]
    pick = (found["x_mm"] + dx, found["y_mm"] + dy)
    text = f"Dobot x {found['x_mm']:.1f}  y {found['y_mm']:.1f} mm"
    if dx or dy:
        text += f"  -> pick x {pick[0]:.1f}  y {pick[1]:.1f} (offset {dx:+.1f}, {dy:+.1f})"
    if lock_x is not None:
        text += f"  camera-side limit x {lock_x:.1f}: " + ("ok" if pick[0] <= lock_x + DobotArm.LOCK_SLACK_MM else "PAST IT")
    return found, text


def watch_picture(frame, board, whole, roi, axis, mask=None, colour=None, robot=None, calibration=None):
    """What the belt stop sees: roi, the centre line with its stop band, the board and its offset.

    mask: board_mask output, drawn in red where pixels count as board. colour: text about the camera.
    robot: robot_view output; calibration: draws the markers it was fitted on, with their Dobot X, Y.
    """
    import cv2
    import numpy as np
    image = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    height, width = image.shape[:2]
    if mask is not None:
        counted = cv2.resize(mask[0], (width, height), interpolation=cv2.INTER_NEAREST) > 0
        image[counted] = (0.5 * image[counted] + (0, 0, 127)).astype(np.uint8)
    x0, y0, x1, y1 = roi or (0, 0, width, height)
    cv2.rectangle(image, (x0, y0), (x1, y1), (0, 215, 255), 3)
    lines = []
    for index, (name, size) in enumerate((("x", width), ("y", height))):
        if axis in (None, name):
            band, middle = round(Conveyor.CENTER * size), round(stop_point(roi, image.shape, index))
            if name == "x":
                cv2.rectangle(image, (middle - band, y0), (middle + band, y1), (255, 200, 0), 2)
            else:
                cv2.rectangle(image, (x0, middle - band), (x1, middle + band), (255, 200, 0), 2)
    if board is None:
        lines.append("no board in roi")
    else:
        cv2.polylines(image, [np.int32(board.corners)], True, (0, 220, 0) if whole else (0, 140, 255), 4)
        center = board.center
        offsets = {name: (center[i] - stop_point(roi, image.shape, i)) / (width, height)[i] for i, name in enumerate("xy")}
        lines.append(f"board {max(board.size):.0f} px" + ("" if whole else "  (cut off by the roi or image edge)"))
        lines.append("  ".join(f"{name} offset {value * 100:+.1f}%" for name, value in offsets.items()
                               if axis in (None, name)) + f"  (stop within +-{Conveyor.CENTER * 100:.0f}%)")
    if calibration is not None:
        for px, py, rx, ry in calibration.pairs or []:
            cv2.circle(image, (round(px), round(py)), 14, (255, 0, 255), 3)
            cv2.putText(image, f"({rx:.0f},{ry:.0f})", (round(px) + 18, round(py) - 10), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (255, 0, 255), 2, cv2.LINE_AA)
        lines.append(f"calibration: {calibration.points} markers (magenta), RMSE {calibration.rmse_mm:.1f} mm"
                     if calibration.rmse_mm is not None else f"calibration: {calibration.points} markers")
    if robot is not None:
        found, text = robot
        if found:
            x, y = (round(v) for v in found["center_px"])
            cv2.drawMarker(image, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 40, 4)
        lines.append(text)
    if colour:
        lines.append(colour)
    for row, text in enumerate(lines):
        cv2.putText(image, text, (20, 50 + 45 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 6, cv2.LINE_AA)
        cv2.putText(image, text, (20, 50 + 45 * row), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def cmd_watch(args):
    """Live camera with what the belt stop sees, without moving anything. Slide a board by hand.

    Keys: q quit, m show the pixels taken for the board, [ ] white balance -/+ 200 K,
    - = exposure -/+ 15 %, a toggle auto white balance, r drag ROI, c clear ROI,
    s save exposure, white balance and roi to the settings file.
    """
    import cv2
    config = load_config(motion=False)
    camera_config = config["camera"]
    axis = camera_config.get("belt_axis") if camera_config.get("belt_axis") in ("x", "y") else None
    device = RealSense(camera_config, time.sleep)
    exposure, balance = camera_config["exposure"], camera_config["white_balance"]
    manual_exposure = exposure if isinstance(exposure, (int, float)) else 90
    manual_balance = balance if isinstance(balance, (int, float)) else 6100
    window, shown, printed, masked = "belt watch (q: quit)", True, 0.0, False
    path = state_dir(ROOT) / "calibration.json"
    calibration = Calibration.load(path) if path.is_file() else None
    lock_x = config["dobot"].get("lock_x_mm")
    print("보드를 손으로 벨트 위에서 밀어 보세요. 노란 사각형=roi, 파란 띠=멈추는 범위(roi 가운데), "
          "초록=보드 전체가 보임, 주황=잘림.\n"
          "키: m=보드로 보는 픽셀(빨강) 보기, [와 ]=화이트밸런스 -/+200K, -와 = 는 노출 -/+15%, "
          "a=자동 화이트밸런스 토글, r=ROI 드래그 선택, c=ROI 초기화, s=노출/화이트밸런스/ROI 저장, q=종료")
    try:
        while True:
            frame = device._frame()
            board, whole = device.find_board(frame)
            robot = (robot_view(frame, calibration, lock_x, config["dobot"].get("pick_offset_mm"))
                     if board is not None else None)
            colour, strength = belt_colour(frame, camera_config["roi"])
            wb_text = "auto" if balance == "auto" else f"{balance} K"
            camera = (f"exposure {exposure}  white balance {wb_text}" +
                      (f"  belt RGB {colour} strength {strength}" if colour else "") +
                      (f"  (pixels near belt {device.belt} ignored)" if device.belt else ""))
            if time.monotonic() - printed > 0.5:
                printed = time.monotonic()
                if board is None:
                    text = "보드 없음"
                else:
                    center = [round(v) for v in board.center]
                    offsets = [(board.center[i] - stop_point(camera_config["roi"], frame.shape, i)) / frame.shape[1 - i]
                               for i in (0, 1)]
                    text = (f"보드 중심 {center} px, 긴 변 {max(board.size):.0f} px, "
                            f"x {offsets[0] * 100:+.1f}% / y {offsets[1] * 100:+.1f}%" + ("" if whole else " · 잘림(정지 판단 안 함)"))
                belt = (f" | 벨트 색 {colour}, 색 강도 {strength}" +
                        (f" → 벨트 색 {device.belt} 근처는 보드에서 제외" if device.belt else "") if colour else "")
                print(text + belt + (f" | {robot[1]}" if robot else ""))
            if not shown:
                continue
            try:
                picture = watch_picture(frame, board, whole, camera_config["roi"], axis,
                                        board_mask(frame) if masked else None, camera, robot, calibration)
                cv2.imshow(window, cv2.resize(picture, None, fx=0.5, fy=0.5))
                key = cv2.waitKey(1) & 0xFF
            except cv2.error:
                shown = False                      # no display (SSH): keep printing
                print("화면을 띄울 수 없어 숫자만 출력합니다. Ctrl+C로 종료")
                continue
            if key == ord("q"):
                break
            if key == ord("m"):
                masked = not masked
            elif key == ord("a"):
                balance = manual_balance if balance == "auto" else "auto"
                exposure, balance = device.set_colour(exposure, balance)
                if isinstance(balance, (int, float)):
                    manual_balance = balance
                wb_label = "auto" if balance == "auto" else f"{balance} K"
                print(f"노출 {exposure}, 화이트밸런스 {wb_label}, 벨트 색 다시 측정: {device.measure_belt()}")
            elif key in (ord("["), ord("]"), ord("-"), ord("=")):
                if key in (ord("["), ord("]")) and balance == "auto":
                    balance = manual_balance
                if key in (ord("-"), ord("=")) and exposure == "auto":
                    exposure = manual_exposure
                if key in (ord("["), ord("]")):
                    balance += {ord("["): -200, ord("]"): 200}[key]
                if key in (ord("-"), ord("=")):
                    exposure *= {ord("-"): 1 / 1.15, ord("="): 1.15}[key]
                exposure, balance = device.set_colour(exposure, balance)
                if isinstance(exposure, (int, float)):
                    manual_exposure = exposure
                if isinstance(balance, (int, float)):
                    manual_balance = balance
                wb_label = "auto" if balance == "auto" else f"{balance} K"
                print(f"노출 {exposure}, 화이트밸런스 {wb_label}, 벨트 색 다시 측정: {device.measure_belt()}")
            elif key == ord("r"):
                old_roi = camera_config["roi"]
                camera_config["roi"] = []
                raw = device._frame()
                camera_config["roi"] = old_roi
                roi_win = "select ROI (Enter: ok, Esc: cancel)"
                preview = cv2.resize(cv2.cvtColor(raw, cv2.COLOR_RGB2BGR), None, fx=0.5, fy=0.5)
                try:
                    rx, ry, rw, rh = cv2.selectROI(roi_win, preview, fromCenter=False, showCrosshair=True)
                finally:
                    cv2.destroyWindow(roi_win)
                if rw > 0 and rh > 0:
                    new_roi = [max(0, round(rx * 2)), max(0, round(ry * 2)),
                               min(raw.shape[1], round((rx + rw) * 2)), min(raw.shape[0], round((ry + rh) * 2))]
                    if new_roi[0] < new_roi[2] and new_roi[1] < new_roi[3]:
                        camera_config["roi"] = new_roi
                        device.measure_belt()
                        print(f"ROI 적용: {new_roi} (s 키로 저장)")
            elif key == ord("c"):
                camera_config["roi"] = []
                device.measure_belt()
                print("ROI 초기화 (전체 화면, s 키로 저장)")
            elif key == ord("s"):
                saved = json.loads((ROOT / CONFIG_NAME).read_text(encoding="utf-8"))
                saved["camera"].update(exposure=exposure, white_balance=balance, roi=camera_config["roi"])
                (ROOT / CONFIG_NAME).write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"저장: camera.exposure={exposure}, camera.white_balance={balance}, camera.roi={camera_config['roi']}")
    except KeyboardInterrupt:
        pass
    finally:
        device.close()
        if shown:
            cv2.destroyAllWindows()


def cmd_snapshot(args):
    from PIL import Image
    full_config = load_config(root=ROOT, motion=False)
    camera_cfg = dict(full_config["camera"])
    if getattr(args, "white_balance", None) is not None:
        camera_cfg["white_balance"] = _parse_cli_camera_setting(args.white_balance, "white_balance")
    if getattr(args, "exposure", None) is not None:
        camera_cfg["exposure"] = _parse_cli_camera_setting(args.exposure, "exposure")
    if getattr(args, "roi", None) is not None:
        camera_cfg["roi"] = _parse_roi(args.roi, camera_cfg.get("width"), camera_cfg.get("height"))
    camera_cfg["exposure"] = _camera_setting(camera_cfg["exposure"], "exposure")
    camera_cfg["white_balance"] = _camera_setting(camera_cfg["white_balance"], "white_balance")
    camera_cfg["roi"] = _parse_roi(camera_cfg.get("roi", []), camera_cfg.get("width"), camera_cfg.get("height"))
    device = RealSense(camera_cfg, time.sleep)
    try:
        path = Path(args.out) if getattr(args, "out", None) else state_dir(ROOT) / "snapshot.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        frame = device.capture()
        Image.fromarray(frame).save(path)
    finally:
        device.close()
    if getattr(args, "save", False):
        full_config["camera"].update(exposure=camera_cfg["exposure"],
                                     white_balance=camera_cfg["white_balance"],
                                     roi=camera_cfg["roi"])
        (ROOT / CONFIG_NAME).write_text(json.dumps(full_config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"저장: {path} (exposure={camera_cfg['exposure']}, white_balance={camera_cfg['white_balance']}, roi={camera_cfg['roi']})")
    if getattr(args, "save", False):
        print(f"설정 저장: {ROOT / CONFIG_NAME}")
    if hasattr(frame, "shape"):
        clipped = float((frame >= 250).all(axis=2).mean() * 100)
        try:
            board = locate_board(frame)
            print(f"진단: 흰색 포화 {clipped:.1f}%, 보드 검출 {board.size[0]:.0f}x{board.size[1]:.0f} px "
                  f"(긴 변 {max(board.size):.0f} px)")
        except BoardNotFound:
            print(f"진단: 흰색 포화 {clipped:.1f}%, 보드 미검출")
        except ImportError:
            print(f"진단: 흰색 포화 {clipped:.1f}%")


def cmd_pose(args):
    """Tool position, the four joint angles, and what they mean for a locked X. No motion."""
    config = load_config(motion=False)["dobot"]
    link = open_dobot(config["port"])
    try:
        x, y, z, r, *joints = link.pose()
    finally:
        link.serial.close()
    print(f"{x:.2f},{y:.2f}   (z={z:.2f} mm)")
    print(f"TCP  x {x:.2f}  y {y:.2f}  z {z:.2f} mm  r {r:.2f}°")
    print("관절 J1(베이스 회전) {:.2f}°  J2(뒤팔) {:.2f}°  J3(앞팔) {:.2f}°  J4(손목) {:.2f}°".format(*joints))
    from pcb_line_sim import dobot_fk
    fx, fy, fz = dobot_fk(*joints[:3])
    gap = math.dist((fx, fy, fz), (x, y, z))
    print(f"관절로 계산한 흡착컵 끝  x {fx:.1f}  y {fy:.1f}  z {fz:.1f} mm · 보고값과 {gap:.1f} mm 차이" +
          (" (일치: 좌표는 흡착컵 끝 기준)" if gap < 2 else " → 공구 설정이나 팔 길이 모델을 확인하세요"))
    lock = config.get("lock_x_mm")
    if lock is None:
        print(f"X를 고정하려면 pcb_line_devices.json의 dobot에 \"lock_x_mm\": {x:.1f} 를 넣으세요.")
    else:
        note = ("" if abs(x - lock) <= DobotArm.ARRIVED_MM else
                " → 카메라 쪽 한계를 넘어 이 상태로는 움직이지 않습니다" if x > lock else " (한계보다 Dobot 쪽: 움직일 수 있음)")
        print(f"카메라 쪽 X 한계 {lock:.1f} mm와의 차이 {x - lock:+.2f} mm{note}")


def cmd_home(args):
    _confirm("Dobot이 원점 복귀를 하며 크게 회전합니다.")
    link = open_dobot(load_config(motion=False)["dobot"]["port"])
    arm = DobotArm(link, {}, time.sleep, None)

    def run():
        link.clear_alarms()
        link.start_queue()
        arm.homing()
    _guarded([arm], run)
    link.serial.close()
    print("원점 복귀 완료")


def cmd_lift(args):
    """Find the PCB, pick it at its centre, raise it, hold it, then put it back."""
    if not (0 < args.height <= 150 and 0 <= args.hold <= 60):
        raise SystemExit("--height는 0~150 mm, --hold는 0~60초로 지정하세요.")
    # The reject bin is not visited, so it may still be unmeasured.
    config = load_config(only=("dobot", "camera"), optional={f"dobot.reject_bin_mm[{i}]" for i in range(3)})
    path = state_dir(ROOT) / "calibration.json"
    if not path.is_file():
        raise SystemExit("카메라-Dobot 캘리브레이션이 없습니다. 먼저 python pcb_line_devices.py calibrate 를 실행하세요.")
    camera = RealSense(config["camera"], time.sleep)
    camera.calibration = Calibration.load(path)
    picture = state_dir(ROOT) / "lift_check.png"
    try:
        camera.flush()
        frame = camera._frame()
        board, whole = camera.find_board(frame)
        try:
            found = locate_on_belt(frame, camera.calibration)
        finally:
            # What the camera took for the board, before anything moves: open it if the numbers look wrong.
            import cv2
            view = (robot_view(frame, camera.calibration, config["dobot"].get("lock_x_mm"),
                               config["dobot"].get("pick_offset_mm")) if board else None)
            cv2.imwrite(str(picture), watch_picture(frame, board, whole, config["camera"]["roi"],
                                                    config["camera"].get("belt_axis"), robot=view,
                                                    calibration=camera.calibration))
            print(f"확인 사진: {picture}")
    finally:
        camera.close()
    dx, dy, dz = [float(v) for v in (list(config["dobot"].get("pick_offset_mm") or []) + [0, 0, 0])[:3]]
    pick = (found["x_mm"] + dx, found["y_mm"] + dy, config["dobot"]["belt_z_mm"] + dz)
    print(f"PCB 중심: 화면 ({found['center_px'][0]:.0f}, {found['center_px'][1]:.0f}) px → "
          f"카메라가 계산한 Dobot x {found['x_mm']:.1f}, y {found['y_mm']:.1f} mm")
    if config["dobot"].get("pick_mm"):
        pick = tuple(config["dobot"]["pick_mm"])
        print(f"흡착 위치: 고정 위치 dobot.pick_mm x {pick[0]:.1f}, y {pick[1]:.1f}, z {pick[2]:.1f} mm (라인과 같은 자리)")
    else:
        print(f"흡착 위치: x {pick[0]:.1f}, y {pick[1]:.1f}, z {pick[2]:.1f} mm (보정 {dx:+.1f}, {dy:+.1f}, {dz:+.1f})")
    _confirm(f"Dobot이 이 좌표로 {'원호(MoveC)로 ' if getattr(args, 'arc', False) else ''}내려가 PCB를 흡착하고 "
             f"{args.height:g} mm 올린 뒤 {args.hold:g}초 유지하고 " +
             ("그 자리에서 놓습니다(떨어뜨림)." if args.drop else "다시 내려놓습니다."))
    link = open_dobot(config["dobot"]["port"])
    arm = DobotArm(link, config["dobot"], time.sleep, lambda: False)

    def run():
        arm.start()
        arm.lift(found["x_mm"], found["y_mm"], args.height, args.hold, put_back=not args.drop,
                 arc=getattr(args, "arc", False))
    try:
        _guarded([arm], run)
    except SystemExit:
        if arm.last is not None:                   # it got past the checks, so it may hold the board
            print("흡착이 켜진 채 멈췄을 수 있습니다. 보드를 받친 뒤 python pcb_line_devices.py release 로 흡착을 끄세요.")
        raise
    finally:
        link.serial.close()
    print(f"완료: 흡착 위치 오차 {arm.last['error_mm']:.1f} mm (Dobot이 보고한 위치와 목표의 거리)")


def cmd_pick_offset(args):
    """Measure pick_offset_mm: where the camera puts a resting board, against where the cup goes by hand."""
    config = load_config(only=("dobot", "camera"), optional={f"dobot.reject_bin_mm[{i}]" for i in range(3)})
    path = state_dir(ROOT) / "calibration.json"
    if not path.is_file():
        raise SystemExit("카메라-Dobot 캘리브레이션이 없습니다. 먼저 python pcb_line_devices.py calibrate 를 실행하세요.")
    print("보드를 벨트가 멈추는 자리(roi 가운데)에 놓고, Dobot 팔은 화면 밖으로 치워 두세요.")
    input("준비되면 Enter: ")
    camera = RealSense(config["camera"], time.sleep)
    camera.calibration = Calibration.load(path)
    try:
        found = camera.locate()
    finally:
        camera.close()
    print(f"카메라가 계산한 보드 중심: Dobot x {found['x_mm']:.1f}, y {found['y_mm']:.1f} mm")
    input("Dobot 팔의 잠금 해제 버튼을 누른 채, 흡착컵을 보드 중심에 흡착할 깊이로 대고 Enter: ")
    link = open_dobot(config["dobot"]["port"])
    try:
        x, y, z = link.pose()[:3]
    finally:
        link.serial.close()
    offset = [round(x - found["x_mm"], 1), round(y - found["y_mm"], 1), round(z - config["dobot"]["belt_z_mm"], 1)]
    print(f"흡착컵 위치: x {x:.1f}, y {y:.1f}, z {z:.1f} mm → 보정값 pick_offset_mm = {offset} "
          f"(x, y는 카메라 값 기준, z는 belt_z_mm {config['dobot']['belt_z_mm']} 기준)")
    lock = config["dobot"].get("lock_x_mm")
    if lock is not None and x > lock + DobotArm.LOCK_SLACK_MM:
        print(f"주의: 이 위치 x {x:.1f}는 카메라 쪽 한계 lock_x_mm {lock}를 넘습니다. 카메라와 부딪히지 않는다면 "
              f"lock_x_mm를 {x + 3:.0f} 정도로 올려야 이 위치에서 흡착할 수 있습니다.")
    if input("pcb_line_devices.json에 저장할까요? (yes): ").strip() == "yes":
        saved = json.loads((ROOT / CONFIG_NAME).read_text(encoding="utf-8"))
        saved["dobot"]["pick_offset_mm"] = offset
        (ROOT / CONFIG_NAME).write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding="utf-8")
        print("저장했습니다. 움직이는 명령 전에 python pcb_line_devices.py home 으로 원점 복귀하세요.")


def cmd_release(args):
    """Stop the Dobot queue and turn the suction off, e.g. after a stop with a board still held."""
    link = open_dobot(load_config(motion=False)["dobot"]["port"])
    try:
        link.force_stop()
        link.suction(False)
    finally:
        link.serial.close()
    print("Dobot 정지, 흡착 꺼짐")


def click_point(frame, title):
    """Show a frame and return the pixel clicked (full resolution), or None if skipped with Esc."""
    import cv2
    scale, chosen = 0.5, []
    image = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), None, fx=scale, fy=scale)

    def mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN:
            chosen[:] = [(x / scale, y / scale)]
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, mouse)
    while True:
        shown = image.copy()
        if chosen:
            x, y = (round(v * scale) for v in chosen[0])
            cv2.drawMarker(shown, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 30, 2)
        cv2.imshow(title, shown)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and chosen:
            break
        if key == 27:
            chosen.clear()
            break
    cv2.destroyWindow(title)
    return chosen[0] if chosen else None


def cmd_calibrate(args):
    """Pair camera pixels with Dobot positions by hand and save the camera-to-Dobot transform."""
    config = load_config(motion=False)
    camera = RealSense({**config["camera"], "roi": []}, time.sleep)     # markers may lie outside the roi
    link = open_dobot(config["dobot"]["port"])
    pixels, robot, heights = [], [], []
    print("마커(작은 점 스티커 등)를 PCB 윗면과 같은 높이에, 보드가 멈추는 자리를 둘러싸게 5곳 이상 놓습니다.\n"
          "한 점마다: ① 팔을 화면 밖으로 치우고 화면에서 마커 중심을 클릭 → Enter (건너뛰기 Esc)\n"
          "           ② Dobot 팔의 잠금 해제 버튼을 누른 채 흡착컵 끝을 마커 중심에 닿게 하고 Enter")
    try:
        while True:
            answer = input(f"\n[{len(pixels) + 1}번째 점] 팔을 치우고 Enter (다 했으면 q): ").strip().lower()
            if answer == "q":
                break
            point = click_point(camera.capture(), "click the marker centre, then Enter (Esc: skip)")
            if point is None:
                continue
            input("흡착컵 끝을 그 마커에 닿게 하고 Enter: ")
            x, y, z = link.pose()[:3]
            pixels.append(point)
            robot.append((x, y))
            heights.append(z)
            print(f"  화면 ({point[0]:.0f}, {point[1]:.0f}) px ↔ Dobot ({x:.1f}, {y:.1f}) mm, z {z:.1f}")
    finally:
        camera.close()
        link.serial.close()
    if len(pixels) < 4:
        raise SystemExit("4점 이상 필요합니다 (정확도 확인에는 5점 이상).")
    result = Calibration.fit(pixels, robot)
    # Each marker judged by the others: fit without it and see where it lands. A clicked marker paired
    # with a different one touched stands out here, while a fit that includes it spreads its error.
    misses = []
    for index, (p, r) in enumerate(zip(pixels, robot)):
        others = [i for i in range(len(pixels)) if i != index]
        try:
            alone = Calibration.fit([pixels[i] for i in others], [robot[i] for i in others]) if len(others) >= 5 else result
        except ValueError:
            alone = result
        misses.append(math.dist(alone.to_mm(p), r))
    typical = sorted(misses)[len(misses) // 2]
    print("\n점별 오차 (나머지 점으로 계산한 위치와 흡착컵이 닿은 위치의 거리):")
    for number, (p, r, miss) in enumerate(zip(pixels, robot, misses), 1):
        flag = "  ← 의심: 클릭한 마커와 닿은 마커가 다르거나 높이가 다를 수 있음" if miss > max(5.0, 3 * typical) else ""
        print(f"  {number:2d}. 화면 ({p[0]:.0f}, {p[1]:.0f}) ↔ Dobot ({r[0]:.1f}, {r[1]:.1f}) · 오차 {miss:.1f} mm{flag}")
    path = state_dir(ROOT) / "calibration.json"
    result.save(path)
    print(f"저장: {path}\n마커 {result.points}점 · 재투영 오차 RMSE {result.rmse_mm:.2f} mm (목표 ±3 mm)\n"
          f"닿았을 때 z 평균 {sum(heights) / len(heights):.1f} mm → dobot.belt_z_mm의 참고값")
    if result.points == 4:
        print("4점은 항상 오차 0으로 맞으므로, 정확도를 확인하려면 마커를 5점 이상 사용하세요.")
    print("팔을 손으로 옮겼으니, 움직이는 명령(lift 등) 전에 python pcb_line_devices.py home 으로 원점 복귀하세요.")


def cmd_teach(args):
    config = load_config(motion=False)["arm"]
    device = SoArm(ServoBus(open_serial(config["port"], 1_000_000)), config, time.sleep, None)
    device.verify()
    _confirm("토크를 끕니다. 팔이 떨어지므로 손으로 받치세요.")
    device.relax()
    read = lambda: {joint: device.bus.position(servo) for joint, servo in device.JOINTS.items()}
    taught = {"homing": {str(s): device.bus.read(s, device.bus.HOMING) for s in range(1, 7)}, "poses": {}}
    for name, label in device.POSES.items():
        input(f"팔을 '{label}' 자세로 옮기고 Enter: ")
        taught["poses"][name] = read()
    input("그리퍼를 보드가 들어갈 만큼 벌리고 Enter: ")
    taught["gripper_open"] = device.bus.position(device.GRIPPER)
    input("그리퍼를 아무것도 잡지 않은 채 완전히 닫고 Enter: ")
    taught["gripper_closed"] = device.bus.position(device.GRIPPER)
    if abs(taught["gripper_open"] - taught["gripper_closed"]) < 3 * config["grip_margin_ticks"]:
        raise SystemExit("그리퍼를 벌린 위치와 닫은 위치가 너무 가깝습니다. 다시 실행하세요.")
    path = taught_path(ROOT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(taught, indent=2), encoding="utf-8")
    device.close()
    print(f"저장: {path}\n먼저 낮은 speed_ticks_s로 'arm' 명령을 실행해 경로를 확인하세요.")


def stop_overrun(fed, rest, size):
    """How far a board ran on after the stop was decided, from Conveyor.fed. Pixels along the travel.

    None if the belt did not move or no motion was seen. overrun_s is that distance at the speed seen
    just before: camera, program, Wi-Fi and motor together.
    """
    path = fed.get("path", [])
    if len(path) < 3 or fed["lapses"]:
        return None
    times, offsets = [t - path[0][0] for t, _ in path], [v for _, v in path]
    middle, centre = sum(times) / len(times), sum(offsets) / len(offsets)
    spread = sum((t - middle) ** 2 for t in times)
    speed = sum((t - middle) * (v - centre) for t, v in zip(times, offsets)) / spread if spread else 0.0
    if abs(offsets[-1] - offsets[0]) < 0.01 or not speed:
        return None
    direction = 1 if speed > 0 else -1
    overrun = (rest - offsets[-1]) * direction
    return {"rest_px": rest * direction * size, "overrun_px": overrun * size, "speed_px_s": abs(speed) * size,
            "overrun_s": overrun / abs(speed), "confirm_s": fed["confirm_s"]}


def save_overruns(rows, delay_ms, scale, root):
    """Append the runs to stop_test.csv and print their summary."""
    if not rows:
        return print("밀린 거리를 잰 기록이 없습니다. 보드를 화면 중앙에서 떨어진 투입구에 놓고 다시 하세요.")
    path = state_dir(root) / "stop_test.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = ("rest_px", "overrun_px", "speed_px_s", "overrun_s", "confirm_s", "trip_s")
    new = not path.exists()
    with path.open("a", encoding="utf-8") as file:
        if new:
            file.write("time,stop_delay_ms,mm_per_px," + ",".join(keys) + "\n")
        for row in rows:
            values = ["" if row[key] is None else f"{row[key]:.4f}" for key in keys]
            file.write(f"{row['time']},{delay_ms:g},{'' if scale is None else f'{scale:.5f}'}," + ",".join(values) + "\n")

    def line(label, values):
        mean, worst = sum(values) / len(values), max(values, key=abs)
        text = f"{label}: 평균 {mean:+.0f}px, 최대 {worst:+.0f}px"
        print(text if scale is None else text + f" (평균 {mean * scale:+.1f}mm, 최대 {worst * scale:+.1f}mm)")
    print(f"\n[밀림 시험] {len(rows)}회 · 일부러 늦춘 시간 {delay_ms:g} ms")
    line("정지 명령 뒤 밀린 거리", [row["overrun_px"] for row in rows])
    line("화면 중앙에서 멈춘 위치", [row["rest_px"] for row in rows])
    print(f"정지 명령부터 멈출 때까지: 평균 {sum(row['overrun_s'] for row in rows) / len(rows) * 1000:.0f} ms (카메라·모터 포함)")
    trips = [row["trip_s"] for row in rows if row["trip_s"] is not None]
    if trips:
        print(f"Wi-Fi 왕복: 평균 {sum(trips) / len(trips) * 1000:.0f} ms, 최대 {max(trips) * 1000:.0f} ms")
    if scale is None:
        print("mm로도 보려면 보드(초록 부분)의 긴 변을 자로 재어 --board-mm 72.3 처럼 적으세요.")
    print(f"저장: {path}")


def cmd_motion(args):
    """Repeat one station alone and report the success rate (WBS 4.4 and 5.3)."""
    stop_only, delay_ms = getattr(args, "stop_only", False), getattr(args, "stop_delay", 0.0)
    if delay_ms and not stop_only:
        raise SystemExit("--stop-delay는 --stop-only와 함께 쓰세요.")
    if not 0 <= delay_ms <= 500:
        raise SystemExit("--stop-delay는 0~500 ms여야 합니다.")
    board_mm = getattr(args, "board_mm", None)
    if board_mm is not None and not 10 <= board_mm <= 500:
        raise SystemExit("--board-mm는 10~500 mm여야 합니다.")
    rows, scales = [], []
    if args.command == "belt":
        # The belt is tried before the robots are measured; without discharge it needs no distances.
        config = load_config(only=("conveyor", "camera"),
                             optional={"conveyor.release_mm", "conveyor.speed_mm_s"} if stop_only else set())
    else:
        config = load_config()
    labels = {"belt": "컨베이어가 움직입니다. 보드를 투입구에 놓으세요." +
                      (" 화면 중앙에 오면 멈춥니다." if stop_only else ""),
              "pick": "Dobot이 카메라 아래 보드를 집어 불량함으로 옮깁니다.",
              "arm": "SO-ARM101이 끝단의 보드를 적재함으로 옮깁니다."}
    _confirm(labels[args.command])
    devices = []
    if args.command == "arm":
        arm = SoArm(ServoBus(open_serial(config["arm"]["port"], 1_000_000)), config["arm"], time.sleep, load_taught(ROOT))
        devices, action, first = [arm], arm.transfer, arm.prepare
    else:
        camera = RealSense(config["camera"], time.sleep)
        camera.trace = getattr(args, "trace", False)
        if args.command == "belt":
            belt = Conveyor(BeltHub(config["conveyor"]), camera, config["conveyor"], time.sleep)
            devices, first = [belt], belt.prepare
            belt.stop_delay_s = delay_ms / 1000

            def action():
                belt.hub.trips.clear()
                belt.feed()
                offsets = sorted(v for v in (camera.board_offset() for _ in range(belt.LOST)) if v is not None)
                if not offsets:
                    raise DeviceFault("멈춘 보드의 위치를 읽지 못했습니다. roi와 조명을 확인하세요.")
                offset = offsets[len(offsets) // 2]
                size = config["camera"]["width" if config["camera"]["belt_axis"] == "x" else "height"]
                print(f"정지 위치: 화면 중앙에서 {offset * 100:+.1f}% ({offset * size:+.0f}px, 화면 오른쪽/아래가 +)")
                if not stop_only:
                    belt.release()
                    return True
                run = stop_overrun(belt.fed, offset, size)
                if run is None:
                    print("밀린 거리는 재지 못했습니다 (벨트가 움직이지 않았거나 Wi-Fi 끊김으로 다시 출발함).")
                else:
                    trips = list(belt.hub.trips)
                    rows.append({**run, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                 "trip_s": sum(trips) / len(trips) if trips else None})
                    board = camera.find_board(camera.latest)[0] if board_mm else None
                    # The board itself is the ruler: a robot calibration may be off by a factor on the belt.
                    scale = board_mm / max(board.size) if board else None
                    if scale:
                        scales.append(scale)
                    print(f"정지 명령 뒤 밀린 거리: {run['overrun_px']:+.0f}px"
                          + ("" if scale is None else f" ({run['overrun_px'] * scale:+.1f}mm)")
                          + f", 멈출 때까지 {run['overrun_s'] * 1000:.0f} ms")
                return True
        else:
            camera.calibration = Calibration.load(state_dir(ROOT) / "calibration.json")
            link = open_dobot(config["dobot"]["port"])
            dobot = DobotArm(link, config["dobot"], time.sleep, camera.pick_missed,
                             pallet_path=state_dir(ROOT) / "pallet.json", before_pick=camera.before_pick)
            devices, first = [dobot], dobot.prepare

            def action():
                found = camera.locate()
                return dobot.sort(found["x_mm"], found["y_mm"], found["angle_deg"])
    results = []

    def run():
        first()
        for number in range(1, args.repeat + 1):
            if number > 1:
                input("중앙의 보드를 치우고 투입구에 다시 놓은 뒤 Enter: " if stop_only else "보드를 다시 놓고 Enter: ")
            results.append(action())
            print(f"{number}/{args.repeat}: {'성공' if results[-1] else '실패'}")
    try:
        _guarded(devices, run)
    finally:
        if stop_only:
            save_overruns(rows, delay_ms, sorted(scales)[len(scales) // 2] if scales else None, ROOT)     # also the runs before a Ctrl+C or a fault
    print(f"성공 {sum(results)}/{len(results)}회")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, action in (("check", cmd_check), ("watch", cmd_watch), ("pose", cmd_pose),
                         ("calibrate", cmd_calibrate), ("release", cmd_release), ("pick-offset", cmd_pick_offset),
                         ("home", cmd_home), ("teach", cmd_teach)):
        commands.add_parser(name).set_defaults(run=action)
    shot = commands.add_parser("snapshot")
    shot.add_argument("--white-balance", help='화이트밸런스 ("auto" 또는 Kelvin 숫자, 예: 6100)')
    shot.add_argument("--exposure", help='노출 ("auto" 또는 숫자, 예: 90)')
    shot.add_argument("--roi", help='벨트 ROI "x0,y0,x1,y1" 또는 "none" (예: 120,190,1880,910)')
    shot.add_argument("--save", action="store_true", help="적용한 exposure/white_balance/roi를 pcb_line_devices.json에 저장")
    shot.add_argument("--out", help="저장할 이미지 경로 (기본: .pcb_lab/line/snapshot.png)")
    shot.set_defaults(run=cmd_snapshot)
    item = commands.add_parser("lift", help="PCB 중심을 흡착해 들어 올렸다가 내려놓기")
    item.add_argument("--height", type=float, default=50.0, help="들어 올릴 높이 mm (기본 50)")
    item.add_argument("--hold", type=float, default=3.0, help="들고 있을 시간 초 (기본 3)")
    item.add_argument("--drop", action="store_true", help="내려놓지 않고 들어 올린 자리에서 흡착을 끔")
    item.add_argument("--arc", action="store_true", help="보드로 내려갈 때 원호(MoveC)로, 마지막은 수직으로 내려감")
    item.set_defaults(run=cmd_lift)
    for name in ("belt", "pick", "arm"):
        item = commands.add_parser(name)
        item.add_argument("--repeat", type=int, default=1)
        if name == "belt":
            item.add_argument("--stop-only", action="store_true",
                              help="화면 중앙에서 멈추기만 하고 배출하지 않음 (release_mm, speed_mm_s 없이 시험)")
            item.add_argument("--stop-delay", type=float, default=0.0, metavar="MS",
                              help="정지 명령을 일부러 이만큼 늦게 보냄 (0~500 ms, --stop-only 전용). 느린 통신의 밀림을 재현")
            item.add_argument("--board-mm", type=float, metavar="MM",
                              help="보드(초록 부분) 긴 변의 실제 길이. 밀린 거리를 mm로도 표시")
            item.add_argument("--trace", action="store_true",
                              help="프레임마다 보드 위치, 잘림 여부(whole), offset을 출력")
        item.set_defaults(run=cmd_motion)
    args = parser.parse_args()
    try:
        args.run(args)
    except InferenceError as error:
        raise SystemExit(f"오류: {error}")


if __name__ == "__main__":
    main()
