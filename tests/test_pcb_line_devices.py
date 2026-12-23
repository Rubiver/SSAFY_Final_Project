"""Drivers against byte-level emulators written from the protocol documents. No hardware needed."""
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, Timer
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import copy
import io
import json
import math
import socket
import struct
import time

import numpy as np
from PIL import Image

import pcb_belt_rpi as pi
import pcb_line_devices as hw
from pcb_inference import InferenceError, PredictionService
from pcb_line import LineController
from pcb_line_sim import camera_matrix, project, render, simulated_calibration
from test_pcb_line import Boards, fake_model

CONFIG = json.loads((Path(hw.__file__).parent / "pcb_line_devices.example.json").read_text(encoding="utf-8"))
CONFIG["workspace_checked"] = True
CONFIG["dobot"].update(belt_z_mm=-20, travel_z_mm=30, reject_bin_mm=[60, -230, -10], suction_wait_s=.01, move_timeout_s=3,
                       limits_mm={"x": [40, 260], "y": [-250, 60], "z": [-25, 60]})
CONFIG["conveyor"].update(host="127.0.0.1", token="test-token-0123456789", speed_mm_s=40, release_mm=2, feed_timeout_s=20)
CONFIG["arm"].update(speed_ticks_s=20000)
CONFIG["camera"].update(belt_axis="x")
CONFIG["agv"].update(capacity=2)


class Line:
    """The virtual world behind the emulators: what lies on the belt right now."""
    def __init__(self):
        self.boards, self.on_belt = [], None
        self.approach = 3                      # camera frames until a board arrives
        self.start, self.step = -110, 22       # mm from its final place, and movement per frame
        self.offset = 0
        self.pick_failures, self.slipping, self.frames = 0, False, 0
        self.motor = FakeMotor(self)

    @property
    def pose(self):
        return 230, 5 + self.offset, 4


class FakeMotor:
    """The GPIO pins of the Raspberry Pi; everything above them is the real pcb_belt_rpi code."""
    def __init__(self, line):
        self.line, self.running, self.leaving, self.log = line, False, False, []

    def on(self):
        self.leaving = self.line.on_belt is not None
        self.running = True
        self.log.append("on")

    def off(self):
        if self.running:
            self.log.append("off")
            if self.leaving and not self.line.slipping:
                self.line.on_belt = None
        self.running = False


def raspberry_pi(test, line, port, lease=5, **changes):
    """The real Pi program. The long lease hides slow rendering in the tests."""
    config = {"laptop": "127.0.0.1", "port": port, "token": CONFIG["conveyor"]["token"], **changes}
    stop = Event()
    thread = Thread(target=pi.follow, args=(pi.Belt(line.motor, lease), config, stop), daemon=True)
    thread.start()
    test.addCleanup(lambda: (stop.set(), thread.join(2)))
    return SimpleNamespace(config=config, unplug=stop.set)



class SlowLink:
    """A slow Wi-Fi between the Pi and the laptop: every datagram is delayed, by delay to delay + jitter."""
    def __init__(self, test, hub_port, delay, jitter=0.0):
        self.front, self.back = (socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2))
        for side in (self.front, self.back):
            side.bind(("127.0.0.1", 0))
            side.settimeout(.02)
        self.port, self.pi, self.stop = self.front.getsockname()[1], None, Event()
        rng = np.random.default_rng(0)

        def carry(source, send):
            while not self.stop.is_set():
                try:
                    data, peer = source.recvfrom(4096)
                except OSError:
                    continue
                send(data, peer, delay + jitter * rng.random())

        def deliver(side, data, peer):
            try:
                side.sendto(data, peer)
            except OSError:
                pass                                   # the test is over

        def to_hub(data, peer, wait):
            self.pi = peer
            Timer(wait, deliver, (self.back, data, ("127.0.0.1", hub_port))).start()

        def to_pi(data, peer, wait):
            Timer(wait, deliver, (self.front, data, self.pi)).start()
        for args in ((self.front, to_hub), (self.back, to_pi)):
            Thread(target=carry, args=args, daemon=True).start()
        test.addCleanup(lambda: (self.stop.set(), time.sleep(.05), self.front.close(), self.back.close()))

def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class FakeSerial:
    def __init__(self):
        self.out, self.broken, self.closed = b"", False, False

    def reset_input_buffer(self):
        self.out = b""

    def read(self, count):
        data, self.out = self.out[:count], self.out[count:]
        return data

    def write(self, data):
        if self.broken or self.closed:
            raise OSError("device disconnected")
        self.handle(bytes(data))

    def close(self):
        self.closed = True


class FakeDobot(FakeSerial):
    def __init__(self, line):
        super().__init__()
        self.line, self.position, self.moving_to = line, [200.0, 0.0, 10.0], None
        self.index, self.done, self.running = 0, 0, False
        self.suction = self.holding = False
        self.tool = None                            # end effector X offset, unset after power-on
        self.arc_speed, self.arcs, self.targets = None, [], []
        self.pick_z = -19                           # the cup reaches the board at or below this height
        self.alarm, self.frozen, self.log = b"\0" * 16, False, []
        self.home, self.homed_from = [209.7, 0.0, 100.0], []     # where homing ends, where each one began

    def handle(self, data):
        assert data[:2] == b"\xaa\xaa" and data[2] == len(data) - 4, data
        assert (sum(data[3:-1]) + data[-1]) % 256 == 0, "checksum"
        command, ctrl, params = data[3], data[4], data[5:-1]
        self.log.append((command, ctrl))
        if command != 242:
            self._advance()                        # the robot moves between any two messages
        reply = b""
        if command == 10:
            reply = struct.pack("<8f", *self.position, 0, 0, 45, 45, 0)
        elif command == 20:
            reply = self.alarm
        elif command == 21:
            assert ctrl == 1
            self.alarm = b"\0" * 16
        elif command == 31:
            assert ctrl == 3 and len(params) == 4
            self.homed_from.append(list(self.position))
            self.index += 1
            self.moving_to = list(self.home)
            reply = struct.pack("<Q", self.index)
        elif command == 60:
            assert ctrl == 1 and len(params) == 12
            self.tool = struct.unpack("<3f", params)
        elif command == 62:
            assert ctrl == 1 and params[0] == 1
            self.suction = bool(params[1])
            if self.suction and self.line.on_belt and self.position[2] <= self.pick_z:
                if self.line.pick_failures:
                    self.line.pick_failures -= 1
                elif math.dist(self.position[:2], self.line.pose[:2]) < 8:
                    self.holding, self.line.on_belt = True, None
            elif not self.suction:
                self.holding = False
        elif command == 83:
            assert len(params) == 8
        elif command == 100:
            assert ctrl == 1 and len(params) == 16
            self.arc_speed = struct.unpack("<4f", params)
        elif command == 101:
            assert ctrl == 3 and len(params) == 32
            *through, _, x, y, z, _ = struct.unpack("<8f", params)
            self.arcs.append((list(self.position), through, [x, y, z]))
            self.index += 1
            self.moving_to = [x, y, z]
            reply = struct.pack("<Q", self.index)
        elif command == 84:
            assert ctrl == 3 and len(params) == 17
            mode, *target = struct.unpack("<B4f", params)
            assert mode in (1, 2)
            self.index += 1
            self.moving_to = target[:3]
            self.targets.append([round(v, 2) for v in target[:3]])
            reply = struct.pack("<Q", self.index)
        elif command == 240:
            self.running = True
        elif command == 242:
            self.running, self.moving_to = False, None
        elif command == 245:
            self.index = self.done = 0
        elif command == 246:
            reply = struct.pack("<Q", self.done)
        else:
            raise AssertionError(f"unexpected command {command}")
        payload = bytes([command, ctrl]) + reply
        # Line noise before a frame must be skipped.
        self.out = b"\x00\xaa\x01" + b"\xaa\xaa" + bytes([len(payload)]) + payload + bytes([(256 - sum(payload) % 256) % 256])

    def _advance(self):
        if self.running and self.moving_to and not self.frozen:
            self.position, self.moving_to, self.done = list(self.moving_to), None, self.index


class FakeServos(FakeSerial):
    def __init__(self, line):
        super().__init__()
        self.line = line
        self.memory = {i: bytearray(80) for i in range(1, 7)}
        self.blocked_at, self.stuck, self.max_jump, self.error = None, False, 0, 0
        for i in self.memory:
            self.put(i, 3, 777)
            self.put(i, 31, 100 + i)
            self.put(i, 42, 4000)                      # a stale goal from the previous session
            self.put(i, 56, 2000)

    def put(self, servo, address, value):
        self.memory[servo][address:address + 2] = value.to_bytes(2, "little")

    def get(self, servo, address):
        return int.from_bytes(self.memory[servo][address:address + 2], "little")

    def _follow(self, servo):
        if not self.memory[servo][40] or self.stuck:
            return
        goal = self.get(servo, 42)
        if servo == 6 and self.blocked_at is not None:
            goal = max(goal, self.blocked_at)          # closing means decreasing ticks
        self.max_jump = max(self.max_jump, abs(goal - self.get(servo, 56)))
        self.put(servo, 56, goal)

    def handle(self, data):
        assert data[:2] == b"\xff\xff" and data[3] == len(data) - 4 and (sum(data[2:]) & 0xFF) == 0xFF, data
        servo, instruction, params = data[2], data[4], data[5:-1]
        if instruction == 0x83:
            assert servo == 0xFE and params[:2] == bytes([42, 2]) and (len(params) - 2) % 3 == 0
            for i in range(2, len(params), 3):
                self.memory[params[i]][42:44] = params[i + 1:i + 3]
                self._follow(params[i])
            return
        reply = b""
        if instruction == 2:
            reply = bytes(self.memory[servo][params[0]:params[0] + params[1]])
        else:
            assert instruction == 3
            self.memory[servo][params[0]:params[0] + len(params) - 1] = params[1:]
            if params[0] == 40:
                self._follow(servo)
        body = bytes([servo, len(reply) + 2, self.error]) + reply
        self.out = b"\xff\xff" + body + bytes([255 - sum(body) % 256])


class Future:
    def __init__(self, value=None, done=True):
        self.value, self.finished, self.callbacks = value, done, []

    def done(self):
        return self.finished

    def result(self):
        return self.value

    def add_done_callback(self, callback):
        callback(self) if self.finished else self.callbacks.append(callback)

    def finish(self, value):
        self.value, self.finished = value, True
        for callback in self.callbacks:
            callback(self)


class Handle:
    def __init__(self, status=4, accepted=True, done=True):
        self.accepted, self.cancelled = accepted, 0
        self.outcome = Future(SimpleNamespace(status=status), done)

    def get_result_async(self):
        return self.outcome

    def cancel_goal_async(self):
        self.cancelled += 1


class FakeRos:
    def __init__(self):
        self.loads, self.goals, self.stops, self.next = [], [], 0, lambda: Future(Handle())

    def robot_online(self):
        return True

    def publish_load(self, count):
        self.loads.append(count)

    def navigate(self, pose):
        self.goals.append(pose)
        return self.next()

    def stop_wheels(self):
        self.stops += 1

    def close(self):
        pass


class FakeCamera(hw.RealSense):
    def __init__(self, config, wait):
        hw.Device.__init__(self, wait)
        self.config = config
        self.rng = np.random.default_rng(0)

    def _frame(self):
        line = self.line
        if line.motor.running and line.on_belt:
            line.offset += line.step
        elif line.motor.running and line.boards:
            line.frames += 1
            if line.frames > line.approach:
                line.on_belt, line.frames, line.offset = line.boards.pop(0), 0, line.start
        if line.on_belt is None:
            self.latest = np.full((1080, 1920, 3), 60, np.uint8)
        else:
            self.latest = self.picture(line.on_belt, line.pose)
        return self.latest

    def picture(self, board, pose):
        return render(Boards().image(board, ""), pose, self.rng)

    def close(self):
        pass


def taught():
    joints = list(hw.SoArm.JOINTS)
    poses = {name: {joint: 1500 + 100 * i + 10 * j for j, joint in enumerate(joints)} for i, name in enumerate(hw.SoArm.POSES)}
    return {"homing": {str(i): 100 + i for i in range(1, 7)}, "poses": poses, "gripper_open": 2500, "gripper_closed": 1500}


class DriverTests(TestCase):
    def setUp(self):
        self.line = Line()
        self.dobot, self.servos = FakeDobot(self.line), FakeServos(self.line)
        self.link = hw.DobotLink(self.dobot)
        self.sleep = lambda s: time.sleep(min(s, .001))

    def arm(self, **changes):
        arm = hw.SoArm(hw.ServoBus(self.servos), {**CONFIG["arm"], **changes}, self.sleep, taught())
        return arm

    def test_documented_frames(self):
        # Get pose: payload 0A 00, checksum 0x100 - 0x0A.
        self.assertEqual(hw.DobotLink.frame(10, 0), bytes.fromhex("aaaa020a00f6"))
        # Ping servo 1 is the standard FF FF 01 02 01 FB example.
        self.assertEqual(hw.ServoBus.frame(1, 1), bytes.fromhex("ffff010201fb"))

    def belt(self, lease=5, fresh=5, **changes):
        config = {**CONFIG["conveyor"], "port": 0, **changes}
        hub = hw.BeltHub(config, "127.0.0.1")
        hub.FRESH_S = fresh
        self.addCleanup(hub.close)
        self.pi = raspberry_pi(self, self.line, hub.server.server_port, lease)
        camera = FakeCamera(CONFIG["camera"], self.sleep)
        camera.line = self.line
        belt = hw.Conveyor(hub, camera, config, self.sleep)
        belt.prepare()
        return belt

    def until(self, condition, limit=3):
        began = time.monotonic()
        while not condition():
            self.assertLess(time.monotonic() - began, limit)
            time.sleep(.002)
        return time.monotonic() - began

    def test_belt_stops_with_the_board_at_the_centre_of_the_image(self):
        self.line.boards = ["OK"]
        belt = self.belt()
        seen = []
        original = belt.camera.board_offset
        belt.camera.board_offset = lambda: seen.append(original()) or seen[-1]
        self.assertIsNone(belt.feed())
        self.assertEqual(self.line.motor.log, ["on", "off"])
        # It was whole in view before, but the belt ran on to the centre.
        self.assertTrue(any(v is not None and v < -.1 for v in seen), seen)
        self.assertLess(abs(seen[-1]), belt.CENTER)
        self.assertIsNone(belt.feed())                 # already there: no motion
        self.assertEqual(self.line.motor.log, ["on", "off"])
        belt.release()
        self.assertEqual((self.line.motor.log, self.line.on_belt), (["on", "off"] * 2, None))

    def test_belt_command_stops_the_board_at_the_centre_without_the_robots(self):
        port, load = free_port(), hw.load_config
        example = json.loads((Path(hw.__file__).parent / "pcb_line_devices.example.json").read_text(encoding="utf-8"))
        example["conveyor"].update(port=port, token=CONFIG["conveyor"]["token"])
        example["camera"].update(belt_axis="x")
        self.line.boards = ["OK"]
        raspberry_pi(self, self.line, port)

        def camera(config, wait):
            device = FakeCamera(config, self.sleep)
            device.line = self.line
            return device
        output = io.StringIO()
        with TemporaryDirectory() as temp:
            (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps(example))
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), \
                 patch.object(hw, "RealSense", camera), patch("builtins.input", return_value="yes"), \
                 patch.object(hw, "ROOT", Path(temp)), patch.object(hw.BeltHub, "FRESH_S", 5), \
                 redirect_stdout(output):                          # 5 s: the first rendering is slow
                hw.cmd_motion(SimpleNamespace(command="belt", repeat=1, stop_only=True))
        self.assertEqual(self.line.motor.log, ["on", "off"])
        self.assertEqual(self.line.on_belt, "OK")                  # stopped under the camera, not discharged
        self.assertRegex(output.getvalue(), r"정지 위치: 화면 중앙에서 [+-]\d+\.\d%")
        self.assertIn("성공 1/1회", output.getvalue())

    def test_belt_command_measures_how_far_a_late_stop_overruns(self):
        # A board that moves with the motor's running time, behind a Wi-Fi of 160 ms round trip.
        speed, width, one_way = 0.2, 1920, 0.08                    # image widths per second, px, s
        load = hw.load_config
        port = free_port()
        example = json.loads((Path(hw.__file__).parent / "pcb_line_devices.example.json").read_text(encoding="utf-8"))
        example["conveyor"].update(port=port, token=CONFIG["conveyor"]["token"])
        example["camera"].update(belt_axis="x")

        class Motor:
            began, ran = None, 0.0

            def on(self):
                self.began = time.monotonic()

            def off(self):
                if self.began is not None:
                    self.ran += time.monotonic() - self.began
                self.began = None

            def travel(self):
                began = self.began
                return speed * (self.ran + (0 if began is None else time.monotonic() - began))
        motor = Motor()
        link = SlowLink(self, port, one_way)
        raspberry_pi(self, SimpleNamespace(motor=motor), link.port, lease=pi.LEASE_S)

        class Camera(FakeCamera):
            def flush(self):
                pass

            latest = None

            def find_board(self, frame):
                return SimpleNamespace(size=(500, 660)), True      # px

            def board_offset(self):
                time.sleep(.01)
                return .2 - motor.travel()                         # arrives from the right
        means, hubs = {}, []

        class Hub(hw.BeltHub):
            def __init__(self, *args):
                super().__init__(*args)
                hubs.append(self)
        with TemporaryDirectory() as temp:
            (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps(example))
            for delay in (0, 190):
                output, motor.ran = io.StringIO(), 0.0
                with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), \
                     patch.object(hw, "RealSense", Camera), patch("builtins.input", return_value="yes"), \
                     patch.object(hw, "ROOT", Path(temp)), patch.object(hw, "BeltHub", Hub), redirect_stdout(output):
                    hw.cmd_motion(SimpleNamespace(command="belt", repeat=1, stop_only=True, stop_delay=delay,
                                                  board_mm=72.6))
                hubs.pop().close()                                 # the command leaves this to its exit
                self.assertIn(f"1회 · 일부러 늦춘 시간 {delay} ms", output.getvalue())
            header, *rows = (hw.state_dir(temp) / "stop_test.csv").read_text(encoding="utf-8").splitlines()
        rows = [dict(zip(header.split(","), row.split(","))) for row in rows]
        for delay, row in zip((0, 190), rows):
            self.assertEqual(float(row["stop_delay_ms"]), delay)
            self.assertAlmostEqual(float(row["mm_per_px"]), .11)   # the board is the ruler
            means[delay] = float(row["overrun_px"])
            # Forward along the travel, although the offset falls: one way over the Wi-Fi plus the delay.
            self.assertAlmostEqual(means[delay] / (speed * width), one_way + delay / 1000, delta=.05)
            self.assertAlmostEqual(float(row["overrun_s"]), one_way + delay / 1000, delta=.05)
            self.assertAlmostEqual(float(row["trip_s"]), 2 * one_way, delta=.05)
        self.assertGreater(means[190] - means[0], .15 * speed * width)

    def test_overrun_is_not_reported_when_the_belt_did_not_carry_the_board_in(self):
        moving = {"path": [(i / 30, -.1 + i * .01) for i in range(11)], "lapses": 0, "confirm_s": .1}
        self.assertAlmostEqual(hw.stop_overrun(moving, .03, 1000)["overrun_px"], 30)
        self.assertIsNone(hw.stop_overrun({}, .03, 1000))                          # already at the centre
        self.assertIsNone(hw.stop_overrun({**moving, "lapses": 1}, .03, 1000))     # restarted on the way
        with redirect_stdout(io.StringIO()):
            for wrong in ({"stop_only": False, "stop_delay": 100.0}, {"stop_only": True, "stop_delay": 900.0},
                          {"stop_only": True, "board_mm": 0.0}):
                with self.assertRaises(SystemExit):
                    hw.cmd_motion(SimpleNamespace(command="belt", repeat=1, **wrong))

    def test_a_board_flickering_out_for_a_few_frames_still_stops_at_the_centre(self):
        # On the real cell the outline touched the roi edge for a frame (whole=False) on its way in.
        self.line.boards = ["OK"]
        belt = self.belt()
        original, calls = belt.camera.board_offset, []

        def flicker():
            value = original()
            calls.append(value)
            seen = [v for v in calls if v is not None]
            if len(seen) in (2, 3, 4, 5) and value is not None and value < -.05:
                return None                                        # four frames in a row, cut off
            return value
        belt.camera.board_offset = flicker
        with redirect_stdout(io.StringIO()):
            self.assertIsNone(belt.feed())
        self.assertEqual(self.line.motor.log, ["on", "off"])
        self.assertLess(abs(original()), belt.CENTER + .01)
        # Right after the stop a flickering frame or two is not taken for a board gone off screen.
        script = iter(["look", None, None])                       # resting at the centre, then two flickers
        belt.camera.board_offset = lambda: original() if (step := next(script, "look")) == "look" else step
        log = list(self.line.motor.log)
        self.assertIsNone(belt.feed())
        self.assertEqual(self.line.motor.log, log)                # it was already there: no motion

    def test_trace_prints_every_frame_the_stop_looks_at(self):
        self.line.boards = ["OK"]
        belt = self.belt()
        belt.camera.trace = True
        output = io.StringIO()
        with redirect_stdout(output):
            belt.feed()
        lines = [line for line in output.getvalue().splitlines() if line.startswith("[trace]")]
        self.assertIn("[trace] board_x=None board_y=None 긴변=None whole=False offset=None", lines)
        self.assertRegex(lines[-1], r"\[trace\] board_x=\d+ board_y=\d+ 긴변=\d+ whole=True offset=-?0\.0\d+$")

    def test_a_good_board_is_carried_on_until_out_of_sight_or_the_next_comes_in(self):
        self.line.boards = ["OK"]
        belt = self.belt(release_mm=None)
        belt.feed()
        self.assertIn(belt.direction, (1, -1))                          # learnt from the board's approach
        belt.release()                                                  # no distance: by the camera
        self.assertEqual((self.line.motor.log, self.line.on_belt), (["on", "off"] * 2, None))
        # The next board coming in from the entry side ends the pass at once; it is fed next.
        entry = -belt.direction * .25
        frames = [belt.direction * .05, belt.direction * .2, entry]
        script = iter(frames)
        belt.camera.board_offset = lambda: next(script)
        belt.pass_on()
        self.assertEqual(list(script), [])                              # it stopped on the third frame
        self.assertFalse(self.line.motor.running)

    def test_fast_board_is_caught_when_it_crosses_the_centre_between_two_frames(self):
        self.line.boards, self.line.start, self.line.step = ["OK"], -60, 35        # -25 mm, then +10 mm
        belt = self.belt()
        self.assertIsNone(belt.feed())
        self.assertEqual(self.line.offset, 10)
        self.assertEqual(self.line.motor.log, ["on", "off"])

    def test_board_that_leaves_without_reaching_the_centre_stops_the_line(self):
        self.line.on_belt, self.line.offset = "OK", 40                             # already past the centre
        belt = self.belt()
        with self.assertRaisesRegex(hw.DeviceFault, "지나갔습니다"):
            belt.feed()
        self.assertFalse(self.line.motor.running)

    def test_partial_board_has_no_offset_and_the_axis_is_respected(self):
        camera = FakeCamera(dict(CONFIG["camera"]), self.sleep)
        camera.line = self.line
        frame = camera.picture("OK", (230, -105, 4))
        hw.locate_board(frame)                         # visible, but cut off
        camera._frame = lambda: frame
        self.assertIsNone(camera.board_offset())
        frame = camera.picture("OK", (230, -25, 4))
        across = camera.board_offset()
        camera.config["belt_axis"] = "y"
        self.assertTrue(across < -.08 and abs(camera.board_offset()) < .03)

    def test_watch_shows_the_board_and_its_offset_without_moving_anything(self):
        import cv2
        frame = FakeCamera(CONFIG["camera"], self.sleep).picture("OK", (230, -25, 4))
        shown = []

        def camera(config, wait):
            device = FakeCamera(config, self.sleep)
            device._frame = lambda: frame
            device.set_colour = lambda exposure, balance: [round(exposure), round(balance)]
            return device
        output, keys = io.StringIO(), iter("m]-sq")
        with TemporaryDirectory() as temp:
            path = Path(temp) / hw.CONFIG_NAME
            path.write_text(json.dumps({**CONFIG, "camera": {**CONFIG["camera"], "belt_axis": None}}))
            load = hw.load_config
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(cv2, "imshow", lambda name, image: shown.append(image)), \
                 patch.object(cv2, "waitKey", lambda delay: ord(next(keys))), patch.object(cv2, "destroyAllWindows", lambda: None), \
                 redirect_stdout(output):
                hw.cmd_watch(SimpleNamespace())
            saved = json.loads(path.read_text())["camera"]
        self.assertEqual(len(shown), 5)
        self.assertEqual(shown[0].shape[:2], (540, 960))
        # m shows the pixels taken for the board in red; the colour keys reach the settings file.
        self.assertGreater(shown[1][..., 2].mean(), shown[0][..., 2].mean())
        expected = [round(CONFIG["camera"]["exposure"] / 1.15), CONFIG["camera"]["white_balance"] + 200]
        self.assertEqual([saved["exposure"], saved["white_balance"]], expected)
        self.assertIn("벨트 색", output.getvalue())
        self.assertRegex(output.getvalue(), r"보드 중심 \[\d+, \d+\] px, 긴 변 \d+ px, x [+-]\d+\.\d% / y [+-]\d+\.\d%")
        self.assertEqual(self.line.motor.log, [])
        board, whole = FakeCamera(CONFIG["camera"], self.sleep).find_board(frame)
        self.assertTrue(whole)
        picture = hw.watch_picture(frame, None, False, [], "x")
        self.assertEqual(picture.shape, frame.shape)

    def test_a_bluish_black_belt_is_not_taken_for_the_board(self):
        # Colours measured on the real cell: the black belt looks blue to the D435i.
        rng = np.random.default_rng(3)
        frame = np.empty((1080, 1920, 3), np.float32)
        frame[:] = (36, 52, 77)                                           # belt
        frame[:90], frame[990:] = (242, 244, 247), (242, 244, 247)        # white rails
        frame[150:930, 120:1010] = (65, 88, 119)                          # laminate film over the belt
        frame[180:900, 150:980] = (215, 220, 229)                         # white paper margin
        frame[210:820, 180:950] = (72, 130, 151)                          # green of the printed board
        frame[300:700:40, 250:900] = (45, 95, 110)                        # dark traces
        frame = np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        camera = FakeCamera({**CONFIG["camera"], "roi": [0, 90, 1920, 990]}, self.sleep)
        camera._frame = lambda: frame
        self.addCleanup(hw.set_belt_colour, None)
        hw.set_belt_colour(None)
        self.assertGreater(max(hw.locate_board(frame).size), 1700)        # the whole belt, as on the cell
        self.assertIsNotNone(camera.measure_belt())
        board = hw.locate_board(frame)
        self.assertAlmostEqual(max(board.size), 770, delta=25)
        self.assertAlmostEqual(min(board.size), 610, delta=25)
        self.assertAlmostEqual(board.center[0], 565, delta=10)
        # A belt that looks grey is left alone.
        grey = np.full_like(frame, 60)
        grey[300:700, 600:1200] = (40, 140, 60)
        camera._frame = lambda: grey
        self.assertIsNone(camera.measure_belt())

    def test_the_board_stops_in_the_middle_of_the_roi(self):
        camera = FakeCamera({**CONFIG["camera"], "roi": [200, 0, 1400, 1080]}, self.sleep)     # board x 280..1190
        frame = camera.picture("OK", (230, -25, 4))
        camera._frame = lambda: frame
        board, whole = camera.find_board(frame)
        self.assertTrue(whole)
        self.assertAlmostEqual(camera.board_offset(), (board.center[0] - 800) / 1920)
        camera.config["roi"] = []
        self.assertAlmostEqual(camera.board_offset(), board.center[0] / 1920 - .5)

    def test_feed_starts_again_after_a_short_wifi_gap_but_not_forever(self):
        self.line.boards, self.line.approach = ["OK"], 10 ** 9                 # no board until the gap is over
        belt = self.belt(lease=.3)
        port = self.pi.config["port"]
        output, result = io.StringIO(), []

        def feed():
            with redirect_stdout(output):
                try:
                    result.append(belt.feed())
                except hw.DeviceFault as error:
                    result.append(error)
        thread = Thread(target=feed)
        thread.start()
        self.until(lambda: self.line.motor.running)                         # waiting for the board
        self.pi.config["port"] = 1                                          # the Wi-Fi drops out
        self.until(lambda: not self.line.motor.running)
        time.sleep(.3)
        self.pi.config["port"] = port                                       # and is back
        self.line.approach = 0                                              # now the board comes
        thread.join(20)
        self.assertEqual(result, [None])
        self.assertIn("다시 확인하고 출발합니다 (1/3)", output.getvalue())
        self.assertEqual(self.line.motor.log, ["on", "off", "on", "off"])
        self.assertLess(abs(belt.camera.board_offset()), belt.CENTER + .02)
        # A Wi-Fi that keeps dropping out still stops the line.
        hub, lapse = belt.hub, iter(range(10))
        hub.renew = lambda: (_ for _ in ()).throw(hw.BeltLapse()) if next(lapse) >= 0 else None
        self.line.on_belt, self.line.boards = None, ["OK"]
        with redirect_stdout(io.StringIO()), self.assertRaisesRegex(hw.DeviceFault, "스스로 멈췄"):
            belt.feed()

    def test_belt_timeout_operator_stop_and_slipping(self):
        belt = self.belt(feed_timeout_s=.05)
        with self.assertRaisesRegex(hw.DeviceFault, "중앙에 오지"):
            belt.feed()
        self.assertFalse(self.line.motor.running)
        belt.stopping = lambda: True
        self.assertIs(belt.feed(), False)
        self.assertFalse(self.line.motor.running)
        self.line.on_belt, self.line.slipping = "OK", True
        with self.assertRaisesRegex(hw.DeviceFault, "배출한 뒤"):
            belt.release()
        self.assertFalse(self.line.motor.running)

    def test_belt_cannot_restart_after_halt(self):
        belt = self.belt()
        belt.hub.run()
        self.until(lambda: self.line.motor.running)
        belt.halt("비상정지")
        self.assertFalse(self.line.motor.running)          # confirmed by the Pi, not assumed
        for action in (belt.feed, belt.release, belt.hub.run, belt.hub.renew):
            with self.assertRaises(hw.DeviceFault):
                action()
        self.assertEqual(self.line.motor.log, ["on", "off"])
        belt.ready()
        belt.hub.run()
        self.until(lambda: self.line.motor.running)

    def test_belt_stops_when_the_camera_loop_hangs_although_the_server_still_answers(self):
        hub = self.belt(fresh=.3).hub
        hub.run()
        began = time.monotonic()
        while time.monotonic() - began < .7:               # renewed well past one period
            hub.renew()
            time.sleep(.02)
        self.assertTrue(self.line.motor.running)
        self.assertLess(self.until(lambda: not self.line.motor.running), .6)
        with self.assertRaisesRegex(hw.DeviceFault, "카메라 확인"):
            hub.renew()
        time.sleep(.2)
        self.assertEqual(self.line.motor.log, ["on", "off"])

    def test_belt_stops_itself_without_answers_and_stays_stopped_when_they_return(self):
        hub = self.belt(lease=.3).hub
        hub.run()
        self.until(lambda: self.line.motor.running)
        hub.renew()
        self.pi.config["port"] = 1                         # Wi-Fi gone
        self.assertLess(self.until(lambda: not self.line.motor.running), .8)
        self.pi.config["port"] = hub.server.server_port    # and back, while "run" is still wanted
        time.sleep(.5)
        self.assertEqual(self.line.motor.log, ["on", "off"])
        with self.assertRaisesRegex(hw.DeviceFault, "스스로 멈췄"):
            hub.renew()

    def test_silent_pi_is_a_fault_and_fails_the_halt_in_time(self):
        belt = self.belt()
        belt.hub.run()
        self.until(lambda: self.line.motor.running)
        self.pi.unplug()
        with self.assertRaisesRegex(hw.DeviceFault, "응답하지"):
            while True:
                belt.hub.renew()
                time.sleep(.01)
        began = time.monotonic()
        with self.assertRaisesRegex(hw.DeviceFault, "응답하지"):
            belt.halt("비상정지")
        self.assertLess(time.monotonic() - began, 1.9)

    def test_timed_run_ends_on_the_pi(self):
        hub = self.belt().hub
        hub.run(.3)
        self.until(lambda: self.line.motor.running)
        self.assertTrue(.2 < self.until(lambda: not self.line.motor.running) < .45)
        self.until(hub.renew)
        self.assertEqual(self.line.motor.log, ["on", "off"])

    def test_slow_answer_does_not_start_the_belt_and_old_reports_are_ignored(self):
        belt = pi.Belt(self.line.motor, .2)
        state = {"id": "a", "run": True, "seconds": None}
        self.assertFalse(belt.apply(state, time.monotonic() - .3))
        self.assertEqual(self.line.motor.log, [])
        hub = hw.BeltHub({**CONFIG["conveyor"], "port": 0}, "127.0.0.1")
        self.addCleanup(hub.close)
        report = lambda number, running: {"id": hub.id, "running": running, "finished": False, "boot": "b", "number": number}
        hub.exchange(report(2, False))
        hub.exchange(report(1, True))
        self.assertFalse(hub.report["running"])
        hub.exchange({**report(1, True), "boot": "restarted"})
        self.assertTrue(hub.report["running"])

    def test_slow_wifi_keeps_the_belt_running_and_the_stop_is_pushed(self):
        # Round trips of 0.3 to 0.44 s, as measured on the classroom Wi-Fi: the old request-and-wait
        # link stopped the belt by itself within a second.
        config = {**CONFIG["conveyor"], "port": 0}
        hub = hw.BeltHub(config, "127.0.0.1")
        self.addCleanup(hub.close)
        link = SlowLink(self, hub.server.server_port, .15, .07)
        raspberry_pi(self, self.line, link.port, lease=pi.LEASE_S)
        hub.connect(time.sleep, 5)
        hub.run()
        began = time.monotonic()
        while time.monotonic() - began < 2:
            hub.renew()
            time.sleep(.03)
        self.assertEqual(self.line.motor.log, ["on"])                # never stopped on its own
        self.assertTrue(all(.3 <= trip < .5 for trip in hub.trips), list(hub.trips))
        asked = time.monotonic()
        Thread(target=hub.stop, daemon=True).start()
        # Pushed: one delay to the Pi, not a wait for the next report plus a round trip.
        self.assertLess(self.until(lambda: not self.line.motor.running), .15 + .07 + .05)
        self.until(lambda: hub.report["running"] is False and hub.reported > asked)

    def test_unsigned_or_pushed_run_cannot_move_the_belt(self):
        token = CONFIG["conveyor"]["token"].encode()
        state = {"kind": "state", "id": "x", "run": True, "seconds": None}
        self.assertIsNone(pi.unseal(token, pi.seal(b"another-token-0123456789", state)))
        tampered = pi.seal(token, state).replace(b'"run":true', b'"run":false')
        self.assertIsNone(pi.unseal(token, tampered))
        self.assertEqual(pi.unseal(token, pi.seal(token, state)), state)
        belt = pi.Belt(self.line.motor, .5)
        self.assertFalse(belt.apply(state, None))                   # a push never starts a run
        self.assertTrue(belt.apply(state, time.monotonic()))
        self.assertFalse(belt.apply({**state, "id": "old", "run": False}, None))   # nor stops another
        self.assertTrue(self.line.motor.running)
        self.assertTrue(belt.apply({**state, "run": False}, None))
        self.assertEqual(self.line.motor.log, ["on", "off"])
        # The laptop ignores reports it cannot verify, and says why the Pi is not heard.
        hub = hw.BeltHub({**CONFIG["conveyor"], "port": 0}, "127.0.0.1")
        self.addCleanup(hub.close)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as fake:
            report = {"kind": "report", "id": "x", "running": True, "finished": False, "boot": "b", "number": 1}
            fake.sendto(pi.seal(b"another-token-0123456789", report), ("127.0.0.1", hub.server.server_port))
            self.until(lambda: hub.rejected)
        self.assertIsNone(hub.report)

    def test_wrong_token_is_refused_and_named(self):
        with self.assertRaisesRegex(hw.DeviceFault, "16자"):
            hw.BeltHub({**CONFIG["conveyor"], "token": "", "port": 0}, "127.0.0.1")
        hub = hw.BeltHub({**CONFIG["conveyor"], "port": 0}, "127.0.0.1")
        self.addCleanup(hub.close)
        raspberry_pi(self, self.line, hub.server.server_port, token="wrong")
        with self.assertRaisesRegex(hw.DeviceFault, "토큰"):
            hub.connect(time.sleep, 1)
        self.assertIsNone(hub.report)
        with self.assertRaisesRegex(hw.DeviceFault, "포트"):
            hw.BeltHub({**CONFIG["conveyor"], "port": hub.server.server_port}, "127.0.0.1")

    def test_dobot_rejects_targets_outside_limits_before_moving(self):
        arm = hw.DobotArm(self.link, CONFIG["dobot"], self.sleep, lambda: False)
        arm.prepare()
        sent = self.dobot.index
        for target in ((300, 0), (230, 80), (45, 0), (float("nan"), 0)):
            with self.assertRaises(hw.DeviceFault):
                arm.sort(*target, 0)
        self.assertEqual(self.dobot.index, sent)

    def test_dobot_lift_picks_raises_holds_and_puts_back(self):
        self.line.on_belt = "NG"                                        # lies at x 230, y 5
        held, moves = [], []
        wait = lambda s: held.append((s, self.dobot.holding, list(self.dobot.position))) or self.sleep(s)
        arm = hw.DobotArm(self.link, CONFIG["dobot"], wait, lambda: False)
        original = arm._move
        arm._move = lambda x, y, z, mode: moves.append((round(x), round(y), round(z), mode)) or original(x, y, z, mode)
        arm.start()
        arm.lift(230, 5, 50, 3)
        joint, line = hw.DobotArm.JOINT_MOVE, hw.DobotArm.LINEAR_MOVE
        self.assertEqual(moves, [(200, 0, 30, line),                    # up first: it started low
                                 (230, 5, 30, joint), (230, 5, -20, line), (230, 5, 30, line),
                                 (230, 5, -20, line), (230, 5, 30, line)])
        self.assertIn((3, True, [230, 5, 30]), held)                    # held 3 s, 50 mm above the belt
        self.assertFalse(self.dobot.suction)
        self.assertLess(arm.last["error_mm"], 1)
        # Dropping instead releases it up there.
        self.line.on_belt, moves[:] = "NG", []
        arm.lift(230, 5, 50, 0, put_back=False)
        self.assertEqual(moves[-1], (230, 5, 30, line))
        self.assertFalse(self.dobot.suction or self.dobot.holding)

    def test_the_camera_side_limit_is_never_crossed(self):
        self.dobot.position = [230.6, 0.0, 10.0]                        # where homing left it, by the camera
        config = {**CONFIG["dobot"], "lock_x_mm": 230.0}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: False)
        moves, original = [], arm._move
        arm._move = lambda x, y, z, mode: moves.append((x, y, z, mode)) or original(x, y, z, mode)
        sent = []
        queue = self.link.queue
        self.link.queue = lambda command, params: sent.append(struct.unpack("<B4f", params)) or queue(command, params)
        arm.start()
        self.assertAlmostEqual(arm.lock_x, 230.6, places=3)             # the limit is where it stood after homing
        arm.lift(226.0, 5, 50, 0)                                       # picks where the camera saw the board
        self.assertTrue(moves)
        self.assertTrue(all(x <= 230.6 + 1e-3 for x, *_ in moves))     # 230.6000061: the float the robot sends
        self.assertEqual({round(x, 3) for x, *_ in moves[1:]}, {226.0})
        self.assertEqual({mode for mode, *_ in sent}, {hw.DobotArm.LINEAR_MOVE})    # no joint moves at all
        self.assertEqual(arm.last["seen_mm"], [226.0, 5])
        # A board past the limit, a bin by the camera, or a robot already past it: no motion at all.
        count = len(sent)
        with self.assertRaisesRegex(hw.DeviceFault, "카메라 쪽 한계 lock_x_mm"):
            arm.lift(233.0, 5, 50, 0)
        beyond = hw.DobotArm(self.link, {**config, "reject_bin_mm": [240, 0, 10]}, self.sleep, lambda: False)
        beyond.start()
        with self.assertRaisesRegex(hw.DeviceFault, "카메라 쪽 X 한계"):
            beyond.sort(226.0, 5, 0)
        self.assertEqual(len(sent), count)
        self.dobot.position = [240.0, 0.0, 10.0]
        with self.assertRaisesRegex(hw.DeviceFault, "카메라 쪽 X 한계.*넘어 있어 움직이지 않았습니다.*home"):
            hw.DobotArm(self.link, config, self.sleep, lambda: False).start()

    def test_pick_offset_command_measures_and_saves_the_correction(self):
        self.line.on_belt = "OK"                                        # resting at x 230, y 5
        fake = FakeDobot(self.line)
        fake.position = [244.8, 28.6, -21.4]                            # the cup held on the board by hand
        camera = lambda config, wait: setattr(device := FakeCamera(config, self.sleep), "line", self.line) or device
        output, load = io.StringIO(), hw.load_config
        with TemporaryDirectory() as temp:
            (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps(CONFIG))
            simulated_calibration(np.random.default_rng(1)).save(Path(temp) / ".pcb_lab/line/calibration.json")
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(hw, "open_serial", lambda port, rate: fake), \
                 patch("builtins.input", side_effect=["", "", "yes"]), redirect_stdout(output):
                hw.cmd_pick_offset(SimpleNamespace())
            saved = json.loads((Path(temp) / hw.CONFIG_NAME).read_text())["dobot"]["pick_offset_mm"]
        dx, dy, dz = saved
        self.assertAlmostEqual(dx, 244.8 - 230, delta=2)                # against where the camera put the board
        self.assertAlmostEqual(dy, 28.6 - 5, delta=2)
        self.assertAlmostEqual(dz, -21.4 - CONFIG["dobot"]["belt_z_mm"], places=1)
        self.assertIn("저장했습니다", output.getvalue())

    def test_the_pick_offset_moves_every_pick_by_the_same_amount(self):
        # Measured on the real cell: the cup came down at (203.7, -12.8), the board centre was (218.5, 10.9).
        self.dobot.position = [209.7, 0.0, 30.0]
        config = {**CONFIG["dobot"], "lock_x_mm": 225.0, "pick_offset_mm": [14.8, 23.6, -1.4],
                  "limits_mm": {"x": [40, 260], "y": [-250, 60], "z": [-25, 60]}}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: False)
        arm.start()
        self.assertEqual(arm.pick_point(203.7, -12.8), (218.5, 10.8, -21.4))
        arm.lift(203.7, -12.8, 30, 0)
        self.assertIn([218.5, 10.8, -21.4], self.dobot.targets)
        with self.assertRaisesRegex(hw.DeviceFault, r"x=225\.8 mm\(카메라 211\.0 \+ 보정 \+14\.8\)"):
            arm.pick_point(211.0, 0)

    def test_pose_shows_the_tool_the_joints_and_the_lock(self):
        load = hw.load_config
        for lock, expected in ((None, '"lock_x_mm": 200.0'), (230.0, "-30.00 mm (한계보다 Dobot 쪽: 움직일 수 있음)"),
                               (190.0, "+10.00 mm → 카메라 쪽 한계를 넘어 이 상태로는 움직이지 않습니다")):
            output = io.StringIO()
            with TemporaryDirectory() as temp:
                dobot = {**CONFIG["dobot"], **({} if lock is None else {"lock_x_mm": lock})}
                (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps({**CONFIG, "dobot": dobot}))
                with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), \
                     patch.object(hw, "open_serial", lambda port, rate: FakeDobot(self.line)), redirect_stdout(output):
                    hw.cmd_pose(SimpleNamespace())
            self.assertIn("TCP  x 200.00  y 0.00  z 10.00 mm", output.getvalue())
            self.assertIn("관절 J1(베이스 회전) 0.00°", output.getvalue())
            self.assertIn(expected, output.getvalue())

    def test_a_port_another_program_holds_is_refused_with_its_name(self):
        import os
        import sys
        with TemporaryDirectory() as temp:
            device = Path(temp) / "ttyACM0"
            device.write_text("")
            link = Path(temp) / "by-id"
            link.symlink_to(device)
            with open(device) as held:                                  # this process holds it, like a ROS node
                self.assertEqual(hw.port_users(str(link)), [])          # our own process does not count
                with patch.object(hw.os if hasattr(hw, "os") else os, "getpid", lambda: -1):
                    users = hw.port_users(str(link))
                self.assertTrue(users and users[0].endswith(f"({os.getpid()})"), users)
                with patch.object(os, "getpid", lambda: -1), patch.dict(sys.modules, {"serial": SimpleNamespace()}):
                    with self.assertRaisesRegex(hw.DeviceFault, "다른 프로그램이 .*쓰고 있습니다"):
                        hw.open_serial(str(link), 115200)

    def test_a_lost_reply_is_asked_again_but_a_move_is_never_sent_twice(self):
        # Another program on the same port, or a busy USB link, swallows one reply now and then.
        swallowed = []
        handle = self.dobot.handle

        def lossy(data):
            handle(data)
            if not swallowed:
                swallowed.append(data[3])
                self.dobot.out = b""
        self.dobot.handle = lossy
        self.assertEqual(len(self.link.pose()), 8)                    # read: asked again
        self.assertEqual(swallowed, [10])
        self.link.start_queue()
        swallowed.clear()                                             # the next reply is the move's
        sent = self.dobot.index
        with self.assertRaisesRegex(hw.DeviceFault, "응답하지"):
            self.link.queue(84, struct.pack("<B4f", 2, 230, 0, 30, 0))
        self.assertEqual(self.dobot.index, sent + 1)                  # queued once, not twice

    def test_every_connection_puts_the_coordinates_at_the_suction_cup(self):
        # On the real cell the Dobot reported the forearm's end: x 149.9 where the cup is at 209.6.
        fake = FakeDobot(self.line)
        with patch.object(hw, "open_serial", lambda port, rate: fake):
            hw.open_dobot("port")
        self.assertAlmostEqual(fake.tool[0], 59.7, places=4)
        self.assertEqual(fake.tool[1:], (0.0, 0.0))
        from pcb_line_sim import dobot_fk, dobot_ik
        self.assertEqual([round(v, 1) for v in dobot_ik(209.6, 0, 100.08)], [0.0, 3.0, 13.7])    # its joints
        self.assertAlmostEqual(dobot_fk(-0.01, 3.02, 13.67)[0], 209.6, delta=.1)

    def test_lift_can_come_down_along_an_arc_that_ends_straight_down(self):
        self.dobot.position = [209.7, 0.0, 100.0]                       # home, as on the real cell
        config = {**CONFIG["dobot"], "lock_x_mm": 209.7, "belt_z_mm": -11.2, "travel_z_mm": 20.0,
                  "limits_mm": {"x": [204.7, 214.7], "y": [-100, 100], "z": [-16, 60]}}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: False)
        arm.start()
        self.assertEqual(self.dobot.arc_speed, (40.0, 40.0, 40.0, 40.0))   # 2 mm/s per percent at 20 %
        arm.lift(208.0, -13.6, 50, 0, arc=True)
        (start, through, end), = self.dobot.arcs
        radius = 20.0 + 11.2
        for point in (start, through, end):
            self.assertAlmostEqual(point[0], 208.0, places=3)           # the whole arc on the board's X
        self.assertAlmostEqual(start[1], -13.6 + radius, places=3)      # beside the board, on the home side
        self.assertAlmostEqual(start[2], 20.0, places=3)                # at travel height
        self.assertAlmostEqual(end[1], -13.6, places=3)
        self.assertAlmostEqual(end[2], -11.2, places=3)
        centre = (start[1], end[2])                                     # level with the pick point: it ends
        for point in (start, through, end):                             # moving straight down
            self.assertAlmostEqual(math.dist(point[1:], centre), radius, places=3)
        self.assertFalse(self.dobot.suction)
        # An arc too small to come down on is refused before anything moves.
        low = hw.DobotArm(self.link, {**config, "travel_z_mm": -5.0}, self.sleep, lambda: False)
        low.start()
        sent = self.dobot.index
        with self.assertRaisesRegex(hw.DeviceFault, "원호로 내려가려면"):
            low.lift(208.0, -13.6, 50, 0, arc=True)
        self.assertEqual((self.dobot.index, len(self.dobot.arcs)), (sent, 1))

    def test_stacking_on_the_real_pallet_goes_round_the_base_and_never_past_the_camera_line(self):
        # The cell as measured: home on the camera line, pallet at the Dobot's side (base at -91.6 deg).
        self.dobot.position = [209.7, 0.0, 100.0]
        self.line.on_belt, self.line.offset = "NG", 0
        config = {**CONFIG["dobot"], "lock_x_mm": 209.7, "belt_z_mm": -11.2, "travel_z_mm": 20.0,
                  "limits_mm": {"x": [-20, 214.7], "y": [-240, 100], "z": [-45, 60]},
                  "pallet_mm": [-6.13, -227.07, -42.34], "pallet_thickness_mm": 4, "pallet_capacity": 5}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: self.line.on_belt is not None)
        arm.start()
        self.dobot.pick_z = -11                                         # the board top on the real belt
        with patch.object(Line, "pose", property(lambda line: (208.0, 5, 0))):
            self.assertTrue(arm.stack(208.0, 5))
        self.assertEqual(self.dobot.targets[-1], [209.7, 0.0, 100.0])  # back home before the belt runs
        self.assertGreaterEqual(arm.last["waypoints"], 1)               # 50 mm up, straight would be out of reach
        self.assertTrue(all(x <= 209.7 + .5 for x, _, _ in self.dobot.targets), self.dobot.targets)
        self.assertIn([-6.13, -227.07, -37.34], self.dobot.targets)     # first layer: 4 mm board, 1 mm gap
        from pcb_line_sim import dobot_ik
        legs = [[209.7, 0.0, 100.0]] + self.dobot.targets
        for a, b in zip(legs, legs[1:]):                                 # every straight leg is reachable
            for i in range(41):
                dobot_ik(*(u + (v - u) * i / 40 for u, v in zip(a, b)))
        self.assertEqual(arm.pallet_count, 1)

    PALLET = {"pick_mm": [200, 0, -20], "pallet_mm": [60, -230, -10], "pallet_thickness_mm": 4, "pallet_capacity": 5}

    def pallet_arm(self, count=None, text=None, visible=lambda: False, **options):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "line" / "pallet.json"
        if count is not None or text is not None:
            path.parent.mkdir()
            path.write_text(json.dumps({"count": count}) if text is None else text)
        arm = hw.DobotArm(self.link, {**CONFIG["dobot"], **self.PALLET}, self.sleep, visible, path, **options)
        arm.start()
        return arm, path

    def test_recovering_keeps_the_number_of_boards_on_the_pallet(self):
        for count in (3, 5):
            arm, path = self.pallet_arm(count)
            arm.halt("비상정지")
            arm.ready()
            self.assertEqual((arm.pallet_count, json.loads(path.read_text())["count"]), (count, count))
        with self.assertRaisesRegex(hw.DeviceFault, "팔레트 비움"):       # still full: the Dobot does not move
            arm.stack(0, 0)
        self.assertEqual(self.dobot.targets, [])

    def test_a_stop_while_laying_a_board_down_still_counts_it(self):
        for when in ("lowering", "released"):
            arm, path = self.pallet_arm(2)
            suction, move = arm.link.suction, arm._move

            def stop_on_release(on):
                suction(on)
                if not on:
                    arm.halt("비상정지")

            def stop_when_low(x, y, z, *args, **options):
                if y == -230 and z < 5:
                    arm.halt("비상정지")
                move(x, y, z, *args, **options)
            stop = (patch.object(arm.link, "suction", stop_on_release) if when == "released"
                    else patch.object(arm, "_move", stop_when_low))
            with stop, self.assertRaisesRegex(hw.DeviceFault, "정지"):
                arm.stack(0, 0)
            arm.ready()
            self.assertEqual((arm.pallet_count, json.loads(path.read_text())["count"]), (3, 3), when)

    def test_a_failed_pick_is_not_counted(self):
        arm, path = self.pallet_arm(2, visible=lambda: True)
        self.assertFalse(arm.stack(0, 0))
        self.assertEqual((arm.pallet_count, json.loads(path.read_text())["count"]), (2, 2))

    def test_an_unreadable_pallet_count_is_a_full_pallet_and_a_missing_one_an_empty_one(self):
        self.assertEqual(self.pallet_arm()[0].pallet_count, 0)
        for text in ('{"cou', "", "[]", '{"count": "2"}', '{"count": -1}', '{"count": true}', '{"count": null}'):
            arm, path = self.pallet_arm(text=text)
            self.assertTrue(arm.pallet_full, text)
        with patch.object(Path, "replace", side_effect=OSError("power cut")), self.assertRaises(OSError):
            hw.write_pallet(path, 1)
        self.assertEqual(path.read_text(), text)                         # the old file is whole
        hw.write_pallet(path, 1)
        self.assertEqual((hw.read_pallet(path, 5), [p.name for p in path.parent.iterdir()]), (1, ["pallet.json"]))

    def test_a_neighbour_on_the_belt_is_not_mistaken_for_a_failed_pick(self):
        def frame(*centres, width=500):
            image = np.full((1080, 1920, 3), 60, np.uint8)
            for x in centres:
                image[340:740, max(0, x - width // 2):x + width // 2] = (20, 130, 60)
            return image
        camera = FakeCamera({**CONFIG["camera"], "roi": []}, self.sleep)
        shown = []
        camera._frame = lambda: shown[-1]

        def missed(before, after):
            shown.append(before)
            camera.before_pick()
            shown.append(after)
            return camera.pick_missed()
        for stop in (960, 1200, 720):                                   # wherever near the centre it lies
            self.assertFalse(missed(frame(stop), frame()))
            self.assertTrue(missed(frame(stop), frame(stop)))           # not picked at all
            self.assertTrue(missed(frame(stop), frame(stop + 60)))      # only pushed
        self.assertFalse(missed(frame(960, 1650), frame(1650)))         # picked, the next board waits
        self.assertFalse(missed(frame(960, 1920), frame(1920)))         # ... half in view
        self.assertTrue(missed(frame(960, 1650), frame(960, 1650)))
        self.assertTrue(missed(frame(960, 1650), frame(400, 1650)))     # fell off the cup on the way
        # The same through the arm: the board at the stop is carried off while the next one waits.
        shown.append(frame(960, 1650))
        arm, _ = self.pallet_arm(0, visible=camera.pick_missed, before_pick=camera.before_pick)
        suction = arm.link.suction
        with patch.object(arm.link, "suction", lambda on: (suction(on), on and shown.append(frame(1650)))):
            self.assertTrue(arm.stack(0, 0))
        self.assertEqual(arm.pallet_count, 1)

    def test_a_fixed_pick_goes_straight_down_from_home_then_up_50_mm(self):
        # The cell as measured: home, the board centre where the conveyor stops it, the pallet.
        self.dobot.position = [209.7, 0.0, 100.0]
        self.dobot.pick_z = -15
        self.line.on_belt = "NG"
        config = {**CONFIG["dobot"], "lock_x_mm": 222.0, "belt_z_mm": -11.2, "travel_z_mm": 20.0,
                  "limits_mm": {"x": [-20, 222], "y": [-240, 100], "z": [-45, 60]}, "pick_mm": [215.5, 8.2, -15.8],
                  "pallet_mm": [-6.13, -227.07, -42.34], "pallet_thickness_mm": 4, "pallet_capacity": 5}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: self.line.on_belt is not None)
        arm.start()
        with patch.object(Line, "pose", property(lambda line: (215.5, 8.2, 0))):
            self.assertTrue(arm.stack(123.0, -45.0))                     # the camera's numbers are not used
        targets = self.dobot.targets
        self.assertEqual(targets[0], [215.5, 8.2, -15.8])                # one straight move from home
        self.assertEqual(targets[1], [215.5, 8.2, 34.2])                 # 50 mm straight up
        self.assertIn([-6.13, -227.07, -37.34], targets)                 # first layer on the pallet
        self.assertEqual(targets[-1], [209.7, 0.0, 100.0])               # home before the belt runs
        self.assertTrue(all(x <= 222.5 for x, _, _ in targets))
        self.assertEqual(arm.last["target_mm"], [215.5, 8.2])
        self.dobot.targets.clear()
        self.line.on_belt = "NG"
        arm.lift(1.0, 2.0, 20, 0)                                         # lift tests the same fixed place
        self.assertIn([215.5, 8.2, -15.8], self.dobot.targets)

    def test_a_rest_pose_across_the_belt_is_reached_through_several_waypoints(self):
        # Reported from the cell: started at (139, 153, 101), 139 degrees round the base from the pallet.
        from pcb_line_sim import dobot_ik
        home = [139.0, 153.0, 101.0]
        for lock in (215.5, 222.0):
            self.dobot.position, self.dobot.pick_z, self.line.on_belt = list(home), -15, "NG"
            self.dobot.targets.clear()
            config = {**CONFIG["dobot"], "lock_x_mm": lock, "belt_z_mm": -11.2, "travel_z_mm": 20.0,
                      "limits_mm": {"x": [-20, 222], "y": [-240, 100], "z": [-45, 60]}, "pick_mm": [215.5, 8.2, -15.8],
                      "pallet_mm": [-6.13, -227.07, -42.34], "pallet_thickness_mm": 4, "pallet_capacity": 5}
            arm = hw.DobotArm(self.link, config, self.sleep, lambda: self.line.on_belt is not None)
            arm.start()
            with patch.object(Line, "pose", property(lambda line: (215.5, 8.2, 0))):
                self.assertTrue(arm.stack(0, 0))
            legs = [home] + self.dobot.targets
            self.assertEqual(legs[-1], home)
            for a, b in zip(legs, legs[1:]):
                for i in range(101):
                    point = [u + (v - u) * i / 100 for u, v in zip(a, b)]
                    dobot_ik(*point)                                     # ValueError past a joint limit
                    self.assertLessEqual(point[0], lock + .5)
        with self.assertRaisesRegex(hw.DeviceFault, "rest_mm"):          # too close to the base at this height
            arm._route((-6.13, -227.07, 34.2), (100.0, 100.0, 101.0), box=False)

    def test_homing_rises_first_when_the_arm_is_low_and_refuses_when_it_cannot(self):
        config = {**CONFIG["dobot"], "lock_x_mm": 215.0, "travel_z_mm": 30.0}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: False)
        # Stopped low, and past the camera limit by a base angle that is wrong before homing.
        self.dobot.position = [225.0, 5.0, -37.0]
        arm.home()
        self.assertEqual(self.dobot.targets, [[225.0, 5.0, 30.0]])       # straight up, nothing else
        self.assertEqual(self.dobot.homed_from, [[225.0, 5.0, 30.0]])
        arm.start()
        self.assertEqual([round(v, 1) for v in arm.rest], self.dobot.home)
        self.dobot.targets.clear()
        arm.home()                                                        # high already: homing at once
        self.assertEqual((self.dobot.targets, len(self.dobot.homed_from)), ([], 2))
        # Folded so far in that it cannot rise, or an alarm left: no motion at all.
        self.dobot.position = [150.0, 0.0, -10.0]
        with self.assertRaisesRegex(hw.DeviceFault, "손으로 들어 올린 뒤"):
            arm.home()
        self.dobot.position, self.dobot.alarm = [200.0, 0.0, 50.0], b"\x01" + b"\0" * 15
        with self.assertRaisesRegex(hw.DeviceFault, "알람"):
            arm.home()
        self.assertEqual((self.dobot.targets, len(self.dobot.homed_from)), ([], 2))

    def test_dobot_lift_checks_every_point_before_moving(self):
        arm = hw.DobotArm(self.link, CONFIG["dobot"], self.sleep, lambda: False)
        arm.start()
        sent = self.dobot.index
        for target, height in (((300, 0), 50), ((230, 5), 100)):       # x and top z outside the limits
            with self.assertRaises(hw.DeviceFault):
                arm.lift(*target, height, 0)
        self.assertEqual(self.dobot.index, sent)

    def test_lift_command_takes_the_pcb_centre_from_the_camera(self):
        self.line.on_belt = "NG"
        camera = lambda config, wait: setattr(device := FakeCamera(config, self.sleep), "line", self.line) or device
        output = io.StringIO()
        with TemporaryDirectory() as temp:
            (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps({**CONFIG, "dobot": {**CONFIG["dobot"], "reject_bin_mm": [None] * 3}}))
            simulated_calibration(np.random.default_rng(1)).save(Path(temp) / ".pcb_lab/line/calibration.json")
            load, seen = hw.load_config, []
            wait = lambda s: seen.append((s, self.dobot.holding)) if s == 3 else None
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(hw, "open_serial", lambda port, rate: self.dobot), \
                 patch.object(hw.time, "sleep", wait), patch("builtins.input", return_value="yes"), redirect_stdout(output):
                hw.cmd_lift(SimpleNamespace(height=50.0, hold=3.0, drop=False))
        self.assertRegex(output.getvalue(), r"Dobot x 2[23]\d\.\d, y [-\d]\.\d mm")
        self.assertIn((3, True), seen)                                  # the board was held for 3 s
        self.assertIn("완료: 흡착 위치 오차", output.getvalue())
        self.assertFalse(self.dobot.suction)
        self.assertIn("확인 사진:", output.getvalue())

    def test_calibrate_pairs_clicks_with_touches_and_flags_a_mismatch(self):
        truth = simulated_calibration(np.random.default_rng(1))
        clicks = [(300, 200), (1600, 220), (1650, 900), (320, 880), (960, 540), (960, 220), (960, 880), (320, 540), (1620, 540)]
        touches = [truth.to_mm(c) for c in clicks]
        touches[2] = (touches[2][0] + 25, touches[2][1])            # touched a different marker
        fake, answers = FakeDobot(self.line), iter([""] * 2 * len(clicks) + ["q"])
        points, poses = iter(clicks), iter(touches)

        def touched(prompt=""):
            answer = next(answers)
            if "닿게" in prompt:
                fake.position = [*next(poses), -12.0]
            return answer
        camera = lambda config, wait: setattr(device := FakeCamera(config, self.sleep), "line", self.line) or device
        output, load = io.StringIO(), hw.load_config
        with TemporaryDirectory() as temp:
            (Path(temp) / hw.CONFIG_NAME).write_text(json.dumps(CONFIG))
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(hw, "open_serial", lambda port, rate: fake), \
                 patch.object(hw, "click_point", lambda frame, title: next(points)), \
                 patch("builtins.input", touched), redirect_stdout(output):
                hw.cmd_calibrate(SimpleNamespace())
            saved = hw.Calibration.load(Path(temp) / ".pcb_lab/line/calibration.json")
        self.assertEqual(len(saved.pairs), 9)
        flagged = [line for line in output.getvalue().splitlines() if "의심" in line]
        self.assertEqual(len(flagged), 1)
        self.assertIn(" 3. 화면 (1650, 900)", flagged[0])

    def test_the_picture_shows_where_the_dobot_would_go_and_the_markers(self):
        frame = FakeCamera(CONFIG["camera"], self.sleep).picture("OK", (230, 5, 4))
        truth = simulated_calibration(np.random.default_rng(1))
        corners = [[200, 150], [1700, 150], [1700, 950], [200, 950], [960, 540]]
        calibration = hw.Calibration.fit(corners, [truth.to_mm(c) for c in corners])
        with TemporaryDirectory() as temp:
            calibration.save(Path(temp) / "c.json")
            loaded = hw.Calibration.load(Path(temp) / "c.json")
        self.assertEqual(len(loaded.pairs), 5)                             # the markers are kept
        found, text = hw.robot_view(frame, loaded, lock_x=209.6)
        self.assertAlmostEqual(found["x_mm"], 230, delta=2)
        self.assertRegex(text, r"Dobot x 2\d\d\.\d  y [-\d.]+ mm  camera-side limit x 209\.6: PAST IT")
        board, whole = FakeCamera(CONFIG["camera"], self.sleep).find_board(frame)
        plain = hw.watch_picture(frame, board, whole, [], "x")
        drawn = hw.watch_picture(frame, board, whole, [], "x", robot=(found, text), calibration=loaded)
        self.assertGreater(np.abs(drawn.astype(int) - plain).sum(), 0)
        self.assertEqual(hw.robot_view(frame, None)[0], None)

    def test_dobot_alarm_timeout_and_disconnect_become_faults(self):
        config = {**CONFIG["dobot"], "move_timeout_s": .05}
        arm = hw.DobotArm(self.link, config, self.sleep, lambda: False)
        arm.prepare()
        self.dobot.alarm = bytes([0, 0b100]) + bytes(14)
        with self.assertRaisesRegex(hw.DeviceFault, "0x0A"):
            arm.sort(230, 0, 0)
        with self.assertRaisesRegex(hw.DeviceFault, "알람"):
            arm.prepare()
        self.dobot.alarm = bytes(16)
        self.dobot.frozen = True
        with self.assertRaisesRegex(hw.DeviceFault, "제시간"):
            arm.sort(230, 0, 0)
        self.dobot.broken = True
        with self.assertRaisesRegex(hw.DeviceFault, "통신 오류"):
            arm.halt("비상정지")

    def test_corrupt_reply_is_not_accepted(self):
        original = self.dobot.handle
        self.dobot.handle = lambda data: (original(data), setattr(self.dobot, "out", self.dobot.out[:-1] + b"\x00"))
        with self.assertRaisesRegex(hw.DeviceFault, "체크섬"):
            self.link.pose()

    def test_servo_torque_starts_from_present_position(self):
        arm = self.arm()
        arm.verify()
        arm.hold()
        self.assertEqual(self.servos.max_jump, 0)      # the stale goal of 4000 was never followed
        self.assertTrue(all(m[40] for m in self.servos.memory.values()))

    def test_arm_transfer_detects_held_board_and_empty_grip(self):
        arm = self.arm(speed_ticks_s=4000)
        arm.prepare()
        self.servos.max_jump = 0
        self.servos.blocked_at = 1700
        self.assertTrue(arm.transfer())
        # Motion is streamed in small steps, never as one far goal.
        self.assertLess(self.servos.max_jump, 4000 * hw.SoArm.PERIOD * 1.7)
        self.servos.blocked_at = None
        self.assertFalse(arm.transfer())
        self.assertEqual(arm.state, "파지 실패")

    def test_arm_collision_overload_and_changed_homing(self):
        arm = self.arm()
        arm.prepare()
        self.servos.stuck = True
        with self.assertRaises(hw.DeviceFault):
            arm.transfer()
        self.servos.stuck = False
        self.servos.error = 32
        with self.assertRaisesRegex(hw.DeviceFault, "과부하"):
            arm.transfer()
        self.servos.error = 0
        self.servos.put(3, 31, 999)
        with self.assertRaisesRegex(hw.DeviceFault, "teach"):
            self.arm().prepare()

    def test_arm_halt_freezes_and_keeps_torque(self):
        arm = self.arm(speed_ticks_s=200)
        arm.wait = time.sleep
        arm.hold()
        failures = []

        def move():
            try:
                arm._pose("drop")
            except hw.DeviceFault as error:
                failures.append(error)
        thread = Thread(target=move)
        thread.start()
        time.sleep(.15)
        arm.halt("비상정지")
        frozen = [self.servos.get(i, 56) for i in range(1, 7)]
        thread.join(2)
        self.assertEqual(len(failures), 1)
        self.assertEqual(frozen, [self.servos.get(i, 56) for i in range(1, 7)])
        self.assertTrue(all(m[40] for m in self.servos.memory.values()))

    def test_turtlebot_load_count_delivery_and_failures(self):
        ros = FakeRos()
        bot = hw.TurtleBot(ros, CONFIG["agv"], self.sleep)
        for _ in range(2):
            bot.confirm_load()
        self.assertEqual(ros.loads, [1, 2])
        with self.assertRaisesRegex(hw.DeviceFault, "적재함"):
            bot.deliver_if_full()
        bot.config = {**CONFIG["agv"], "deliver": True, "unload_pose": [1, 2, 0], "unload_wait_s": 0}
        bot.deliver_if_full()
        self.assertEqual((ros.goals, bot.loaded, bot.trips, ros.loads[-1]), ([[1, 2, 0], [0, 0, 0]], 0, 1, 0))
        for handle, text in ((Handle(accepted=False), "거부"), (Handle(status=6), "실패")):
            ros.next = lambda: Future(handle)
            with self.assertRaisesRegex(hw.DeviceFault, text):
                bot._drive([0, 0, 0])

    def test_turtlebot_goal_is_cancelled_even_if_accepted_after_the_halt(self):
        ros = FakeRos()
        bot = hw.TurtleBot(ros, {**CONFIG["agv"], "deliver": True}, self.sleep)
        late, running = Future(done=False), Handle(done=False)
        for future, handle, accept_late in ((late, Handle(), True), (Future(running), running, False)):
            ros.next = lambda: future
            stopped = Event()

            def wait(seconds):
                if stopped.is_set():
                    raise RuntimeError("stopped")
                time.sleep(.002)
            bot.wait, bot.halted = wait, False
            thread = Thread(target=lambda: self.assertRaises(RuntimeError, bot._drive, [0, 0, 0]))
            thread.start()
            time.sleep(.03)
            stopped.set()
            bot.halt("비상정지")
            thread.join(2)
            if accept_late:
                future.finish(handle)
            self.assertGreaterEqual(handle.cancelled, 1)
        self.assertGreater(ros.stops, 0)


class ConfigTests(TestCase):
    def test_example_is_refused_until_measured_and_checked(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / hw.CONFIG_NAME
            with self.assertRaisesRegex(hw.DeviceFault, "없습니다"):
                hw.load_config(temp)
            path.write_text((Path(hw.__file__).parent / "pcb_line_devices.example.json").read_text(encoding="utf-8"))
            with self.assertRaisesRegex(hw.DeviceFault, "dobot.belt_z_mm"):
                hw.load_config(temp)
            self.assertIn("dobot", hw.load_config(temp, motion=False))
            path.write_text(json.dumps({**CONFIG, "workspace_checked": False}))
            with self.assertRaisesRegex(hw.DeviceFault, "workspace_checked"):
                hw.load_config(temp)
            path.write_text(json.dumps({**CONFIG, "camera": {**CONFIG["camera"], "belt_axis": "left"}}))
            with self.assertRaisesRegex(hw.DeviceFault, "belt_axis"):
                hw.load_config(temp)
            path.write_text(json.dumps(CONFIG))
            self.assertEqual(hw.load_config(temp), CONFIG)

    def test_belt_alone_needs_only_the_conveyor_and_the_camera(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / hw.CONFIG_NAME
            example = json.loads((Path(hw.__file__).parent / "pcb_line_devices.example.json").read_text(encoding="utf-8"))
            example["conveyor"].update(token="test-token-0123456789")
            example["camera"].update(belt_axis="x")
            path.write_text(json.dumps(example))
            belt_only = {"only": ("conveyor", "camera")}
            with self.assertRaisesRegex(hw.DeviceFault, "conveyor.speed_mm_s, conveyor.release_mm"):
                hw.load_config(temp, **belt_only)
            stop_only = hw.load_config(temp, **belt_only, optional={"conveyor.release_mm", "conveyor.speed_mm_s"})
            self.assertIsNone(stop_only["dobot"]["belt_z_mm"])       # the robots are not asked for
            with self.assertRaisesRegex(hw.DeviceFault, "dobot.belt_z_mm"):
                hw.load_config(temp)                                 # the whole line still is
            example["camera"].update(belt_axis=None)
            path.write_text(json.dumps(example))
            with self.assertRaisesRegex(hw.DeviceFault, "camera.belt_axis"):
                hw.load_config(temp, **belt_only, optional={"conveyor.release_mm", "conveyor.speed_mm_s"})

    def test_camera_auto_and_roi_validation(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / hw.CONFIG_NAME
            valid = copy.deepcopy(CONFIG)
            valid["camera"].update(exposure="auto", white_balance="auto", roi=[120, 190, 1880, 910])
            path.write_text(json.dumps(valid))
            self.assertEqual(hw.load_config(temp), valid)
            for field in ("exposure", "white_balance"):
                for bad in (0, -10, "manual", True):
                    invalid = copy.deepcopy(CONFIG)
                    invalid["camera"][field] = bad
                    path.write_text(json.dumps(invalid))
                    with self.assertRaisesRegex(hw.DeviceFault, f"camera\\.{field}"):
                        hw.load_config(temp)
            for bad_roi in ([100, 100, 100, 200], [-1, 0, 100, 100], [0, 0, 2000, 100], [0, 0, 100], "bad"):
                invalid = copy.deepcopy(CONFIG)
                invalid["camera"]["roi"] = bad_roi
                path.write_text(json.dumps(invalid))
                with self.assertRaisesRegex(hw.DeviceFault, "camera\\.roi"):
                    hw.load_config(temp)


class RealSenseOptionTests(TestCase):
    sleep = staticmethod(lambda s: time.sleep(min(s, .001)))     # as in DriverTests

    @staticmethod
    def _fake_rs(fail_on_option=False):
        calls = {"options": [], "wait_for_frames": 0, "stopped": 0}
        ranges = {
            "exposure": SimpleNamespace(min=1, max=10000, step=1),
            "white_balance": SimpleNamespace(min=2800, max=6500, step=10),
        }

        class FakeSensor:
            def get_option_range(self, option):
                return ranges[option]

            def set_option(self, option, value):
                calls["options"].append((option, value))
                if fail_on_option:
                    raise RuntimeError("option rejected")

        class FakePipeline:
            def start(self, stream):
                return SimpleNamespace(get_device=lambda: SimpleNamespace(first_color_sensor=lambda: FakeSensor()))

            def wait_for_frames(self, timeout):
                calls["wait_for_frames"] += 1
                return SimpleNamespace()

            def stop(self):
                calls["stopped"] += 1

        class FakeConfig:
            def enable_device(self, serial):
                pass

            def enable_stream(self, *args):
                pass

        fake_rs = SimpleNamespace(
            pipeline=FakePipeline,
            config=FakeConfig,
            stream=SimpleNamespace(color="color"),
            format=SimpleNamespace(rgb8="rgb8"),
            option=SimpleNamespace(
                enable_auto_exposure="enable_auto_exposure",
                exposure="exposure",
                enable_auto_white_balance="enable_auto_white_balance",
                white_balance="white_balance",
            ),
        )
        return fake_rs, calls

    def test_auto_white_balance_warms_up_and_measures_belt(self):
        import sys
        fake_rs, calls = self._fake_rs()
        cfg = {**CONFIG["camera"], "exposure": 90, "white_balance": "auto"}
        with patch.dict(sys.modules, {"pyrealsense2": fake_rs}), patch.object(hw.RealSense, "measure_belt") as measure:
            cam = hw.RealSense(cfg, lambda _: None)
        self.assertEqual(calls["options"], [
            ("enable_auto_exposure", 0),
            ("exposure", 90),
            ("enable_auto_white_balance", 1),
        ])
        self.assertEqual(calls["wait_for_frames"], hw.RealSense.AUTO_WARMUP_FRAMES)
        measure.assert_called_once()
        cam.close()
        self.assertEqual(calls["stopped"], 1)

    def test_manual_clamped_set_colour_skips_warmup(self):
        import sys
        fake_rs, calls = self._fake_rs()
        cfg = {**CONFIG["camera"], "exposure": 90, "white_balance": 7000}
        with patch.dict(sys.modules, {"pyrealsense2": fake_rs}), patch.object(hw.RealSense, "measure_belt"):
            cam = hw.RealSense(cfg, lambda _: None)
        self.assertEqual(calls["options"], [
            ("enable_auto_exposure", 0),
            ("exposure", 90),
            ("enable_auto_white_balance", 0),
            ("white_balance", 6500),
        ])
        self.assertEqual(calls["wait_for_frames"], 0)
        cam.close()

    def test_option_runtime_error_stops_pipeline(self):
        import sys
        fake_rs, calls = self._fake_rs(fail_on_option=True)
        with patch.dict(sys.modules, {"pyrealsense2": fake_rs}), patch.object(hw.RealSense, "measure_belt"):
            with self.assertRaises(hw.DeviceFault):
                hw.RealSense({**CONFIG["camera"], "exposure": 90, "white_balance": "auto"}, lambda _: None)
        self.assertEqual(calls["stopped"], 1)

    def test_cmd_snapshot_overrides_and_saves_roi_and_colour(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            base_cfg = copy.deepcopy(CONFIG)
            base_cfg["camera"].update(exposure=156, white_balance=4600, roi=[])
            (root / hw.CONFIG_NAME).write_text(json.dumps(base_cfg), encoding="utf-8")
            captured_cfg = {}
            out_path = root / "out" / "shot.png"

            class StubCamera:
                def __init__(self, cfg, wait):
                    captured_cfg.update(cfg)

                def capture(self):
                    return Image.new("RGB", (16, 16), (0, 128, 0))

                def close(self):
                    pass

            args = SimpleNamespace(white_balance="auto", exposure="90", roi="120,190,1880,910", save=True, out=str(out_path))
            with patch.object(hw, "ROOT", root), patch.object(hw, "RealSense", StubCamera), \
                 patch.object(Image, "fromarray", side_effect=lambda x: x):
                hw.cmd_snapshot(args)
            self.assertEqual(captured_cfg["white_balance"], "auto")
            self.assertEqual(captured_cfg["exposure"], 90)
            self.assertEqual(captured_cfg["roi"], [120, 190, 1880, 910])
            self.assertTrue(out_path.is_file())
            saved = json.loads((root / hw.CONFIG_NAME).read_text(encoding="utf-8"))["camera"]
            self.assertEqual((saved["exposure"], saved["white_balance"], saved["roi"]),
                             (90, "auto", [120, 190, 1880, 910]))

    def test_cmd_watch_drag_roi_clear_and_save(self):
        import cv2
        frame = FakeCamera(CONFIG["camera"], self.sleep).picture("OK", (230, -25, 4))

        def camera(config, wait):
            device = FakeCamera(config, self.sleep)
            device._frame = lambda: frame
            device.set_colour = lambda exposure, balance: [exposure if exposure == "auto" else round(exposure),
                                                           balance if balance == "auto" else round(balance)]
            return device

        with TemporaryDirectory() as temp:
            path = Path(temp) / hw.CONFIG_NAME
            path.write_text(json.dumps(CONFIG))
            load = hw.load_config
            keys = iter("rsq")
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(cv2, "imshow", lambda name, image: None), \
                 patch.object(cv2, "waitKey", lambda delay: ord(next(keys))), \
                 patch.object(cv2, "selectROI", lambda *a, **kw: (60, 95, 880, 360)), \
                 patch.object(cv2, "destroyWindow", lambda name: None), \
                 patch.object(cv2, "destroyAllWindows", lambda: None), redirect_stdout(io.StringIO()):
                hw.cmd_watch(SimpleNamespace())
            saved = json.loads(path.read_text())["camera"]
            self.assertEqual(saved["roi"], [120, 190, 1880, 910])

            keys = iter("csq")
            with patch.object(hw, "load_config", lambda **kwargs: load(temp, **kwargs)), patch.object(hw, "ROOT", Path(temp)), \
                 patch.object(hw, "RealSense", camera), patch.object(cv2, "imshow", lambda name, image: None), \
                 patch.object(cv2, "waitKey", lambda delay: ord(next(keys))), \
                 patch.object(cv2, "destroyAllWindows", lambda: None), redirect_stdout(io.StringIO()):
                hw.cmd_watch(SimpleNamespace())
            saved = json.loads(path.read_text())["camera"]
            self.assertEqual(saved["roi"], [])


class HardwareLineTests(TestCase):
    """The whole controller on emulated devices."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        weights = self.root / "runs/pcb/HRIPCB/finetune/weights/best.pt"
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"fixture")
        pointer = self.root / ".pcb_lab/HRIPCB/finetune.json"
        pointer.parent.mkdir(parents=True)
        pointer.write_text(json.dumps({"weights": weights.relative_to(self.root).as_posix()}))
        self.config = copy.deepcopy(CONFIG)
        self.world = Line()
        self.dobot, self.servos, self.ros = FakeDobot(self.world), FakeServos(self.world), FakeRos()
        self.servos.blocked_at = 1700
        simulated_calibration(np.random.default_rng(1)).save(self.root / ".pcb_lab/line/calibration.json")
        hw.taught_path(self.root).write_text(json.dumps(taught()))
        FakeCamera.line = self.world
        self.motor = self.world.motor
        self.config["conveyor"]["port"] = free_port()
        self.pi = raspberry_pi(self, self.world, self.config["conveyor"]["port"])
        predictions = PredictionService(self.root)

        def opened(port, baudrate):
            serial = self.dobot if baudrate == 115200 else self.servos
            serial.closed = False
            return serial
        for patcher in (patch.object(hw.BeltHub, "FRESH_S", 5), patch.object(hw, "open_serial", side_effect=opened), patch.object(hw, "RealSense", FakeCamera),
                        patch.object(hw, "RosLink", side_effect=lambda: self.ros),
                        patch.object(predictions, "run_model", side_effect=fake_model)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.line = LineController(self.root, predictions)

    def tearDown(self):
        self.line.shutdown()
        self.temp.cleanup()

    def start(self, boards, **options):
        (self.root / hw.CONFIG_NAME).write_text(json.dumps(self.config))
        self.world.boards = list(boards)
        self.line.start({"mode": "hardware", "count": len(boards), "area_clear": True, **options})

    def finish(self):
        self.line.thread.join(40)
        self.assertFalse(self.line.thread.is_alive())

    def test_conveyor_and_camera_alone_with_boards_taken_away_by_hand(self):
        # Step one on the real cell: no Dobot, no discharge distance, no SO-ARM101 or TurtleBot3.
        # Defective boards are taken away by hand; good ones are carried on until out of sight.
        self.config["workspace_checked"] = False
        self.config["dobot"].update(enabled=False, belt_z_mm=None, travel_z_mm=None)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        (self.root / ".pcb_lab/line/calibration.json").unlink()        # only the Dobot needs it
        (self.root / hw.CONFIG_NAME).write_text(json.dumps(self.config))
        self.assertIsNone(self.line.hardware_problem())
        stop, pictures = Event(), []

        def operator():
            while not stop.is_set():
                if "치울" in self.line.message:
                    if not pictures:
                        pictures.append(self.line.live_image())        # what the web page shows meanwhile
                    self.world.on_belt = None                           # taken away by hand
                time.sleep(.01)
        Thread(target=operator, daemon=True).start()
        self.addCleanup(stop.set)
        self.start(["NG", "OK"])
        self.finish()
        snapshot = self.line.snapshot()
        self.assertEqual((snapshot["state"], snapshot["message"]), ("IDLE", "모든 사이클을 완료했습니다."))
        self.assertEqual([c["route"] for c in self.line.cycles], ["작업자 (불량)", "컨베이어 끝단"])
        self.assertEqual([c["result"] for c in self.line.cycles], ["NG", "OK"])
        self.assertEqual(self.dobot.log, [])                            # the Dobot was never opened
        self.assertEqual(self.motor.log, ["on", "off"] * 3)              # fed twice, the good board carried on
        self.assertIsNone(self.world.on_belt)
        uploads = self.line.inspector.predictions.history()["records"]
        self.assertEqual([u["verdict"] for u in uploads], ["NG", "OK"])
        self.assertTrue(pictures and pictures[0].startswith(b"\xff\xd8"))
        with Image.open(io.BytesIO(pictures[0])) as picture:
            self.assertEqual(picture.size, (960, 540))

    def test_a_full_pallet_waits_for_the_transport_to_empty_it_over_http(self):
        from pcb_dashboard import make_server
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pallet_mm=[60, -200, -24], pallet_thickness_mm=4,
                                    pallet_capacity=2)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)     # good boards are carried on
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        server = make_server(0, self.root)
        server.line = self.line
        Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        pallet = lambda: json.load(urlopen(url + "/api/pallet", timeout=5))
        self.assertEqual(pallet(), {"enabled": False, "count": 0, "capacity": 5, "full": False, "waiting": False,
                                    "line_state": "IDLE", "updated_at": None})
        during, save = [], hw.DobotArm._save_pallet

        def counted(arm):
            save(arm)
            during.append(self.line.pallet())
        with patch.object(hw.DobotArm, "_save_pallet", counted):
            self.start(["OK", "NG", "NG", "NG"])
            self.wait_for(lambda: self.line.state == "PALLET", 40)
        # The last board counts with the Dobot still above the pallet: not yet the transport's turn.
        self.assertEqual([(p["count"], p["full"], p["line_state"]) for p in during], [(1, False, "DOBOT"), (2, False, "DOBOT")])
        # What the transport team polls: full, and the line waiting with the belt still.
        seen = pallet()
        self.assertEqual({k: seen[k] for k in ("enabled", "count", "capacity", "full", "waiting")},
                         {"enabled": True, "count": 2, "capacity": 2, "full": True, "waiting": True})
        self.assertFalse(self.motor.running)
        self.assertEqual(self.world.boards, ["NG"])                     # the next board was not fed
        self.assertEqual([c["route"] for c in self.line.cycles], ["컨베이어 끝단", "팔레트 1/2", "팔레트 2/2"])
        self.assertIn([60, -200, -19], self.dobot.targets)               # one layer higher each:
        self.assertIn([60, -200, -15], self.dobot.targets)               # 1 mm above the board below
        self.assertEqual(self.line.snapshot()["pallet"]["count"], 2)
        time.sleep(0.5)
        self.assertEqual(self.line.state, "PALLET")                      # it keeps waiting
        # The SO-ARM took the stack away: an empty POST, then the line goes on by itself.
        answer = json.load(urlopen(Request(url + "/api/pallet/empty", b"", method="POST"), timeout=5))
        self.assertEqual((answer["emptied"], answer["count"], answer["full"]), (2, 0, False))
        self.finish()
        self.assertEqual(self.line.state, "IDLE")
        self.assertEqual([c["route"] for c in self.line.cycles][-1], "팔레트 1/2")
        self.assertEqual(json.loads((self.root / ".pcb_lab/line/pallet.json").read_text())["count"], 1)
        self.assertEqual([e["kind"] for e in self.line.events], ["팔레트 가득", "팔레트 비움"])
        self.assertEqual(pallet()["count"], 1)                          # read from the file once idle
        with self.assertRaises(HTTPError) as refused:                    # another web page may not empty it
            urlopen(Request(url + "/api/pallet/empty", b"", {"Origin": "http://evil.example"}, method="POST"), timeout=5)
        self.assertEqual(refused.exception.code, 403)

    def test_filling_the_pallet_for_a_test_makes_the_line_wait_until_emptied(self):
        from pcb_dashboard import make_server
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pallet_mm=[60, -200, -24], pallet_thickness_mm=4,
                                    pallet_capacity=5)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        server = make_server(0, self.root)
        server.line = self.line
        Thread(target=server.serve_forever, kwargs={"poll_interval": .01}, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        post = lambda route: json.load(urlopen(Request(url + route, b"", method="POST"), timeout=5))
        self.world.approach = 10 ** 9                                    # nobody has laid a board on the belt yet
        self.start(["OK", "OK", "OK"])
        self.wait_for(lambda: self.motor.running, 40)
        filled = post("/api/pallet/fill")
        self.assertEqual((filled["filled_from"], filled["count"], filled["full"]), (0, 5, True))
        self.wait_for(lambda: self.line.state == "PALLET", 40)
        self.assertEqual(self.line.cycles, [])                           # at once, without a board coming first
        self.assertEqual(self.motor.log, ["on", "off"])
        self.assertEqual(self.dobot.targets, [[200.0, 0.0, 30.0]])       # the rise before homing: nothing was stacked
        self.world.frames, self.world.approach = 0, 3
        self.assertEqual(post("/api/pallet/empty")["emptied"], 5)
        self.finish()
        self.assertEqual(self.line.state, "IDLE")
        self.assertEqual([c["route"] for c in self.line.cycles], ["컨베이어 끝단"] * 3)
        self.assertEqual([e["kind"] for e in self.line.events], ["팔레트 가득", "팔레트 비움"])
        # Filled while the line is off: the next start waits before the belt moves at all.
        post("/api/pallet/fill")
        belt = len(self.motor.log)
        self.start(["OK"])
        self.wait_for(lambda: self.line.state == "PALLET", 40)
        self.assertEqual((len(self.motor.log), self.line.cycles), (belt, []))
        post("/api/pallet/empty")
        self.finish()
        self.assertEqual([c["route"] for c in self.line.cycles], ["컨베이어 끝단"])

    def test_every_start_homes_the_dobot_before_the_belt_runs(self):
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pallet_mm=[60, -200, -24], pallet_thickness_mm=4)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)
        elsewhere = [139.0, 153.0, 101.0]                                # moved by hand since the last run
        for run in (1, 2):
            self.dobot.position = list(elsewhere)
            self.start(["NG"])
            self.finish()
            self.assertEqual(self.line.state, "IDLE", self.line.message)
            self.assertEqual(self.dobot.homed_from, [elsewhere] * run)
            self.assertEqual(self.dobot.targets[-1], self.dobot.home)     # back to home, not to where it was
        # An emergency stop during homing: no belt, and the next start homes again.
        belt = len(self.motor.log)
        self.dobot.frozen, self.dobot.position = True, list(elsewhere)
        self.start(["OK"])
        self.wait_for(lambda: len(self.dobot.homed_from) == 3, 40)
        self.line.estop()
        self.finish()
        self.assertEqual((self.line.state, self.dobot.running), ("ESTOP", False))
        self.assertEqual((self.dobot.position, len(self.motor.log)), (elsewhere, belt))
        self.dobot.frozen = False
        self.line.reset()
        self.start(["OK"])
        self.finish()
        self.assertEqual((self.line.state, len(self.dobot.homed_from)), ("IDLE", 4))

    def test_recovering_from_an_emergency_stop_at_a_full_pallet_waits_until_it_is_emptied(self):
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pallet_mm=[60, -200, -24], pallet_thickness_mm=4,
                                    pallet_capacity=1)
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        self.start(["NG", "NG"])
        self.wait_for(lambda: self.line.state == "PALLET", 40)
        self.line.estop()
        self.finish()
        message = self.line.reset()["message"]
        self.assertIn("팔레트는 1장", message)
        self.assertEqual(self.line.pallet()["count"], 1)                 # the board still lies there
        belt, moves = len(self.motor.log), len(self.dobot.targets)
        self.start(["NG"])
        self.wait_for(lambda: self.line.state == "PALLET", 40)
        self.assertEqual(len(self.motor.log), belt)
        self.assertNotIn([60, -200, -19], self.dobot.targets[moves:])    # nothing laid onto the board there
        self.line.empty_pallet()
        self.wait_for(lambda: self.line.pallet()["full"], 40)            # emptied, then one board laid down
        self.assertIn([60, -200, -19], self.dobot.targets[moves:])
        self.line.stop()
        self.finish()
        self.assertEqual(self.line.state, "IDLE")

    def test_stopping_while_the_pallet_waits(self):
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pallet_mm=[60, -200, -24], pallet_thickness_mm=4,
                                    pallet_capacity=1)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        self.start(["NG", "NG"])
        self.wait_for(lambda: self.line.state == "PALLET", 40)
        self.line.stop()
        self.finish()
        self.assertEqual(self.line.state, "IDLE")
        self.assertIn("작업자가 정지했습니다", self.line.message)
        self.assertEqual(self.line.pallet()["count"], 1)                # kept: still full on the next start

    def test_other_computers_reach_only_the_pallet(self):
        from pcb_dashboard import DashboardHandler
        handler = DashboardHandler.__new__(DashboardHandler)
        refusals = []
        handler.send_error = lambda code, message=None: refusals.append(code)
        handler.client_address = ("192.168.0.20", 5000)
        self.assertFalse(handler._remote_refused("/api/pallet"))
        self.assertFalse(handler._remote_refused("/api/pallet/empty"))
        self.assertTrue(handler._remote_refused("/api/line/start"))
        self.assertFalse(handler._remote_refused("/api/pallet/fill"))    # the hand-over is tried from the SO-ARM laptop
        self.assertTrue(handler._remote_refused("/line"))
        handler.client_address = ("127.0.0.1", 5000)
        self.assertFalse(handler._remote_refused("/api/line/start"))
        self.assertEqual(refusals, [403, 403])

    def test_a_fixed_pick_needs_no_calibration_or_camera_coordinates(self):
        self.config["dobot"].update(reject_bin_mm=[None] * 3, pick_mm=[230, 5, -20], pallet_mm=[60, -200, -24],
                                    pallet_thickness_mm=4, pallet_capacity=5)
        self.config["conveyor"].update(release_mm=None, speed_mm_s=None)
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        (self.root / ".pcb_lab/line/calibration.json").unlink()
        (self.root / hw.CONFIG_NAME).write_text(json.dumps(self.config))
        self.assertIsNone(self.line.hardware_problem())
        self.start(["NG", "OK"])
        self.finish()
        self.assertEqual(self.line.snapshot()["state"], "IDLE")
        self.assertEqual([c["route"] for c in self.line.cycles], ["팔레트 1/5", "컨베이어 끝단"])
        # The emulator starts low (z 10), so it rises before homing; from home it goes straight down.
        self.assertEqual(self.dobot.targets[:2], [[200.0, 0.0, 30.0], [230, 5, -20]])
        self.assertEqual(self.dobot.targets[-1], [209.7, 0.0, 100.0])    # back to home

    def test_good_and_bad_boards_with_one_failed_pick(self):
        self.world.pick_failures = 1
        self.start(["NG", "OK"])
        self.finish()
        snapshot = self.line.snapshot()
        self.assertEqual((snapshot["state"], snapshot["message"]), ("IDLE", "모든 사이클을 완료했습니다."))
        self.assertEqual([c["route"] for c in self.line.cycles], ["불량함", "TurtleBot3"])
        self.assertEqual(self.line.cycles[0]["retries"], {"judge": 0, "pick": 1, "grip": 0})
        self.assertIsNone(snapshot["summary"]["judge_accuracy"])
        self.assertFalse(snapshot["simulated"])
        self.assertGreater(self.line.cycles[0]["cycle_s"], .1)
        # Both photos are in the server's upload history, with the untouched full-size original.
        predictions = self.line.inspector.predictions
        uploads = predictions.history()["records"]
        self.assertEqual([(u["filename"], u["verdict"], u["source"]) for u in uploads],
                         [("PCB-0001_NG.jpg", "NG", "line"), ("PCB-0002_OK.jpg", "OK", "line")])
        self.assertEqual([u["detection_count"] > 0 for u in uploads], [True, False])
        self.assertEqual([c["original_url"] for c in snapshot["cycles"]], [u["original_url"] for u in uploads])
        for upload in uploads:
            for url in (upload["original_url"], upload["annotated_url"]):
                with Image.open(predictions.image_path(url)) as photo:
                    self.assertEqual(photo.size, (1920, 1080))
        self.assertEqual(self.ros.loads, [1])
        self.assertTrue(self.dobot.closed and self.servos.closed)
        self.assertEqual((self.motor.running, self.dobot.suction), (False, False))
        # Ports are closed now; an emergency stop must not report dead devices.
        self.assertNotIn("전원", self.line.estop()["message"])
        self.assertEqual(self.line.reset()["state"], "IDLE")

    def test_refuses_without_confirmation_settings_or_calibration(self):
        with self.assertRaisesRegex(InferenceError, "작업 반경"):
            self.start(["OK"], area_clear=False)
        self.config["workspace_checked"] = False
        with self.assertRaisesRegex(InferenceError, "workspace_checked"):
            self.start(["OK"])
        self.config["workspace_checked"] = True
        (self.root / ".pcb_lab/line/calibration.json").unlink()
        with self.assertRaisesRegex(InferenceError, "캘리브레이션"):
            self.start(["OK"])
        self.assertEqual(self.dobot.log, [])

    def wait_for(self, condition, seconds=15):
        limit = time.time() + seconds
        while not condition():
            self.assertLess(time.time(), limit, (self.line.state, self.line.message))
            time.sleep(.005)

    def test_emergency_stop_while_the_belt_runs_then_recover(self):
        self.world.approach = 10 ** 9
        self.start(["OK"])
        self.wait_for(lambda: self.motor.running)
        self.assertEqual(self.line.estop()["state"], "ESTOP")
        self.assertFalse(self.motor.running)
        self.assertIn((242, 1), self.dobot.log)
        self.finish()
        self.assertFalse(self.motor.running)
        self.assertEqual(self.line.reset()["state"], "IDLE")
        self.assertTrue(self.dobot.closed)

    def test_dead_device_is_reported_and_others_still_stop(self):
        self.world.approach = 10 ** 9
        self.start(["OK"])
        self.wait_for(lambda: self.motor.running)
        self.servos.broken = True
        message = self.line.estop()["message"]
        self.assertIn("SO-ARM101", message)
        self.assertIn("전원", message)
        self.assertFalse(self.motor.running)
        self.assertEqual(self.ros.stops > 1, True)

    def test_operator_stop_while_waiting_and_unplugged_dobot(self):
        self.world.approach = 10 ** 9
        self.start(["OK"])
        self.wait_for(lambda: self.motor.running)
        self.line.stop()
        self.finish()
        self.assertEqual((self.line.state, self.line.cycles, self.motor.running), ("IDLE", [], False))
        self.start(["OK"])
        self.wait_for(lambda: self.motor.running)
        self.dobot.broken = True
        self.pi.config["token"] = "changed"            # the laptop hears nothing from the Pi any more
        self.finish()
        self.assertEqual(self.line.state, "ERROR")
        self.assertIn("전원을 끄세요", self.line.message)
        with self.assertRaisesRegex(InferenceError, "복구 실패"):
            self.line.reset()
        self.dobot.broken, self.pi.config["token"] = False, CONFIG["conveyor"]["token"]
        self.assertEqual(self.line.reset()["state"], "IDLE")
        self.assertFalse(self.motor.running)

    def test_disabled_arm_and_turtlebot(self):
        self.config["arm"]["enabled"] = self.config["agv"]["enabled"] = False
        self.start(["OK"])
        self.finish()
        self.assertEqual(self.line.state, "IDLE")
        self.assertEqual(self.line.cycles[0]["route"], "컨베이어 끝단")
        self.assertEqual(self.ros.loads, [])
