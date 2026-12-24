"""터틀봇 HOME <-> 폐기장 자동 왕복.

  python3 shuttle.py pose            현재 좌표 출력 (경유점 만들 때)
  python3 shuttle.py record home     현재 좌표를 HOME으로 저장 (폐기장은 record dump)
  python3 shuttle.py run             HOME에서 적재 완료 신호를 기다리며 왕복 반복
  python3 shuttle.py run --at-home   로봇이 HOME에 놓여 있다고 보고 초기 위치도 설정
  python3 shuttle.py virtual         가상 주행. 바퀴와 Nav2를 쓰지 않고 진행 상황만 보여준다.

한 바퀴: HOME에서 적재 완료 신호 -> 폐기장 -> HOME 도착 -> 웹 관제에 비움 신호 -> 공정 재개

SO-ARM과의 약속 (std_msgs/Bool)
  /turtlebot/at_home        터틀봇 -> SO-ARM. 0.5초마다 발행, True일 때만 적재 가능
  /soarm/loading_complete   SO-ARM -> 터틀봇. at_home이 False로 바뀔 때까지 반복 전송
"""

import argparse
import json
import math
import re
import signal
import sys
import threading
import time
import urllib.request
from pathlib import Path

import rclpy
import yaml
from geometry_msgs.msg import PoseStamped
from nav2_simple_commander.robot_navigator import BasicNavigator, TaskResult
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformException, TransformListener

CONFIG = Path(__file__).with_name("shuttle_config.yaml")
LINE = "http://192.168.110.102:8765"
DEPART_DELAY = 3.0      # 적재 완료 후 출발까지 (초)
DUMP_WAIT = 5.0         # 폐기장 대기 (초)
GOAL_TIMEOUT = 120.0    # goal 하나의 제한 시간 (초)
EMPTY_RETRY = 2.0       # 비움 신호가 실패했을 때 다시 보내는 간격 (초)
MAX_TRIES = 3           # goal 하나의 최대 시도 횟수
ARRIVE_RADIUS = 0.30    # Nav2가 성공이라 해도 이보다 멀면 도착으로 보지 않는다 (m)
VIRTUAL_SPEED = 0.15    # 가상 주행 속도, nav2_params.yaml의 실제 속도와 같다 (m/s)
VIRTUAL_TURN = 3.0      # 가상 주행에서 구간마다 방향을 맞추는 시간 (초)
HOME_RADIUS = 0.40      # 시작할 때 HOME으로 인정하는 거리 (m)


class ShuttleError(Exception):
    """사람이 확인해야 하는 문제. 로봇을 멈추고 프로그램을 끝낸다."""


class ShuttleNode(Node):
    """신호 송수신과 현재 위치. 주행 중에도 별도 스레드에서 계속 돈다."""

    def __init__(self):
        super().__init__("turtlebot_shuttle")
        self.at_home = False
        self.loaded = threading.Event()
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.home_pub = self.create_publisher(Bool, "/turtlebot/at_home", 10)
        self.create_subscription(Bool, "/soarm/loading_complete", self.on_loaded, 10)
        self.create_timer(0.5, self.publish_home)

    def publish_home(self):
        self.home_pub.publish(Bool(data=self.at_home))

    def on_loaded(self, msg):
        if msg.data:
            self.load_done()

    def load_done(self):
        # HOME에서 기다릴 때만 받는다. 주행 중에 온 중복 신호는 버린다.
        if self.at_home:
            self.at_home = False
            self.publish_home()
            self.loaded.set()

    def watch_api(self, server):
        """웹 API를 0.5초마다 읽어 팔레트 상태가 바뀌면 출력한다. (별도 스레드)"""
        shown = None
        while True:
            try:
                with urllib.request.urlopen(server + "/api/pallet", timeout=3) as response:
                    pallet = json.load(response)
                state = f"{pallet['count']}/{pallet['capacity']}  full={pallet['full']}  라인={pallet['line_state']}"
            except Exception as error:
                state = f"조회 실패: {error}"
            if state != shown:
                self.get_logger().info(f"[API] 팔레트 {state}")
                shown = state
            time.sleep(0.5)

    def pose(self):
        """map 기준 (x, y, yaw_deg). 아직 위치를 모르면 None."""
        try:
            tf = self.tf_buffer.lookup_transform("map", "base_footprint", rclpy.time.Time())
        except TransformException:
            return None
        t, q = tf.transform.translation, tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return t.x, t.y, math.degrees(yaw)

    def wait_pose(self, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if (pose := self.pose()) is not None:
                return pose
            time.sleep(0.1)
        raise ShuttleError("map 기준 위치를 알 수 없습니다. Nav2와 2D Pose Estimate를 확인하세요.")

    def check_graph(self, allow_teleop=False):
        """Nav2 중복 실행과 키보드 조종을 찾는다. 좌표 기록 중에는 조종을 허용한다."""
        names = self.get_node_names()
        doubled = [n for n in ("amcl", "bt_navigator", "controller_server") if names.count(n) > 1]
        if doubled:
            raise ShuttleError(f"Nav2가 중복 실행 중입니다 {doubled}. 모두 끄고 하나만 다시 켜세요.")
        if not allow_teleop and any("teleop" in n for n in names):
            raise ShuttleError("teleop이 켜져 있습니다. Nav2와 /cmd_vel이 충돌하므로 끄세요.")


def distance(pose, point):
    return math.hypot(pose[0] - point["x"], pose[1] - point["y"])


def angle_error(a, b):
    return abs((a - b + 180) % 360 - 180)


def check_point(name, point):
    try:
        values = [float(point[k]) for k in ("x", "y", "yaw_deg")]
    except (TypeError, KeyError, ValueError):
        raise ShuttleError(f"{CONFIG.name}의 {name} 좌표가 비었거나 잘못됐습니다: {point}")
    if not all(map(math.isfinite, values)):
        raise ShuttleError(f"{CONFIG.name}의 {name} 좌표가 숫자가 아닙니다: {point}")
    return dict(zip(("x", "y", "yaw_deg"), values))


def load_config():
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8")) or {}
    config = {name: check_point(name, data.get(name)) for name in ("home", "dump")}
    for name in ("via_to_dump", "via_to_home"):
        config[name] = [check_point(name, p) for p in data.get(name) or []]
    return config


def record(node, name):
    x, y, yaw = node.wait_pose(10)
    line = f"{name}: {{x: {x:.3f}, y: {y:.3f}, yaw_deg: {yaw:.1f}}}"
    text, changed = re.subn(rf"^{name}:.*$", line, CONFIG.read_text(encoding="utf-8"), flags=re.M)
    if changed != 1:
        raise ShuttleError(f"{CONFIG.name}에서 '{name}:' 줄을 찾지 못했습니다. 직접 넣으세요: {line}")
    CONFIG.write_text(text, encoding="utf-8")
    print("저장:", line)


def make_goal(navigator, point):
    goal = PoseStamped()
    goal.header.frame_id = "map"
    goal.header.stamp = navigator.get_clock().now().to_msg()
    goal.pose.position.x = point["x"]
    goal.pose.position.y = point["y"]
    half = math.radians(point["yaw_deg"]) / 2
    goal.pose.orientation.z = math.sin(half)
    goal.pose.orientation.w = math.cos(half)
    return goal


def stop(navigator):
    """진행 중인 goal을 취소하고 끝날 때까지 잠시 기다린다."""
    if navigator.result_future is None or navigator.result_future.done():
        return
    # navigator.cancelTask()는 Nav2가 죽었을 때 끝없이 기다리므로 제한 시간을 두고 직접 취소한다.
    cancel = navigator.goal_handle.cancel_goal_async()
    rclpy.spin_until_future_complete(navigator, cancel, timeout_sec=3)
    if not cancel.done():
        print("경고: goal 취소 응답이 없습니다. 로봇이 멈췄는지 확인하세요.", file=sys.stderr)
        return
    end = time.monotonic() + 5
    while not navigator.isTaskComplete() and time.monotonic() < end:
        pass


def drive(node, navigator, name, point):
    for attempt in range(1, MAX_TRIES + 1):
        node.get_logger().info(f"{name}(으)로 이동 ({attempt}/{MAX_TRIES})")
        if navigator.goToPose(make_goal(navigator, point)):
            end = time.monotonic() + GOAL_TIMEOUT
            while not navigator.isTaskComplete():
                if time.monotonic() > end:
                    node.get_logger().warning("제한 시간 초과, goal 취소")
                    stop(navigator)
                    break
            else:
                if navigator.getResult() == TaskResult.SUCCEEDED:
                    time.sleep(0.5)     # 멈춘 뒤의 위치로 오차를 잰다
                    pose = node.wait_pose(10)
                    error = (f"오차 {distance(pose, point) * 100:.0f}cm, "
                             f"{angle_error(pose[2], point['yaw_deg']):.0f}도")
                    # 통신이 늦으면 Nav2가 움직이지 않고도 성공으로 끝낼 수 있다.
                    if distance(pose, point) <= ARRIVE_RADIUS:
                        node.get_logger().info(f"{name} 도착 ({error})")
                        return
                    node.get_logger().warning(f"Nav2는 성공이라 했지만 {name}에 없음 ({error})")
        if attempt < MAX_TRIES:
            node.get_logger().warning(f"{name} 이동 실패, 3초 후 재시도")
            navigator.clearAllCostmaps()
            time.sleep(3)
    raise ShuttleError(f"{name} 이동이 {MAX_TRIES}번 실패했습니다. 로봇 위치와 장애물을 확인하세요.")


def clear_obstacles(navigator):
    """위치가 잠깐 어긋났을 때 남은 가짜 장애물을 지우고, 라이다로 다시 채워지길 기다린다."""
    navigator.clearAllCostmaps()
    time.sleep(1)


def set_home_pose(node, navigator, home):
    """AMCL이 HOME 근처 위치를 내놓을 때까지 초기 위치를 보낸다."""
    for _ in range(10):
        navigator.setInitialPose(make_goal(navigator, home))
        time.sleep(2)
        pose = node.pose()
        if pose and distance(pose, home) < HOME_RADIUS and angle_error(pose[2], home["yaw_deg"]) < 30:
            return
    raise ShuttleError("초기 위치 설정에 실패했습니다. Nav2(amcl) 상태를 확인하세요.")


def empty_pallet(node, server):
    """웹 관제에 비움 신호를 보내 공정을 다시 돌린다. 성공할 때까지 반복한다."""
    while True:
        try:
            request = urllib.request.Request(server + "/api/pallet/empty", b"", method="POST")
            with urllib.request.urlopen(request, timeout=3) as response:
                pallet = json.load(response)
            node.get_logger().info(f"비움 신호 전송, 공정 재개: {pallet}")
            return
        except Exception as error:      # 409: Dobot이 옮기는 중
            node.get_logger().warning(f"비움 신호 재시도: {error}")
        time.sleep(EMPTY_RETRY)


def trips(node, config, go, prepare, server):
    """적재 완료를 기다렸다가 왕복하기를 반복한다. go(이름, 지점)가 한 구간을 이동한다."""
    trip = 0
    while True:
        node.loaded.clear()
        node.at_home = True
        node.get_logger().info("HOME 대기: 적재 완료 신호를 기다립니다.")
        while not node.loaded.wait(0.5):
            pass
        trip += 1
        node.get_logger().info(f"[{trip}회차] 적재 완료, {DEPART_DELAY:.0f}초 후 출발")
        time.sleep(DEPART_DELAY - 1)
        prepare()
        for i, point in enumerate(config["via_to_dump"], 1):
            go(f"경유점 {i}", point)
        go("폐기장", config["dump"])
        node.get_logger().info(f"폐기장에서 {DUMP_WAIT:.0f}초 대기")
        time.sleep(DUMP_WAIT - 1)
        prepare()
        for i, point in enumerate(config["via_to_home"], 1):
            go(f"복귀 경유점 {i}", point)
        go("HOME", config["home"])
        empty_pallet(node, server)      # at_home을 켜기 전에 보내야 쏘암이 같은 팔레트로 또 움직이지 않는다


def run(node, navigator, config, at_home, server):
    home = config["home"]
    time.sleep(3)       # 주변 노드를 찾을 시간
    node.check_graph()
    if at_home:
        set_home_pose(node, navigator, home)
    pose = node.wait_pose(10)
    if distance(pose, home) > HOME_RADIUS:
        raise ShuttleError(f"로봇이 HOME에서 {distance(pose, home):.2f}m 떨어져 있습니다. "
                           "HOME에 놓고 2D Pose Estimate를 다시 하세요.")
    # localizer 기본값(amcl)을 쓰면 초기 위치를 (0, 0)으로 덮어쓸 수 있어 bt_navigator만 확인한다.
    navigator.waitUntilNav2Active(localizer="bt_navigator")
    trips(node, config, lambda name, point: drive(node, navigator, name, point),
          lambda: clear_obstacles(navigator), server)


def run_virtual(node, config, server):
    """주행 명령을 전혀 보내지 않는다. 구간 거리와 속도로 계산한 시간만큼 진행 상황을 출력한다."""
    here = config["home"]

    def go(name, point):
        nonlocal here
        log = node.get_logger()
        length = math.hypot(point["x"] - here["x"], point["y"] - here["y"])
        log.info(f"[가상] {name}(으)로 이동, {length:.2f}m")
        time.sleep(VIRTUAL_TURN)
        steps = max(1, round(length / VIRTUAL_SPEED / 2))
        for i in range(1, steps + 1):
            time.sleep(length / VIRTUAL_SPEED / steps)
            x, y = (here[k] + (point[k] - here[k]) * i / steps for k in ("x", "y"))
            log.info(f"[가상] {name} {100 * i // steps}%  x={x:.2f} y={y:.2f}")
        log.info(f"[가상] {name} 도착")
        here = point

    node.get_logger().info("가상 주행 모드: 바퀴는 움직이지 않습니다.")
    threading.Thread(target=node.watch_api, args=(server,), daemon=True).start()
    trips(node, config, go, lambda: time.sleep(1), server)


def interrupt(*_):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pose")
    commands.add_parser("record").add_argument("name", choices=("home", "dump"))
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--at-home", action="store_true")
    run_parser.add_argument("--server", default=LINE)
    commands.add_parser("virtual").add_argument("--server", default=LINE)
    args = parser.parse_args()

    # rclpy가 Ctrl+C에서 먼저 종료되면 goal을 취소할 수 없으므로 신호를 직접 처리한다.
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    node = ShuttleNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spinner = threading.Thread(target=executor.spin, daemon=True)
    spinner.start()
    navigator = None
    code = 0
    try:
        if args.command == "pose":
            print("x: {:.3f}, y: {:.3f}, yaw_deg: {:.1f}".format(*node.wait_pose(10)))
        elif args.command == "record":
            time.sleep(3)
            node.check_graph(allow_teleop=True)
            record(node, args.name)
        elif args.command == "virtual":
            run_virtual(node, load_config(), args.server)
        else:
            config = load_config()
            navigator = BasicNavigator()
            run(node, navigator, config, args.at_home, args.server)
    except ShuttleError as error:
        print("중단:", error, file=sys.stderr)
        code = 1
    except KeyboardInterrupt:
        print("사용자 종료")
    finally:
        node.at_home = False
        if navigator is not None:
            stop(navigator)
        node.publish_home()
        time.sleep(0.2)
        executor.shutdown()
        spinner.join(2)
        rclpy.shutdown()
    return code


if __name__ == "__main__":
    sys.exit(main())
