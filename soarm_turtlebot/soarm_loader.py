"""팔레트가 가득 차고(5/5) 터틀봇이 HOME에 있는 상태가 3초 유지되면 SO-ARM 적재를 한 번 실행한다.

  /usr/bin/python3 soarm_loader.py                     run_act.sh로 적재
  /usr/bin/python3 soarm_loader.py --act-cmd "명령"    다른 명령으로 적재 (시험용)
  /usr/bin/python3 soarm_loader.py --signal-only       적재 없이 터틀봇 출발 신호만 보낸다
                                                       (soarm_pick_place.py가 사용)

비움 신호(/api/pallet/empty)는 터틀봇이 폐기장을 거쳐 HOME에 돌아온 뒤 shuttle.py가 보낸다.

ACT 명령은 적재가 끝나면 종료 코드 0으로 끝나야 한다. 그때를 적재 완료로 본다.
"""

import argparse
import json
import shlex
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from std_msgs.msg import Bool

LINE = "http://192.168.110.102:8765"
ACT = Path(__file__).resolve().with_name("run_act.sh")
START_DELAY = 3.0       # 시작 조건이 이만큼 유지되면 적재 시작 (초)


def call(url):
    with urllib.request.urlopen(url, timeout=3) as response:
        return json.load(response)


def run_act(command):
    process = subprocess.Popen(command)
    try:
        return process.wait()
    except KeyboardInterrupt:
        # 바로 죽이면 팔이 중간에 멈춘다. LeRobot이 처음 자세로 돌아가고 끝날 때까지 기다린다.
        process.wait()
        raise


class Loader(Node):
    def __init__(self):
        super().__init__("soarm_loader")
        self.at_home = False
        self.seen = 0.0
        self.done_pub = self.create_publisher(Bool, "/soarm/loading_complete", 10)
        self.create_subscription(Bool, "/turtlebot/at_home", self.on_home, 10)

    def on_home(self, msg):
        self.at_home = msg.data
        self.seen = time.monotonic()

    def fresh(self):
        return time.monotonic() - self.seen < 2.0

    def spin_for(self, seconds):
        end = time.monotonic() + seconds
        while (left := end - time.monotonic()) > 0:
            rclpy.spin_once(self, timeout_sec=left)

    def signal_loaded(self):
        """터틀봇이 HOME에 있을 때 적재 완료를 보내고, 출발한 것을 확인하면 끝낸다."""
        while not (self.at_home and self.fresh()):
            self.spin_for(0.1)
        while not (self.fresh() and not self.at_home):
            self.done_pub.publish(Bool(data=True))
            self.spin_for(0.5)
        self.get_logger().info("터틀봇이 적재 완료 신호를 받았습니다.")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--act-cmd", default=f"bash {shlex.quote(str(ACT))}",
                        help="ACT 적재 동작 실행 명령 (기본: run_act.sh)")
    parser.add_argument("--signal-only", action="store_true", help="터틀봇 출발 신호만 보내고 끝낸다")
    parser.add_argument("--server", default=LINE)
    args = parser.parse_args()
    command = shlex.split(args.act_cmd)

    rclpy.init(args=[])
    node = Loader()
    log = node.get_logger()
    if args.signal_only:
        node.signal_loaded()
        return 0
    log.info("팔레트와 터틀봇을 기다립니다.")
    ready_since = None
    while True:
        node.spin_for(0.5)
        try:
            pallet = call(args.server + "/api/pallet")
        except Exception as error:
            log.warning(f"팔레트 조회 실패: {error}")
            continue
        if not (pallet["full"] and node.at_home and node.fresh()):
            if ready_since is not None:
                log.warning("시작 조건이 풀려 적재를 취소하고 다시 기다립니다.")
                ready_since = None
            continue
        if ready_since is None:
            ready_since = time.monotonic()
            log.info(f"팔레트 가득 참, {START_DELAY:.0f}초 후 적재를 시작합니다.")
        if time.monotonic() - ready_since < START_DELAY:
            continue
        ready_since = None

        log.info(f"팔레트 {pallet['count']}/{pallet['capacity']}, 적재 시작")
        code = run_act(command)
        if code != 0:
            log.error(f"적재 실패(종료 코드 {code}). 팔레트와 SO-ARM을 확인한 뒤 다시 실행하세요.")
            return 1

        node.signal_loaded()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
