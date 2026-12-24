"""팔레트 count가 5가 되면 3초 뒤 SO-ARM Pick & Place를 한 번 실행한다.

  bash run_act.sh wait      웹 관제를 계속 조회하다가 count가 5가 되면 3초 뒤 시작
  bash run_act.sh url       아래 URL로 요청을 받았을 때만 시작

    POST http://<이 PC>:8766/api/soarm/start    3초 뒤 시작. 준비 상태가 아니면 409
    GET  http://<이 PC>:8766/api/soarm          현재 상태
         LOADING 준비 중, READY 시작 가능, STARTING 3초 대기, MOVING 동작 중, WAITING 비움 대기, STOPPING 종료 중
    요청이 와도 3초 뒤 웹 관제의 count가 5가 아니면 움직이지 않는다.

모델과 팔을 미리 준비해 두고 기다리므로 신호를 받은 뒤 바로 움직인다.
동작이 끝나면 처음 자세로 돌아가 터틀봇에 출발 신호를 보낸다. 비움 신호는 터틀봇이 폐기장을
거쳐 HOME에 돌아온 뒤 보내며(shuttle.py), 그때 count가 0이 되면 다음 5개를 기다린다.

팔레트를 터틀봇에 놓고 시작 자세로 돌아오면 한 번만 하고 끝낸다. --duration 안에 끝내지 못하면
출발 신호를 보내지 않고 멈춘다. 이때는 사람이 확인하고 비움 신호를 보내야 다시 시작한다.
"""

import json
import logging
import os
import socket
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from lerobot.configs import parser
from lerobot.rollout import RolloutConfig, build_rollout_context
from lerobot.rollout.strategies.base import BaseStrategy
from lerobot.rollout.strategies.core import send_next_action
from lerobot.scripts import lerobot_rollout  # noqa: F401  로봇과 카메라 종류를 등록한다
from lerobot.utils.constants import OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.process import ProcessSignalHandler
from lerobot.utils.robot_utils import precise_sleep
from lerobot.utils.utils import init_logging

SERVER = os.environ.get("PALLET_SERVER", "http://192.168.110.102:8765")
BY_URL = os.environ.get("START_BY") == "url"
URL_PORT = int(os.environ.get("SOARM_PORT", "8766"))
START_DELAY = 3.0       # count가 5가 된 뒤 움직이기까지 (초). Dobot이 비켜날 시간
# ROS는 시스템 파이썬(3.10)이 필요하므로 출발 신호는 별도 프로세스로 보낸다.
SIGNAL = ["bash", "-c", 'source /opt/ros/humble/setup.bash && exec /usr/bin/python3 "$0" --signal-only',
          str(Path(__file__).resolve().with_name("soarm_loader.py"))]
POLL = 0.1              # API 조회 간격 (초)

# 학습 데이터 50회에서 구한 자세 기준 (도, 그리퍼는 0~100)
PLACE_PAN = 60.0        # shoulder_pan이 이보다 크면 터틀봇 쪽 (놓을 때 약 75)
GRIP_OPEN = 10.0        # 그리퍼가 이보다 크면 놓은 것 (손잡이를 잡으면 약 7)
FOLDED = {"shoulder_lift.pos": -103.0, "elbow_flex.pos": 96.5}      # 접힌 시작 자세
FOLDED_ERROR = 8.0
FOLDED_TIME = 0.5       # 접힌 자세가 이만큼 유지되면 돌아온 것으로 본다 (초)

log = logging.getLogger("soarm")


class OnePass:
    """관절 위치를 보고 '터틀봇 쪽에서 놓기 -> 시작 자세로 복귀'가 한 번 끝났는지 판단한다."""

    def __init__(self):
        self.placed = False
        self.folded_since = None

    def done(self, obs, now):
        if obs["shoulder_pan.pos"] > PLACE_PAN and obs["gripper.pos"] > GRIP_OPEN:
            self.placed = True
        folded = all(abs(obs[joint] - value) < FOLDED_ERROR for joint, value in FOLDED.items())
        if not (self.placed and folded):
            self.folded_since = None
            return False
        if self.folded_since is None:
            self.folded_since = now
        return now - self.folded_since >= FOLDED_TIME


class OnceStrategy(BaseStrategy):
    """LeRobot의 base 전략과 같지만 한 번 옮기고 돌아오면 끝낸다."""

    def run(self, ctx):
        """한 번 끝냈으면 True, 시간이 다 되거나 종료 요청이 오면 False."""
        cfg, robot = ctx.runtime.cfg, ctx.hardware.robot_wrapper
        interval = self._interpolator.get_control_interval(cfg.fps)
        one_pass = OnePass()
        self._engine.resume()
        start = time.perf_counter()
        while not ctx.runtime.shutdown_event.is_set():
            tick = time.perf_counter()
            if tick - start >= cfg.duration:
                return False
            obs = robot.get_observation()
            if one_pass.done(obs, tick):
                return True
            send_next_action(self._process_observation_and_notify(ctx.processors, obs), obs, ctx, self._interpolator)
            precise_sleep(max(0.0, interval - (time.perf_counter() - tick)))
        return False


class StartServer(ThreadingHTTPServer):
    """시작 요청을 받는 URL. 팔이 움직이므로 웹 관제 서버와 이 PC의 요청만 받는다."""

    daemon_threads = True

    def __init__(self):
        super().__init__(("", URL_PORT), StartHandler)
        self.state = "LOADING"
        self.lock = threading.Lock()
        self.requested = threading.Event()
        self.allowed = {"127.0.0.1", socket.gethostbyname(urlsplit(SERVER).hostname)}
        threading.Thread(target=self.serve_forever, daemon=True).start()

    def set_state(self, state):
        with self.lock:
            self.state = state

    def request_start(self):
        """준비 상태일 때 한 번만 받아들인다."""
        with self.lock:
            if self.state != "READY":
                return False
            self.state = "STARTING"
            self.requested.set()
            return True

    def wait_start(self, stop):
        self.requested.clear()
        self.set_state("READY")
        while not stop.is_set():
            if self.requested.wait(POLL):
                return True
        return False


class StartHandler(BaseHTTPRequestHandler):
    timeout = 5

    def reply(self, code, **body):
        data = json.dumps({**body, "state": self.server.state}, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path != "/api/soarm":
            return self.reply(404, error="없는 주소입니다")
        self.reply(200)

    def do_POST(self):
        client = self.client_address[0]
        if self.path != "/api/soarm/start":
            return self.reply(404, error="없는 주소입니다")
        if client not in self.server.allowed and client != self.connection.getsockname()[0]:
            log.warning("허용하지 않은 %s의 시작 요청을 거절했습니다.", client)
            return self.reply(403, error=f"허용하지 않은 장치입니다: {client}")
        if not self.server.request_start():
            return self.reply(409, accepted=False, error="지금은 시작할 수 없습니다")
        log.info("%s에서 시작 요청을 받았습니다.", client)
        self.reply(200, accepted=True, delay=START_DELAY)

    def log_message(self, *args):
        pass


def get_pallet():
    with urllib.request.urlopen(SERVER + "/api/pallet", timeout=3) as response:
        return json.load(response)


def is_full(pallet):
    # Dobot이 5번째 PCB를 놓으면 count가 바로 5가 되고(라인 DOBOT), full은 약 11초 뒤에 켜진다.
    # count를 기준으로 시작하되, 라인을 다시 켤 때의 준비 동작(PREPARE)처럼 다른 상태에서는 시작하지 않는다.
    return pallet["count"] >= pallet["capacity"] and (pallet["full"] or pallet["line_state"] == "DOBOT")


def is_emptied(pallet):
    # full은 라인 상태에 따라 잠깐 꺼질 수 있으므로 count로 판단한다.
    return pallet["count"] < pallet["capacity"]


def wait_pallet(stop, condition):
    """팔레트가 condition을 만족할 때까지 기다린다. 종료 요청이면 False."""
    failed = False
    while not stop.is_set():
        try:
            pallet = get_pallet()
            if failed:
                log.info("팔레트 조회가 다시 됩니다.")
            failed = False
            if condition(pallet):
                return True
        except Exception as error:
            if not failed:
                log.warning("팔레트 조회 실패, 계속 시도합니다: %s", error)
            failed = True
        stop.wait(POLL)
    return False


def still_full():
    try:
        return is_full(get_pallet())
    except Exception as error:
        log.warning("시작 직전 팔레트 조회 실패: %s", error)
        return False


def warm_up(ctx):
    """첫 추론은 느리므로 미리 한 번 계산한다. 결과는 팔에 보내지 않는다."""
    obs = ctx.processors.robot_observation_processor(ctx.hardware.robot_wrapper.get_observation())
    ctx.policy.inference.get_action(build_dataset_frame(ctx.data.dataset_features, obs, prefix=OBS_STR))


def signal_and_wait(stop):
    """터틀봇에 출발 신호를 보내고, 돌아와서 팔레트를 비울 때까지 기다린다."""
    sender = subprocess.Popen(SIGNAL, start_new_session=True)
    try:
        wait_pallet(stop, is_emptied)
    finally:
        sender.terminate()
        sender.wait()


@parser.wrap()
def main(cfg: RolloutConfig):
    init_logging()
    if cfg.duration <= 0:
        raise ValueError("--duration이 필요합니다. 없으면 동작이 끝나지 않습니다.")
    stop = ProcessSignalHandler(use_threads=True).shutdown_event
    server = StartServer() if BY_URL else None      # 포트가 사용 중이면 팔을 연결하기 전에 끝난다
    set_state = server.set_state if server else lambda state: None
    ctx = build_rollout_context(cfg, stop)
    strategy = OnceStrategy(cfg.strategy)
    try:
        strategy.setup(ctx)
        warm_up(ctx)
        while not stop.is_set():
            if server:
                log.info("준비 완료. POST :%d/api/soarm/start 요청을 기다립니다.", URL_PORT)
                started = server.wait_start(stop)
            else:
                log.info("준비 완료. 팔레트에 PCB 5개가 쌓이기를 기다립니다.")
                started = wait_pallet(stop, is_full)
            if not started:
                break
            start = time.monotonic() + START_DELAY
            log.info("시작 신호 수신, %.0f초 후 Pick & Place를 시작합니다.", START_DELAY)
            strategy.setup(ctx)         # 이전 회차의 추론 상태를 지운다
            if stop.wait(max(0, start - time.monotonic() - POLL)):
                break
            if not still_full():
                log.warning("웹 관제의 count가 5가 아니거나 라인이 준비 중이어서 취소합니다.")
                continue
            if stop.wait(max(0, start - time.monotonic())):
                break
            log.info("Pick & Place 시작")
            set_state("MOVING")
            began = time.monotonic()
            finished = strategy.run(ctx)
            if stop.is_set():           # 도중에 멈췄으면 출발 신호를 보내지 않는다
                break
            strategy._return_to_initial_position(ctx.hardware)
            set_state("WAITING")
            if not finished:
                log.error("%.0f초 안에 적재를 끝내지 못했습니다. 출발 신호를 보내지 않습니다. 팔레트를 확인한 뒤 "
                          "웹 관제에서 비우면(POST /api/pallet/empty) 다음 5개를 기다립니다.", cfg.duration)
                wait_pallet(stop, is_emptied)
                continue
            log.info("Pick & Place 끝 (%.0f초). 터틀봇이 폐기장을 거쳐 돌아올 때까지 기다립니다.",
                     time.monotonic() - began)
            signal_and_wait(stop)       # 비워질 때까지 기다려 같은 팔레트로 두 번 움직이지 않는다
    finally:
        set_state("STOPPING")
        strategy.teardown(ctx)          # 처음 자세로 돌아간 뒤 연결을 끊는다


if __name__ == "__main__":
    main()
