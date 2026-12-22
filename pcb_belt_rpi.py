"""Conveyor motor program for the Raspberry Pi. It follows the belt state published by the laptop.

  python3 pcb_belt_rpi.py run 3     # turn the belt for 3 seconds, to measure its speed
  python3 pcb_belt_rpi.py follow    # ask the laptop for the state, drive the motor, report back

Needs only Python 3.9+ and gpiozero, both part of Raspberry Pi OS. Copy this file and
pcb_belt_rpi.json to the Pi.

Safety: the belt turns only while the laptop keeps answering "run". LEASE_S after the question
that got the last such answer, it stops here, whatever happened to the laptop or the Wi-Fi. Every
run has an id and starts at most once, so a belt that stopped by itself stays stopped until the
laptop orders a new run.

Transport: a signed UDP report every POLL_S, without waiting for the answers. Each answer names the
report it answers, so a slow Wi-Fi only delays the answers: as long as the round trip stays below
LEASE_S - POLL_S, "run" keeps arriving every POLL_S. The token itself is never sent.
"""
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
import argparse
import hashlib
import hmac
import json
import math
import os
import select
import signal
import socket
import sys
import time
import uuid

CONFIG = Path(__file__).resolve().parent / "pcb_belt_rpi.json"
LEASE_S = 0.6
POLL_S = 0.05
IDLE_POLL_S = 0.5          # while the laptop does not answer
MAX_DATAGRAM = 2048


def seal(token, message):
    """Signed datagram: HMAC-SHA256 of the JSON body, a newline, the body."""
    body = json.dumps(message, separators=(",", ":")).encode()
    return hmac.new(token, body, hashlib.sha256).hexdigest().encode() + b"\n" + body


def unseal(token, datagram):
    """The message, or None if it was not signed with this token. ValueError if unreadable."""
    mac, _, body = datagram.partition(b"\n")
    if not hmac.compare_digest(mac, hmac.new(token, body, hashlib.sha256).hexdigest().encode()):
        return None
    message = json.loads(body)
    if not isinstance(message, dict):
        raise ValueError("not an object")
    return message


class Motor:
    """PWM pin plus level pins, which covers the usual drivers:

    DC (L298N, TB6612): pwm_pin = ENA, on_pins = [IN1], low_pins = [IN2], duty_percent sets the speed
    Stepper (A4988, TB6600): pwm_pin = STEP, duty_percent = 50, pwm_hz sets the speed
    """

    def __init__(self, config):
        from gpiozero import DigitalOutputDevice, PWMOutputDevice
        self.duty = config["duty_percent"] / 100
        self.low = [DigitalOutputDevice(pin) for pin in config["low_pins"]]
        self.levels = [DigitalOutputDevice(pin) for pin in config["on_pins"]]
        self.pwm = PWMOutputDevice(config["pwm_pin"], frequency=config["pwm_hz"])

    def on(self):
        for pin in self.levels:
            pin.on()
        self.pwm.value = self.duty

    def off(self):
        self.pwm.off()
        for pin in self.levels:
            pin.off()


class Belt:
    def __init__(self, motor, lease=LEASE_S):
        self.motor, self.lease, self.lock = motor, lease, Lock()
        self.id = None                             # the state this belt follows
        self.running = False
        self.finished = False                      # this run reached its own time limit
        self.deadline = self.end = 0.0
        self.motor.off()
        Thread(target=self._watch, daemon=True, name="belt-lease").start()

    def _off(self):
        self.motor.off()
        self.running = False

    def _watch(self):
        try:
            while True:
                time.sleep(0.02)
                with self.lock:
                    now = time.monotonic()
                    if self.running and now >= self.end:
                        self._off()
                        self.finished = True
                    elif self.running and now > self.deadline:
                        self._off()
                        print("노트북 상태를 받지 못해 벨트를 멈췄습니다.", flush=True)
        except BaseException:
            # A belt without this watch must not run; systemd restarts us with the pins low.
            os._exit(1)

    def apply(self, state, asked):
        """Follow one answer. asked is when the question was sent, so a slow answer adds no time.

        asked None means the laptop pushed the state without being asked: that may only stop the
        run it names, never start or prolong one. True means the laptop should hear about it at once.
        """
        run_id, run, seconds = state["id"], state["run"] is True, state["seconds"]
        with self.lock:
            now = time.monotonic()
            if asked is None:
                if run or run_id != self.id or not self.running:
                    return False
                self._off()
                return True
            deadline = asked + self.lease
            if not run:
                changed = self.running or self.id != run_id
                self._off()
                if self.id != run_id:
                    self.id, self.finished = run_id, False
                return changed
            if now >= deadline:
                return False
            if self.id == run_id:
                # Answers may arrive out of order; a stopped run is not started again.
                self.deadline = max(self.deadline, deadline)
                return False
            self._off()
            self.id, self.finished = run_id, False
            self.deadline = deadline
            self.end = now + (math.inf if seconds is None else float(seconds))
            self.running = True
            self.motor.on()
            return True

    def status(self):
        with self.lock:
            return {"id": self.id, "running": self.running, "finished": self.finished}


def follow(belt, config, stop=None):
    """Report every POLL_S and follow every answer, without waiting for one before the next report."""
    stop, boot, number = stop or Event(), uuid.uuid4().hex, 0
    asked, trips = {}, deque(maxlen=40)            # report number -> when it was sent; round trips
    connected, answered, due, began = None, -math.inf, 0.0, time.monotonic()
    link = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        while not stop.is_set():
            now = time.monotonic()
            online = now - answered < 5
            if online != connected and (online or now - began > 1):
                connected = online
                print("노트북과 연결됐습니다." if online else
                      "노트북을 기다립니다. 노트북 IP, 포트, 토큰과 방화벽(UDP)을 확인하세요.", flush=True)
            if now >= due:
                number += 1
                asked[number] = now
                asked.pop(number - 100, None)      # an answer this late can no longer matter
                report = {"kind": "report", **belt.status(), "boot": boot, "number": number,
                          "trip_s": trips[-1] if trips else None}
                try:
                    link.sendto(seal(config["token"].encode(), report), (config["laptop"], config["port"]))
                except OSError:
                    pass                           # no network yet: the next report tries again
                due = now + (POLL_S if online else IDLE_POLL_S)
            if not select.select([link], [], [], max(0.0, due - time.monotonic()))[0]:
                continue
            try:
                message = unseal(config["token"].encode(), link.recv(MAX_DATAGRAM))
            except (OSError, ValueError):
                continue
            if not message or message.get("kind") != "state" or message.get("boot") != boot:
                continue
            sent = None if message.get("number") is None else asked.pop(message["number"], None)
            if sent is None and message.get("number") is not None:
                continue                           # a duplicate, or an answer to someone else
            try:
                changed = belt.apply(message, sent)
            except (KeyError, TypeError, ValueError):
                continue
            if sent is not None:
                answered = time.monotonic()
                trips.append(answered - sent)
            if changed:
                due = 0.0                          # tell the laptop at once
    finally:
        link.close()


def load_config(path=CONFIG):
    if not path.is_file():
        raise SystemExit(f"{path.name}이 없습니다. pcb_belt_rpi.example.json을 복사해 값을 채우세요.")
    config = json.loads(path.read_text(encoding="utf-8"))
    missing = [key for key in ("laptop", "port", "token", "pwm_pin", "pwm_hz", "duty_percent") if config.get(key) is None]
    if missing:
        raise SystemExit(f"{path.name}에서 채우지 않은 값: {', '.join(missing)}")
    if not (isinstance(config["token"], str) and config["token"].isascii() and len(config["token"]) >= 16):
        raise SystemExit("token은 영문·숫자 16자 이상이어야 합니다.")
    if not (0 < config["pwm_hz"] <= 10000 and 0 < config["duty_percent"] <= 100):
        raise SystemExit("pwm_hz는 10000 이하, duty_percent는 100 이하의 양수여야 합니다.")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("follow")
    commands.add_parser("run").add_argument("seconds", type=float)
    args = parser.parse_args()
    config = load_config()
    # systemctl stop and a closed SSH window must stop the motor too.
    for name in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), lambda *_: sys.exit(0))
    motor = Motor(config)
    motor.off()
    try:
        if args.command == "run":
            motor.on()
            time.sleep(args.seconds)
        else:
            follow(Belt(motor), config)
    except KeyboardInterrupt:
        pass
    finally:
        motor.off()


if __name__ == "__main__":
    main()
