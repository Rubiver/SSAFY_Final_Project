"""Conveyor motor program for the Raspberry Pi. It follows the belt state published by the laptop.

  python3 pcb_belt_rpi.py run 3     # turn the belt for 3 seconds, to measure its speed
  python3 pcb_belt_rpi.py follow    # ask the laptop for the state, drive the motor, report back

Needs only Python 3.9+ and gpiozero, both part of Raspberry Pi OS. Copy this file and
pcb_belt_rpi.json to the Pi.

Safety: the belt turns only while the laptop keeps answering "run". LEASE_S after the last such
answer it stops here, whatever happened to the laptop or the Wi-Fi. Every run has an id and starts
at most once, so a belt that stopped by itself stays stopped until the laptop orders a new run.
"""
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from threading import Event, Lock, Thread
import argparse
import json
import math
import os
import signal
import sys
import time
import uuid

CONFIG = Path(__file__).resolve().parent / "pcb_belt_rpi.json"
LEASE_S = 0.6
POLL_S = 0.05
TIMEOUT_S = 0.2            # a fresh request beats a long wait for a lost one
IDLE_POLL_S = 0.5          # the laptop only listens while a run or a check is open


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

        True means something changed and the laptop should hear about it at once.
        """
        run_id, run, seconds = state["id"], state["run"] is True, state["seconds"]
        with self.lock:
            now, deadline = time.monotonic(), asked + self.lease
            if not run:
                changed = self.running or self.id != run_id
                self._off()
                if self.id != run_id:
                    self.id, self.finished = run_id, False
                return changed
            if now >= deadline:
                return False
            if self.id == run_id:
                self.deadline = deadline           # a stopped run is not started again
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


def exchange(belt, config, boot, number):
    """Report the real state and follow the answer. Errors mean no usable answer arrived."""
    asked = time.monotonic()
    connection = HTTPConnection(config["laptop"], config["port"], timeout=TIMEOUT_S)
    try:
        connection.request("POST", "/belt", json.dumps({**belt.status(), "boot": boot, "number": number}),
                           {"Content-Type": "application/json", "X-Belt-Token": config["token"]})
        response = connection.getresponse()
        state = json.loads(response.read())
    finally:
        connection.close()
    if response.status != 200:
        raise ValueError(state.get("error"))
    return belt.apply(state, asked)


def follow(belt, config, stop=None):
    stop, boot, number = stop or Event(), uuid.uuid4().hex, 0
    connected, answered = None, -math.inf
    while not stop.is_set():
        number += 1
        changed = False
        try:
            changed = exchange(belt, config, boot, number)
            answered, problem = time.monotonic(), None
        except (OSError, HTTPException, ValueError, KeyError, TypeError, AttributeError) as error:
            problem = error
        online = time.monotonic() - answered < 5
        if online != connected:
            connected = online
            print("노트북과 연결됐습니다." if online else f"노트북을 기다립니다: {problem}", flush=True)
        if not changed:
            stop.wait(POLL_S if online else IDLE_POLL_S)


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
