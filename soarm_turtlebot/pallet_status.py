"""웹 관제에서 팔레트 상태를 조회한다. --watch로 0.5초마다 조회할 수 있다."""

import argparse
import json
import sys
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def get_pallet(server, device=None):
    headers = {"User-Agent": f"pallet-monitor/{device}"} if device else {}
    request = Request(server.rstrip("/") + "/api/pallet", headers=headers)
    with urlopen(request, timeout=3) as response:
        pallet = json.load(response)
    if not isinstance(pallet, dict):
        raise ValueError("팔레트 상태는 JSON 객체여야 합니다")
    for field, kind in (
        ("enabled", bool), ("count", int), ("capacity", int), ("full", bool),
        ("waiting", bool), ("line_state", str), ("updated_at", str),
    ):
        if type(pallet.get(field)) is not kind:
            raise ValueError(f"필드 누락 또는 형식 오류: {field}")
    return pallet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="http://192.168.110.102:8765")
    parser.add_argument("--device", choices=("soarm", "turtlebot"),
                        help="출력과 HTTP User-Agent에 표시할 장비 이름")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    prefix = f"[{args.device}] " if args.device else ""

    while True:
        try:
            pallet = get_pallet(args.server, args.device)
            print(f"{prefix}팔레트 {pallet['count']}/{pallet['capacity']}  "
                  f"full={pallet['full']}  라인={pallet['line_state']}  "
                  f"enabled={pallet['enabled']}  waiting={pallet['waiting']}  "
                  f"갱신={pallet['updated_at']}", flush=True)
        except (URLError, OSError, ValueError) as error:
            print(f"{prefix}팔레트 조회 실패: {error}", file=sys.stderr)
            if not args.watch:
                return 1
        if not args.watch:
            return 0
        time.sleep(0.5)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        pass
