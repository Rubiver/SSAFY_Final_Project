# PCB 불량 분류 라인

촬영 → `best.pt` 판정 → 불량은 Dobot이 불량함으로, 양품은 SO-ARM101이 TurtleBot3로 옮기는 라인의 소프트웨어입니다.
**시뮬레이션**(기본)과 **실제 장비** 두 모드가 있고, 판정·좌표 변환·순서 제어·예외 처리는 같은 코드를 씁니다.
실제 장비 모드는 [Ubuntu 22.04 노트북](#실제-장비-연결-ubuntu-2204)용이며 아직 장비에서 검증하지 않았습니다.

## 다른 PC에서 처음 실행

Python 3.10~3.12가 필요합니다. 저장소를 받은 폴더에서 실행하세요. 시뮬레이션은 장비나 GPU 없이 동작합니다.

Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-pcb.txt
.\.venv\Scripts\python.exe pcb_line.py e2e --ok 3 --ng 3
.\.venv\Scripts\python.exe pcb_dashboard.py serve
```

Ubuntu:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-pcb.txt
.venv/bin/python pcb_line.py e2e --ok 3 --ng 3
.venv/bin/python pcb_dashboard.py serve
```

`e2e`가 끝나고 `judge_accuracy`가 표시되면 정상입니다. 마지막 명령 뒤에 <http://localhost:8765/line>을 엽니다.
전체 테스트는 위의 파이썬으로 `-m unittest discover -s tests`를 실행합니다. 실제 장비를 연결하려면 [Ubuntu 설치 순서](#실제-장비-연결-ubuntu-2204)를 따르세요.
저장소에는 시뮬레이션용 불량 사진 12장만 있습니다. 성능 측정(`tune`)과 재학습에는 `HRIPCB` 전체 데이터셋이 따로 필요합니다.

## 실행 (개발한 Windows PC)

```powershell
.\.venv_local\Scripts\python.exe pcb_dashboard.py serve
```

<http://localhost:8765/line> 에서 수량과 배속을 정하고 **시작**을 누릅니다.
**가상 작업 셀**에서 D435i 실시간 영상, 위에서 본 배치, 옆에서 본 Dobot 팔이 함께 움직입니다. 동작을 자세히 보려면 1배로 실행하세요. 기존 평가·업로드 화면은 그대로 `/`에 있습니다.

`.venv`는 다른 PC의 Python 경로를 가리켜 이 PC에서 실행되지 않습니다. `.venv_local`은 이 PC의 Python 3.11로 만들었고
`.venv`에 설치된 패키지를 읽어 씁니다. `.venv`를 지우면 함께 동작하지 않습니다.
설치된 PyTorch는 CPU 버전입니다(추론 약 65 ms/장, 라인은 보드마다 5장을 찍어 판정 약 0.35초).

| 명령 (`.\.venv_local\Scripts\python.exe` 뒤에) | 하는 일 |
|---|---|
| `pcb_line.py e2e --ok 10 --ng 10` | 화면 없이 연속 실행하고 지표 출력 |
| `pcb_line.py tune` | Val로 판정 임계값·입력 크기를 정하고 Test로 확인 (CPU에서 10분 이상) |
| `pcb_line.py calibrate markers.csv` | 실제 카메라–Dobot 변환 행렬 계산·저장 |
| `pcb_line.py use-model PCB_REAL_FT --conf 0.25` | 라인과 검사 API가 판정에 쓸 모델과 기준값 지정 (이름 없이 실행하면 모델 목록). 이전 설정은 `verdict.previous.json` |
| `/line` 판정 기준 conf 칸 | 값을 넣으면 그 실행에만 그 값으로 판정 (0.05~0.95). 비우면 `use-model`로 저장한 값. 브라우저가 마지막 입력값을 기억 |
| `-m unittest discover -s tests` | 전체 테스트 |

## 장비 배치와 Dobot 흡착 순서

```text
 [불량함]   [Dobot]
 ────────────────────────────
    컨베이어   →  (진행 방향)
 ────────────────────────────
            [D435i]   ← 벨트 옆에서 Dobot 쪽을 비스듬히 내려다봄
```

1. 실시간 영상에서 PCB가 화면 중앙에 오면 벨트를 멈추고, 1920×1080 사진 5장으로 판정합니다.
2. 불량이면 **새 영상에서 PCB를 다시 찾아** 중심을 Dobot 좌표(mm)로 바꿉니다. 재시도할 때도 매번 다시 찾습니다.
3. Dobot이 그 좌표 위로 이동 → 하강·흡착 → 불량함으로 옮깁니다. 영상에서 PCB를 찾지 못하면 라인을 멈춥니다.

옆에서 찍으면 PCB가 사다리꼴로 보여 화면상의 중심이 실제 중심과 어긋납니다(시뮬레이션에서 평균 3.3 mm, 최대 7 mm).
그래서 캘리브레이션으로 **위에서 본 모양으로 편 뒤** 중심을 구하고 판정합니다. 실제 장비 모드도 같은 코드를 씁니다.

벨트는 Dobot을 위에 두고 볼 때 왼쪽 → 오른쪽으로 움직입니다. 아직 가정한 값: 불량함 위치(Dobot 왼쪽), 카메라 높이(벨트 위 180 mm), 벨트 중심까지 거리(230 mm),
벨트 속도(60 mm/s). `pcb_line_sim.py`의 배치 상수에서 바꿉니다. SO-ARM101과 TurtleBot3는 그림에 없어 위치 없이 시간만 흉내 냅니다.

| 카메라 위치 (같은 사진, 5장 평균 0.25 기준) | 사진 속 PCB 긴 변 | 불량 검출 | 양품 통과 | 좌표 오차 최대 |
|---|---|---|---|---|
| 벨트 바로 위 | 857 px | 50 / 51 | 49 / 50 | 1.0 mm |
| 옆, 벨트 위 180 mm (가상 셀의 기본값) | 564 px | 49 / 51 | 50 / 50 | 1.0 mm |
| 옆, 벨트 위 250 mm | 453 px | 45 / 51 | 49 / 50 | 1.1 mm |

멀어질수록 작은 결함을 놓칩니다. **보드 전체가 보이는 범위에서 카메라를 최대한 가깝게** 다세요.
가상 영상은 어디나 초점이 맞지만, 실제 D435i는 비스듬히 찍으면 가까운 쪽과 먼 쪽의 선명도가 다를 수 있으니 `snapshot`으로 확인하세요.

## 측정 결과 (2026-12-17, 카메라가 벨트 바로 위에 있을 때)

| 항목 | 결과 |
|---|---|
| 판정 기준 (Val로 결정) | 960px, 5장 평균 신뢰도 0.25 이상 결함 1개 → 불량 |
| Test 불량 검출 | 가상 벨트 100 / 102장, 인쇄물 촬영 76 / 102장 |
| Test 양품 통과 | 가상 벨트 99 / 100장, 인쇄물 촬영 98 / 100장 (보드 10종 × 10회) |
| 연속 100사이클 | 중단 없음, 판정 99/100(불량 1장 놓침), 흡착 재시도 2회, 파지 재시도 1회 |
| 흡착 위치 오차 | 평균 0.32 mm, 최대 0.71 mm (시뮬레이션) |

위 표와 저장된 판정 기준은 카메라가 벨트 바로 위에 있는 가상 사진으로 구한 것입니다.
지금의 옆 배치로 연속 60사이클을 돌린 결과는 판정 59/60(불량 1장 놓침), 흡착 재시도 1회, 위치 오차 평균 0.22 mm, 최대 0.76 mm입니다(2026-12-19).

**여러 장 판정:** 벨트가 멈춘 뒤 5장을 연속으로 찍고, 같은 자리의 신뢰도를 평균 냅니다(안 잡힌 사진은 0). 한 장에서만 튄 박스는
묻히고, 약해도 매번 나오는 결함은 남습니다. 촬영 중 보드가 움직이면 판정하지 않고 다시 찍습니다.
같은 Test 사진에서 한 장 판정(0.34)과 비교하면 불량은 204장 중 171장 → 176장, 양품 오탐은 200장 중 2.4장 → 3장입니다.
`tune`은 양품 오탐이 Val에서 1% 이하인 값 중 불량을 가장 많이 잡는 값을 고릅니다.
"인쇄물 촬영"은 종이 출력물을 웹캠으로 찍은 것처럼 흐림·반사·잡음을 넣은 가상 사진입니다.

해석할 때 주의할 점:

- 데이터셋에 양품 사진이 없습니다. 같은 보드 사진 25장의 픽셀 중앙값으로 결함을 지워 양품을 만들었습니다.
- Test의 보드 10종은 학습에도 나온 보드입니다. 처음 보는 보드나 D435i 실촬영에서는 성능이 더 낮을 수 있습니다.
- 장비 동작 시간, 흡착·파지 실패율(4%), 보드 크기(95 mm), 로봇 좌표는 가정값입니다. 사이클 타임(약 10초)과 처리 성공률은 장비의 성능이 아닙니다.

## 검사 API

`POST /inspect` — 본문에 이미지 파일을 그대로 보내거나(`image/jpeg`, `image/png`), JSON `{"image_base64", "pcb_id", "conf"}`로 보냅니다.

```powershell
curl.exe -X POST -H "Content-Type: image/jpeg" --data-binary "@HRIPCB/images/test/01_short_16.jpg" http://localhost:8765/inspect
```

| 필드 | 내용 |
|---|---|
| `pcb_id`, `result` | 보드 ID, `OK` 또는 `NG` |
| `defects[]` | `class_name`, `confidence`(여러 장이면 평균), `shots`(잡힌 장수), `center_px`, `polygon_px` |
| `center_px`, `angle_deg` | PCB 중심 픽셀과 회전각 |
| `robot` | Dobot 좌표 `x_mm`, `y_mm`. `calibrate`를 하기 전에는 `null` |
| `settings` | 사용한 기준값, 입력 크기, 장수. 이 API는 사진 1장이라 1장용 기준(0.32)을 씁니다 |
| `timing_ms` | 위치 검출·추론·전체 시간 |

오류는 `{"error": "..."}`입니다. PCB를 찾지 못하면 422, 다른 추론이 진행 중이면 429입니다.
**오류 응답을 양품으로 처리하지 마세요.** 검사 기록은 `runs/line/inspections.jsonl`에 쌓입니다.
PCB는 벨트보다 색이 뚜렷한 영역으로 찾으므로, 흑백 이미지나 검정·흰색 기판은 찾지 못합니다.
서버는 이 PC(127.0.0.1)에서만 접속할 수 있습니다. 실제 장비 모드에서만 벨트 상태용 UDP 포트(8770)가 따로 열립니다.

## 불량품 반출 (팔레트 API)

Dobot이 불량 PCB를 팔레트에 쌓고, `dobot.pallet_capacity`(기본 5)장이 되면 라인이 **불량품 반출 대기**(`PALLET`) 상태로 멈춰 기다립니다(벨트·Dobot 정지). 반출 공정(SO-ARM)은 아래 API로 적재 수를 감지하고, 팔레트를 비운 뒤 알려 주면 라인이 스스로 이어서 돕니다. 웹 `/line` 상단에 `팔레트 n/5`가 표시되고, 작업자가 직접 치웠을 때는 **팔레트 비움** 버튼을 씁니다.

| API | 설명 |
|---|---|
| `GET /api/pallet` | `{"enabled": true, "count": 5, "capacity": 5, "full": true, "waiting": true, "line_state": "PALLET", "updated_at": "..."}`. `full`이 true면 반출 시작. 5장째를 내려놓아도 Dobot이 원위치로 돌아온 뒤에 true가 되고, 오류·비상정지·시작 준비(원점 복귀) 중에는 false |
| `POST /api/pallet/empty` | 팔레트를 비웠다고 알림(본문 없어도 됨). 적재 수가 0이 되고, 기다리던 라인이 이어서 동작. Dobot이 옮기는 중(`DOBOT`)에는 409 |
| `POST /api/pallet/fill` | **시험용.** 실제로 쌓지 않고 적재 수만 최대로 만듦. 보드를 기다리며 벨트가 돌던 중이면 바로 멈추고, 촬영·판정·분류 중이면 그 동작을 끝낸 뒤 멈춤. 라인이 꺼져 있으면 다음 시작 때 벨트를 돌리지 않고 대기. 웹 `/line`의 **가득 채우기 (시험)** 버튼과 같음 |

다른 컴퓨터에서 접속하려면 서버를 `python pcb_dashboard.py serve --host 0.0.0.0`으로 켭니다. 다른 컴퓨터에는 이 세 API만 열리고, 시작·정지·비상정지 같은 나머지 API와 웹 페이지는 노트북에서만 됩니다. 노트북 방화벽에서 `8765/tcp`를 열어야 할 수 있습니다(`sudo ufw allow 8765/tcp`).

반출 쪽 예시 (Python, 표준 라이브러리만):

```python
import json, time, urllib.request
LINE = "http://<노트북 IP>:8765"
while True:
    pallet = json.load(urllib.request.urlopen(LINE + "/api/pallet", timeout=3))
    if pallet["full"]:
        move_so_arm()                                       # 반출 동작 (조원 코드)
        urllib.request.urlopen(urllib.request.Request(LINE + "/api/pallet/empty", b"", method="POST"), timeout=3)
    time.sleep(0.5)
```

## 불량품 반출 (ROS 2 토픽)

대시보드 서버를 `--ros`로 켜면 ROS 2 노드 `/pcb_line`이 팔레트 상태를 토픽으로 발행합니다. 메시지는 `std_msgs`만 써서 따로 빌드할 패키지가 없습니다. 이 팀의 `ROS_DOMAIN_ID`는 **33**입니다(TurtleBot3, SO-ARM 노트북과 같게).

| 토픽 | 타입 | 방향 | 내용 |
|---|---|---|---|
| `/pcb_line/pallet_count` | `std_msgs/Int32` | 발행 | 적재 수 |
| `/pcb_line/pallet_full` | `std_msgs/Bool` | 발행 | `pallet_capacity`장이고 Dobot이 원위치면 true → 반출 시작 |
| `/pcb_line/pallet_status` | `std_msgs/String` | 발행 | JSON: count, capacity, full, waiting, line_state, updated_at |
| `/pcb_line/pallet_emptied` | `std_msgs/Empty` | 구독 | 반출이 끝났다는 알림 → 적재 수 0, 기다리던 라인 재개 |

발행 토픽은 QoS를 RELIABLE + TRANSIENT_LOCAL(깊이 1)로 해서, 나중에 켠 노드도 현재 값을 바로 받습니다. 받는 쪽도 같은 QoS(`durability=TRANSIENT_LOCAL`)로 구독해야 이 값을 받습니다. 값이 바뀌면 바로, 바뀌지 않아도 1초마다 다시 발행합니다. Dobot이 보드를 옮기는 중에 받은 `pallet_emptied`는 무시합니다.

```bash
source /opt/ros/humble/setup.bash
export ROS_DOMAIN_ID=33
source .venv_ubuntu/bin/activate
python pcb_dashboard.py serve --ros
```

다른 컴퓨터에서 확인:

```bash
export ROS_DOMAIN_ID=33
ros2 topic echo /pcb_line/pallet_full --qos-durability transient_local --qos-reliability reliable
ros2 topic pub --once /pcb_line/pallet_emptied std_msgs/msg/Empty "{}"
```

반출 쪽(SO-ARM) 노드 예시:

```python
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy
from std_msgs.msg import Bool, Empty

class PalletPickup(Node):
    def __init__(self):
        super().__init__("pallet_pickup")
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.done = self.create_publisher(Empty, "/pcb_line/pallet_emptied", 10)
        self.create_subscription(Bool, "/pcb_line/pallet_full", self.on_full, latched)
        self.armed = True

    def on_full(self, message):
        if not message.data:              # 비워진 것을 확인한 뒤에만 다음 반출을 받음
            self.armed = True
            return
        if self.armed:                    # 1초마다 다시 오는 true로 두 번 반출하지 않게
            self.armed = False
            move_so_arm()                 # 반출 동작 (조원 코드). 완전히 끝난 뒤에만 아래를 보냄
            self.done.publish(Empty())

rclpy.init()
rclpy.spin(PalletPickup())
```

두 컴퓨터가 같은 네트워크(같은 공유기)에 있어야 하고, 방화벽이 DDS(UDP 멀티캐스트, 7400번대 포트)를 막으면 보이지 않습니다. `ros2 topic list`에 `/pcb_line/...`이 안 보이면 양쪽에서 `sudo ufw disable`로 잠깐 확인해 보세요. 웹 API(`/api/pallet`)도 그대로 쓸 수 있습니다.

## 자동 복구

실제 장비 라인은 카메라가 순간적으로 틀리는 문제를 스스로 복구하고, 화면의 **자동 복구 기록**과 `runs/line/<실행ID>/events.jsonl`에 남깁니다.

| 상황 | 동작 |
|---|---|
| 판정 실패 (촬영 중 보드 움직임, 보드 미검출, 시간 초과) | 기다렸다가 보드를 다시 세우고 다시 찍음(3회까지). 그래도 안 되면 **미판정**으로 기록하고 양품으로 넘기지 않고 불량 경로로 보냄 |
| 막 올라온 보드를 놓침, 멈춘 뒤 보드가 사라짐 | 다시 투입 |
| 보드가 중앙을 지나감 | 카메라 밖으로 보내고 다음 보드를 받음 (미판정 보드가 지나갔으므로 확인 필요) |
| 보드가 오래 오지 않음 | 계속 기다림 |
| 판정한 보드 없이 자동 복구가 5번 넘게 이어짐 | 라인 정지 (구조적인 문제) |

Dobot 알람·범위 초과, 라즈베리파이 무응답, 비상정지는 사람이 확인해야 하므로 그대로 멈춥니다.

## 예외 처리

| 상황 | 동작 |
|---|---|
| 판정 5초 초과, PCB 미검출 | 다시 촬영 1회 → 또 실패하면 라인 정지 |
| 흡착·파지 실패 | 재시도 1회 → 또 실패하면 라인 정지 |
| 비상정지 | 진행 중인 동작을 중단하고 전 장비 정지. **복구** 전에는 시작 불가 |

판정하지 못한 보드는 양품으로 넘어가지 않습니다. 화면의 비상정지는 소프트웨어 정지이므로, 실제 셀에는 전원을 끊는 물리 비상정지 버튼이 따로 필요합니다.

## 실제 장비 연결 (Ubuntu 22.04)

드라이버는 `pcb_line_devices.py`에 있습니다. **실제 장비에서는 아직 한 번도 실행하지 않았습니다.**
프로토콜 문서대로 만든 가짜 장비로만 시험했으므로, 아래 순서대로 낮은 속도에서 하나씩 확인하세요.

> **먼저 준비할 것:** 장비 전원을 끊는 물리 비상정지. 화면의 비상정지는 서버와 USB가 살아 있을 때만 듣습니다.
> 노트북이 꺼지거나 네트워크가 끊기면 컨베이어는 스스로 멈추지만, **라즈베리파이 자체가 멈추면 계속 돌 수 있습니다.** 모터 전원도 함께 끊기게 하세요.

### 1. 노트북으로 옮기기

`.venv`, `.venv_local`은 Windows용이라 옮기지 않습니다. 필요한 것:

- `pcb_*.py`, `pcb_*.example.json`, `requirements-line-ubuntu.txt`, `pcb_dashboard/`, `tests/`
- `runs/pcb/HRIPCB/finetune/`, `.pcb_lab/HRIPCB/`, `.pcb_lab/line/` (점으로 시작하는 폴더는 숨김이라 빠뜨리기 쉽습니다)
- 시뮬레이션도 쓰려면 `HRIPCB/`

### 2. 설치

NVIDIA 드라이버와 [ROS 2 Humble](https://docs.ros.org/en/humble/Installation/Ubuntu-Install-Debs.html)을 먼저 설치합니다.

```bash
sudo apt install python3-venv ros-humble-nav2-msgs
sudo usermod -aG dialout $USER        # 시리얼 포트 권한. 로그아웃 후 다시 로그인
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages .venv_ubuntu
source .venv_ubuntu/bin/activate
pip install -r requirements-line-ubuntu.txt
python -c "import torch; print(torch.cuda.is_available())"
```

마지막 줄이 `True`면 판정에 GPU를 자동으로 씁니다. `False`여도 CPU로 동작합니다.
D435i가 권한 오류를 내면 [librealsense udev 규칙](https://github.com/IntelRealSense/librealsense/blob/master/config/99-realsense-libusb.rules)을 설치하세요.

새 터미널마다 다음 두 줄이 필요합니다.

```bash
source /opt/ros/humble/setup.bash
source .venv_ubuntu/bin/activate
```

### 3. 라즈베리파이 (컨베이어)

노트북이 벨트의 목표 상태(동작/정지)를 관리하고, 라즈베리파이가 0.05초마다 UDP로 실제 상태를 보고하며 답으로 목표 상태를 받습니다.
답을 기다리지 않고 다음 보고를 보내므로, Wi-Fi가 느려도 왕복이 0.55초 안쪽이면 벨트가 끊기지 않습니다. 정지는 다음 보고를 기다리지 않고 노트북이 바로 보냅니다.
벨트에 센서가 없으므로 **보드가 화면 중앙에 왔는지는 노트북이 카메라로 판단**합니다.

- 라즈베리파이는 "동작" 답을 받은 보고를 보낸 시각부터 0.6초가 지나도록 새 "동작" 답이 없으면 스스로 벨트를 멈춥니다. 연결이 돌아와도 저절로 다시 움직이지 않습니다.
- 노트북의 카메라 확인이 0.5초 멈추면 상태가 "정지"로 바뀝니다.
- 보드를 기다리는 중에 Wi-Fi 끊김으로 벨트가 멈추면, 노트북이 카메라를 다시 보고 새로 출발시킵니다(한 번 투입에 3회까지). 비상정지 뒤에는 출발하지 않습니다.
- 노트북은 라즈베리파이가 "멈췄음"을 보고한 뒤에 촬영합니다.
- 배출 시간은 라즈베리파이가 직접 재므로 Wi-Fi 지연이 배출 거리에 영향을 주지 않습니다. 투입 정지는 지연만큼 밀리므로 `roi`에 여유를 두세요.

노트북 USB에는 Dobot과 D435i만 꽂고, 라즈베리파이와 노트북을 **같은 Wi-Fi**에 연결합니다.

- 공유기의 DHCP 예약 등으로 **노트북** IP를 고정하고(`hostname -I`로 확인) 라즈베리파이 설정의 `laptop`에 넣습니다.
- 노트북에 방화벽을 쓰고 있으면 `sudo ufw allow 8770/udp`로 엽니다. 이 포트로는 벨트 상태만 주고받고, 로봇을 조작하는 대시보드는 열리지 않습니다.
- 두 기기 모두 Wi-Fi 절전을 끕니다: `sudo iw dev wlan0 set power_save off` (장치 이름은 `iw dev`로 확인, 재부팅하면 풀립니다).
- 학교·회사의 공용 Wi-Fi는 기기끼리의 통신을 막는 경우가 많습니다. 메시지는 토큰으로 서명해 위조할 수 없지만 암호화되지는 않으므로, 비밀번호가 걸린 전용 공유기나 핫스팟을 쓰세요.

`pcb_belt_rpi.py`와 `pcb_belt_rpi.example.json`을 라즈베리파이의 `/home/pi/belt/`에 복사하고 예시 파일의 이름을 `pcb_belt_rpi.json`으로 바꿔 채웁니다.

| 값 | 내용 |
|---|---|
| `token` | `python3 -c "import secrets; print(secrets.token_hex(16))"`로 만든 값. 노트북의 `conveyor.token`과 같아야 함 |
| DC 모터 (L298N 등) | `pwm_pin` = ENA, `on_pins` = [IN1], `low_pins` = [IN2], `duty_percent`로 속도 조절 |
| 스테퍼 (TB6600, A4988 등) | `pwm_pin` = STEP, `duty_percent` = 50, `pwm_hz`로 속도 조절. 방향은 DIR 핀을 `on_pins` 또는 `low_pins`에 |

핀은 BCM 번호입니다. 모터 전원은 GPIO가 아니라 드라이버에 따로 공급하고, 드라이버와 라즈베리파이의 GND를 연결하세요.

예: 라즈베리파이 5에서 STEP 27, DIR 17, ENABLE 22(0이면 동작)인 스테퍼 드라이버는
`"pwm_pin": 27, "pwm_hz": 2000, "duty_percent": 50, "on_pins": [], "low_pins": [22, 17]`입니다.
벨트가 반대로 돌면 17을 `on_pins`로 옮기고, 속도는 `pwm_hz`로 조절합니다. 라즈베리파이 5에는 `python3-gpiozero`와 `python3-lgpio`가 필요하고,
같은 핀을 쓰는 다른 프로그램은 먼저 끄세요.

```bash
python3 pcb_belt_rpi.py run 3      # 3초간 벨트가 움직임. 이동 거리(mm) ÷ 3 = speed_mm_s
python3 pcb_belt_rpi.py follow     # 노트북 상태를 받아 벨트를 제어
```

전원을 켤 때 자동으로 시작하려면 `/etc/systemd/system/pcb-belt.service`를 만들고 `sudo systemctl enable --now pcb-belt`를 실행합니다.
프로그램이 비정상 종료하면 핀이 켜진 채 남을 수 있어, 바로 다시 시작해 핀을 끄도록 했습니다. 서비스가 실행 중이면 `run`은 쓸 수 없습니다.

```ini
[Unit]
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0
[Service]
User=pi
ExecStart=/usr/bin/python3 -u /home/pi/belt/pcb_belt_rpi.py follow
Restart=always
RestartSec=1
[Install]
WantedBy=multi-user.target
```

### 4. 설정 파일

```bash
cp pcb_line_devices.example.json pcb_line_devices.json
ls -l /dev/serial/by-id/
```

`port`에는 `/dev/ttyUSB0`이 아니라 위에서 나온 `by-id` 경로를 씁니다. 꽂는 순서가 바뀌어도 그대로입니다.
`null`은 반드시 측정해야 하는 값입니다. 하나라도 남아 있으면 실제 장비 모드가 시작되지 않습니다.

| 값 | 측정 방법 |
|---|---|
| `dobot.belt_z_mm` | 흡착컵이 보드에 살짝 눌릴 때 `pose`의 z |
| `dobot.travel_z_mm` | `belt_z_mm` + 30 이상. 주변 구조물보다 높아야 함 |
| `dobot.reject_bin_mm` | 불량함 위에서 놓을 위치. **카메라 화면 밖**이어야 함 |
| `dobot.limits_mm` | 허용할 x, y, z 범위. 벗어난 목표는 움직이기 전에 거부 |
| (좌표 기준) | 모든 명령은 연결할 때 Dobot의 공구 설정을 흡착컵(앞으로 59.7 mm)으로 맞춥니다. 그래서 `pose`와 모든 좌표는 팔 끝이 아니라 흡착컵 끝 기준입니다. 다른 프로그램에서 본 값과 x가 약 60 mm 다를 수 있습니다 |
| `dobot.lock_x_mm` (선택) | 카메라가 +X 쪽 바로 옆에 있는 배치에서, 원점 복귀 후 `pose`로 본 x. 이 x를 넘는(카메라 쪽) 목표는 움직이기 전에 거부하고, 모든 이동을 직선(MOVL)으로 함. 관절 이동(MOVJ)은 같은 x 사이에서도 x가 최대 약 8 mm 부풀기 때문. 직선으로 닿지 않는 구간(베이스에 너무 가까움)은 경유점을 자동으로 넣음 |
| `dobot.pick_offset_mm` (선택) | 카메라가 계산한 보드 중심에 더하는 보정 `[dx, dy, dz]` (dz는 `belt_z_mm`에 더함). 흡착 위치가 일정하게 어긋나면 `pick-offset` 명령으로 측정해 저장 |
| `dobot.pick_mm` (선택) | 컨베이어가 보드를 늘 같은 자리에 세우므로 고정 흡착 위치 `[x, y, z]`에서 집음(카메라 좌표·캘리브레이션 불필요). 원점에서 MoveL 한 번으로 내려가 흡착하고, MoveL로 50 mm 올린 뒤 팔레트로 이동. 흡착컵을 보드 중심에 대고 찍은 `pose` 값을 넣음 |
| `dobot.rest_mm` (선택) | 팔레트에 내려놓은 뒤, 벨트를 다시 돌리기 전에 돌아갈 위치. 없으면 원점 복귀 위치. `/line`의 실제 장비 라인은 시작할 때마다 원점 복귀를 먼저 함(팔이 `travel_z_mm`보다 낮으면 수직으로 올린 뒤). 크게 회전하니 주변을 비울 것 |
| `dobot.pallet_mm` (선택) | 불량함 대신 불량 PCB를 쌓을 팔레트. 빈 팔레트에 흡착컵 끝이 닿을 때의 `pose` 값 `[x, y, z]`. 넣으면 `reject_bin_mm`은 필요 없음 |
| `dobot.pallet_thickness_mm`, `dobot.pallet_capacity` | 보드 한 장 두께(기본 4)와 쌓을 장수(기본 5). n번째 보드는 팔레트 z + n×두께 + 1 mm에서 놓음. 다 차면 라인이 기다리고, 팔레트를 비운 뒤 **팔레트 비움** 버튼이나 `/api/pallet/empty`로 알리면 다시 1장부터 셈. **복구**는 적재 수를 바꾸지 않음 |
| `conveyor.port`, `token` | 벨트 상태 포트와 토큰. 라즈베리파이 설정과 같아야 함 |
| `conveyor.speed_mm_s` | 라즈베리파이에서 `run`으로 잰 속도 |
| `conveyor.release_mm` | 카메라 정지 위치부터 끝단 스토퍼까지 거리. 정지 위치가 몇 mm씩 달라지므로 조금 길게 |
| `camera.exposure`, `white_balance` | `"auto"` 또는 양수(기본 `90`, `6100`). `watch`(`a` 자동 WB, `[`/`]`·`-`/`=` 수동 조절, `s` 저장) 또는 `snapshot --white-balance auto --exposure 90 --save`로 확인·저장 |
| `camera.belt_axis` | 화면에서 보드가 좌우로 움직이면 `"x"`, 위아래로 움직이면 `"y"` |
| `camera.roi` | 벨트 영역 `[x0, y0, x1, y1]`. `watch`에서 `r`로 드래그 선택(`c` 초기화, `s` 저장)하거나 `snapshot --roi 120,190,1880,910 --save`로 바로 적용 가능. 보드는 roi의 가운데에서 멈추므로 진행 방향으로 보드 길이보다 충분히 길게 잡고 끝단 스토퍼는 빼야 함. 빈 값이면 전체 화면 |

팔이나 TurtleBot3 없이 시작하려면 `enabled`를 `false`로 둡니다. `dobot.enabled`를 `false`로 두면 불량 보드를, `conveyor.release_mm`을 비워 두면 양품 보드를 작업자가 손으로 치우고, 카메라가 보드가 사라진 것을 보면 다음 보드를 투입합니다. 컨베이어와 카메라만으로 웹 화면에서 검사 공정을 돌릴 수 있습니다. 모두 확인한 뒤 `workspace_checked`를 `true`로 바꿉니다.

### 5. 하나씩 확인

서버와 같은 포트를 쓰므로 **실제 장비 사이클이 도는 중에는 실행하지 마세요.** 앞에 `python pcb_line_devices.py`를 붙입니다.

| 순서 | 명령 | 확인할 것 | 움직임 |
|---|---|---|---|
| 1 | `check` | 전 장비 연결. 라즈베리파이 왕복은 최대 550 ms 미만이어야 하고, 짧을수록 정지 위치가 정확함 | 없음 |
| 2 | `home` | Dobot 원점 복귀 | **있음** |
| 3 | `calibrate` | 화면에서 마커를 클릭하고 흡착컵 끝을 그 마커에 대어 5점 이상 기록 → 카메라-Dobot 변환 저장 (손으로 `snapshot`, `pose`, CSV를 만들어 `pcb_line.py calibrate`로 계산해도 됨) | 손으로 |
| 3-1 | `watch` | 벨트를 움직이지 않고 카메라가 보는 보드, roi, 멈추는 범위, 방향(x/y)을 확인. 보드를 손으로 밀어 봄 | 없음 |
| 4 | `belt --stop-only` | 보드가 roi 가운데에서 멈추는지. 벨트·카메라 설정만 있으면 되고, 멈춘 위치를 출력. `--trace`를 붙이면 프레임마다 보드 위치, 잘림 여부(whole), offset 출력. 벨트 방향(왼→오, 오→왼)은 설정이 필요 없음 | **있음** |
| 4-0 | `belt --stop-only --repeat 10` | 정지 명령을 낸 뒤 보드가 **더 밀린 거리**와 멈출 때까지 걸린 시간의 평균·최대. `--stop-delay 190`을 붙이면 정지를 190 ms 늦게 보내 느린 통신의 밀림을 재현(0~500 ms). 결과는 `.pcb_lab/line/stop_test.csv`에 쌓임. `--board-mm 72.3`처럼 보드(초록 부분) 긴 변의 길이를 적으면 mm로도 표시 | **있음** |
| 4-1 | `belt` | 위에 더해 배출 거리(`release_mm`, `speed_mm_s` 필요) | **있음** |
| 4-1b | `pick-offset` | 보드를 멈추는 자리에 두고, 흡착컵을 손으로 보드 중심에 대면 카메라 계산값과의 차이를 `pick_offset_mm`으로 저장 | 손으로 |
| 4-2 | `lift` | PCB 중심을 흡착해 50 mm 들어 올리고 3초 유지한 뒤 내려놓기 (`--height`, `--hold`, `--drop`, `--arc`: 원호로 내려가 마지막은 수직). 불량함 좌표 없이 시험. 멈추면 `release`로 흡착 끄기 | **있음** |
| 5 | `pick --repeat 20` | 흡착 성공률 | **있음** |
| 6 | `teach` | 손으로 자세 5개와 그리퍼 위치 기록. **토크가 꺼져 팔이 떨어지므로 받치세요** | 손으로 |
| 7 | `arm --repeat 20` | 파지 성공률 | **있음** |

마커는 벨트 바닥이 아니라 **PCB 윗면과 같은 높이**에 놓고, 보드가 멈추는 자리를 둘러싸게 벨트 폭 전체로 넓게 펼치세요. 카메라가 비스듬해서 높이가 1 mm 다르면 좌표도 약 1 mm 어긋납니다.
CSV는 헤더 없이 한 줄에 `픽셀x,픽셀y,로봇x_mm,로봇y_mm`입니다. 4점은 항상 오차 0으로 맞으므로 5점 이상 측정하세요.
카메라나 Dobot을 옮기면 캘리브레이션을 다시 해야 합니다.

### 6. 라인 실행

```bash
python pcb_dashboard.py serve
```

<http://localhost:8765/line>에서 **실제 장비**를 고르고 보드 수를 정한 뒤, 작업 반경을 확인하고 시작합니다.
보드가 화면 중앙에 오면 벨트를 멈추고 1920×1080 사진 5장을 찍어 판정합니다. 첫 번째 사진의 원본과 결함을 표시한 사진은 자동으로 서버에 등록됩니다.
이 화면의 **원본 사진 열기**나 `/`의 이미지 검사 이력에서 볼 수 있고, `runs/pcb/<데이터셋>/uploads/`에 저장됩니다.

벨트에는 보드를 한 장씩 올리세요. 검은 벨트와 색이 다른 초록 등의 기판이어야 위치를 찾습니다.

TurtleBot3는 기본적으로 제자리에 서서 적재만 받고, `/pcb_line/load_count`(`std_msgs/Int32`)로 적재 수를 알립니다.
적재함이 차면 라인이 멈춥니다. 비우고 **복구**를 누르면 이어서 쓸 수 있습니다.
이동까지 쓰려면 Nav2를 실행하고 `unload_pose`, `load_pose`(지도 좌표 x, y, 방향 rad)를 측정한 뒤 `deliver`를 `true`로 바꿉니다.

### 장비별 동작과 한계

- **Dobot 흡착:** 진공 센서가 없어, 보드를 들고 화면 밖으로 나간 뒤 카메라에 보드가 남아 있는지로 성공을 판단합니다. 이동 중에 떨어뜨린 것은 알 수 없습니다.
- **벨트 색:** 검은 벨트도 카메라에는 푸르게 보일 수 있습니다(일부 천은 적외선을 반사). 카메라가 시작할 때 roi의 어두운 부분에서 벨트 색을 재고, 그 색에 가까운 픽셀은 보드로 보지 않습니다. `watch`에서 m 키로 보드로 보는 픽셀을 확인하세요.
- **보드 도착 감지:** 실시간 영상에서 보드 중심이 화면 중앙 ±3%에 들어오거나 중앙을 지나는 순간 정지시킵니다. 실제로는 정지 지연만큼 더 가서 멈춥니다. 중앙을 놓치고 보드가 화면을 벗어나면 라인을 멈춥니다. 위치 검출이 색에 의존하므로 벨트 위의 색 있는 물체도 보드로 볼 수 있습니다.
- **해상도:** D435i 컬러 센서의 최대는 1920×1080입니다. 사진에서 보드 긴 변이 960px 이상이면 모델 입력(960px)을 다 채웁니다. 모자라면 카메라를 낮추되, 초점이 고정이라 너무 가까우면 흐려지므로 `snapshot`으로 선명도를 확인하세요.
- **벨트 속도:** 시간으로 거리를 계산하므로 부하에 따라 달라집니다. 스테퍼는 가속 없이 바로 출발하니 탈조하면 `pwm_hz`를 낮추세요.
- **SO-ARM101:** 배운 자세를 그대로 재생하므로 보드가 스토퍼에 일정하게 정렬돼야 합니다. 그리퍼가 끝까지 닫히면 파지 실패로 봅니다. 얇은 기판이면 `grip_margin_ticks`를 조정하세요. LeRobot으로 다시 캘리브레이션하면 `teach`도 다시 해야 합니다.
- **비상정지:** 벨트와 Dobot은 멈추고, 흡착과 팔의 토크는 유지합니다(보드와 팔이 떨어지지 않도록). **복구를 누르면 흡착이 풀립니다.** 팔레트 적재 수는 복구해도 그대로입니다(실제로 치웠을 때만 **팔레트 비움**). Dobot이 보드를 든 채 팔레트 위에서 멈췄다면, 복구하기 전에 손으로 받아 내세요. 내려놓던 중이었다면 이미 세어진 보드라 적재 수가 실제보다 1 많을 수 있지만, 다음 보드를 한 층 높이 놓을 뿐 부딪히지 않습니다. 멈추지 못한 장비가 있으면 화면에 이름과 함께 전원을 끄라고 표시합니다.
- **판정 정확도:** 실제 보드에는 정답이 없어 계산하지 않습니다. D435i 촬영본으로 임계값을 다시 확인하기 전에는 시뮬레이션의 정확도를 기대하지 마세요.

## WBS 대응

| WBS | 상태 |
|---|---|
| 1.2 메시지 규격, 2.4 평가, 3.2 위치·자세, 3.3 검사 API, 3.4 대시보드 | 구현 |
| 2.5 임계값 튜닝 | 데이터셋 기준 완료, D435i 실촬영 필요 |
| 4.2 캘리브레이션 | 계산 도구 구현, 마커 실측 필요 |
| 6.1 통합 컨트롤러, 6.2 예외 처리, 6.3 E2E 측정 | 시뮬레이션에서 동작, 실장비 측정 필요 |
| 4.3 역기구학 | 계산 구현, 장비 비교 검증 필요 |
| 3.1 D435i 캡처, 4.1 컨베이어, 4.4 흡착 테스트, 5.x SO-ARM101·TurtleBot3 | 드라이버 구현, 실장비 검증 필요 |

라인이 동작하는 동안에는 이미지 업로드·실시간 카메라·모델 평가가 거부됩니다(409). 추론을 함께 쓰면 판정 시간이 초과되기 때문입니다.

기획서는 FastAPI를 적었지만 기존 대시보드 서버를 확장했습니다. 추가 설치가 필요 없고 모델·추론 잠금을 함께 씁니다.

## 파일

- `pcb_line.py` 통합 컨트롤러와 명령 · `pcb_line_vision.py` 위치 검출·판정·좌표 변환 · `pcb_line_sim.py` 가상 셀 · `pcb_line_devices.py` 실제 장비 드라이버 · `pcb_belt_rpi.py` 라즈베리파이 벨트 프로그램 · `pcb_real_finetune.py` D435i 실촬영 수집·자동 라벨링·파인튜닝
- `pcb_dashboard/line.*`, `cell.js` 화면 · `tests/test_pcb_line.py`, `tests/test_pcb_line_devices.py`, `tests/test_pcb_real_finetune.py` 테스트
- `.pcb_lab/line/` 양품 이미지, 판정 기준, 캘리브레이션 · `runs/line/<실행ID>/` 프레임과 사이클 기록
