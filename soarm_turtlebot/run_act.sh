#!/bin/bash
# SO-ARM이 팔레트를 들어 옮기는 ACT 추론을 실행한다. 끝나면 처음 자세로 돌아간다.
#   bash run_act.sh wait                 웹 관제의 count가 5가 될 때마다 3초 뒤 한 번 실행
#   bash run_act.sh url                  POST http://<이 PC>:8766/api/soarm/start 요청을 받으면 3초 뒤 한 번 실행
#   bash run_act.sh                      기다리지 않고 바로 한 번 실행 (단독 시험)
#   POLICY=/경로/pretrained_model bash run_act.sh   다른 체크포인트로 실행
#   DURATION=40 bash run_act.sh wait     동작 시간 변경 (초, 기본 45)
POLICY=${POLICY:-$HOME/outputs/train/act_20000steps_v2/checkpoints/last/pretrained_model}
DURATION=${DURATION:-45}   # 최대 동작 시간. wait, url 모드는 한 번 옮기고 돌아오면 더 일찍 끝난다
# ttyACM 번호는 다시 꽂으면 바뀌므로 팔로워 팔의 고유 이름을 쓴다.
PORT=${PORT:-/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B14111556-if00}
# 이름은 학습 데이터와 같아야 한다: front(0)는 그리퍼 쪽, wrist(2)는 위에서 본 화면이다.
CAMERAS="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, fourcc: MJPG}, wrist: {type: opencv, index_or_path: 2, width: 640, height: 480, fps: 30, fourcc: MJPG}}"

BIN=$HOME/miniforge3/envs/lerobot/bin
case $1 in
wait|url) export START_BY=$1; PROGRAM=("$BIN/python" "$(dirname "$(realpath "$0")")/soarm_pick_place.py") ;;
"") PROGRAM=("$BIN/lerobot-rollout") ;;
*) sed -n '2,7p' "$0"; exit 1 ;;
esac

[ -d "$POLICY" ] || { echo "모델이 없습니다: $POLICY" >&2; exit 1; }
[ -e "$PORT" ] || { echo "팔로워 팔이 연결되지 않았습니다: $PORT" >&2; exit 1; }

# ROS(파이썬 3.10) 경로가 LeRobot(3.12)에 섞이지 않게 지운다.
exec env -u PYTHONPATH -u LD_LIBRARY_PATH "${PROGRAM[@]}" \
    --strategy.type=base \
    --policy.path="$POLICY" \
    --robot.type=so101_follower \
    --robot.port="$PORT" \
    --robot.id=my_follower_arm \
    --robot.cameras="$CAMERAS" \
    --task="Pick up the ball and place it into the box" \
    --duration="$DURATION"
