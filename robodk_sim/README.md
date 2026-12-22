# RoboDK 공정 시뮬레이션

PCB 투입부터 검사, 분류, 이송, 복귀까지를 RoboDK에서 재현한 에피소드입니다.

![에피소드 완료 화면](preview.png)

## 실행

1. RoboDK에서 `PCB_Inspection_Cell.rdk`를 엽니다. (6.2.3에서 확인)
2. 트리 맨 아래의 `PCB_Episode`를 더블클릭합니다. 1배속으로 약 2분 걸리고, 시작할 때 자동으로 초기화됩니다.

검사 이미지와 `log.csv`는 `results/`에 저장됩니다.

## 에피소드

1. PCB가 컨베이어 왼쪽에서 투입되어 D435i 중앙에서 멈추고 검사를 받습니다.
2. 정상은 배출함으로 넘어가고, 불량은 Dobot이 인계구역 팔레트에 쌓습니다.
3. 불량 5개가 쌓이면 SO-ARM 101이 팔레트를 TurtleBot3에 올립니다.
4. TurtleBot3가 적재장소에서 트레이를 기울여 PCB를 내리고 복귀합니다. SO-ARM이 빈 팔레트를 되돌려 놓습니다.

## 수정

- 투입 순서, 불량 종류, 적재 개수: `pcb_episode.py` 맨 위 설정
- 장비 배치: `pcb_episode.py`의 배치 상수와 `build_station.py`

매크로는 `.rdk` 안에 복사되어 있으므로, 수정한 뒤에는 RoboDK를 켠 상태에서 스테이션을 다시 만들어야 합니다.

```
C:\RoboDK\Python-Embedded\python.exe build_station.py
```

## 한계

- 판정은 `EPISODE`에 적힌 값이며 실제 YOLO 추론이 아닙니다.
- SO-ARM 101, TurtleBot3, D435i는 대략적인 치수로 만든 단순 모델입니다.
- 컨베이어는 2m 모델을 약 42cm로 축소한 것입니다.
