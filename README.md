# PCB 불량 분류 라인

D435i 카메라로 컨베이어 위의 PCB를 촬영해 YOLO로 불량을 판정하고, Dobot Magician이 불량 보드를 흡착해 팔레트에 쌓는 시스템입니다.
양품은 벨트로 배출합니다. 불량이 5장 쌓이면 SO-ARM101이 팔레트를 TurtleBot3에 싣고, TurtleBot3가 폐기장까지 옮깁니다.
2026-12-23에 실제 장비를 연결해 전체 공정을 시연했습니다. 장비 없이 동작하는 가상 셀도 들어 있습니다.

설치, 실행, 장비 연결 방법은 [README_PCB_LINE.md](README_PCB_LINE.md)에 있습니다.
