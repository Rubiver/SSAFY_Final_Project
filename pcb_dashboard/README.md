# PCB 평가 대시보드

04 노트북의 val/test 평가 → `DetMetrics` 값 추출 → JSON 저장 → 로컬 HTTP API → Chart.js 갱신.
Chart.js 4.5.1을 프로젝트에 포함했으므로 실행 중 CDN 연결은 필요 없습니다.
서버는 `127.0.0.1`에만 연결합니다. 이미지 업로드 추론에는 학습용 가상환경의 Ultralytics/PyTorch/Pillow가 필요합니다.

## 이미지 업로드 검사

페이지 위쪽에서 검사 모델을 선택하고 이미지(최대 20장, 파일당 12MB)를 고른 뒤 **YOLO 검사 시작**을 누르세요.
JPG/PNG/WEBP/BMP를 지원하며 한 장씩 검사합니다. 원본과 박스 표시 이미지, 클래스별 개수,
평균 신뢰도, 픽셀 좌표를 확인하고 결과 이미지를 저장할 수 있습니다.
검사 모델·신뢰도 임계값·입력 크기가 같은 이력을 모아 누적 통계를 표시합니다.
이미지와 기록은 `runs/pcb/<dataset>/uploads/<요청ID>/`에 저장되어 서버 재시작 후에도 유지됩니다.
미탐지는 정상 판정이 아니며, 정답 라벨이 없는 업로드 결과는 Val/Test mAP·Recall에 합산하지 않습니다.
새 개선 후보 학습을 완료하면 `improved` 모델을 선택할 수 있습니다.

이전 서버를 사용 중이라 업로드 메뉴가 동작하지 않으면 서버를 종료한 뒤 아래 가상환경 명령으로 다시 시작하세요.

## 사용 순서

`04_파인튜닝.ipynb`를 다시 열어 새 **4.0 Chart.js 대시보드 연결** 셀을 확인하세요.
VS Code에 이전 파일이 열려 있으면 디스크의 변경 내용을 다시 불러오세요.

이미 학습을 끝냈으므로 **4.2 학습은 재실행할 필요가 없습니다.**

1. 커널을 새로 시작했다면 맨 위 공통 설정 셀을 실행합니다.
2. **4.0 대시보드 연결** 셀을 실행하고 출력된 링크를 엽니다.
3. 커널에 모델이 없다면 **4.3 저장된 모델** 셀을 실행합니다.
4. **4.4 val** 또는 **4.6 test** 셀을 실행합니다.
5. 평가가 성공하면 JSON이 저장되고, 열린 대시보드가 2초마다 확인하여 갱신합니다.

기본 주소: <http://127.0.0.1:8765>

노트북에서 시작한 서버는 커널 종료 시 함께 종료됩니다. 커널과 별도로 실행하려면
프로젝트 루트의 PowerShell에서 다음 명령을 사용하세요.

```powershell
.\.venv\Scripts\python.exe pcb_dashboard.py serve
```

포트가 사용 중이면 `--port 8766`으로 실행하거나 노트북의 `start_dashboard(port=8766)`을 사용하세요.
같은 프로젝트의 서버가 이미 실행 중이면 노트북은 해당 서버를 재사용합니다.
서버가 꺼져 있는 동안 저장된 결과도 다음 시작 때 불러옵니다.
HTML을 파일로 직접 열면 API에 연결되지 않으므로 HTTP 주소를 사용하세요.

## 표시 내용

- 최신 Test: Precision, Recall, mAP50, mAP50–95, Val 대비 차이(%p)
- 전체 성능: 같은 모델·평가 설정의 Val/Test 비교
- 결함별 성능: Precision, Recall, AP50, AP50–95 선택
- Test 평가 이력: 선택한 데이터셋의 평가 실행 순서(학습 epoch 아님)
- 클래스 상세: 이미지 수, 결함 수, 클래스별 지표
- 데이터 출처·평가 시각·체크포인트·평가 설정 확인

`최신 모델 따라가기`가 켜져 있으면 새 모델 평가를 자동 선택합니다.
과거 모델을 직접 선택하면 이 옵션이 꺼져 해당 모델을 계속 볼 수 있습니다.
모델 파일의 SHA-256과 평가 설정으로 Val/Test를 묶습니다. 같은 `best.pt` 경로에 새 가중치를
저장해도 다른 모델로 구분합니다. 새 모델의 Test가 아직 없으면 이전 모델의 값을 섞지 않고 대기 상태를 표시합니다.
이력에는 서로 다른 모델·설정도 들어갈 수 있으므로 툴팁에서 조건을 확인하세요.

## 저장 파일과 재사용

```text
pcb_dashboard.py                  # 결과 저장 및 로컬 서버
pcb_dashboard/                    # 화면, JS, CSS, 로컬 Chart.js
runs/pcb/<dataset>/evaluations/    # 평가 1회당 JSON 1개
notebook_backups/before_chartjs/   # 수정 직전 04 노트북
```

JSON은 임시 파일에 완성한 뒤 교체하여 저장 중인 불완전한 결과가 노출되지 않도록 했습니다.
새 평가는 이전 결과를 덮어쓰지 않습니다. 손상된 JSON은 건너뛰고 화면에 알립니다.
모델 클래스 중 평가 대상에 없던 클래스의 지표는 0으로 만들지 않고 빈 값으로 표시합니다.
공유한 기존 결과는 `initial-console-val/test.json`으로 넣었으며, 화면에 **콘솔 로그·반올림된 값**으로 표시합니다.
기존 결과의 실제 실행 시각은 알 수 없어 기록 시각과 구분합니다. 이후 자동 수집 결과는 반올림 전 값을 저장합니다.

다른 스크립트에서도 평가 직후 아래 함수를 사용하면 같은 화면에 반영됩니다.

```python
from pcb_dashboard import publish_evaluation

settings = dict(imgsz=640, conf=0.001, iou=0.7, max_det=300,
                augment=False, agnostic_nms=False)
metrics = model.val(data=str(DATA_YAML), split="test", **settings)
publish_evaluation(metrics, dataset=DATASET_NAME, split="test",
                   weights=BEST_PT, evaluation=settings,
                   image_count=len(images("test")))
```

`weights`에는 실제 평가에 사용한 파일을, `evaluation`에는 실제 적용한 설정을 전달하세요.
이 파이프라인은 평가 결과를 기록합니다. 모델 학습이나 평가를 주기적으로 자동 실행하지는 않습니다.

## 검증

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

동시 결과 저장, 반올림·미평가 클래스 처리, 모델/설정별 분리, 손상된 기록 처리,
서버 재시작 없이 새 JSON 반영을 검사합니다.

참고: [Chart.js 업데이트 API](https://www.chartjs.org/docs/latest/developers/updates.html),
[Ultralytics DetMetrics](https://docs.ultralytics.com/reference/utils/metrics/#ultralytics.utils.metrics.DetMetrics).
