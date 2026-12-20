"""Run label-based evaluation in an isolated process, sharing the inference lock."""
from pathlib import Path
from threading import Lock, Thread
import json
import os
import subprocess
import sys
import uuid
from pcb_inference import InferenceError


class EvaluationJobs:
    def __init__(self, predictions):
        self.predictions = predictions
        self.guard = Lock()
        self.job = None

    def status(self):
        with self.guard:
            return dict(self.job) if self.job else None

    def start(self, payload):
        if not isinstance(payload, dict):
            raise InferenceError("JSON 객체가 필요합니다.")
        model = next((m for m in self.predictions.models() if m["id"] == payload.get("model_id")), None)
        if model is None:
            raise InferenceError("모델이 변경되었습니다. 목록을 새로고침하세요.", 409)
        split = payload.get("split", "val")
        imgsz = payload.get("imgsz", 640)
        if split not in {"val", "test", "both"} or imgsz not in {640, 960, 1280}:
            raise InferenceError("평가 split과 입력 크기를 확인하세요.")
        root = self.predictions.root
        if not (root / model["dataset"] / "data.yaml").is_file():
            raise InferenceError("이 모델의 라벨 데이터셋이 서버에 없습니다.")
        if not self.predictions.lock.acquire(blocking=False):
            raise InferenceError("추론 또는 평가가 진행 중입니다. 카메라를 정지하고 다시 실행하세요.", 429)
        job = {"id": uuid.uuid4().hex, "state": "running", "model": model,
               "split": split, "imgsz": imgsz, "error": None}
        with self.guard:
            self.job = job
        try:
            Thread(target=self._run, args=(dict(job),), daemon=True).start()
        except Exception:
            self.predictions.lock.release()
            with self.guard:
                self.job["state"] = "failed"
            raise
        return dict(job)

    def _run(self, job):
        root = self.predictions.root
        logs = root / ".pcb_lab" / "evaluation_jobs"
        try:
            logs.mkdir(parents=True, exist_ok=True)
            log = logs / (job["id"] + ".log")
            model = job["model"]
            command = [sys.executable, str(Path(__file__).resolve()), "--worker",
                       str(root), model["dataset"], model["path"], model["sha256"],
                       job["split"], str(job["imgsz"])]
            with log.open("w", encoding="utf-8") as handle:
                result = subprocess.run(command, cwd=root, stdout=handle, stderr=subprocess.STDOUT,
                                        env={**os.environ, "PYTHONUTF8": "1"},
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if result.returncode:
                raise RuntimeError(f"평가 실패: {log.relative_to(root)} 로그를 확인하세요.")
            with self.guard:
                self.job.update(state="completed")
        except Exception as error:
            with self.guard:
                self.job.update(state="failed", error=str(error))
        finally:
            self.predictions.lock.release()


def worker(args):
    from hashlib import sha256
    import pcb_utils as pcb
    from pcb_training import evaluate_weights
    root, dataset, relative, digest, split, imgsz = args
    if Path(root).resolve() != pcb.ROOT.resolve():
        raise ValueError("평가 프로젝트 경로 불일치")
    weights = Path(root) / relative
    if sha256(weights.read_bytes()).hexdigest() != digest:
        raise ValueError("평가 시작 전에 가중치가 변경되었습니다.")
    pcb.select_dataset(dataset)
    for selected in ("val", "test") if split == "both" else (split,):
        evaluate_weights(weights, split=selected, imgsz=int(imgsz), batch=4,
                         name="dashboard_" + selected)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    worker(sys.argv[2:])
