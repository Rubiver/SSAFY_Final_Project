"""PCB small-defect training experiments; test split is never used for tuning.

python pcb_training.py preview
python pcb_training.py resolution --sizes 640 960
python pcb_training.py train
"""
from pathlib import Path
import argparse
import json
import math
import time

ROOT = Path(__file__).resolve().parent


class TrainingDeadline:
    """Request a normal checkpoint-saving stop between batches; keep the epoch cap intact."""
    def __init__(self, hours, clock=None):
        if not math.isfinite(hours) or hours <= 0:
            raise ValueError("max_hours는 0보다 큰 유한한 값이어야 합니다.")
        self.clock = clock or time.monotonic
        self.deadline = self.clock() + hours * 3600
        self.triggered = False

    def __call__(self, trainer):
        if self.clock() >= self.deadline:
            trainer.stop = True
            if not self.triggered:
                print("학습 시간 한도 도달: 현재 결과를 검증하고 가중치를 저장한 뒤 종료합니다.", flush=True)
            self.triggered = True


def training_config(*, max_hours=None, **overrides):
    """Validate arguments against the installed Ultralytics before training."""
    import torch
    from ultralytics.cfg import get_cfg
    from pcb_utils import DATASET_NAME, RUNS_DIR, SEED, prepare_data_yaml
    settings = json.loads((ROOT / "pcb_train_improved.json").read_text(encoding="utf-8"))
    settings.update(data=str(prepare_data_yaml()), device=0 if torch.cuda.is_available() else "cpu",
                    workers=0, cache=False, amp=torch.cuda.is_available(), seed=SEED,
                    deterministic=True, fraction=1.0, project=str(RUNS_DIR),
                    name="pcb_aug_960", exist_ok=False, plots=True, save=True)
    settings.update(overrides)
    if max_hours is not None:
        if not math.isfinite(max_hours) or max_hours <= 0:
            raise ValueError("max_hours는 0보다 큰 유한한 값이어야 합니다.")
        if settings.get("time"):
            raise ValueError("epoch 수를 자동 변경하는 Ultralytics time과 max_hours를 함께 사용할 수 없습니다.")
    if settings["epochs"] < 1 or settings["imgsz"] < 32 or settings["batch"] < 1:
        raise ValueError("epochs, imgsz, batch를 확인하세요.")
    # Preserve a useful augmentation phase even in short smoke-test experiments.
    settings["close_mosaic"] = min(settings["close_mosaic"], max(0, settings["epochs"] // 4))
    get_cfg(overrides=settings)
    return settings


def preview_augmentations(count=4, **overrides):
    """Preview the actual train-time Ultralytics transforms, including updated boxes."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.torch_utils import init_seeds
    from pcb_utils import RUNS_DIR
    if not 1 <= count <= 12:
        raise ValueError("미리보기는 1~12장으로 설정하세요.")
    settings = training_config(**overrides)
    init_seeds(settings["seed"])
    data = check_det_dataset(settings["data"])
    dataset = YOLODataset(img_path=data["train"], data=data, task="detect",
                          imgsz=settings["imgsz"], batch_size=settings["batch"],
                          augment=True, hyp=get_cfg(overrides=settings), cache=False, rect=False)
    fig, axes = plt.subplots((count + 1) // 2, 2, figsize=(16, 8 * ((count + 1) // 2)), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for index, ax in zip(range(count), axes.flat):
        sample = dataset[index * max(1, len(dataset) // count)]
        image = sample["img"].permute(1, 2, 0).numpy()
        height, width = image.shape[:2]
        ax.imshow(image)
        for cls, (cx, cy, w, h) in zip(sample["cls"].flatten().tolist(), sample["bboxes"].tolist()):
            x, y, bw, bh = (cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height
            ax.add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor="lime", linewidth=1))
            ax.text(x, max(0, y - 2), data["names"][int(cls)], fontsize=7, color="black",
                    bbox={"facecolor": "lime", "alpha": 0.75, "pad": 1})
        ax.set_title(f"Train augmentation {index + 1} | {len(sample['cls'])} boxes")
    fig.tight_layout()
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    target = RUNS_DIR / "augmentation_preview.png"
    fig.savefig(target, dpi=120)
    plt.close(fig)
    return target


def evaluate_weights(weights, *, imgsz=960, name="improved_val", batch=2, split="val"):
    from hashlib import sha256
    import torch
    from ultralytics import YOLO
    from pcb_utils import DATASET_NAME, RUNS_DIR, images, prepare_data_yaml, assert_pcb_model
    from pcb_dashboard import publish_evaluation
    if split not in {"val", "test"}:
        raise ValueError("평가 split은 val 또는 test여야 합니다.")
    weights = Path(weights).resolve(strict=True)
    initial_hash = sha256(weights.read_bytes()).hexdigest()
    model = YOLO(str(weights))
    assert_pcb_model(model)
    evaluation = dict(imgsz=imgsz, conf=0.001, iou=0.7, max_det=300, augment=False, agnostic_nms=False)
    metrics = model.val(data=str(prepare_data_yaml()), split=split, **evaluation,
                        batch=batch, device=0 if torch.cuda.is_available() else "cpu",
                        workers=0, plots=True, project=str(RUNS_DIR), name=name, exist_ok=False)
    if sha256(weights.read_bytes()).hexdigest() != initial_hash:
        raise RuntimeError("평가 중 가중치 파일이 변경되어 결과를 게시하지 않았습니다. 완료된 가중치로 다시 평가하세요.")
    path = publish_evaluation(metrics, dataset=DATASET_NAME, split=split, weights=weights,
                              evaluation=evaluation, image_count=len(images(split)))
    return json.loads(path.read_text(encoding="utf-8"))


def compare_resolutions(sizes=(640, 960), weights=None):
    """Fast val-only experiment using the current model, with no retraining."""
    from pcb_utils import checkpoint, RUNS_DIR
    weights = Path(weights) if weights is not None else checkpoint("finetune")
    records = []
    for size in sizes:
        if size not in {640, 960, 1280}:
            raise ValueError("해상도는 640/960/1280 중 선택하세요.")
        records.append(evaluate_weights(weights, imgsz=size, name=f"resolution_{size}"))
    summary = [{"imgsz": r["evaluation"]["imgsz"], **r["overall"], "speed_ms": r["speed_ms"]} for r in records]
    (RUNS_DIR / "resolution_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def train_improved(*, max_hours=None, baseline_weights=None, **overrides):
    from ultralytics import YOLO
    from pcb_utils import checkpoint, remember_weights, audit_dataset
    settings = training_config(max_hours=max_hours, **overrides)
    audit_dataset()
    try:
        baseline = checkpoint("finetune")
    except FileNotFoundError:
        baseline = None
    if baseline_weights is not None:
        baseline = Path(baseline_weights).resolve(strict=True)
    model = YOLO(settings["model"])
    if baseline_weights is not None:
        from pcb_utils import assert_pcb_model
        assert_pcb_model(YOLO(str(baseline)))
    train_args = {key: value for key, value in settings.items() if key != "model"}
    deadline = TrainingDeadline(max_hours) if max_hours is not None else None
    if deadline:
        # Ultralytics's built-in `time` recalculates epochs. This callback preserves both limits.
        model.add_callback("on_train_batch_end", deadline)
        model.add_callback("on_fit_epoch_end", deadline)
    model.train(**train_args)
    best = remember_weights(model.trainer.best, "improved")
    # Compare at the SAME input size, not the baseline's old 640px evaluation.
    before = evaluate_weights(baseline, imgsz=settings["imgsz"], batch=settings["batch"],
                              name="baseline_same_resolution") if baseline else None
    after = evaluate_weights(best, imgsz=settings["imgsz"], batch=settings["batch"], name="improved_val")
    comparison = {"settings": settings, "weights": str(best),
                  "max_hours": max_hours, "time_limit_reached": bool(deadline and deadline.triggered),
                  "baseline": before, "candidate": after,
                  "delta": {key: after["overall"][key] - before["overall"][key]
                            for key in after["overall"]} if before else None}
    target = best.parent.parent / "comparison.json"
    target.write_text(json.dumps(comparison, ensure_ascii=False, indent=2), encoding="utf-8")
    print("개선 후보 모델:", best)
    print("동일 해상도 val 비교:", target)
    print("변화량:", comparison["delta"])
    print("기존 finetune은 유지됩니다. 업로드 검사 모델 목록에서 improved를 선택하세요.")
    return comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["preview", "resolution", "train", "test"])
    parser.add_argument("--dataset", help="이번 실행에만 사용할 데이터셋 폴더 (예: PCB_COMBINED)")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--max-hours", type=float, help="학습 시간 한도. 종료 시 검증/저장 시간은 별도")
    parser.add_argument("--model", choices=["yolo26n.pt", "yolo26s.pt"])
    parser.add_argument("--sizes", type=int, nargs="+", default=[640, 960])
    args = parser.parse_args()
    if args.dataset:
        from pcb_utils import select_dataset
        select_dataset(args.dataset)
    overrides = {key: getattr(args, key) for key in ("epochs", "imgsz", "batch", "model", "max_hours") if getattr(args, key) is not None}
    if args.command == "preview":
        print(preview_augmentations(**overrides))
    elif args.command == "resolution":
        compare_resolutions(args.sizes)
    elif args.command == "test":
        from pcb_utils import checkpoint
        best = checkpoint("improved")
        comparison = json.loads((best.parent.parent / "comparison.json").read_text(encoding="utf-8"))
        print(evaluate_weights(best, split="test", name="improved_test",
                               imgsz=args.imgsz or comparison["settings"]["imgsz"],
                               batch=args.batch or comparison["settings"]["batch"]))
    else:
        train_improved(**overrides)


if __name__ == "__main__":
    main()
