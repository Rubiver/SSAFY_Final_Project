"""Shared paths and dataset checks for the PCB notebooks (no training on import)."""
from collections import Counter
from functools import lru_cache
from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "pcb_config.json").read_text(encoding="utf-8"))
DATASET_NAME = CONFIG["dataset"]
SEED = int(CONFIG.get("seed", 42))
DATASET_DIR = ROOT / DATASET_NAME
RUNS_DIR = ROOT / "runs" / "pcb" / DATASET_NAME
STATE_DIR = ROOT / ".pcb_lab" / DATASET_NAME
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def select_dataset(name):
    """Select a dataset for this Python process; do not change pcb_config.json."""
    global DATASET_NAME, DATASET_DIR, RUNS_DIR, STATE_DIR
    if not name or Path(name).name != name or name in {".", ".."} or "/" in name or "\\" in name:
        raise ValueError("데이터셋 이름은 프로젝트 내 폴더 이름이어야 합니다.")
    if not (ROOT / name / "data.yaml").is_file():
        raise FileNotFoundError(ROOT / name / "data.yaml")
    DATASET_NAME = name
    DATASET_DIR = ROOT / name
    RUNS_DIR = ROOT / "runs" / "pcb" / name
    STATE_DIR = ROOT / ".pcb_lab" / name
    dataset_spec.cache_clear()
    split_dir.cache_clear()
    return dataset_spec()


@lru_cache(maxsize=1)
def dataset_spec():
    import yaml
    source = DATASET_DIR / "data.yaml"
    if not source.is_file():
        raise FileNotFoundError(f"데이터셋 설정을 확인하세요: {source}")
    spec = yaml.safe_load(source.read_text(encoding="utf-8-sig"))
    names = spec["names"]
    names = dict(enumerate(names)) if isinstance(names, list) else {int(k): v for k, v in names.items()}
    if sorted(names) != list(range(len(names))) or spec.get("nc", len(names)) != len(names):
        raise ValueError("data.yaml의 nc 또는 클래스 ID가 잘못되었습니다.")
    spec["names"] = names
    spec["nc"] = len(names)
    # The downloaded YAML uses a relative path; resolve against this project.
    spec["path"] = DATASET_DIR.resolve().as_posix()
    return spec


@lru_cache(maxsize=6)
def split_dir(split, kind="images"):
    if split not in {"train", "val", "test"} or kind not in {"images", "labels"}:
        raise ValueError("지원하지 않는 split 또는 kind입니다.")
    path = DATASET_DIR / dataset_spec()[split]
    if kind == "labels":
        relative = path.relative_to(DATASET_DIR)
        if relative.parts[0] != "images":
            raise ValueError("이 실습은 images/<split>, labels/<split> 구조를 사용합니다.")
        path = DATASET_DIR / "labels" / Path(*relative.parts[1:])
    if not path.is_dir():
        raise FileNotFoundError(path)
    return path


def images(split="val"):
    paths = sorted(p for p in split_dir(split).rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"{split} 이미지가 없습니다.")
    return paths


def label_path(image_path, split):
    return split_dir(split, "labels") / Path(image_path).relative_to(split_dir(split)).with_suffix(".txt")


def read_labels(path, nc):
    rows = []
    for line_no, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        values = list(map(float, line.split()))
        if len(values) != 5 or not all(math.isfinite(v) for v in values):
            raise ValueError(f"잘못된 라벨: {path}:{line_no}")
        cls, cx, cy, width, height = values
        if not (cls.is_integer() and 0 <= cls < nc and 0 <= cx <= 1 and 0 <= cy <= 1
                and 0 < width <= 1 and 0 < height <= 1):
            raise ValueError(f"라벨 범위 오류: {path}:{line_no}")
        rows.append((int(cls), cx, cy, width, height))
    return rows


def audit_dataset():
    nc = dataset_spec()["nc"]
    report = {}
    for split in ("train", "val", "test"):
        paths = images(split)
        expected = {label_path(p, split) for p in paths}
        actual = set(split_dir(split, "labels").rglob("*.txt"))
        if expected != actual:
            raise ValueError(f"{split}: 누락 라벨 {len(expected - actual)}, 고아 라벨 {len(actual - expected)}")
        counts = Counter()
        empty = 0
        for path in sorted(expected):
            rows = read_labels(path, nc)
            counts.update(row[0] for row in rows)
            empty += not rows
        report[split] = {"images": len(paths), "boxes": sum(counts.values()),
                         "empty_labels": empty, "class_counts": dict(sorted(counts.items()))}
    return report


def prepare_data_yaml():
    import yaml
    spec = dataset_spec()
    for split in ("train", "val", "test"):
        split_dir(split)
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    target = STATE_DIR / "data.local.yaml"
    target.write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return target


def remember_weights(path, stage):
    if stage not in {"quick", "finetune", "improved"}:
        raise ValueError(stage)
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"학습 가중치가 없습니다: {path}")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    # Relative paths keep saved checkpoints usable when the project is moved.
    (STATE_DIR / f"{stage}.json").write_text(
        json.dumps({"weights": path.relative_to(ROOT).as_posix()}, indent=2), encoding="utf-8")
    return path


def checkpoint(stage="quick"):
    record = STATE_DIR / f"{stage}.json"
    if not record.is_file():
        raise FileNotFoundError("학습 모델이 없습니다. 먼저 02의 초기 학습 또는 04의 본 학습을 실행하세요.")
    path = ROOT / json.loads(record.read_text(encoding="utf-8"))["weights"]
    if not path.is_file():
        raise FileNotFoundError(f"가중치가 이동/삭제되었습니다. 학습을 다시 실행하세요: {path}")
    return path


def assert_pcb_model(model):
    if model.names != dataset_spec()["names"]:
        raise ValueError("모델 클래스와 데이터셋이 다릅니다. 선택한 PCB 데이터로 다시 학습하세요.")


def plot_ground_truth(ax, image_path, split="val"):
    from PIL import Image
    from matplotlib.patches import Rectangle
    names = dataset_spec()["names"]
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    width, height = image.size
    ax.imshow(image)
    for cls, cx, cy, w, h in read_labels(label_path(image_path, split), len(names)):
        x, y, bw, bh = (cx - w / 2) * width, (cy - h / 2) * height, w * width, h * height
        ax.add_patch(Rectangle((x, y), bw, bh, fill=False, edgecolor="lime", linewidth=1.5))
        ax.text(x, max(0, y - 3), names[cls], color="black", fontsize=8,
                bbox={"facecolor": "lime", "alpha": 0.8, "pad": 1})
    ax.set_title(f"Ground truth: {Path(image_path).name}")
    ax.axis("off")
