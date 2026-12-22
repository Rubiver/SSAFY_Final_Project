"""Collect D435i real board crops, synthesize D435i camera-domain & golden OK samples,
auto-label NG boards via homography, fine-tune YOLO, and benchmark OK/NG separation.

Workflows:
  A. Zero-capture domain upgrade (HRIPCB + golden OK boards + D435i camera degradation):
       python pcb_real_finetune.py build --hripcb ~/final_base_yolo/yolo_0918/HRIPCB \\
           --camera-sim 1 --golden-sim 12 --val-mode mixed
       python pcb_real_finetune.py train --epochs 50 --imgsz 960 --batch 8

  B. With real D435i captures (5-10 shots per board, varied positions/angles):
       python pcb_real_finetune.py capture --board OK-03 --tag coated
       python pcb_real_finetune.py capture --board 08_mouse_bite_09 --tag matte
       python pcb_real_finetune.py build --hripcb ~/final_base_yolo/yolo_0918/HRIPCB \\
           --camera-sim 1 --golden-sim 8
       python pcb_real_finetune.py train --epochs 40 --imgsz 960 --batch 8
       python pcb_real_finetune.py eval-real --weights runs/pcb/PCB_REAL_FT/real_ft_960/weights/best.pt \\
           --baseline runs/pcb/HRIPCB/finetune/weights/best.pt
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
import io
import json
import math
import os
import random
import re
import shutil
import time

from pcb_utils import IMAGE_SUFFIXES, read_labels

ROOT = Path(__file__).resolve().parent
CAPTURES_DIR = ROOT / ".pcb_lab" / "real_captures"
GOLDEN_DIR = ROOT / ".pcb_lab" / "line" / "golden"
DEFAULT_DATASET = "PCB_REAL_FT"
DEFAULT_THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.32, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
HRIPCB_NAMES = {
    0: "missing_hole",
    1: "mouse_bite",
    2: "open_circuit",
    3: "short",
    4: "spur",
    5: "spurious_copper",
}


# --- Board identity & label resolution ---------------------------------------------------

def load_print_entries(root=ROOT):
    """Load printed board entries from prints/pcb_print_sheets.json or pcb_print_sheet.boards()."""
    manifest = Path(root) / "prints" / "pcb_print_sheets.json"
    if manifest.is_file():
        return json.loads(manifest.read_text(encoding="utf-8"))
    try:
        import pcb_print_sheet
        return [item for _, page in pcb_print_sheet.boards() for item in page]
    except Exception:
        return []


def find_hripcb_sample(hripcb_dir, stem):
    """Locate (image_path, label_path) for an HRIPCB stem across train/val/test."""
    hripcb = Path(hripcb_dir).expanduser().resolve()
    for split in ("test", "val", "train"):
        img_dir = hripcb / "images" / split
        lbl_dir = hripcb / "labels" / split
        if not img_dir.is_dir():
            continue
        for suffix in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            img_path = img_dir / f"{stem}{suffix}"
            if img_path.is_file():
                lbl_path = lbl_dir / f"{stem}.txt"
                return img_path, lbl_path if lbl_path.is_file() else None
    return None, None


def resolve_board_spec(board_arg, *, root=ROOT, hripcb_dir=None):
    """Resolve --board (e.g. 'OK-03', 'NG-02', 'OK', or '08_mouse_bite_09') into metadata."""
    token = str(board_arg).strip()
    if not token:
        raise ValueError("--board 값을 입력하세요 (예: OK-03, NG-02, 08_mouse_bite_09).")
    upper = token.upper()
    if upper == "OK" or re.fullmatch(r"OK-\d+", upper):
        entries = {e["id"].upper(): e for e in load_print_entries(root)}
        entry = entries.get(upper)
        return {
            "board_id": upper,
            "truth": "OK",
            "source_stem": None,
            "board_code": entry["board"] if entry else None,
        }
    entries = {e["id"].upper(): e for e in load_print_entries(root)}
    if upper in entries:
        entry = entries[upper]
        stem = Path(entry["source"]).stem if entry["truth"] == "NG" else None
        return {
            "board_id": entry["id"],
            "truth": entry["truth"],
            "source_stem": stem,
            "board_code": entry.get("board"),
        }
    # Direct HRIPCB defective stem (e.g. 08_mouse_bite_09)
    stem = Path(token).stem
    if hripcb_dir is not None:
        img_path, _ = find_hripcb_sample(hripcb_dir, stem)
        if img_path is None:
            raise FileNotFoundError(f"HRIPCB에서 '{stem}' 이미지를 찾지 못했습니다: {hripcb_dir}")
    board_code = stem[:2] if re.match(r"\d\d_", stem) else None
    return {
        "board_id": stem,
        "truth": "NG",
        "source_stem": stem,
        "board_code": board_code,
    }


def _safe_tag(tag):
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (tag or "").strip()).strip("_")
    return cleaned[:40]


def manifest_path(captures_dir=CAPTURES_DIR):
    return Path(captures_dir) / "manifest.jsonl"


def read_manifest(captures_dir=CAPTURES_DIR):
    path = manifest_path(captures_dir)
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            records.append(json.loads(line))
    return records


def append_manifest(record, captures_dir=CAPTURES_DIR):
    path = manifest_path(captures_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- Geometry & homography label projection ----------------------------------------------

def _project_point(matrix, x, y):
    m = matrix
    w = m[2][0] * x + m[2][1] * y + m[2][2]
    if abs(w) < 1e-9:
        raise ValueError("Homography projective denominator is zero.")
    px = (m[0][0] * x + m[0][1] * y + m[0][2]) / w
    py = (m[1][0] * x + m[1][1] * y + m[1][2]) / w
    return px, py


def transform_yolo_boxes(boxes, matrix, src_size, dst_size, min_px=4.0):
    """Project normalized YOLO boxes from src_size=(w, h) to dst_size=(w, h) via 3x3 homography."""
    src_w, src_h = src_size
    dst_w, dst_h = dst_size
    projected = []
    for cls, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * src_w
        y1 = (cy - bh / 2.0) * src_h
        x2 = (cx + bw / 2.0) * src_w
        y2 = (cy + bh / 2.0) * src_h
        corners = [_project_point(matrix, px, py) for px, py in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))]
        xs = [min(max(p[0], 0.0), float(dst_w)) for p in corners]
        ys = [min(max(p[1], 0.0), float(dst_h)) for p in corners]
        nx1, nx2 = min(xs), max(xs)
        ny1, ny2 = min(ys), max(ys)
        if (nx2 - nx1) < min_px or (ny2 - ny1) < min_px:
            continue
        ncx = ((nx1 + nx2) / 2.0) / dst_w
        ncy = ((ny1 + ny2) / 2.0) / dst_h
        nbw = (nx2 - nx1) / dst_w
        nbh = (ny2 - ny1) / dst_h
        if 0.0 <= ncx <= 1.0 and 0.0 <= ncy <= 1.0 and 0.0 < nbw <= 1.0 and 0.0 < nbh <= 1.0:
            projected.append((int(cls), ncx, ncy, nbw, nbh))
    return projected


def format_yolo_labels(boxes):
    return "".join(f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cls, cx, cy, bw, bh in boxes)


def estimate_homography(src_rgb, dst_rgb, *, min_inliers=15):
    """Find homography src_rgb -> dst_rgb using SIFT (fallback ORB) + RANSAC.

    Returns (matrix_3x3_list, inlier_count, good_match_count) or (None, 0, good_count).
    """
    import cv2
    import numpy as np

    src_gray = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2GRAY)
    dst_gray = cv2.cvtColor(dst_rgb, cv2.COLOR_RGB2GRAY)

    # Downscale very large HRIPCB source images (~2800px) so features match the ~650px camera crop scale.
    src_h, src_w = src_gray.shape[:2]
    dst_h, dst_w = dst_gray.shape[:2]
    scale = min(1.0, (max(dst_w, dst_h) * 1.4) / max(src_w, src_h))
    src_small = cv2.resize(src_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1.0 else src_gray

    # Equalize local contrast so printed/coated photos match clean digital templates.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    src_eq = clahe.apply(src_small)
    dst_eq = clahe.apply(dst_gray)

    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=3000)
        norm = cv2.NORM_L2
    else:
        detector = cv2.ORB_create(nfeatures=4000)
        norm = cv2.NORM_HAMMING

    kp1, des1 = detector.detectAndCompute(src_eq, None)
    kp2, des2 = detector.detectAndCompute(dst_eq, None)
    if des1 is None or des2 is None or len(kp1) < min_inliers or len(kp2) < min_inliers:
        return None, 0, 0

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in (pair,) if m.distance < 0.75 * n.distance]
    if len(good) < min_inliers:
        return None, 0, len(good)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2) / scale
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    if matrix is None or mask is None:
        return None, 0, len(good)
    inliers = int(mask.ravel().sum())
    if inliers < min_inliers:
        return None, inliers, len(good)

    # Sanity check: source image corners should map to a valid convex quadrilateral roughly inside dst.
    src_corners = np.float32([[[0, 0]], [[src_w, 0]], [[src_w, src_h]], [[0, src_h]]])
    mapped = cv2.perspectiveTransform(src_corners, matrix).reshape(4, 2)
    area = cv2.contourArea(mapped)
    dst_area = float(dst_w * dst_h)
    if not (0.2 * dst_area <= area <= 2.5 * dst_area) or not cv2.isContourConvex(mapped.astype(np.float32)):
        return None, inliers, len(good)

    return matrix.tolist(), inliers, len(good)


def draw_preview(rgb_image, boxes, names=HRIPCB_NAMES):
    """Draw mapped YOLO boxes on a copy of rgb_image for human visual verification."""
    from PIL import Image, ImageDraw
    image = Image.fromarray(rgb_image) if not isinstance(rgb_image, Image.Image) else rgb_image.copy()
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for cls, cx, cy, bw, bh in boxes:
        x1, y1 = (cx - bw / 2.0) * w, (cy - bh / 2.0) * h
        x2, y2 = (cx + bw / 2.0) * w, (cy + bh / 2.0) * h
        draw.rectangle([x1, y1, x2, y2], outline=(75, 255, 140), width=2)
        draw.text((max(2, x1), max(2, y1 - 12)), names.get(cls, str(cls)), fill=(75, 255, 140))
    return image


# --- Dataset splitting & linking ---------------------------------------------------------

def split_real_samples(samples, val_ratio=0.2, seed=42):
    """Stratified split by (truth, board_id). Groups with <2 samples stay in train."""
    rng = random.Random(seed)
    groups = defaultdict(list)
    for item in samples:
        groups[(item["truth"], item["board_id"])].append(item)
    train_items, val_items = [], []
    for key in sorted(groups):
        group = list(groups[key])
        rng.shuffle(group)
        if len(group) < 2 or val_ratio <= 0:
            train_items.extend(group)
            continue
        val_count = max(1, round(len(group) * val_ratio))
        val_count = min(val_count, len(group) - 1)
        val_items.extend(group[:val_count])
        train_items.extend(group[val_count:])
    return train_items, val_items


def _link_or_copy(src, dst):
    src, dst = Path(src).resolve(), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    try:
        os.symlink(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _dump_data_yaml(spec):
    """Serialize YOLO data.yaml cleanly even in minimal environments without PyYAML."""
    try:
        import yaml
        return yaml.safe_dump(spec, allow_unicode=True, sort_keys=False)
    except ImportError:
        lines = [
            f"path: {spec['path']}",
            f"train: {spec['train']}",
            f"val: {spec['val']}",
            f"test: {spec['test']}",
            f"nc: {spec['nc']}",
            "names:",
        ]
        for key, value in spec["names"].items():
            lines.append(f"  {key}: {value}")
        return "\n".join(lines) + "\n"


# --- D435i camera-domain simulation & golden OK negative mining --------------------------

def simulate_d435i_camera(image, rng, *, target_long_range=(520, 780), allow_flip=False):
    """Apply photometric & resolution degradation mimicking D435i captures of printed PCBs.

    Geometry (aspect ratio / coordinates) is preserved unless allow_flip=True (OK boards only),
    so normalized YOLO bounding boxes on NG images remain exact.
    """
    from PIL import Image, ImageChops, ImageEnhance, ImageFilter

    resample = getattr(Image, "Resampling", Image).BILINEAR
    img = image.convert("RGB")
    if allow_flip:
        if rng.random() < 0.5:
            img = img.transpose(getattr(Image, "Transpose", Image).FLIP_LEFT_RIGHT)
        if rng.random() < 0.5:
            img = img.transpose(getattr(Image, "Transpose", Image).FLIP_TOP_BOTTOM)

    # 1. Downscale to D435i conveyor crop resolution (~520-780px long edge)
    w, h = img.size
    long_side = max(w, h)
    lo, hi = target_long_range
    target_long = rng.randint(min(lo, hi), max(lo, hi))
    if long_side > target_long:
        scale = target_long / float(long_side)
        img = img.resize((max(16, round(w * scale)), max(16, round(h * scale))), resample)

    # 2. Subtle fixed-focus defocus / conveyor motion blur
    if rng.random() < 0.75:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 1.1)))

    # 3. White-balance / print ink color-cast shift (per-channel LUT)
    r_gain = rng.uniform(0.91, 1.09)
    g_gain = rng.uniform(0.93, 1.07)
    b_gain = rng.uniform(0.90, 1.10)
    lut = (
        [min(255, max(0, int(round(i * r_gain)))) for i in range(256)] +
        [min(255, max(0, int(round(i * g_gain)))) for i in range(256)] +
        [min(255, max(0, int(round(i * b_gain)))) for i in range(256)]
    )
    img = img.point(lut)

    # 4. Exposure / contrast / saturation drift
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.84, 1.18))
    img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.80, 1.18))
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.78, 1.15))

    # 5. Soft overhead lighting / glossy glare gradient
    if rng.random() < 0.65:
        gw, gh = 24, 24
        cx, cy = rng.uniform(0.15, 0.85), rng.uniform(0.15, 0.85)
        spread = rng.uniform(0.28, 0.65)
        peak = rng.uniform(110.0, 210.0)
        pixels = []
        for py in range(gh):
            ny = (py + 0.5) / gh
            for px in range(gw):
                nx = (px + 0.5) / gw
                d2 = ((nx - cx) ** 2 + (ny - cy) ** 2) / (2.0 * spread * spread)
                val = int(max(0, min(255, round(peak * math.exp(-d2)))))
                pixels.append((val, val, val))
        glare = Image.new("RGB", (gw, gh))
        glare.putdata(pixels)
        glare = glare.resize(img.size, resample)
        screened = ImageChops.screen(img, glare)
        img = Image.blend(img, screened, rng.uniform(0.08, 0.28))

    # 6. Mild RGB stream JPEG compression texture
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=rng.randint(72, 92), subsampling=0)
    buf.seek(0)
    with Image.open(buf) as decoded:
        return decoded.convert("RGB")


def load_golden_templates(golden_dir=GOLDEN_DIR):
    """Load cropped defect-free golden PCB templates from .pcb_lab/line/golden/index.json."""
    golden_path = Path(golden_dir)
    index_file = golden_path / "index.json"
    if not index_file.is_file():
        return []
    index = json.loads(index_file.read_text(encoding="utf-8"))
    templates = []
    for code in sorted(index):
        entry = index[code]
        img_file = golden_path / entry["file"]
        if img_file.is_file():
            templates.append({"board_code": code, "path": img_file, "crop": entry.get("crop")})
    return templates


# --- Commands ----------------------------------------------------------------------------

def cmd_capture(args):
    """Capture upright cropped board photos from D435i (or an existing image file)."""
    from PIL import Image
    spec = resolve_board_spec(args.board, root=ROOT, hripcb_dir=args.hripcb)
    captures_dir = Path(args.captures).resolve()
    board_dir = captures_dir / spec["board_id"]
    board_dir.mkdir(parents=True, exist_ok=True)
    tag = _safe_tag(args.tag)
    suffix = f"_{tag}" if tag else ""

    def save_crop(crop_rgb, board):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
        filename = f"{spec['board_id']}_{stamp}{suffix}.jpg"
        rel_path = Path(spec["board_id"]) / filename
        out_path = captures_dir / rel_path
        Image.fromarray(crop_rgb).save(out_path, quality=98, subsampling=0)
        record = {
            "file": rel_path.as_posix(),
            "board_id": spec["board_id"],
            "truth": spec["truth"],
            "source_stem": spec["source_stem"],
            "board_code": spec["board_code"],
            "tag": tag,
            "crop_size": [int(crop_rgb.shape[1]), int(crop_rgb.shape[0])],
            "board_px": [round(float(board.size[0]), 1), round(float(board.size[1]), 1)],
            "captured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        append_manifest(record, captures_dir)
        return out_path, record

    if args.from_image:
        import numpy as np
        from pcb_line_vision import locate_board
        frame = np.array(Image.open(args.from_image).convert("RGB"))
        board = locate_board(frame)
        crop, _ = board.crop(frame)
        out_path, record = save_crop(crop, board)
        print(f"저장: {out_path} ({record['truth']} / {record['board_id']}, {record['crop_size'][0]}x{record['crop_size'][1]} px)")
        return

    import cv2
    from pcb_line_devices import RealSense, load_config, watch_picture
    from pcb_line_vision import BoardNotFound

    config = load_config(ROOT, motion=False)
    camera_cfg = config["camera"]
    axis = camera_cfg.get("belt_axis") if camera_cfg.get("belt_axis") in ("x", "y") else None
    device = RealSense(camera_cfg, time.sleep)
    saved_count = 0
    window = f"capture {spec['board_id']} ({spec['truth']}) - Space: save, q: quit"
    print(f"촬영 대상: {spec['board_id']} ({spec['truth']}" +
          (f", 원본 {spec['source_stem']}" if spec["source_stem"] else "") +
          (f", 태그 {tag}" if tag else "") + ")")
    print("조작: Space/Enter = 크롭 저장, q = 종료 (보드를 조금씩 옮기거나 기울여 5~10장 찍으세요)")
    try:
        while True:
            frame = device._frame()
            board, whole = device.find_board(frame)
            if args.count and args.headless:
                if board is not None and whole:
                    crop, _ = board.crop(frame)
                    out_path, _ = save_crop(crop, board)
                    saved_count += 1
                    print(f"[{saved_count}/{args.count}] 저장: {out_path}")
                    if saved_count >= args.count:
                        break
                    time.sleep(0.3)
                continue
            status = f"{spec['board_id']} ({spec['truth']})  saved: {saved_count}" + (f"/{args.count}" if args.count else "")
            picture = watch_picture(frame, board, whole, camera_cfg["roi"], axis, None, status)
            cv2.imshow(window, cv2.resize(picture, None, fx=0.5, fy=0.5))
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break
            if key in (ord(" "), 13, 10):
                if board is None:
                    print("보드를 찾지 못했습니다. 벨트 위에 보드를 올려주세요.")
                    continue
                crop, _ = board.crop(frame)
                out_path, record = save_crop(crop, board)
                saved_count += 1
                print(f"[{saved_count}] 저장: {out_path} ({record['crop_size'][0]}x{record['crop_size'][1]} px)")
                if args.count and saved_count >= args.count:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        device.close()
        if not args.headless:
            cv2.destroyAllWindows()
    print(f"완료: {spec['board_id']} 총 {saved_count}장 저장")


def build_dataset(*, hripcb_dir, captures_dir=CAPTURES_DIR, output_name=DEFAULT_DATASET,
                  real_repeat=5, val_ratio=0.2, min_inliers=15, val_mode="real", seed=42, root=ROOT,
                  camera_sim=0, camera_sim_val=0, golden_dir=None, golden_sim=0, golden_val=0):
    """Assemble a D435i-ready YOLO dataset from HRIPCB, golden OK boards, and optional real captures."""
    from PIL import Image

    hripcb = Path(hripcb_dir).expanduser().resolve()
    if not (hripcb / "data.yaml").is_file():
        raise FileNotFoundError(f"HRIPCB data.yaml을 찾지 못했습니다: {hripcb / 'data.yaml'}")
    captures_dir = Path(captures_dir).resolve()
    records = read_manifest(captures_dir)

    golden_templates = load_golden_templates(golden_dir) if golden_dir is not None and (golden_sim > 0 or golden_val > 0) else []
    if not records and camera_sim <= 0 and not golden_templates:
        raise ValueError(
            f"촬영된 실촬영 기록이 없고({manifest_path(captures_dir)}), "
            "camera_sim / golden_sim 옵션도 비활성화되어 있습니다."
        )

    out_dir = Path(root).resolve() / output_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Cache loaded HRIPCB source images & labels for real NG captures
    src_cache = {}
    mapped_samples = []
    skipped = []
    has_real_ng = any(rec.get("truth") != "OK" for rec in records)
    np = None
    if has_real_ng:
        import numpy as np

    for rec in records:
        img_path = captures_dir / rec["file"]
        if not img_path.is_file():
            skipped.append({"file": rec["file"], "reason": "missing_file"})
            continue
        if rec["truth"] == "OK":
            mapped_samples.append({**rec, "image_path": img_path, "boxes": [], "inliers": None})
            continue
        stem = rec.get("source_stem")
        if not stem:
            skipped.append({"file": rec["file"], "reason": "missing_source_stem"})
            continue
        if stem not in src_cache:
            s_img, s_lbl = find_hripcb_sample(hripcb, stem)
            if s_img is None or s_lbl is None:
                src_cache[stem] = None
            else:
                with Image.open(s_img) as opened:
                    rgb = np.array(opened.convert("RGB"))
                boxes = read_labels(s_lbl, len(HRIPCB_NAMES))
                src_cache[stem] = (rgb, boxes)
        cached = src_cache[stem]
        if cached is None:
            skipped.append({"file": rec["file"], "reason": f"hripcb_not_found:{stem}"})
            continue
        src_rgb, src_boxes = cached
        with Image.open(img_path) as opened:
            dst_rgb = np.array(opened.convert("RGB"))
        matrix, inliers, matches = estimate_homography(src_rgb, dst_rgb, min_inliers=min_inliers)
        if matrix is None:
            skipped.append({"file": rec["file"], "reason": f"homography_failed(inliers={inliers},matches={matches})"})
            continue
        dst_boxes = transform_yolo_boxes(
            src_boxes, matrix,
            (src_rgb.shape[1], src_rgb.shape[0]),
            (dst_rgb.shape[1], dst_rgb.shape[0]),
        )
        if not dst_boxes:
            skipped.append({"file": rec["file"], "reason": "no_boxes_after_projection"})
            continue
        draw_preview(dst_rgb, dst_boxes).save(preview_dir / Path(rec["file"]).name, quality=92)
        mapped_samples.append({**rec, "image_path": img_path, "boxes": dst_boxes, "inliers": inliers})

    if records and not mapped_samples and camera_sim <= 0 and not golden_templates:
        raise ValueError(f"유효하게 매핑된 실촬영 샘플이 0장입니다. 스킵 사유: {skipped[:5]}")

    real_train, real_val = split_real_samples(mapped_samples, val_ratio=val_ratio, seed=seed)
    rng = random.Random(seed)

    # 1. Add base HRIPCB train images/labels (+ optional D435i camera-domain simulated copies)
    hripcb_train_count = 0
    camera_sim_train_count = 0
    for img_path in sorted((hripcb / "images" / "train").rglob("*")):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lbl_path = hripcb / "labels" / "train" / img_path.relative_to(hripcb / "images" / "train").with_suffix(".txt")
        if not lbl_path.is_file():
            continue
        _link_or_copy(img_path, out_dir / "images" / "train" / f"hri_{img_path.name}")
        _link_or_copy(lbl_path, out_dir / "labels" / "train" / f"hri_{img_path.stem}.txt")
        hripcb_train_count += 1
        if camera_sim > 0:
            with Image.open(img_path) as opened:
                base_img = opened.convert("RGB")
                for copy_idx in range(int(camera_sim)):
                    sim_stem = f"sim_hri_{img_path.stem}_s{copy_idx}"
                    degraded = simulate_d435i_camera(base_img, rng, allow_flip=False)
                    degraded.save(out_dir / "images" / "train" / f"{sim_stem}.jpg", quality=92, subsampling=0)
                    _link_or_copy(lbl_path, out_dir / "labels" / "train" / f"{sim_stem}.txt")
                    camera_sim_train_count += 1

    # 2. Add real train samples (oversampled by real_repeat)
    for idx, sample in enumerate(real_train):
        label_text = format_yolo_labels(sample["boxes"])
        base = f"real_{idx:04d}_{Path(sample['file']).stem}"
        for rep in range(max(1, int(real_repeat))):
            stem = f"{base}_r{rep}" if real_repeat > 1 else base
            _link_or_copy(sample["image_path"], out_dir / "images" / "train" / f"{stem}{sample['image_path'].suffix}")
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    # 3. Add golden OK (empty-label) D435i-simulated negative samples for train & val
    golden_train_count = 0
    golden_val_count = 0
    for tmpl in golden_templates:
        with Image.open(tmpl["path"]) as opened:
            board_img = opened.convert("RGB")
            if tmpl.get("crop"):
                board_img = board_img.crop(tuple(tmpl["crop"]))
            for idx in range(max(0, int(golden_sim))):
                stem = f"golden_ok_{tmpl['board_code']}_{idx:02d}"
                degraded = simulate_d435i_camera(board_img, rng, allow_flip=True)
                degraded.save(out_dir / "images" / "train" / f"{stem}.jpg", quality=92, subsampling=0)
                (out_dir / "labels" / "train" / f"{stem}.txt").write_text("", encoding="utf-8")
                golden_train_count += 1
            for idx in range(max(0, int(golden_val))):
                stem = f"golden_val_{tmpl['board_code']}_{idx:02d}"
                degraded = simulate_d435i_camera(board_img, rng, allow_flip=True)
                degraded.save(out_dir / "images" / "val" / f"{stem}.jpg", quality=92, subsampling=0)
                (out_dir / "labels" / "val" / f"{stem}.txt").write_text("", encoding="utf-8")
                golden_val_count += 1

    # 4. Populate val split
    has_real_val_ng = any(sample["boxes"] for sample in real_val)
    use_real_val = len(real_val) > 0 and has_real_val_ng
    for idx, sample in enumerate(real_val):
        stem = f"real_val_{idx:04d}_{Path(sample['file']).stem}"
        _link_or_copy(sample["image_path"], out_dir / "images" / "val" / f"{stem}{sample['image_path'].suffix}")
        (out_dir / "labels" / "val" / f"{stem}.txt").write_text(format_yolo_labels(sample["boxes"]), encoding="utf-8")

    hripcb_val_count = 0
    camera_sim_val_count = 0
    if val_mode == "mixed" or not use_real_val:
        for img_path in sorted((hripcb / "images" / "val").rglob("*")):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            lbl_path = hripcb / "labels" / "val" / img_path.relative_to(hripcb / "images" / "val").with_suffix(".txt")
            if not lbl_path.is_file():
                continue
            _link_or_copy(img_path, out_dir / "images" / "val" / f"hri_{img_path.name}")
            _link_or_copy(lbl_path, out_dir / "labels" / "val" / f"hri_{img_path.stem}.txt")
            hripcb_val_count += 1
            if camera_sim_val > 0:
                with Image.open(img_path) as opened:
                    base_img = opened.convert("RGB")
                    for copy_idx in range(int(camera_sim_val)):
                        sim_stem = f"sim_val_{img_path.stem}_s{copy_idx}"
                        degraded = simulate_d435i_camera(base_img, rng, allow_flip=False)
                        degraded.save(out_dir / "images" / "val" / f"{sim_stem}.jpg", quality=92, subsampling=0)
                        _link_or_copy(lbl_path, out_dir / "labels" / "val" / f"{sim_stem}.txt")
                        camera_sim_val_count += 1

    # 5. Populate test split from HRIPCB test so audit_dataset() and dashboard evaluation work
    for img_path in sorted((hripcb / "images" / "test").rglob("*")):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lbl_path = hripcb / "labels" / "test" / img_path.relative_to(hripcb / "images" / "test").with_suffix(".txt")
        if not lbl_path.is_file():
            continue
        _link_or_copy(img_path, out_dir / "images" / "test" / img_path.name)
        _link_or_copy(lbl_path, out_dir / "labels" / "test" / f"{img_path.stem}.txt")

    spec = {
        "path": output_name,
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(HRIPCB_NAMES),
        "names": HRIPCB_NAMES,
    }
    (out_dir / "data.yaml").write_text(_dump_data_yaml(spec), encoding="utf-8")

    report = {
        "dataset": output_name,
        "hripcb_dir": str(hripcb),
        "hripcb_train": hripcb_train_count,
        "camera_sim_train": camera_sim_train_count,
        "golden_ok_train": golden_train_count,
        "golden_ok_val": golden_val_count,
        "hripcb_val": hripcb_val_count,
        "camera_sim_val": camera_sim_val_count,
        "real_total": len(mapped_samples),
        "real_ok": sum(s["truth"] == "OK" for s in mapped_samples),
        "real_ng": sum(s["truth"] == "NG" for s in mapped_samples),
        "real_train": len(real_train),
        "real_val": len(real_val),
        "real_repeat": real_repeat,
        "val_mode": "real" if (val_mode == "real" and use_real_val) else "mixed",
        "skipped_count": len(skipped),
        "skipped": skipped,
        "previews_dir": str(preview_dir),
    }
    (out_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


# --- OK/NG evaluation & optimal threshold analysis ---------------------------------------

def load_eval_items(source="val", *, dataset=DEFAULT_DATASET, captures_dir=CAPTURES_DIR, root=ROOT):
    """Collect [(path, truth, label_name)] for evaluation from val split, captures manifest, or OK/NG dir."""
    root = Path(root).resolve()
    items = []
    if source == "val":
        val_dir = root / dataset / "images" / "val"
        lbl_dir = root / dataset / "labels" / "val"
        if not val_dir.is_dir():
            raise FileNotFoundError(f"val 이미지 폴더를 찾지 못했습니다: {val_dir}")
        real_imgs = sorted(p for p in val_dir.glob("real_val_*") if p.suffix.lower() in IMAGE_SUFFIXES)
        if real_imgs:
            chosen = real_imgs
            source_kind = "real_val"
        else:
            sim_imgs = sorted(
                p for p in val_dir.iterdir()
                if p.suffix.lower() in IMAGE_SUFFIXES and (p.name.startswith("sim_val_") or p.name.startswith("golden_val_"))
            )
            chosen = sim_imgs or sorted(p for p in val_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
            source_kind = "sim_val" if sim_imgs else "all_val"
        for img_path in chosen:
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            truth = "NG" if (lbl_path.is_file() and lbl_path.read_text(encoding="utf-8").strip()) else "OK"
            items.append({"path": img_path, "truth": truth, "name": img_path.name})
        return items, source_kind

    if source == "captures":
        cap_dir = Path(captures_dir).resolve()
        for rec in read_manifest(cap_dir):
            img_path = cap_dir / rec["file"]
            if img_path.is_file() and rec.get("truth") in ("OK", "NG"):
                items.append({"path": img_path, "truth": rec["truth"], "name": rec["file"]})
        return items, "captures"

    folder = Path(source).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"평가 폴더를 찾지 못했습니다: {folder}")
    for sub in sorted(folder.iterdir()):
        if not sub.is_dir():
            continue
        upper = sub.name.upper()
        if upper not in ("OK", "NG"):
            continue
        for img_path in sorted(sub.rglob("*")):
            if img_path.is_file() and img_path.suffix.lower() in IMAGE_SUFFIXES:
                items.append({"path": img_path, "truth": upper, "name": f"{upper}/{img_path.name}"})
    return items, f"folder:{folder.name}"


def summarize_ok_ng(entries, *, thresholds=DEFAULT_THRESHOLDS, names=HRIPCB_NAMES):
    """Compute OK/NG separation metrics, per-class false positive breakdown, and optimal conf threshold."""
    ok_entries = [e for e in entries if e["truth"] == "OK"]
    ng_entries = [e for e in entries if e["truth"] == "NG"]
    n_ok, n_ng = len(ok_entries), len(ng_entries)

    sweep = []
    for conf in thresholds:
        ok_pass = sum(e["top_conf"] < conf for e in ok_entries)
        ok_fp = n_ok - ok_pass
        ng_catch = sum(e["top_conf"] >= conf for e in ng_entries)
        specificity = (ok_pass / n_ok) if n_ok else None
        fpr = (ok_fp / n_ok) if n_ok else None
        recall = (ng_catch / n_ng) if n_ng else None
        precision = (ng_catch / (ng_catch + ok_fp)) if (ng_catch + ok_fp) else (1.0 if n_ng == 0 else 0.0)
        f1 = (2 * precision * recall / (precision + recall)) if (recall is not None and (precision + recall) > 0) else 0.0
        if specificity is not None and recall is not None:
            balanced_acc = (specificity + recall) / 2.0
        elif specificity is not None:
            balanced_acc = specificity
        elif recall is not None:
            balanced_acc = recall
        else:
            balanced_acc = 0.0
        sweep.append({
            "conf": round(float(conf), 3),
            "ok_pass": ok_pass,
            "ok_total": n_ok,
            "specificity": round(specificity, 4) if specificity is not None else None,
            "fpr": round(fpr, 4) if fpr is not None else None,
            "ng_catch": ng_catch,
            "ng_total": n_ng,
            "recall": round(recall, 4) if recall is not None else None,
            "precision": round(precision, 4),
            "f1": round(f1, 4),
            "balanced_acc": round(balanced_acc, 4),
        })

    if n_ok and n_ng:
        recommended = max(
            sweep,
            key=lambda row: (row["f1"], row["balanced_acc"], row["specificity"] or 0.0, -row["conf"]),
        )
    elif n_ok:
        recommended = max(sweep, key=lambda row: (row["specificity"] or 0.0, -row["conf"]))
    elif n_ng:
        recommended = max(sweep, key=lambda row: (row["recall"] or 0.0, row["conf"]))
    else:
        recommended = sweep[0] if sweep else None

    def fp_breakdown(conf_cut):
        counts = Counter()
        for entry in ok_entries:
            for box in entry.get("boxes", ()):
                if box["confidence"] >= conf_cut:
                    cls_name = names.get(int(box["class_id"]), str(box["class_id"]))
                    counts[cls_name] += 1
        return dict(counts.most_common())

    rec_conf = recommended["conf"] if recommended else 0.25
    worst_ok = sorted(ok_entries, key=lambda e: -e["top_conf"])[:5]
    weakest_ng = sorted(ng_entries, key=lambda e: e["top_conf"])[:5]
    return {
        "counts": {"ok": n_ok, "ng": n_ng, "total": len(entries)},
        "recommended": recommended,
        "fp_by_class_at_recommended": fp_breakdown(rec_conf),
        "fp_by_class_at_025": fp_breakdown(0.25),
        "worst_ok": [{"name": e["name"], "top_conf": round(e["top_conf"], 4)} for e in worst_ok],
        "weakest_ng": [{"name": e["name"], "top_conf": round(e["top_conf"], 4)} for e in weakest_ng],
        "sweep": sweep,
    }


def evaluate_weights_on_items(weights, items, *, imgsz=960, locate=False):
    """Run a YOLO checkpoint over evaluation items and return summarized OK/NG metrics."""
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from pcb_line_vision import RAW_CONF, fuse

    weights_path = Path(weights).expanduser().resolve()
    model = YOLO(str(weights_path))
    device = 0 if torch.cuda.is_available() else "cpu"
    entries = []
    locate_board_fn = None
    np = None
    if locate:
        import numpy as np
        from pcb_line_vision import locate_board as locate_board_fn

    for item in items:
        with Image.open(item["path"]) as opened:
            pil_img = opened.convert("RGB")
        if locate and locate_board_fn is not None:
            frame = np.array(pil_img)
            board = locate_board_fn(frame)
            crop, _ = board.crop(frame)
            infer_input = Image.fromarray(crop)
        else:
            infer_input = pil_img
        result = model.predict(infer_input, conf=RAW_CONF, imgsz=imgsz,
                               device=device, verbose=False, save=False)[0]
        boxes = [{"class_id": int(b.cls[0].item()), "confidence": float(b.conf[0].item()),
                  "xyxy": [float(v) for v in b.xyxy[0].tolist()]} for b in result.boxes]
        fused = fuse([boxes])
        top_conf = max((b["confidence"] for b in fused), default=0.0)
        entries.append({
            "name": item["name"],
            "truth": item["truth"],
            "top_conf": top_conf,
            "boxes": [{"class_id": b["class_id"], "confidence": b["confidence"]} for b in fused],
        })
    summary = summarize_ok_ng(entries)
    summary["weights"] = str(weights_path)
    summary["imgsz"] = imgsz
    return summary


def _print_eval_summary(title, summary):
    counts = summary["counts"]
    print(f"\n=== {title} ({counts['ok']} OK, {counts['ng']} NG · imgsz={summary.get('imgsz')}) ===")
    for row in summary["sweep"]:
        ok_txt = f"{row['ok_pass']}/{row['ok_total']}" if row["ok_total"] else "-"
        ng_txt = f"{row['ng_catch']}/{row['ng_total']}" if row["ng_total"] else "-"
        print(f"  conf={row['conf']:.2f} | OK 통과 {ok_txt:>7s} | NG 검출 {ng_txt:>7s} | F1={row['f1']:.3f} | BalAcc={row['balanced_acc']:.3f}")
    rec = summary["recommended"]
    if rec:
        print(f"  추천 임계값: conf={rec['conf']:.2f} (F1={rec['f1']:.3f}, BalAcc={rec['balanced_acc']:.3f})")
    if summary["fp_by_class_at_025"]:
        print(f"  OK 오탐 클래스 분포 (conf>=0.25): {summary['fp_by_class_at_025']}")
    if summary["worst_ok"]:
        top = summary["worst_ok"][0]
        print(f"  OK 중 최고 오탐 점수: {top['top_conf']:.3f} ({top['name']})")
    if summary["weakest_ng"]:
        low = summary["weakest_ng"][0]
        print(f"  NG 중 최저 검출 점수: {low['top_conf']:.3f} ({low['name']})")


def cmd_build(args):
    golden_dir = None if args.golden_sim <= 0 and args.golden_val <= 0 else args.golden_dir
    report = build_dataset(
        hripcb_dir=args.hripcb,
        captures_dir=args.captures,
        output_name=args.dataset,
        real_repeat=args.real_repeat,
        val_ratio=args.val_ratio,
        min_inliers=args.min_inliers,
        val_mode=args.val_mode,
        seed=args.seed,
        root=ROOT,
        camera_sim=args.camera_sim,
        camera_sim_val=args.camera_sim_val,
        golden_dir=golden_dir,
        golden_sim=args.golden_sim,
        golden_val=args.golden_val,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if report["real_ng"] > 0:
        print(f"\nNG 라벨 정합 미리보기 폴더: {report['previews_dir']}")
        print("미리보기 이미지에서 초록 박스가 실제 결함 위치에 맞는지 확인한 뒤 train을 실행하세요.")
    else:
        print("\nHRIPCB + D435i 시뮬레이션 + 골든 OK 부정샘플 데이터셋 준비 완료. 바로 train을 실행할 수 있습니다.")


def cmd_train(args):
    """Fine-tune YOLO on the built dataset and register weights for the dashboard/line."""
    import torch
    from ultralytics import YOLO
    from pcb_utils import SEED, audit_dataset, prepare_data_yaml, remember_weights, select_dataset
    import pcb_utils

    select_dataset(args.dataset)
    audit = audit_dataset()
    print("데이터셋 검증:", json.dumps(audit, ensure_ascii=False))

    weights_arg = str(args.weights)
    weights_path = Path(weights_arg).expanduser()
    # Allow official pretrained weights like "yolo26s.pt" to auto-download via Ultralytics.
    if weights_path.is_file():
        model_ref = str(weights_path.resolve())
    elif weights_path.parent == Path(".") and weights_arg.endswith(".pt"):
        model_ref = weights_arg
    else:
        raise FileNotFoundError(f"초기 가중치를 찾지 못했습니다: {weights_path.resolve()}")

    settings = {
        "data": str(prepare_data_yaml()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "optimizer": "AdamW",
        "lr0": args.lr0,
        "lrf": 0.05,
        "cos_lr": True,
        "warmup_epochs": 2.0,
        "weight_decay": 0.0005,
        "hsv_h": 0.015,
        "hsv_s": 0.35,
        "hsv_v": 0.30,
        "degrees": 15.0,
        "translate": 0.08,
        "scale": 0.25,
        "flipud": 0.5,
        "fliplr": 0.5,
        "mosaic": 0.3,
        "close_mosaic": min(10, max(0, args.epochs // 4)),
        "multi_scale": bool(args.multi_scale),
        "device": 0 if torch.cuda.is_available() else "cpu",
        "workers": args.workers,
        "cache": False,
        "amp": torch.cuda.is_available(),
        "seed": SEED,
        "deterministic": True,
        "project": str(pcb_utils.RUNS_DIR),
        "name": args.name,
        "exist_ok": False,
        "plots": True,
        "save": True,
    }
    if args.freeze is not None and args.freeze > 0:
        settings["freeze"] = int(args.freeze)

    model = YOLO(model_ref)
    model.train(**settings)
    best = remember_weights(model.trainer.best, args.stage)
    print(f"\n학습 완료 · 등록된 가중치: {best}")
    print(f"대시보드(/) 및 /line 모델 목록에서 '{args.dataset} · {args.stage}' 을 선택해 테스트하세요.")

    if not args.no_eval_after:
        try:
            items, source_kind = load_eval_items("val", dataset=args.dataset, root=ROOT)
            if items:
                after = evaluate_weights_on_items(best, items, imgsz=args.imgsz)
                _print_eval_summary(f"학습 후 ({source_kind})", after)
                comparison = {"source": source_kind, "candidate": after}
                baseline_path = ROOT / "runs" / "pcb" / "HRIPCB" / "finetune" / "weights" / "best.pt"
                if baseline_path.is_file() and baseline_path.resolve() != best.resolve():
                    before = evaluate_weights_on_items(baseline_path, items, imgsz=args.imgsz)
                    _print_eval_summary(f"기존 기준선 ({source_kind})", before)
                    comparison["baseline"] = before
                report_path = best.parent.parent / "real_eval_comparison.json"
                report_path.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print(f"\nOK/NG 비교 리포트 저장: {report_path}")
        except Exception as error:
            print(f"\n자동 OK/NG 평가 건너뜀: {error}")


def cmd_eval_real(args):
    """Evaluate a trained model (and optional baseline) on OK/NG crops and recommend conf."""
    items, source_kind = load_eval_items(args.source, dataset=args.dataset, captures_dir=args.captures, root=ROOT)
    if not items:
        raise SystemExit(f"평가할 이미지가 없습니다 (source={args.source}, dataset={args.dataset})")

    candidate = evaluate_weights_on_items(args.weights, items, imgsz=args.imgsz, locate=args.locate_board)
    _print_eval_summary(f"평가 모델 [{source_kind}]", candidate)
    payload = {"source": source_kind, "candidate": candidate}

    if args.baseline:
        baseline = evaluate_weights_on_items(args.baseline, items, imgsz=args.imgsz, locate=args.locate_board)
        _print_eval_summary(f"기준선 모델 [{source_kind}]", baseline)
        payload["baseline"] = baseline
        b_rec, c_rec = baseline.get("recommended"), candidate.get("recommended")
        if b_rec and c_rec:
            print(
                f"\n=== Before → After 요약 ===\n"
                f"  추천 conf: {b_rec['conf']:.2f} → {c_rec['conf']:.2f}\n"
                f"  F1:        {b_rec['f1']:.3f} → {c_rec['f1']:.3f} ({c_rec['f1'] - b_rec['f1']:+.3f})\n"
                f"  BalAcc:    {b_rec['balanced_acc']:.3f} → {c_rec['balanced_acc']:.3f} "
                f"({c_rec['balanced_acc'] - b_rec['balanced_acc']:+.3f})"
            )

    if args.out:
        out_path = Path(args.out).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"\n리포트 저장: {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    cap = commands.add_parser("capture", help="D435i(또는 이미지 파일)에서 보드 크롭을 수집")
    cap.add_argument("--board", required=True, help="보드 ID (OK-03, NG-02, OK 또는 HRIPCB 파일명 08_mouse_bite_09)")
    cap.add_argument("--tag", default="", help="재질/조건 메모 (예: coated, matte)")
    cap.add_argument("--count", type=int, default=0, help="목표 촬영 장수 (0이면 q 누를 때까지)")
    cap.add_argument("--headless", action="store_true", help="GUI 창 없이 자동 연속 촬영 (--count와 함께 사용)")
    cap.add_argument("--from-image", help="카메라 대신 기존 전체 프레임 이미지에서 보드 크롭 저장")
    cap.add_argument("--captures", default=str(CAPTURES_DIR), help="촬영본 저장 폴더")
    cap.add_argument("--hripcb", default=None, help="HRIPCB 원본 폴더 (파일명 직접 지정 시 존재 확인용)")
    cap.set_defaults(run=cmd_capture)

    bld = commands.add_parser("build", help="HRIPCB + D435i 시뮬레이션 + 골든 OK + 실촬영 혼합 데이터셋 생성")
    bld.add_argument("--hripcb", default=str(ROOT / "HRIPCB"), help="전체 HRIPCB 데이터셋 경로")
    bld.add_argument("--captures", default=str(CAPTURES_DIR), help="촬영본 저장 폴더 (없어도 시뮬레이션/골든 OK로 생성 가능)")
    bld.add_argument("--dataset", default=DEFAULT_DATASET, help="생성할 데이터셋 폴더명 (기본: PCB_REAL_FT)")
    bld.add_argument("--real-repeat", type=int, default=5, help="학습셋에서 실촬영 샘플 반복 배수 (기본: 5)")
    bld.add_argument("--val-ratio", type=float, default=0.2, help="실촬영 검증셋 비율 (기본: 0.2)")
    bld.add_argument("--min-inliers", type=int, default=15, help="Homography 최소 인라이어 수 (기본: 15)")
    bld.add_argument("--val-mode", choices=["real", "mixed"], default="real",
                     help="val 구성: real=실촬영 중심, mixed=실촬영+HRIPCB/시뮬레이션 val")
    bld.add_argument("--camera-sim", type=int, default=1,
                     help="HRIPCB train 각 이미지당 생성할 D435i 열화 복제본 수 (기본: 1, 0이면 비활성)")
    bld.add_argument("--camera-sim-val", type=int, default=1,
                     help="mixed val에 추가할 D435i 열화 NG 검증 이미지 배수 (기본: 1)")
    bld.add_argument("--golden-dir", default=str(GOLDEN_DIR),
                     help="양품 기준 보드 템플릿 폴더 (기본: .pcb_lab/line/golden)")
    bld.add_argument("--golden-sim", type=int, default=12,
                     help="골든 보드당 학습용 D435i 열화 OK(빈 라벨) 생성 장수 (기본: 12)")
    bld.add_argument("--golden-val", type=int, default=2,
                     help="골든 보드당 검증용 D435i 열화 OK(빈 라벨) 생성 장수 (기본: 2)")
    bld.add_argument("--seed", type=int, default=42)
    bld.set_defaults(run=cmd_build)

    trn = commands.add_parser("train", help="생성된 데이터셋으로 best.pt(또는 yolo26s.pt) 기반 파인튜닝")
    trn.add_argument("--dataset", default=DEFAULT_DATASET, help="학습 데이터셋 폴더명 (기본: PCB_REAL_FT)")
    trn.add_argument("--weights", default=str(ROOT / "runs" / "pcb" / "HRIPCB" / "finetune" / "weights" / "best.pt"),
                     help="초기 가중치 경로 또는 yolo26n.pt/yolo26s.pt (기본: 기존 HRIPCB best.pt)")
    trn.add_argument("--stage", choices=["finetune", "improved"], default="finetune",
                     help="대시보드 등록 단계 이름 (기본: finetune)")
    trn.add_argument("--epochs", type=int, default=40)
    trn.add_argument("--imgsz", type=int, default=960)
    trn.add_argument("--batch", type=int, default=8)
    trn.add_argument("--patience", type=int, default=15)
    trn.add_argument("--lr0", type=float, default=0.0005)
    trn.add_argument("--freeze", type=int, default=0, help="앞쪽 레이어 동결 개수 (소규모 실촬영 파인튜닝 시 10 권장)")
    trn.add_argument("--multi-scale", action="store_true", help="다중 해상도 학습 활성화")
    trn.add_argument("--workers", type=int, default=0, help="DataLoader 워커 수 (Colab/Linux GPU는 2~4 권장)")
    trn.add_argument("--name", default="real_ft_960")
    trn.add_argument("--no-eval-after", action="store_true", help="학습 후 자동 OK/NG 분리도 평가 생략")
    trn.set_defaults(run=cmd_train)

    evl = commands.add_parser("eval-real", help="실촬영/시뮬레이션 OK·NG 분리도 평가 및 최적 conf 추천")
    evl.add_argument("--dataset", default=DEFAULT_DATASET)
    evl.add_argument("--source", default="val",
                     help="평가 대상: val(기본), captures(manifest 직접 평가), 또는 OK/NG 하위 폴더 경로")
    evl.add_argument("--captures", default=str(CAPTURES_DIR), help="source=captures일 때 사용할 촬영 폴더")
    evl.add_argument("--weights", required=True, help="평가할 best.pt 경로")
    evl.add_argument("--baseline", default=None, help="비교할 기존 best.pt 경로 (Before vs After 출력)")
    evl.add_argument("--imgsz", type=int, default=960)
    evl.add_argument("--locate-board", action="store_true", help="전체 카메라 프레임에서 보드를 자동 크롭한 뒤 평가")
    evl.add_argument("--out", default=None, help="JSON 리포트 저장 경로")
    evl.set_defaults(run=cmd_eval_real)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
