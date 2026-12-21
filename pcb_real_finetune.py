"""Collect D435i real board crops, auto-label NG boards via homography, and fine-tune YOLO.

Workflow on the real camera PC:
  1. Capture OK and NG boards (5-10 shots per board, varied positions/angles):
       python pcb_real_finetune.py capture --board OK-03 --tag coated
       python pcb_real_finetune.py capture --board 08_mouse_bite_09 --tag matte
  2. Auto-map HRIPCB labels onto NG crops and build the combined dataset (PCB_REAL_FT):
       python pcb_real_finetune.py build --hripcb ~/final_base_yolo/yolo_0918/HRIPCB
  3. Fine-tune from the current best.pt and evaluate real OK/NG separation:
       python pcb_real_finetune.py train --epochs 40 --batch 8
"""
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import argparse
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
DEFAULT_DATASET = "PCB_REAL_FT"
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
                  real_repeat=5, val_ratio=0.2, min_inliers=15, val_mode="real", seed=42, root=ROOT):
    """Auto-label real captures and assemble a YOLO dataset combining HRIPCB + real captures."""
    import numpy as np
    from PIL import Image
    import yaml

    hripcb = Path(hripcb_dir).expanduser().resolve()
    if not (hripcb / "data.yaml").is_file():
        raise FileNotFoundError(f"HRIPCB data.yaml을 찾지 못했습니다: {hripcb / 'data.yaml'}")
    captures_dir = Path(captures_dir).resolve()
    records = read_manifest(captures_dir)
    if not records:
        raise ValueError(f"촬영된 실촬영 기록이 없습니다: {manifest_path(captures_dir)}")

    out_dir = Path(root).resolve() / output_name
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    preview_dir = out_dir / "previews"
    preview_dir.mkdir(parents=True, exist_ok=True)

    # Cache loaded HRIPCB source images & labels
    src_cache = {}
    mapped_samples = []
    skipped = []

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
                rgb = np.array(Image.open(s_img).convert("RGB"))
                boxes = read_labels(s_lbl, len(HRIPCB_NAMES))
                src_cache[stem] = (rgb, boxes)
        cached = src_cache[stem]
        if cached is None:
            skipped.append({"file": rec["file"], "reason": f"hripcb_not_found:{stem}"})
            continue
        src_rgb, src_boxes = cached
        dst_rgb = np.array(Image.open(img_path).convert("RGB"))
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

    if not mapped_samples:
        raise ValueError(f"유효하게 매핑된 실촬영 샘플이 0장입니다. 스킵 사유: {skipped[:5]}")

    real_train, real_val = split_real_samples(mapped_samples, val_ratio=val_ratio, seed=seed)

    # 1. Add base HRIPCB train images/labels
    hripcb_train_count = 0
    for img_path in sorted((hripcb / "images" / "train").rglob("*")):
        if img_path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        lbl_path = hripcb / "labels" / "train" / img_path.relative_to(hripcb / "images" / "train").with_suffix(".txt")
        if not lbl_path.is_file():
            continue
        _link_or_copy(img_path, out_dir / "images" / "train" / f"hri_{img_path.name}")
        _link_or_copy(lbl_path, out_dir / "labels" / "train" / f"hri_{img_path.stem}.txt")
        hripcb_train_count += 1

    # 2. Add real train samples (oversampled by real_repeat)
    for idx, sample in enumerate(real_train):
        label_text = format_yolo_labels(sample["boxes"])
        base = f"real_{idx:04d}_{Path(sample['file']).stem}"
        for rep in range(max(1, int(real_repeat))):
            stem = f"{base}_r{rep}" if real_repeat > 1 else base
            _link_or_copy(sample["image_path"], out_dir / "images" / "train" / f"{stem}{sample['image_path'].suffix}")
            (out_dir / "labels" / "train" / f"{stem}.txt").write_text(label_text, encoding="utf-8")

    # 3. Populate val split
    use_real_val = len(real_val) > 0
    for idx, sample in enumerate(real_val):
        stem = f"real_val_{idx:04d}_{Path(sample['file']).stem}"
        _link_or_copy(sample["image_path"], out_dir / "images" / "val" / f"{stem}{sample['image_path'].suffix}")
        (out_dir / "labels" / "val" / f"{stem}.txt").write_text(format_yolo_labels(sample["boxes"]), encoding="utf-8")

    if val_mode == "mixed" or not use_real_val:
        for img_path in sorted((hripcb / "images" / "val").rglob("*")):
            if img_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            lbl_path = hripcb / "labels" / "val" / img_path.relative_to(hripcb / "images" / "val").with_suffix(".txt")
            if not lbl_path.is_file():
                continue
            _link_or_copy(img_path, out_dir / "images" / "val" / f"hri_{img_path.name}")
            _link_or_copy(lbl_path, out_dir / "labels" / "val" / f"hri_{img_path.stem}.txt")

    # 4. Populate test split from HRIPCB test so audit_dataset() and dashboard evaluation work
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
    (out_dir / "data.yaml").write_text(yaml.safe_dump(spec, allow_unicode=True, sort_keys=False), encoding="utf-8")

    report = {
        "dataset": output_name,
        "hripcb_dir": str(hripcb),
        "hripcb_train": hripcb_train_count,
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


def cmd_build(args):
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
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nNG 라벨 정합 미리보기 폴더: {report['previews_dir']}")
    print("미리보기 이미지에서 초록 박스가 실제 결함 위치에 맞는지 확인한 뒤 train을 실행하세요.")


def cmd_train(args):
    """Fine-tune YOLO on the built dataset and register weights for the dashboard/line."""
    import torch
    from ultralytics import YOLO
    from pcb_utils import SEED, audit_dataset, prepare_data_yaml, remember_weights, select_dataset
    import pcb_utils

    select_dataset(args.dataset)
    audit = audit_dataset()
    print("데이터셋 검증:", json.dumps(audit, ensure_ascii=False))

    weights = Path(args.weights).expanduser().resolve()
    if not weights.is_file():
        raise FileNotFoundError(f"초기 가중치를 찾지 못했습니다: {weights}")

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
        "device": 0 if torch.cuda.is_available() else "cpu",
        "workers": 0,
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
    model = YOLO(str(weights))
    model.train(**settings)
    best = remember_weights(model.trainer.best, "finetune")
    print(f"\n학습 완료 · 등록된 가중치: {best}")
    print(f"대시보드(/) 및 /line 모델 목록에서 '{args.dataset} · finetune' 을 선택해 테스트하세요.")


def cmd_eval_real(args):
    """Evaluate a trained model on real OK/NG validation crops and suggest a conf threshold."""
    from PIL import Image
    import torch
    from ultralytics import YOLO
    from pcb_line_vision import RAW_CONF, fuse

    out_dir = ROOT / args.dataset
    val_imgs = sorted(p for p in (out_dir / "images" / "val").glob("real_val_*") if p.suffix.lower() in IMAGE_SUFFIXES)
    if not val_imgs:
        raise SystemExit(f"실촬영 val 이미지가 없습니다: {out_dir / 'images' / 'val'}")

    weights = Path(args.weights).expanduser().resolve()
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    scores = {"OK": [], "NG": []}
    for img_path in val_imgs:
        lbl_path = out_dir / "labels" / "val" / f"{img_path.stem}.txt"
        truth = "NG" if (lbl_path.is_file() and lbl_path.read_text(encoding="utf-8").strip()) else "OK"
        result = model.predict(Image.open(img_path).convert("RGB"), conf=RAW_CONF, imgsz=args.imgsz,
                               device=device, verbose=False, save=False)[0]
        boxes = [{"class_id": int(b.cls[0].item()), "confidence": float(b.conf[0].item()),
                  "xyxy": [float(v) for v in b.xyxy[0].tolist()]} for b in result.boxes]
        top_conf = max((b["confidence"] for b in fuse([boxes])), default=0.0)
        scores[truth].append((img_path.name, top_conf))

    print(f"실촬영 Val 평가 ({len(scores['OK'])} OK, {len(scores['NG'])} NG) · imgsz={args.imgsz}")
    for conf in (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50):
        ok_pass = sum(s < conf for _, s in scores["OK"])
        ng_catch = sum(s >= conf for _, s in scores["NG"])
        print(f"  conf={conf:.2f} -> OK 통과 {ok_pass}/{len(scores['OK'])}, NG 검출 {ng_catch}/{len(scores['NG'])}")
    if scores["OK"]:
        worst_ok = max(scores["OK"], key=lambda x: x[1])
        print(f"  OK 중 최고 오탐 점수: {worst_ok[1]:.3f} ({worst_ok[0]})")
    if scores["NG"]:
        worst_ng = min(scores["NG"], key=lambda x: x[1])
        print(f"  NG 중 최저 검출 점수: {worst_ng[1]:.3f} ({worst_ng[0]})")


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

    bld = commands.add_parser("build", help="실촬영 NG 자동 라벨링 + HRIPCB 혼합 데이터셋 생성")
    bld.add_argument("--hripcb", default=str(ROOT / "HRIPCB"), help="전체 HRIPCB 데이터셋 경로")
    bld.add_argument("--captures", default=str(CAPTURES_DIR), help="촬영본 저장 폴더")
    bld.add_argument("--dataset", default=DEFAULT_DATASET, help="생성할 데이터셋 폴더명 (기본: PCB_REAL_FT)")
    bld.add_argument("--real-repeat", type=int, default=5, help="학습셋에서 실촬영 샘플 반복 배수 (기본: 5)")
    bld.add_argument("--val-ratio", type=float, default=0.2, help="실촬영 검증셋 비율 (기본: 0.2)")
    bld.add_argument("--min-inliers", type=int, default=15, help="Homography 최소 인라이어 수 (기본: 15)")
    bld.add_argument("--val-mode", choices=["real", "mixed"], default="real",
                     help="val 구성: real=실촬영 중심(추천), mixed=실촬영+HRIPCB val")
    bld.add_argument("--seed", type=int, default=42)
    bld.set_defaults(run=cmd_build)

    trn = commands.add_parser("train", help="생성된 데이터셋으로 best.pt 기반 파인튜닝")
    trn.add_argument("--dataset", default=DEFAULT_DATASET, help="학습 데이터셋 폴더명 (기본: PCB_REAL_FT)")
    trn.add_argument("--weights", default=str(ROOT / "runs" / "pcb" / "HRIPCB" / "finetune" / "weights" / "best.pt"),
                     help="초기 가중치 경로 (기본: 기존 HRIPCB best.pt)")
    trn.add_argument("--epochs", type=int, default=40)
    trn.add_argument("--imgsz", type=int, default=960)
    trn.add_argument("--batch", type=int, default=8)
    trn.add_argument("--patience", type=int, default=15)
    trn.add_argument("--lr0", type=float, default=0.0005)
    trn.add_argument("--name", default="real_ft_960")
    trn.set_defaults(run=cmd_train)

    evl = commands.add_parser("eval-real", help="실촬영 val 이미지에서 OK/NG 임계값별 분리도 확인")
    evl.add_argument("--dataset", default=DEFAULT_DATASET)
    evl.add_argument("--weights", required=True, help="평가할 best.pt 경로")
    evl.add_argument("--imgsz", type=int, default=960)
    evl.set_defaults(run=cmd_eval_real)

    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
