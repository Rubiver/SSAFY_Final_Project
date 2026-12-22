"""Find which dataset photos a printed defect sheet was made from.

The sample sheets (e.g. PCB_defects_A4_7up_B.pdf) embed the dataset photos unchanged, one per
sample, in label order (B-01, B-02, ...); a closing answer page repeats them. Photos of one board
differ only where the defects are, so each embedded photo is compared with every dataset photo of
the same size and the one with the smallest strongest local difference wins.

  python pcb_find_source.py PCB_defects_A4_7up_B.pdf B-04 B-05 B-06
  python pcb_find_source.py PCB_defects_A4_7up_B.pdf            # every sample on the sheet
"""
import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MATCH = 10.0        # the same photo re-encoded differs by about 4 at most; another photo of the board by 20 or more


def sheet_images(pdf, folder):
    """The sheet's photos in label order: each embedded picture once, masks and repeats left out."""
    listing = subprocess.run(["pdfimages", "-list", str(pdf)], capture_output=True, text=True, check=True).stdout
    order, seen = [], set()
    for line in listing.splitlines()[2:]:
        cells = line.split()
        if len(cells) > 11 and cells[2] == "image" and cells[10] not in seen:
            seen.add(cells[10])
            order.append(int(cells[1]))
    subprocess.run(["pdfimages", "-j", "-png", str(pdf), str(folder / "img")], check=True)
    files = {int(re.search(r"-(\d+)\.", f.name)[1]): f for f in folder.glob("img-*")}
    return [files[number] for number in order]


def strongest_difference(a, b):
    return float(cv2.blur(np.abs(a - b), (15, 15)).max())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("labels", nargs="*", help="예: B-04 B-05 (없으면 시트의 모든 샘플)")
    parser.add_argument("--dataset", type=Path, default=ROOT / "HRIPCB", help="데이터셋 폴더 (기본 HRIPCB)")
    args = parser.parse_args()
    photos = sorted(p for p in args.dataset.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not photos:
        sys.exit(f"{args.dataset}에 사진이 없습니다. --dataset 으로 데이터셋 폴더를 지정하세요.")
    by_size = {}
    for photo in photos:
        image = cv2.imread(str(photo), cv2.IMREAD_GRAYSCALE)
        if image is not None:
            by_size.setdefault(image.shape, []).append(photo)
    print(f"데이터셋 사진 {len(photos)}장 ({args.dataset})")
    with tempfile.TemporaryDirectory() as folder:
        samples = sheet_images(args.pdf, Path(folder))
        prefix = re.search(r"_([A-Z])\.pdf$", args.pdf.name)
        wanted = args.labels or [f"{prefix[1] if prefix else 'S'}-{i:02d}" for i in range(1, len(samples) + 1)]
        for label in wanted:
            number = int(re.search(r"(\d+)$", label)[1])
            if not 1 <= number <= len(samples):
                print(f"{label}: 시트에는 샘플이 {len(samples)}개뿐입니다.")
                continue
            sample = cv2.imread(str(samples[number - 1]), cv2.IMREAD_GRAYSCALE).astype(float)
            same = by_size.get(sample.shape, [])
            if not same:
                print(f"{label}: 크기 {sample.shape[1]}x{sample.shape[0]}인 사진이 데이터셋에 없습니다 (train/val/test 전체가 있는지 확인).")
                continue
            ranked = sorted((strongest_difference(sample, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE).astype(float)), p)
                            for p in same)
            score, best = ranked[0]
            verdict = "일치" if score < MATCH else "일치하는 사진 없음 (가장 가까운 후보)"
            print(f"{label}: {best.relative_to(args.dataset)}  [{verdict}, 차이 {score:.1f}]")
            for other_score, other in ranked[1:3]:
                print(f"         다음 후보 {other.relative_to(args.dataset)} (차이 {other_score:.1f})")


if __name__ == "__main__":
    main()
