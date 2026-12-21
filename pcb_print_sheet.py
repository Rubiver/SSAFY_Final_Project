"""Printable A4 sheets of test boards for the real line: one page of defective, one of good boards.

  python pcb_print_sheet.py            # writes prints/pcb_print_sheets.pdf and a manifest

Each board is cut the same way as in the simulation (the crop in .pcb_lab/line/golden/index.json)
and printed as large as its cell allows. Print at 100 % (actual size) and check the 50 mm bar.
The manifest records which dataset image each printed board came from, so camera photos of the
prints can later be matched with the dataset labels.
"""
from pathlib import Path
import argparse
import io
import json

from PIL import Image

ROOT = Path(__file__).resolve().parent
GOLDEN = ROOT / ".pcb_lab" / "line" / "golden"
TEST = ROOT / "HRIPCB" / "images" / "test"

# Every class once, mouse_bite and spur (the smallest defects) twice: 8 boards over 6 classes.
DEFECTIVE = ["08_missing_hole_05", "08_mouse_bite_09", "08_mouse_bite_06", "05_open_circuit_08",
             "07_short_05", "06_spur_08", "07_spur_02", "07_spurious_copper_09"]
# The four boards of the defective page, plus four others with a wide enough shape to print large.
GOOD = ["05", "06", "07", "08", "01", "04", "09", "10"]

MM = 72 / 25.4                      # PDF points per millimetre
PAGE_W, PAGE_H = 210.0, 297.0       # A4
MARGIN, HEADER = 6.0, 10.0
COLUMNS, ROWS = 2, 4
PAD = 3.0                           # white border kept around each board after cutting
LABEL = 5.0                         # text line under each board
DPI = 600                           # embedded resolution at print size


def boards():
    index = json.loads((GOLDEN / "index.json").read_text(encoding="utf-8"))
    pages = []
    for truth, names in (("NG", DEFECTIVE), ("OK", GOOD)):
        page = []
        for number, name in enumerate(names, 1):
            board = name[:2]
            path = TEST / f"{name}.jpg" if truth == "NG" else GOLDEN / index[board]["file"]
            label = "_".join(name.split("_")[1:-1]) if truth == "NG" else f"board {board}"
            page.append({"id": f"{truth}-{number:02d}", "truth": truth, "class": label if truth == "NG" else None,
                         "board": board, "source": path.relative_to(ROOT).as_posix(),
                         "crop_px": index[board]["crop"], "text": label})
        pages.append((truth, page))
    return pages


def draw(pdf, truth, page):
    from reportlab.lib.utils import ImageReader
    cell_w = (PAGE_W - 2 * MARGIN) / COLUMNS
    cell_h = (PAGE_H - 2 * MARGIN - HEADER) / ROWS
    title = {"NG": "NG PCB (defective) x 8", "OK": "OK PCB (good) x 8"}[truth]
    pdf.setFont("Helvetica-Bold", 10)
    pdf.drawString(MARGIN * MM, (PAGE_H - MARGIN - 5) * MM, title)
    pdf.setFont("Helvetica", 7)
    pdf.drawString(MARGIN * MM, (PAGE_H - MARGIN - 8.5) * MM,
                   "Print at 100% (actual size, no 'fit to page'). The bar must measure 50 mm. Cut on the dashed lines.")
    bar_x, bar_y = PAGE_W - MARGIN - 50, PAGE_H - MARGIN - 6
    pdf.setLineWidth(0.6)
    pdf.line(bar_x * MM, bar_y * MM, (bar_x + 50) * MM, bar_y * MM)
    for tick in range(0, 51, 10):
        pdf.line((bar_x + tick) * MM, bar_y * MM, (bar_x + tick) * MM, (bar_y + (2 if tick % 50 == 0 else 1)) * MM)
    pdf.drawRightString((bar_x + 50) * MM, (bar_y - 3) * MM, "50 mm")
    for slot, item in enumerate(page):
        image = Image.open(ROOT / item["source"]).convert("RGB").crop(item["crop_px"])
        column, row = slot % COLUMNS, slot // COLUMNS
        left = MARGIN + column * cell_w
        top = PAGE_H - MARGIN - HEADER - row * cell_h
        room_w, room_h = cell_w - 2 * PAD - 2, cell_h - 2 * PAD - LABEL - 2
        scale = min(room_w / image.width, room_h / image.height)
        width, height = image.width * scale, image.height * scale
        x = left + (cell_w - width) / 2
        y = top - 1 - PAD - (room_h - height) / 2 - height        # bottom edge of the picture
        pixels = round(width / 25.4 * DPI)
        if pixels < image.width:
            image = image.resize((pixels, round(pixels * image.height / image.width)), Image.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, "JPEG", quality=95, subsampling=0)
        pdf.drawImage(ImageReader(io.BytesIO(buffer.getvalue())), x * MM, y * MM, width * MM, height * MM)
        # Cut line: board, label and a white border, in grey so it is never taken for the board.
        pdf.setStrokeGray(0.6)
        pdf.setDash(2, 2)
        pdf.setLineWidth(0.4)
        pdf.rect((x - PAD) * MM, (y - LABEL - PAD) * MM, (width + 2 * PAD) * MM, (height + LABEL + 2 * PAD) * MM)
        pdf.setDash()
        pdf.setStrokeGray(0)
        pdf.setFillGray(0.2)
        pdf.setFont("Helvetica-Bold", 7.5)
        pdf.drawString(x * MM, (y - 3.6) * MM, item["id"])
        pdf.setFont("Helvetica", 7)
        extra = f"{item['text']}   {width:.0f} x {height:.0f} mm"
        if truth == "NG":
            extra += f"   {Path(item['source']).stem}"
        pdf.drawString((x + 11) * MM, (y - 3.6) * MM, extra)
        pdf.setFillGray(0)
        item["print_mm"] = [round(width, 1), round(height, 1)]
    pdf.showPage()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "prints" / "pcb_print_sheets.pdf"))
    args = parser.parse_args()
    try:
        from reportlab.pdfgen import canvas
    except ImportError:
        raise SystemExit("reportlab이 필요합니다: pip install reportlab")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(out), pagesize=(PAGE_W * MM, PAGE_H * MM))
    pdf.setTitle("PCB test boards")
    pages = boards()
    for truth, page in pages:
        draw(pdf, truth, page)
    pdf.save()
    manifest = out.with_name("pcb_print_sheets.json")
    manifest.write_text(json.dumps([item for _, page in pages for item in page], ensure_ascii=False, indent=2),
                        encoding="utf-8")
    print(f"저장: {out}\n목록: {manifest}")


if __name__ == "__main__":
    main()
