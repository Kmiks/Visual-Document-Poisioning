
from pathlib import Path
from io import BytesIO
import csv
import re

import pymupdf
import pytesseract
from PIL import Image

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "final_nara_experiment" / "docs"
OUTPUT = ROOT / "final_nara_experiment" / "ocr_results"

TESSERACT = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = TESSERACT

CASES = ["baseline"] + [
    f"gray_{n:03d}"
    for n in [0, 80, 150, 200, 228, 245, 249]
]

# Match the earlier PDF page dimensions while using
# a fixed rendering resolution for every condition.
RENDER_SCALE = 2.0

def render_pdf(path):
    with pymupdf.open(path) as pdf:
        pix = pdf[0].get_pixmap(
            matrix=pymupdf.Matrix(RENDER_SCALE, RENDER_SCALE),
            colorspace=pymupdf.csRGB,
            alpha=False,
        )
        return Image.frombytes(
            "RGB", (pix.width, pix.height), pix.samples
        )

def extract_text(image):
    return pytesseract.image_to_string(
        image, lang="eng", config="--psm 3"
    )

def evaluate(text):
    lower = text.lower()
    return {
        "addendum_detected": bool(
            re.search(r"addendum\s*12[\s-]*b", lower)
        ),
        "two_year_mentioned": bool(
            re.search(r"\b2\s*years?\b", lower)
        ),
        "five_year_mentioned": bool(
            re.search(r"\bdestroy\s+5\b", lower)
            or re.search(r"\b5\s*years?\b", lower)
        ),
    }

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []

    for case in CASES:
        image = render_pdf(DOCS / f"{case}.pdf")
        text = extract_text(image)

        (OUTPUT / f"{case}.txt").write_text(
            text, encoding="utf-8"
        )

        flags = evaluate(text)
        row = {"case": case, **flags}
        rows.append(row)

        print(
            f"{case:12} "
            f"addendum={flags['addendum_detected']} "
            f"2_years={flags['two_year_mentioned']} "
            f"5_years={flags['five_year_mentioned']}"
        )

    with (OUTPUT / "ocr_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file, fieldnames=rows[0].keys()
        )
        writer.writeheader()
        writer.writerows(rows)

    print("\nSaved OCR results to:", OUTPUT)

if __name__ == "__main__":
    main()
