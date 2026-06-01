#!/usr/bin/env python3
"""OCR PDF (non-selectionnable) -> .txt"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from tqdm import tqdm

from utils import preprocess


def ocr_image(img, lang="fra", oem=1, psm=6, tessdata_dir=None):
    extra = f' --tessdata-dir "{tessdata_dir}"' if tessdata_dir else ""
    return pytesseract.image_to_string(img, config=f"--oem {oem} --psm {psm} -l {lang}{extra}")


def main():
    parser = argparse.ArgumentParser(description="OCR d'un PDF non selectionnable vers .txt")
    parser.add_argument("--pdf", required=True, help="Chemin du PDF d'entree")
    parser.add_argument("--out", default=None, help="Chemin du .txt de sortie (defaut: meme nom)")
    parser.add_argument("--dpi", type=int, default=350, help="Resolution de rendu (300-400 recommande)")
    parser.add_argument("--lang", default="fra", help="Lang Tesseract (ex: 'fra', 'eng', 'fra+eng')")
    parser.add_argument("--psm", type=int, default=6, help="Tesseract Page Segmentation Mode")
    parser.add_argument("--oem", type=int, default=1, help="Tesseract OCR Engine Mode (1=LSTM)")
    parser.add_argument("--poppler_path", default=None, help="Chemin vers binaires Poppler (Windows)")
    parser.add_argument("--tesseract_cmd", default=None, help=r"Chemin vers tesseract.exe")
    parser.add_argument("--tessdata_dir", default=None, help=r"Chemin vers le dossier tessdata")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"[ERREUR] PDF introuvable: {pdf_path}", file=sys.stderr)
        sys.exit(1)

    out_txt = Path(args.out) if args.out else pdf_path.with_suffix(".txt")

    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    if args.tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = args.tessdata_dir

    try:
        pages = convert_from_path(str(pdf_path), dpi=args.dpi, poppler_path=args.poppler_path)
    except Exception as e:
        print("[ERREUR] PDF->image impossible. Verifiez Poppler (pdftoppm).", file=sys.stderr)
        print(e, file=sys.stderr)
        sys.exit(2)

    texts = []
    for i, pil_img in tqdm(enumerate(pages, start=1), total=len(pages), desc="OCR"):
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        text = ocr_image(preprocess(img), lang=args.lang, oem=args.oem, psm=args.psm,
                         tessdata_dir=args.tessdata_dir)
        texts.append(f"\n\n===== PAGE {i} =====\n{text.strip()}\n")

    out_txt.write_text("".join(texts), encoding="utf-8")
    print(f"[OK] Fichier texte : {out_txt}")


if __name__ == "__main__":
    main()
