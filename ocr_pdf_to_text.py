#!/usr/bin/env python3
"""
OCR PDF (non‑sélectionnable) -> .txt (Windows-friendly)
Ajouts : --tesseract_cmd et --tessdata_dir pour pointer explicitement Tesseract.
"""
import argparse
import os
import sys
from pathlib import Path
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

import cv2
import numpy as np
import pytesseract
from pdf2image import convert_from_path
from tqdm import tqdm

def auto_binarize(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    gray = cv2.bilateralFilter(gray, d=9, sigmaColor=75, sigmaSpace=75)
    thr = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 35, 15)
    return thr

def deskew(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1]
    if np.mean(bin_img) > 127:
        bin_img = 255 - bin_img
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dil = cv2.dilate(bin_img, kernel, iterations=1)
    coords = np.column_stack(np.where(dil > 0))
    if coords.size == 0:
        return img
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.3:
        return img
    (h, w) = img.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated

def preprocess(img):
    try:
        img = deskew(img)
    except Exception:
        pass
    return auto_binarize(img)

def ocr_image(img, lang="fra", oem=1, psm=6, tessdata_dir=None):
    extra = f' --tessdata-dir "{tessdata_dir}"' if tessdata_dir else ""
    config = f'--oem {oem} --psm {psm} -l {lang}{extra}'
    return pytesseract.image_to_string(img, config=config)

def main():
    parser = argparse.ArgumentParser(description="OCR d’un PDF non sélectionnable vers un fichier .txt (Windows-friendly)")
    parser.add_argument("--pdf", required=True, help="Chemin du PDF d’entrée")
    parser.add_argument("--out", default=None, help="Chemin du .txt de sortie (défaut: même nom)")
    parser.add_argument("--dpi", type=int, default=350, help="Résolution de rendu (300‑400 recommandé)")
    parser.add_argument("--lang", default="fra", help="Lang Tesseract (ex: 'fra', 'eng', 'fra+eng')")
    parser.add_argument("--psm", type=int, default=6, help="Tesseract Page Segmentation Mode (par défaut 6)")
    parser.add_argument("--oem", type=int, default=1, help="Tesseract OCR Engine Mode (par défaut 1=LSTM)")
    parser.add_argument("--poppler_path", default=None, help="Chemin vers binaires Poppler (Windows)")
    parser.add_argument("--tesseract_cmd", default=None, help=r"Chemin vers tesseract.exe (ex: C:\Program Files\Tesseract-OCR\tesseract.exe)")
    parser.add_argument("--tessdata_dir", default=None, help=r"Chemin vers le dossier tessdata (ex: C:\Program Files\Tesseract-OCR\tessdata)")
    args = parser.parse_args()

    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        print(f"[ERREUR] PDF introuvable: {pdf_path}", file=sys.stderr); sys.exit(1)

    out_txt = Path(args.out) if args.out else pdf_path.with_suffix(".txt")

    # Tesseract explicit paths
    if args.tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = args.tesseract_cmd
    if args.tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = args.tessdata_dir  # utile aussi pour ocrmypdf si utilisé ailleurs

    # Convert PDF → images
    try:
        pages = convert_from_path(str(pdf_path), dpi=args.dpi, poppler_path=args.poppler_path or None)
    except Exception as e:
        print("[ERREUR] PDF->image impossible. Vérifiez Poppler (pdftoppm) et les permissions.", file=sys.stderr)
        print(e, file=sys.stderr); sys.exit(2)

    texts = []
    for i, pil_img in enumerate(pages, start=1):
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        proc = preprocess(img)
        page_text = ocr_image(proc, lang=args.lang, oem=args.oem, psm=args.psm, tessdata_dir=args.tessdata_dir)
        texts.append(f"\n\n===== PAGE {i} =====\n{page_text.strip()}\n")

    out_txt.write_text("".join(texts), encoding="utf-8")
    print(f"[OK] OCR terminé. Fichier texte écrit : {out_txt}")

if __name__ == "__main__":
    main()
