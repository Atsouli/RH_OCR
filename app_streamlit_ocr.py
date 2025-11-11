import streamlit as st
import io
import os
import tempfile
from pathlib import Path
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True



# Soft dependencies
try:
    import ocrmypdf  # for searchable PDF
    HAS_OCRMYPDF = True
except Exception:
    ocrmypdf = None
    HAS_OCRMYPDF = False

try:
    import pytesseract
    from pdf2image import convert_from_path
    import cv2
    import numpy as np
    HAS_TESSERACT_STACK = True
except Exception:
    HAS_TESSERACT_STACK = False

APP_TITLE = "OCR PDF → PDF recherchable / TXT"
st.set_page_config(page_title=APP_TITLE, page_icon="📝", layout="centered")
st.title("📝 OCR PDF → PDF sélectionnable / fichier TXT")

st.markdown("""
Déposez vos **PDF non sélectionnables** (scans ou protégés).  
L'application tentera de produire :
- un **PDF recherchable** (texte sélectionnable) si *OCRmyPDF* est disponible ;
- un **fichier TXT** extrait (via Tesseract + OpenCV si disponibles).
""")

with st.expander("⚙️ Options"):
    lang = st.text_input("Langues OCR (Tesseract / ocrmypdf)", value="fra", help="Ex: fra")
    dpi = st.slider("DPI de rendu (pdf2image)", min_value=200, max_value=500, value=350, step=50)
    psm = st.selectbox("PSM (Page Segmentation Mode)", [3,4,6,11,12,13], index=2, help="6 = bloc de texte (par défaut)")
    oem = st.selectbox("OEM (OCR Engine Mode)", [0,1,2,3], index=1, help="1 = LSTM (recommandé)")
    poppler_path = st.text_input("Chemin vers Poppler (Windows, optionnel)", value="", help="Laisser vide si Poppler est dans le PATH (pdftoppm)")
    tesseract_cmd = st.text_input("Chemin vers tesseract.exe (Windows, optionnel)", value="", help=r'Ex: C:\Program Files\Tesseract-OCR\tesseract.exe')
    tessdata_dir = st.text_input("Chemin vers le dossier tessdata (Windows, recommandé)", value=r'C:\Program Files\Tesseract-OCR\tessdata', help=r'Ex: C:\Program Files\Tesseract-OCR\tessdata')

st.markdown("---")
uploaded_files = st.file_uploader("Déposez un ou plusieurs PDF", type=["pdf"], accept_multiple_files=True)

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

def tesseract_pdf_to_txt(pdf_path: Path, dpi: int, lang: str, psm: int, oem: int, poppler_path: str | None, tesseract_cmd: str | None, tessdata_dir: str | None) -> str:
    """OCR (TXT) using pdf2image + pytesseract + OpenCV"""
    if tesseract_cmd:
        import pytesseract as _p
        _p.pytesseract.tesseract_cmd = tesseract_cmd
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir

    pages = convert_from_path(str(pdf_path), dpi=dpi, poppler_path=poppler_path or None)
    buf = []
    extra = f' --tessdata-dir "{tessdata_dir}"' if tessdata_dir else ""
    for i, pil_img in enumerate(pages, start=1):
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        proc = preprocess(img)
        cfg = f"--oem {oem} --psm {psm} -l {lang}{extra}"
        text = pytesseract.image_to_string(proc, config=cfg)
        buf.append(f"\\n\\n===== PAGE {i} =====\\n{text.strip()}\\n")
    return "".join(buf)

def run_ocrmypdf_to_pdf(pdf_path: Path, out_pdf_path: Path, lang: str, tessdata_dir: str | None):
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir
    ocrmypdf.ocr(str(pdf_path), str(out_pdf_path), language=lang, rotate_pages=True, deskew=True, optimize=2, force_ocr=True)

if uploaded_files:
    if not HAS_OCRMYPDF and not HAS_TESSERACT_STACK:
        st.error("Aucun moteur disponible. Installez **ocrmypdf** (recommandé) ou **pytesseract + pdf2image + OpenCV**.")
    for up in uploaded_files:
        st.write(f"### Fichier : `{up.name}`")
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            in_pdf = td / up.name
            in_pdf.write_bytes(up.getvalue())

            txt_content = None
            searchable_pdf_bytes = None

            prog = st.progress(0, text="Préparation…")

            # 1) Searchable PDF via ocrmypdf (si disponible)
            if HAS_OCRMYPDF:
                prog.progress(10, text="Création du PDF sélectionnable (OCRmyPDF)…")
                out_pdf = td / f"{in_pdf.stem}_ocr.pdf"
                try:
                    run_ocrmypdf_to_pdf(in_pdf, out_pdf, lang, tessdata_dir if tessdata_dir.strip() else None)
                    searchable_pdf_bytes = out_pdf.read_bytes()
                    prog.progress(55, text="PDF sélectionnable généré ✅")
                except Exception as e:
                    st.warning(f"OCRmyPDF a échoué : {e}")

            # 2) TXT via Tesseract stack (si disponible)
            if HAS_TESSERACT_STACK:
                try:
                    prog.progress(65, text="Extraction du texte (Tesseract)…")
                    text = tesseract_pdf_to_txt(
                        in_pdf, dpi, lang, psm, oem,
                        poppler_path if poppler_path.strip() else None,
                        tesseract_cmd if tesseract_cmd.strip() else None,
                        tessdata_dir if tessdata_dir.strip() else None
                    )
                    txt_content = text.encode("utf-8")
                    prog.progress(95, text="Texte extrait ✅")
                except Exception as e:
                    st.warning(f"Extraction TXT via Tesseract a échoué : {e}")

            prog.progress(100, text="Terminé")

            col1, col2 = st.columns(2)
            with col1:
                if searchable_pdf_bytes:
                    st.download_button(
                        label="⬇️ Télécharger le PDF sélectionnable",
                        data=searchable_pdf_bytes,
                        file_name=f"{Path(up.name).stem}_ocr.pdf",
                        mime="application/pdf"
                    )
                else:
                    st.info("PDF sélectionnable non disponible (installez ocrmypdf pour l'activer).")
            with col2:
                if txt_content:
                    st.download_button(
                        label="⬇️ Télécharger le TXT extrait",
                        data=txt_content,
                        file_name=f"{Path(up.name).stem}.txt",
                        mime="text/plain"
                    )
                else:
                    st.info("TXT non disponible (installez pytesseract/pdf2image/opencv).")

st.markdown("---")
st.caption("""
Dépendances : `ocrmypdf` (recommandé), `tesseract-ocr`, `pdf2image`, `opencv-python`, `numpy`.
Sous Windows : vous pouvez forcer les chemins vers **tesseract.exe** et **tessdata** dans les options.
""")
