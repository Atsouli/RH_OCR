import os
import tempfile
from pathlib import Path

import streamlit as st

from utils import preprocess

try:
    import ocrmypdf
    HAS_OCRMYPDF = True
except Exception:
    ocrmypdf = None
    HAS_OCRMYPDF = False

try:
    import cv2
    import numpy as np
    import pytesseract
    from pdf2image import convert_from_path
    HAS_TESSERACT_STACK = True
except Exception:
    HAS_TESSERACT_STACK = False

LANGUAGES = {
    "Français": "fra",
    "English": "eng",
    "Deutsch": "deu",
    "Español": "spa",
    "Italiano": "ita",
    "Português": "por",
    "Nederlands": "nld",
    "Русский": "rus",
    "العربية": "ara",
    "中文(简体)": "chi_sim",
    "日本語": "jpn",
}

st.set_page_config(page_title="OCR PDF", page_icon="📝", layout="wide")
st.title("📝 OCR PDF → PDF sélectionnable / TXT")
st.markdown("Déposez vos **PDF non sélectionnables** (scans ou protégés) pour obtenir un PDF recherchable et/ou un fichier TXT.")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Paramètres OCR")

    selected_langs = st.multiselect(
        "Langues OCR",
        options=list(LANGUAGES.keys()),
        default=["Français"],
        help="Sélectionnez une ou plusieurs langues",
    )
    lang = "+".join(LANGUAGES[l] for l in selected_langs) if selected_langs else "fra"

    dpi = st.slider("DPI de rendu", min_value=200, max_value=500, value=350, step=50,
                    help="Résolution des images générées depuis le PDF")
    psm = st.selectbox("PSM (Page Segmentation Mode)", [3, 4, 6, 11, 12, 13], index=2,
                       help="6 = bloc de texte (par défaut)")
    oem = st.selectbox("OEM (OCR Engine Mode)", [0, 1, 2, 3], index=1,
                       help="1 = LSTM (recommandé)")

    st.divider()
    st.subheader("🖥️ Chemins Windows (optionnel)")
    poppler_path = st.text_input("Chemin Poppler", value="",
                                 help="Laisser vide si Poppler est dans le PATH")
    tesseract_cmd = st.text_input("Chemin tesseract.exe", value="",
                                  help=r"Ex: C:\Program Files\Tesseract-OCR\tesseract.exe")
    tessdata_dir = st.text_input("Dossier tessdata", value="",
                                 help=r"Ex: C:\Program Files\Tesseract-OCR\tessdata")

    st.divider()
    st.caption(f"OCRmyPDF : {'✅ disponible' if HAS_OCRMYPDF else '❌ non installé'}")
    st.caption(f"Tesseract stack : {'✅ disponible' if HAS_TESSERACT_STACK else '❌ non installé'}")


# ── Helpers ────────────────────────────────────────────────────────────────
def _tesseract_to_txt(pdf_path: Path, dpi: int, lang: str, psm: int, oem: int,
                      poppler_path: str | None, tesseract_cmd: str | None,
                      tessdata_dir: str | None) -> tuple[str, int]:
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir

    pages = convert_from_path(str(pdf_path), dpi=dpi, poppler_path=poppler_path or None)
    extra = f' --tessdata-dir "{tessdata_dir}"' if tessdata_dir else ""
    buf = []
    for i, pil_img in enumerate(pages, start=1):
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        text = pytesseract.image_to_string(preprocess(img), config=f"--oem {oem} --psm {psm} -l {lang}{extra}")
        buf.append(f"\n\n===== PAGE {i} =====\n{text.strip()}\n")
    return "".join(buf), len(pages)


def _run_ocrmypdf(pdf_path: Path, out_pdf_path: Path, lang: str, tessdata_dir: str | None):
    if tessdata_dir:
        os.environ["TESSDATA_PREFIX"] = tessdata_dir
    ocrmypdf.ocr(str(pdf_path), str(out_pdf_path), language=lang,
                 rotate_pages=True, deskew=True, optimize=2, force_ocr=True)


# ── Main ───────────────────────────────────────────────────────────────────
uploaded_files = st.file_uploader(
    "Déposez un ou plusieurs PDF", type=["pdf"], accept_multiple_files=True
)

if uploaded_files:
    if not HAS_OCRMYPDF and not HAS_TESSERACT_STACK:
        st.error("Aucun moteur OCR disponible. Installez **ocrmypdf** ou **pytesseract + pdf2image + opencv**.")
        st.stop()

    for up in uploaded_files:
        with st.container(border=True):
            st.subheader(f"📄 {up.name}")

            with tempfile.TemporaryDirectory() as td:
                td_path = Path(td)
                in_pdf = td_path / up.name
                in_pdf.write_bytes(up.getvalue())

                searchable_pdf_bytes = None
                txt_text = None
                page_count = None

                prog = st.progress(0, text="Préparation…")

                if HAS_OCRMYPDF:
                    prog.progress(10, text="Création du PDF sélectionnable (OCRmyPDF)…")
                    out_pdf = td_path / f"{in_pdf.stem}_ocr.pdf"
                    try:
                        _run_ocrmypdf(in_pdf, out_pdf, lang, tessdata_dir.strip() or None)
                        searchable_pdf_bytes = out_pdf.read_bytes()
                        prog.progress(55, text="PDF sélectionnable généré ✅")
                    except Exception as e:
                        st.warning(f"OCRmyPDF a échoué : {e}")

                if HAS_TESSERACT_STACK:
                    prog.progress(65, text="Extraction du texte (Tesseract)…")
                    try:
                        txt_text, page_count = _tesseract_to_txt(
                            in_pdf, dpi, lang, psm, oem,
                            poppler_path.strip() or None,
                            tesseract_cmd.strip() or None,
                            tessdata_dir.strip() or None,
                        )
                        prog.progress(95, text="Texte extrait ✅")
                    except Exception as e:
                        st.warning(f"Extraction TXT a échoué : {e}")

                prog.progress(100, text="Terminé ✅")

                # Stats
                if txt_text and page_count:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Pages", page_count)
                    c2.metric("Mots extraits", f"{len(txt_text.split()):,}")
                    c3.metric("Caractères", f"{len(txt_text):,}")

                # Downloads
                col1, col2 = st.columns(2)
                with col1:
                    if searchable_pdf_bytes:
                        st.download_button(
                            "⬇️ PDF sélectionnable",
                            data=searchable_pdf_bytes,
                            file_name=f"{in_pdf.stem}_ocr.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    else:
                        st.info("PDF sélectionnable non disponible (installez ocrmypdf).")
                with col2:
                    if txt_text:
                        st.download_button(
                            "⬇️ Fichier TXT",
                            data=txt_text.encode("utf-8"),
                            file_name=f"{in_pdf.stem}.txt",
                            mime="text/plain",
                            use_container_width=True,
                        )
                    else:
                        st.info("TXT non disponible (installez pytesseract/pdf2image/opencv).")

                # Text preview
                if txt_text:
                    with st.expander("👁️ Aperçu du texte extrait"):
                        preview = txt_text[:3000] + ("…" if len(txt_text) > 3000 else "")
                        st.text_area("Texte OCR", preview, height=300, label_visibility="collapsed")
