"""Convert raw data files into normalized Markdown documents."""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dotenv import load_dotenv

from config import DATA_DIR

load_dotenv()
PROCESSED_DIR = Path(DATA_DIR) / "processed"


def ingest_data(data_dir: str = DATA_DIR, output_dir: str | Path = PROCESSED_DIR) -> list[Path]:
    """Convert supported raw files in data/ into data/processed/*.md."""
    source_dir = Path(data_dir)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    for path in sorted(source_dir.iterdir()):
        if path.is_dir() or path.parent == target_dir:
            continue
        if path.suffix.lower() not in {".pdf", ".txt", ".md"}:
            continue
        markdown = _to_markdown(path)
        output_path = target_dir / f"{_slug(path.stem)}.md"
        output_path.write_text(markdown, encoding="utf-8")
        written.append(output_path)
    return written


def _to_markdown(path: Path) -> str:
    title = path.stem.replace("_", " ").replace("-", " ")
    if path.suffix.lower() == ".pdf":
        text = _extract_pdf_text(path)
    else:
        text = path.read_text(encoding="utf-8")
    text = _normalize_text(text)
    if not text:
        raise ValueError(f"No extractable text found in {path}")
    return f"# {title}\n\n_Source: {path.name}_\n\n{text}\n"


def _extract_pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append(f"## Page {index}\n\n{text.strip()}")
    extracted = "\n\n".join(pages)
    if extracted.strip():
        return extracted
    return _extract_pdf_ocr(path)


def _extract_pdf_ocr(path: Path) -> str:
    try:
        import fitz
        import pytesseract
        from pytesseract import TesseractNotFoundError
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            f"{path.name} has no extractable text layer. Install OCR dependencies: "
            "pip install pymupdf pytesseract pillow, and install the Tesseract OCR binary."
        ) from exc

    tesseract_cmd = os.getenv("TESSERACT_CMD", "").strip()
    if tesseract_cmd:
        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    tessdata_dir = os.getenv("TESSDATA_DIR", "").strip()
    if tessdata_dir:
        tessdata_path = Path(tessdata_dir).expanduser().resolve()
        os.environ["TESSDATA_PREFIX"] = str(tessdata_path)
        tessdata_config = f"--tessdata-dir {tessdata_path.as_posix()}"
    else:
        tessdata_config = ""
    try:
        languages = set(pytesseract.get_languages(config=tessdata_config))
    except TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR binary is not installed or not in PATH. "
            "Add TESSERACT_CMD to .env, for example: "
            r'TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe'
        ) from exc
    if "vie" not in languages:
        raise RuntimeError(
            "Tesseract is installed, but Vietnamese language data 'vie' is missing. "
            "Download vie.traineddata and set TESSDATA_DIR in .env."
        )

    document = fitz.open(str(path))
    pages = []
    for index, page in enumerate(document, start=1):
        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)
        try:
            text = pytesseract.image_to_string(image, lang="vie+eng", config=tessdata_config).strip()
        except TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract OCR binary is not installed or not in PATH. "
                "Install it, then add TESSERACT_CMD to .env, for example: "
                r'TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe'
            ) from exc
        if text:
            pages.append(f"## Page {index}\n\n{text}")
    return "\n\n".join(pages)


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _slug(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "_", value.strip())
    return slug.strip("_") or "document"


if __name__ == "__main__":
    outputs = ingest_data()
    print(f"Converted {len(outputs)} files to Markdown:")
    for output in outputs:
        print(f"  {output}")
