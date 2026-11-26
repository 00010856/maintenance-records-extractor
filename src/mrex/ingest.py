"""Turn an input file into a list of page images and/or native text.

Digital PDFs already contain a text layer, so OCR would only add noise:
we read the text layer first and fall back to rasterising + OCR when
a page has too little text (i.e. it is a scan).
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
MIN_NATIVE_CHARS = 40  # below this a PDF page is treated as a scan


@dataclass
class Page:
    number: int
    image: Image.Image | None = None
    native_text: str | None = None


@dataclass
class Document:
    path: Path
    sha256: str
    pages: list[Page] = field(default_factory=list)


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: str | Path, dpi: int = 300) -> Document:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    doc = Document(path=path, sha256=file_hash(path))
    suffix = path.suffix.lower()

    if suffix in IMAGE_SUFFIXES:
        doc.pages.append(Page(number=1, image=Image.open(path).convert("RGB")))
    elif suffix == ".pdf":
        doc.pages.extend(_load_pdf(path, dpi))
    elif suffix == ".txt":
        doc.pages.append(Page(number=1, native_text=path.read_text(encoding="utf-8")))
    else:
        raise ValueError(f"Unsupported file type: {suffix}")
    return doc


def _load_pdf(path: Path, dpi: int) -> list[Page]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages: list[Page] = []
    for i, pdf_page in enumerate(reader.pages, start=1):
        text = (pdf_page.extract_text() or "").strip()
        if len(text) >= MIN_NATIVE_CHARS:
            pages.append(Page(number=i, native_text=text))
        else:
            pages.append(Page(number=i, image=_rasterise(path, i, dpi)))
    return pages


def _rasterise(path: Path, page_no: int, dpi: int) -> Image.Image:
    if shutil.which("pdftoppm") is None:
        raise RuntimeError("Scanned PDF needs poppler-utils (pdftoppm) to be installed.")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "page"
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                str(dpi),
                "-f",
                str(page_no),
                "-l",
                str(page_no),
                "-png",
                "-singlefile",
                str(path),
                str(out),
            ],
            check=True,
            capture_output=True,
        )
        return Image.open(out.with_suffix(".png")).convert("RGB")
