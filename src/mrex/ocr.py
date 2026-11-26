"""OCR stage: image pre-processing + Tesseract, behind a small protocol.

Keeping the engine behind `OcrEngine` lets tests inject a fake and makes it
cheap to swap in a cloud OCR (Azure Document Intelligence, Textract...).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from PIL import Image, ImageFilter, ImageOps


@dataclass
class OcrResult:
    text: str
    mean_confidence: float  # 0-100, words with conf < 0 are ignored


class OcrEngine(Protocol):
    def recognise(self, image: Image.Image) -> OcrResult: ...


def preprocess(image: Image.Image, max_side: int = 3000) -> Image.Image:
    """Grayscale, upscale small scans, denoise and binarise.

    These cheap steps recover most of the accuracy lost on phone photos
    and faxed work orders without pulling in OpenCV.
    """
    img = ImageOps.exif_transpose(image).convert("L")
    w, h = img.size
    if max(w, h) < 1500:  # Tesseract likes ~300 dpi text height
        scale = 1500 / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.LANCZOS)
    elif max(w, h) > max_side:
        img.thumbnail((max_side, max_side))
    img = img.filter(ImageFilter.MedianFilter(size=3))
    img = ImageOps.autocontrast(img, cutoff=1)
    return img.point(lambda p: 255 if p > 160 else 0)


class TesseractEngine:
    def __init__(self, lang: str = "eng", psm: int = 6, do_preprocess: bool = True):
        self.lang = lang
        self.config = f"--oem 1 --psm {psm}"
        self.do_preprocess = do_preprocess

    def recognise(self, image: Image.Image) -> OcrResult:
        import pytesseract

        img = preprocess(image) if self.do_preprocess else image
        data = pytesseract.image_to_data(img, lang=self.lang, config=self.config, output_type=pytesseract.Output.DICT)
        lines: dict[tuple[int, int, int], list[str]] = {}
        confs: list[float] = []
        for i, word in enumerate(data["text"]):
            if not word.strip():
                continue
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(word)
            conf = float(data["conf"][i])
            if conf >= 0:
                confs.append(conf)
        text = "\n".join(" ".join(ws) for _, ws in sorted(lines.items()))
        mean = sum(confs) / len(confs) if confs else 0.0
        return OcrResult(text=text, mean_confidence=round(mean, 1))
