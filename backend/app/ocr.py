"""OCR pipeline for scanned PDFs and images: OpenCV preprocessing, PaddleOCR with Tesseract fallback."""
from __future__ import annotations

from io import BytesIO
import logging
import os
from pathlib import Path
from .config import ENABLE_OCR, OCR_ENGINE

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".bmp", ".webp"}


def is_scanned_document(filename: str, blocks: list[dict] | None = None) -> bool:
    suffix = Path(filename).suffix.lower()
    if suffix in IMAGE_EXTENSIONS:
        return True
    if suffix == ".pdf":
        total_chars = sum(len((b.get("text") or "").strip()) for b in (blocks or []))
        return total_chars < 20
    return False


def preprocess_image_cv2(raw: bytes) -> bytes:
    """Apply OpenCV grayscale, denoising, and adaptive thresholding when cv2 is available."""
    try:
        import cv2
        import numpy as np

        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return raw
        denoised = cv2.medianBlur(img, 3)
        thresh = cv2.adaptiveThreshold(
            denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        ok, encoded = cv2.imencode(".png", thresh)
        return encoded.tobytes() if ok else raw
    except Exception:
        return raw


def run_paddleocr(image_bytes: bytes) -> tuple[str, float] | None:
    try:
        from paddleocr import PaddleOCR
        import numpy as np
        from PIL import Image

        img = np.array(Image.open(BytesIO(image_bytes)).convert("RGB"))
        ocr = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
        res = ocr.ocr(img, cls=True)
        lines: list[str] = []
        confs: list[float] = []
        for page in res or []:
            for entry in page or []:
                if len(entry) >= 2 and isinstance(entry[1], (list, tuple)):
                    txt, conf = entry[1][0], float(entry[1][1])
                    if txt:
                        lines.append(str(txt))
                        confs.append(conf)
        if not lines:
            return None
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.0
        return "\n".join(lines), avg_conf
    except Exception as exc:
        logger.debug("PaddleOCR unavailable (%s); trying Tesseract fallback.", exc)
        return None


def run_tesseract(image_bytes: bytes) -> tuple[str, float] | None:
    try:
        import pytesseract
        from PIL import Image

        img = Image.open(BytesIO(image_bytes))
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        words: list[str] = []
        confs: list[float] = []
        for txt, conf in zip(data.get("text", []), data.get("conf", [])):
            t = str(txt).strip()
            if t:
                words.append(t)
                try:
                    c = float(conf)
                    if c >= 0:
                        confs.append(c / 100.0)
                except Exception:
                    pass
        if not words:
            return None
        avg_conf = round(sum(confs) / len(confs), 3) if confs else 0.5
        return " ".join(words), avg_conf
    except Exception as exc:
        logger.debug("Tesseract OCR unavailable (%s).", exc)
        return None


def extract_with_ocr(
    filename: str,
    raw: bytes,
    engine: str | None = None,
    enabled: bool | None = None,
) -> list[dict]:
    """Run OCR with OpenCV preprocessing; returns structured blocks with ocr_confidence."""
    is_enabled = ENABLE_OCR if enabled is None else enabled
    if os.getenv("ENABLE_OCR", "").lower() == "true" and enabled is None:
        is_enabled = True
    if not is_enabled:
        return []

    processed = preprocess_image_cv2(raw)
    preferred = (engine or OCR_ENGINE).lower()

    result: tuple[str, float] | None = None
    if preferred == "paddleocr":
        result = run_paddleocr(processed) or run_tesseract(processed)
    else:
        result = run_tesseract(processed) or run_paddleocr(processed)

    if not result:
        return []
    text, confidence = result
    return [
        {
            "text": text,
            "kind": "ocr",
            "section_path": Path(filename).name,
            "page": 1,
            "ocr_confidence": confidence,
        }
    ]
