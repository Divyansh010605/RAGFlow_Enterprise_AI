from fastapi.testclient import TestClient
from app.main import app
from app.ocr import extract_with_ocr, is_scanned_document
from app.rag import chunk_blocks


def test_scanned_detection_and_ocr_fallback_chain(monkeypatch):
    assert is_scanned_document("scan.png") is True
    assert is_scanned_document("scan.pdf", []) is True
    assert is_scanned_document("digital.pdf", [{"text": "Plenty of extractable text here."}]) is False

    # PaddleOCR fails -> falls back to Tesseract and records ocr_confidence
    monkeypatch.setattr("app.ocr.run_paddleocr", lambda b: None)
    monkeypatch.setattr("app.ocr.run_tesseract", lambda b: ("Scanned invoice total $450", 0.91))
    blocks = extract_with_ocr("invoice.png", b"fake-png", enabled=True)
    assert len(blocks) == 1
    assert blocks[0]["ocr_confidence"] == 0.91
    chunks = chunk_blocks(blocks)
    assert chunks[0]["metadata"]["ocr_confidence"] == 0.91


def test_ocr_image_upload_queues_background_worker(monkeypatch):
    monkeypatch.setenv("ENABLE_OCR", "true")
    monkeypatch.setattr("app.ocr.run_paddleocr", lambda b: ("Background OCR text", 0.88))
    with TestClient(app) as client:
        tok = client.post(
            "/api/auth/register",
            json={"name": "OcrUser", "email": "ocr@example.com", "password": "password123"},
        ).json()["access_token"]
        res = client.post(
            "/api/documents/upload",
            files={"file": ("scan.png", b"fake-image-bytes", "image/png")},
            headers={"Authorization": f"Bearer {tok}"},
        )
        assert res.status_code == 200
        assert res.json()["status"] == "processing"
