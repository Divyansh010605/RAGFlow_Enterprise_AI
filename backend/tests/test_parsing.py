from app.parsing import parse_document
from app.rag import chunk_blocks


def test_chunk_blocks_keeps_tables_whole_and_preserves_metadata():
    table_text = "| Region | Revenue |\n|---|---|\n" + "\n".join(f"| R{i} | {i*100} |" for i in range(60))
    blocks = [
        {"text": "Intro paragraph.", "kind": "paragraph", "section_path": "Overview", "page": 1},
        {"text": table_text, "kind": "table", "section_path": "Financials", "page": 2},
    ]
    out = chunk_blocks(blocks, size=200, overlap=20)
    assert len(out) == 2
    assert out[0]["metadata"]["section_path"] == "Overview"
    assert out[1]["metadata"]["kind"] == "table"
    assert out[1]["metadata"]["page"] == 2
    assert len(out[1]["text"]) > 200  # Table kept whole


def test_parse_document_docling_mock_and_legacy_fallback(monkeypatch):
    fake_blocks = [{"text": "Docling section text", "kind": "paragraph", "section_path": "Sec 1", "page": 1}]
    monkeypatch.setattr("app.parsing._parse_with_docling", lambda fn, raw: fake_blocks)
    res = parse_document("report.pdf", b"%PDF-1.4 fake", enable_docling=True)
    assert res == fake_blocks

    # Fallback when Docling returns None
    monkeypatch.setattr("app.parsing._parse_with_docling", lambda fn, raw: None)
    txt_res = parse_document("notes.md", b"# Title\n\nBody text.", enable_docling=True)
    assert txt_res and "Body text." in txt_res[0]["text"]
