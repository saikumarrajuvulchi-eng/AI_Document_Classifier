import pytest
from pathlib import Path
from src.document.ocr import OCRAgent

def test_ocr_agent_init():
    ocr = OCRAgent(language="eng")
    assert ocr.language == "eng"
    assert ocr.extract_text(Path("dummy.png")) == ""
