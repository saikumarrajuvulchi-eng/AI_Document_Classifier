import pytest
from pathlib import Path
from src.classifier.service import DocumentPredictionService, PredictionServiceError

def test_service_predict_success():
    """Verify that DocumentPredictionService successfully processes a valid PDF and returns expected fields."""
    service = DocumentPredictionService()
    pdf_path = Path("tests/sample.pdf")
    
    assert pdf_path.exists()
    result = service.predict(pdf_path)
    
    assert isinstance(result, dict)
    assert "category" in result
    assert "confidence" in result
    assert "processing_time" in result
    assert isinstance(result["category"], str)
    assert isinstance(result["confidence"], float)
    assert isinstance(result["processing_time"], float)
    assert result["processing_time"] > 0.0

def test_service_predict_nonexistent():
    """Verify that a nonexistent file raises a PredictionServiceError."""
    service = DocumentPredictionService()
    nonexistent = Path("nonexistent_file_path.pdf")
    
    with pytest.raises(PredictionServiceError) as excinfo:
        service.predict(nonexistent)
    assert "File not found" in str(excinfo.value)

def test_service_predict_unsupported_format(tmp_path):
    """Verify that an unsupported extension raises a PredictionServiceError."""
    service = DocumentPredictionService()
    temp_txt = tmp_path / "test.txt"
    temp_txt.write_text("dummy text")
    
    with pytest.raises(PredictionServiceError) as excinfo:
        service.predict(temp_txt)
    assert "Validation error" in str(excinfo.value)

def test_service_predict_empty_pdf(tmp_path):
    """Verify that parsing an empty PDF file raises a PredictionServiceError."""
    service = DocumentPredictionService()
    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    
    with pytest.raises(PredictionServiceError) as excinfo:
        service.predict(empty_pdf)
    assert "Validation error" in str(excinfo.value)

def test_service_predict_corrupted_pdf(tmp_path):
    """Verify that parsing a corrupted PDF file raises a PredictionServiceError."""
    service = DocumentPredictionService()
    corrupted_pdf = tmp_path / "corrupted.pdf"
    corrupted_pdf.write_text("This is not a PDF")
    
    with pytest.raises(PredictionServiceError) as excinfo:
        service.predict(corrupted_pdf)
    assert "Validation error" in str(excinfo.value)
