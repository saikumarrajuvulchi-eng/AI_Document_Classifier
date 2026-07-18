import pytest
from pathlib import Path
from src.document.parser import DocumentParser, PDFParsingError

# A minimal valid 1-page PDF file containing "Hello World"
MINIMAL_PDF_BYTES = (
    b'%PDF-1.4\n'
    b'1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n'
    b'2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n'
    b'3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n'
    b'4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n'
    b'5 0 obj\n<< /Length 44 >>\nstream\nBT\n/F1 24 Tf\n100 700 Td\n(Hello World) Tj\nET\nendstream\nendobj\n'
    b'xref\n0 6\n0000000000 65535 f \n0000000009 00000 n \n0000000056 00000 n \n0000000111 00000 n \n0000000238 00000 n \n0000000309 00000 n \n'
    b'trailer\n<< /Size 6 /Root 1 0 R >>\n'
    b'startxref\n402\n%%EOF\n'
)

@pytest.fixture
def sample_pdf_path(tmp_path) -> Path:
    """Fixture to dynamically generate a clean sample PDF in a temp directory."""
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(MINIMAL_PDF_BYTES)
    return pdf_file

def test_parse_valid_pdf(sample_pdf_path):
    """Verifies that the DocumentParser successfully extracts text from a valid PDF."""
    parser = DocumentParser()
    extracted_text = parser.parse(sample_pdf_path)
    
    assert "Hello World" in extracted_text
    # Check that it's clean and doesn't raise unexpected errors
    assert isinstance(extracted_text, str)

def test_parse_nonexistent_file():
    """Verifies that FileNotFoundError is raised for non-existent files."""
    parser = DocumentParser()
    non_existent = Path("this_file_does_not_exist.pdf")
    
    with pytest.raises(FileNotFoundError):
        parser.parse(non_existent)

def test_parse_unsupported_format(tmp_path):
    """Verifies that ValueError is raised for unsupported extensions."""
    parser = DocumentParser()
    unsupported_file = tmp_path / "unsupported.xyz"
    unsupported_file.write_text("dummy content")
    
    with pytest.raises(ValueError) as excinfo:
        parser.parse(unsupported_file)
    assert "Unsupported file format" in str(excinfo.value)

def test_parse_corrupted_pdf(tmp_path):
    """Verifies that PDFParsingError is raised for corrupted/invalid PDF streams."""
    parser = DocumentParser()
    corrupted_file = tmp_path / "corrupted.pdf"
    corrupted_file.write_text("This is not a valid PDF content, it is just plain text")
    
    with pytest.raises(PDFParsingError):
        parser.parse(corrupted_file)

def test_parse_empty_pdf(tmp_path):
    """Verifies that parsing an empty PDF file raises a PDFParsingError."""
    parser = DocumentParser()
    empty_file = tmp_path / "empty.pdf"
    empty_file.write_bytes(b"")
    
    with pytest.raises(PDFParsingError):
        parser.parse(empty_file)
