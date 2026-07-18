from pathlib import Path

class OCRAgent:
    """
    OCR utility to perform text extraction from images or scanned PDF pages.
    """

    def __init__(self, language: str = "eng"):
        self.language = language

    def extract_text(self, image_path: Path) -> str:
        """
        Run OCR on the given image/scanned document to extract text.
        """
        return ""
