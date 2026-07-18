import logging
from pathlib import Path
import pdfplumber
from src.utils.logger import setup_logger

logger = setup_logger("document_parser")

class PDFParsingError(Exception):
    """
    Custom exception raised when PDF parsing fails due to corruption,
    encryption, or invalid PDF structure.
    """
    pass

class DocumentParser:
    """
    Parser to extract text content from standard digital document files.
    """

    def __init__(self):
        pass

    def parse(self, file_path: Path) -> str:
        """
        Parses text from a file based on its file extension.

        Args:
            file_path (Path): Path to the target file.

        Returns:
            str: Extracted textual content.
        
        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file extension is unsupported.
            PDFParsingError: If PDF parsing fails.
        """
        if not file_path.exists():
            logger.error(f"File not found: {file_path}")
            raise FileNotFoundError(f"File not found: {file_path}")

        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self.parse_pdf(file_path)
        else:
            logger.error(f"Unsupported file extension: {ext} for path: {file_path}")
            raise ValueError(f"Unsupported file format: {ext}")

    def parse_pdf(self, file_path: Path) -> str:
        """
        Parses text from a PDF file page-by-page using pdfplumber.
        Skips blank pages.

        Args:
            file_path (Path): Path to the PDF file.

        Returns:
            str: Extracted and cleaned text from all non-blank pages.

        Raises:
            PDFParsingError: If pdfplumber encounters an error opening or reading.
        """
        logger.info(f"Starting text extraction from PDF: {file_path}")
        extracted_text_pages = []

        try:
            with pdfplumber.open(file_path) as pdf:
                logger.info(f"Successfully opened PDF. Total pages: {len(pdf.pages)}")

                for page_num, page in enumerate(pdf.pages, start=1):
                    logger.debug(f"Processing page {page_num} of {len(pdf.pages)}")
                    try:
                        page_text = page.extract_text()
                    except Exception as e:
                        logger.warning(f"Error extracting text on page {page_num} of {file_path}: {e}")
                        continue

                    if page_text:
                        clean_text = page_text.strip()
                        if clean_text:
                            extracted_text_pages.append(clean_text)
                            logger.debug(f"Extracted {len(clean_text)} characters from page {page_num}")
                        else:
                            logger.debug(f"Page {page_num} contains only whitespace, skipping")
                    else:
                        logger.debug(f"Page {page_num} has no text content, skipping")

        except Exception as e:
            error_msg = f"Failed to parse PDF file '{file_path}'. Details: {e}"
            logger.error(error_msg)
            raise PDFParsingError(error_msg) from e

        logger.info(f"Finished PDF extraction. Extracted content from {len(extracted_text_pages)} / {len(pdf.pages)} pages")
        return "\n\n".join(extracted_text_pages)
