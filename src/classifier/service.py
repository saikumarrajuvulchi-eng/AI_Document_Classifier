import logging
import time
from pathlib import Path
from typing import Dict, Any

from src.document.parser import DocumentParser, PDFParsingError
from src.classifier.ml import MLClassifier
from src.utils.logger import setup_logger
from src.utils.helpers import load_config

logger = setup_logger("prediction_service")

class PredictionServiceError(Exception):
    """
    Custom exception raised when document classification pipeline fails.
    """
    pass

class DocumentPredictionService:
    """
    A service that wraps document ingestion, parsing, and classification
    into a single prediction pipeline.
    """

    def __init__(self, config_path: Path = None):
        """
        Initializes the service with config, parser, and ML classifier.
        """
        project_root = Path(__file__).resolve().parent.parent.parent
        self.config_path = config_path or project_root / "config" / "config.yaml"
        if not self.config_path.is_absolute():
            self.config_path = project_root / self.config_path
            
        self.config = {}
        
        # Load configuration settings
        if self.config_path.exists():
            try:
                self.config = load_config(self.config_path)
            except Exception as e:
                logger.warning(f"Failed to load config from {self.config_path}: {e}. Operating with defaults.")
        else:
            logger.warning(f"Config file not found at {self.config_path}. Operating with defaults.")

        self.parser = DocumentParser()
        self.classifier = MLClassifier(self.config)

    def predict(self, file_path: Path) -> Dict[str, Any]:
        """
        Parses and classifies a document PDF file.

        Args:
            file_path (Path): Path to the target PDF file.

        Returns:
            Dict[str, Any]: A dictionary containing:
                - 'category' (str): Predicted category name.
                - 'confidence' (float): Confidence score (0.0 to 1.0).
                - 'processing_time' (float): Time taken in seconds.

        Raises:
            PredictionServiceError: Wrap-around exception for any step failure.
        """
        logger.info(f"Received classification prediction request for: {file_path}")
        start_time = time.perf_counter()

        try:
            # 1. Validate file path
            if not file_path.exists():
                raise FileNotFoundError(f"Target file does not exist: {file_path}")
            if not file_path.is_file():
                raise ValueError(f"Target path is not a file: {file_path}")

            # 2. Validate file extension
            if file_path.suffix.lower() != ".pdf":
                raise ValueError(f"Unsupported file format '{file_path.suffix}'. This pipeline only supports '.pdf' files.")

            # 3. Extract text content
            try:
                extracted_text = self.parser.parse(file_path)
            except PDFParsingError as e:
                raise ValueError(f"Document parsing failed: {e}") from e

            # 4. Check if extracted text is blank
            if not extracted_text.strip():
                raise ValueError("Parsed document yielded no textual content. Document is empty or image-only without OCR.")

            # 5. Classify the text content
            try:
                classification = self.classifier.classify(extracted_text)
            except RuntimeError as e:
                raise RuntimeError(f"Classification inference failed: {e}") from e

            # 6. Calculate execution benchmark
            processing_time = time.perf_counter() - start_time
            logger.info(f"Successfully processed prediction for '{file_path.name}' in {processing_time:.4f} seconds.")

            return {
                "category": classification["category"],
                "confidence": classification["confidence"],
                "processing_time": processing_time
            }

        except FileNotFoundError as e:
            logger.error(f"File not found error: {e}")
            raise PredictionServiceError(f"File not found: {e}") from e
        except ValueError as e:
            logger.error(f"Input validation error: {e}")
            raise PredictionServiceError(f"Validation error: {e}") from e
        except RuntimeError as e:
            logger.error(f"ML Pipeline runtime error: {e}")
            raise PredictionServiceError(f"Runtime error: {e}") from e
        except Exception as e:
            logger.error(f"Unexpected exception during prediction: {e}")
            raise PredictionServiceError(f"Unexpected system error: {e}") from e
