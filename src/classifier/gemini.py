from typing import Dict, Any
from src.classifier.base import BaseClassifier

class GeminiClassifier(BaseClassifier):
    """
    Document Classifier powered by Gemini API.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classify text using Gemini.
        """
        return {}
