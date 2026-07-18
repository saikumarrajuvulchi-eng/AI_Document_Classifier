from abc import ABC, abstractmethod
from typing import Dict, Any

class BaseClassifier(ABC):
    """
    Abstract Base Class for Document Classifiers.
    All classification backends should inherit from this class.
    """

    @abstractmethod
    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classifies the given document text.

        Args:
            text (str): Extracted text content of the document.

        Returns:
            Dict[str, Any]: Classification results, typically containing 
                            'category', 'confidence', and other metadata.
        """
        pass
