import logging
from pathlib import Path
from typing import Dict, Any
import joblib
from src.classifier.base import BaseClassifier
from src.utils.logger import setup_logger

logger = setup_logger("ml_classifier")

class MLClassifier(BaseClassifier):
    """
    Document classifier powered by a locally-trained Multinomial Naive Bayes model
    and a TF-IDF text vectorizer.
    """

    def __init__(self, config: Dict[str, Any] = None):
        """
        Initializes the MLClassifier with configuration settings.
        
        Args:
            config (Dict[str, Any]): Application configuration settings.
        """
        self.config = config or {}
        
        # Load paths from config, fallback to default relative paths if not specified
        ml_config = self.config.get("classifier", {}).get("ml", {})
        project_root = Path(__file__).resolve().parent.parent.parent
        
        model_p = Path(ml_config.get("model_path", "models/classifier.joblib"))
        self.model_path = model_p if model_p.is_absolute() else project_root / model_p
        
        vec_p = Path(ml_config.get("vectorizer_path", "models/vectorizer.joblib"))
        self.vectorizer_path = vec_p if vec_p.is_absolute() else project_root / vec_p
        
        self.model = None
        self.vectorizer = None
        
        # Attempt to load model and vectorizer at initialization if they exist
        self._load_assets()

    def _load_assets(self) -> bool:
        """
        Attempts to load the model and vectorizer from disk.
        
        Returns:
            bool: True if loaded successfully, False otherwise.
        """
        if self.model_path.exists() and self.vectorizer_path.exists():
            try:
                logger.info(f"Loading classifier model from {self.model_path}")
                self.model = joblib.load(self.model_path)
                
                logger.info(f"Loading TF-IDF vectorizer from {self.vectorizer_path}")
                self.vectorizer = joblib.load(self.vectorizer_path)
                
                logger.info("ML Classifier assets loaded successfully.")
                return True
            except Exception as e:
                logger.error(f"Error loading ML Classifier assets: {e}")
                self.model = None
                self.vectorizer = None
                return False
        else:
            logger.warning(
                f"Model or vectorizer file not found at: {self.model_path} / {self.vectorizer_path}. "
                "The classifier is not ready for predictions. Please run the training script first."
            )
            return False

    def is_ready(self) -> bool:
        """
        Checks if the model and vectorizer assets are loaded and ready.
        """
        if self.model is None or self.vectorizer is None:
            # Try loading again in case they were generated post-initialization
            return self._load_assets()
        return True

    def classify(self, text: str) -> Dict[str, Any]:
        """
        Classifies the input text using the trained Naive Bayes pipeline.

        Args:
            text (str): Raw document text.

        Returns:
            Dict[str, Any]: Classification details including category and confidence score.

        Raises:
            RuntimeError: If the model or vectorizer assets are not loaded.
        """
        if not self.is_ready():
            error_msg = "Classifier assets are not loaded. Please train the model before running predictions."
            logger.error(error_msg)
            raise RuntimeError(error_msg)

        if not text.strip():
            logger.warning("Empty text passed to classifier. Returning default class.")
            return {"category": "Unknown", "confidence": 0.0}

        try:
            # Transform the input text using the loaded vectorizer
            features = self.vectorizer.transform([text])
            
            # Predict the class label
            prediction = self.model.predict(features)[0]
            
            # Compute probability score as confidence
            probabilities = self.model.predict_proba(features)[0]
            class_index = list(self.model.classes_).index(prediction)
            confidence = float(probabilities[class_index])
            
            logger.info(f"Successfully classified document. Category: {prediction}, Confidence: {confidence:.4f}")
            return {
                "category": str(prediction),
                "confidence": confidence
            }
        except Exception as e:
            error_msg = f"Failed to classify text. Reason: {e}"
            logger.error(error_msg)
            raise RuntimeError(error_msg) from e
