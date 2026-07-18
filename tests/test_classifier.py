import pytest
from src.classifier.rules import RulesClassifier
from src.classifier.gemini import GeminiClassifier
from src.classifier.ml import MLClassifier

def test_rules_classifier_init():
    config = {"rules": {"keyword_mapping_path": "dummy.json"}}
    classifier = RulesClassifier(config)
    assert classifier.config == config
    assert classifier.classify("test text") == {}

def test_gemini_classifier_init():
    config = {"gemini": {"model_name": "gemini-2.5-flash"}}
    classifier = GeminiClassifier(config)
    assert classifier.config == config
    assert classifier.classify("test text") == {}

def test_ml_classifier_unready_init():
    """Verify that MLClassifier behaves gracefully when configuration paths point to non-existent model files."""
    config = {
        "classifier": {
            "ml": {
                "model_path": "nonexistent_model.joblib",
                "vectorizer_path": "nonexistent_vec.joblib"
            }
        }
    }
    classifier = MLClassifier(config)
    assert not classifier.is_ready()
    with pytest.raises(RuntimeError) as excinfo:
        classifier.classify("Some document text")
    assert "Classifier assets are not loaded" in str(excinfo.value)

def test_ml_classifier_ready():
    """Verify that MLClassifier loads successfully using defaults and classifies mock documents correctly."""
    # Using defaults (which point to models/classifier.joblib and models/vectorizer.joblib)
    classifier = MLClassifier()
    assert classifier.is_ready()
    
    # Test resume prediction
    result = classifier.classify("John Doe Resume, software developer skills: Python, Git, BS Computer Science")
    assert "category" in result
    assert "confidence" in result
    assert result["category"] == "Resume"
    assert isinstance(result["confidence"], float)

    # Test invoice prediction
    result_invoice = classifier.classify("INVOICE invoice billing amount due total bill client")
    assert result_invoice["category"] == "Invoice"
    assert result_invoice["confidence"] > 0.0

    # Test empty text prediction
    empty_result = classifier.classify("")
    assert empty_result["category"] == "Unknown"
    assert empty_result["confidence"] == 0.0
