from pathlib import Path

# pyrefly: ignore [missing-import]
from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_api_index():
    """Verify that GET / returns the correct project metadata and status."""
    response = client.get("/")
    assert response.status_code == 200

    data = response.json()
    assert data["project"] == "AI Document Classifier"
    assert data["version"] == "1.0.0"
    assert data["status"] == "running"


def test_api_health():
    """Verify that GET /health returns health metrics, model state, and uptime."""
    response = client.get("/health")
    assert response.status_code == 200

    data = response.json()

    assert "status" in data
    assert "model_loaded" in data
    assert "uptime_seconds" in data

    assert data["model_loaded"] is True
    assert isinstance(data["uptime_seconds"], (int, float))


def test_api_predict_success():
    """Verify that POST /predict successfully classifies a valid uploaded PDF document."""

    sample_pdf = Path("tests/sample.pdf")

    assert sample_pdf.exists(), "tests/sample.pdf not found."

    with open(sample_pdf, "rb") as f:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "sample.pdf",
                    f,
                    "application/pdf",
                )
            },
        )

    assert response.status_code == 200

    data = response.json()

    assert "category" in data
    assert "confidence" in data
    assert "processing_time_ms" in data

    assert isinstance(data["category"], str)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["processing_time_ms"], int)


def test_api_predict_invalid_extension():
    """Verify that POST /predict rejects unsupported file types."""

    response = client.post(
        "/predict",
        files={
            "file": (
                "test.txt",
                b"Hello World",
                "text/plain",
            )
        },
    )

    assert response.status_code == 400
    assert "Unsupported file format" in response.json()["detail"]


def test_api_predict_empty_file():
    """Verify that POST /predict rejects empty PDF uploads."""

    response = client.post(
        "/predict",
        files={
            "file": (
                "empty.pdf",
                b"",
                "application/pdf",
            )
        },
    )

    assert response.status_code == 400
    assert "Uploaded file is empty" in response.json()["detail"]