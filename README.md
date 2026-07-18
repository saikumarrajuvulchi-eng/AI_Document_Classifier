# AI Document Classifier

A production-ready Python application that extracts text from multi-format files (PDF, DOCX, TXT, Images) and classifies them into standardized categories using a locally-trained Machine Learning pipeline (TF-IDF + Multinomial Naive Bayes) with rule-based fallback and Gemini API extension skeletons.

---

## Features

- **Robust PDF Text Parsing**: Powered by `pdfplumber` for multi-page extraction, whitespace stripping, blank page detection, and corrupted file safety.
- **Machine Learning Pipeline**: Custom training script (`src/classifier/train.py`) that fits a TF-IDF vectorizer and a Multinomial Naive Bayes model to categorize documents into **Resume**, **Invoice**, **Receipt**, and **Medical Report**.
- **Self-Generating Synthetic Dataset**: Automatically builds folder schemas and creates 15 placeholder category-specific PDFs if the dataset directory is empty to enable out-of-the-box training.
- **Production REST API**: Built on FastAPI with request logging middleware, unified error handling, and self-documenting Swagger/ReDoc endpoints.
- **High-Performance Inference**: A reusable prediction service that validates inputs and benchmarks execution speed.
- **Unit and Integration Testing**: Complete test coverage via `pytest` for parsing, classification algorithms, service execution, and REST endpoints.

---

## Technologies Used

- **Web Server**: FastAPI, Uvicorn
- **Machine Learning**: scikit-learn, numpy, pandas, joblib
- **Document Processing**: pdfplumber, pypdf, python-docx, Pillow (PIL)
- **Utilities**: PyYAML, httpx, pytest

---

## Project Structure

```
AI_Document_Classifier/
├── config/
│   └── config.yaml          # Application configuration settings
├── dataset/                 # Model training dataset directory (automatically generated)
│   ├── Invoice/
│   ├── Medical/
│   ├── Receipt/
│   └── Resume/
├── models/                  # Serialized training output artifacts (ignored by git)
│   ├── classifier.joblib    # Serialized Naive Bayes model
│   └── vectorizer.joblib    # Serialized TF-IDF vectorizer
├── src/                     # Application source code
│   ├── __init__.py
│   ├── api.py               # FastAPI REST application routes and middleware
│   ├── app.py               # CLI entrypoint for classifying files
│   ├── classifier/
│   │   ├── __init__.py
│   │   ├── base.py          # Abstract classifier interface
│   │   ├── gemini.py        # Gemini API classifier skeleton
│   │   ├── ml.py            # Local Machine Learning classifier
│   │   ├── rules.py         # Keyword/rules classifier fallback
│   │   ├── service.py       # Reusable DocumentPredictionService
│   │   └── train.py         # ML dataset loader and training pipeline CLI
│   ├── document/
│   │   ├── __init__.py
│   │   ├── ocr.py           # Image OCR helper (pytesseract)
│   │   └── parser.py        # Robust PDF text parser
│   └── utils/
│       ├── __init__.py
│       ├── helpers.py       # Config loading helpers
│       └── logger.py        # Unified logging setup
├── tests/                   # Pytest test suite
│   ├── __init__.py
│   ├── conftest.py          # Configures absolute sys.path for tests
│   ├── sample.pdf           # Dummy PDF for pipeline verification
│   ├── test_api.py          # Integration tests for FastAPI endpoints
│   ├── test_classifier.py   # Unit tests for classifiers
│   ├── test_ocr.py          # Mocks for OCR processing
│   ├── test_parser.py       # Unit tests for PDF parser
│   └── test_service.py      # Unit tests for prediction service
├── .gitignore               # Python and build files ignore rules
├── README.md                # Project documentation
└── requirements.txt         # Project package requirements
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system.

### 2. Set Up Virtual Environment
Initialize a local virtual environment:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## Model Training

To initialize the placeholder dataset and train the Naive Bayes model:
```bash
python -m src.classifier.train
```

*This will generate the synthetic dataset under the `dataset/` folder, train the TF-IDF feature extractor, and output serialized artifacts to the `models/` directory.*

---

## Running the API

Start the FastAPI application server locally using Uvicorn:
```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

---

## Swagger Documentation

Once the server is running, interactive API documentation is available at:
- **Swagger UI**: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc UI**: [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Returns project details, version, and server status. |
| `GET` | `/health` | Verifies model load states and returns uptime. |
| `POST` | `/predict` | Receives PDF upload, extracts text, and returns category predictions. |

---

## Example API Request & Response

### Example Request (curl)
To classify a document PDF file, send a `multipart/form-data` request containing the document:
```bash
curl -X POST -F "file=@tests/sample.pdf" http://127.0.0.1:8000/predict
```

### Example Response (JSON)
```json
{
  "category": "Invoice",
  "confidence": 25.0,
  "processing_time_ms": 7
}
```

---

## Running Tests

To run the full suite of unit and API integration tests:
```bash
pytest tests/
```

---

## Deploying on Render

To deploy the FastAPI REST API on [Render](https://render.com/):

1. **Push Repository to GitHub**: Commit your files and push to a remote GitHub repository.
2. **Create Web Service on Render**:
   - Go to the Render Dashboard, click **New +**, and select **Web Service**.
   - Connect your GitHub repository.
3. **Configure Settings**:
   - **Name**: `ai-document-classifier`
   - **Environment/Runtime**: `Python 3`
   - **Branch**: `main`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `python -m uvicorn src.api:app --host 0.0.0.0 --port $PORT`
4. **Environment Variables**:
   - Add any optional variables if needed (e.g. `PYTHONUNBUFFERED=1`).
5. **Trigger Deploy**: Render will install dependencies and serve the FastAPI application globally.

---

## Screenshots

*(Placeholder for future application dashboards and Swagger interface screenshots)*
