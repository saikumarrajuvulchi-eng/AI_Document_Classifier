import logging
import time
import uuid
from pathlib import Path
from typing import Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, status, Request
from fastapi.responses import JSONResponse

from src.classifier.service import DocumentPredictionService, PredictionServiceError
from src.utils.logger import setup_logger

# Initialize API logging and startup timestamp
logger = setup_logger("api_server")
API_START_TIME = time.time()

app = FastAPI(
    title="AI Document Classifier API",
    description="REST API service to parse and classify documents into categories.",
    version="1.0.0"
)

# Instantiate the document prediction service
service = DocumentPredictionService()

# Ensure the temporary uploads directory exists
project_root = Path(__file__).resolve().parent.parent
TMP_DIR = project_root / "tmp"
TMP_DIR.mkdir(exist_ok=True)

# -----------------------------------------------------------------------------
# HTTP Request/Response Logging Middleware
# -----------------------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """
    Logs metadata about incoming requests, returning the status code
    and time spent processing the endpoint request.
    """
    start_time = time.perf_counter()
    method = request.method
    path = request.url.path
    
    logger.info(f"Incoming Request: {method} {path}")
    
    try:
        response = await call_next(request)
        duration = time.perf_counter() - start_time
        logger.info(f"Completed Request: {method} {path} | Status: {response.status_code} | Duration: {duration:.4f}s")
        return response
    except Exception as e:
        duration = time.perf_counter() - start_time
        logger.error(f"Failed Request: {method} {path} | Exception: {e} | Duration: {duration:.4f}s")
        raise

# -----------------------------------------------------------------------------
# Exception Handlers
# -----------------------------------------------------------------------------
@app.exception_handler(PredictionServiceError)
async def prediction_service_exception_handler(request: Request, exc: PredictionServiceError):
    """
    Maps PredictionServiceError exceptions to correct HTTP status codes.
    """
    err_msg = str(exc)
    logger.error(f"Prediction service failure handled: {err_msg}")
    
    # Custom status routing
    if "File not found" in err_msg:
        status_code = status.HTTP_404_NOT_FOUND
    elif "Validation error" in err_msg or "Unsupported file format" in err_msg:
        status_code = status.HTTP_400_BAD_REQUEST
    elif "Runtime error" in err_msg:
        status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    else:
        status_code = status.HTTP_500_INTERNAL_SERVER_ERROR
        
    return JSONResponse(
        status_code=status_code,
        content={"detail": err_msg}
    )

# -----------------------------------------------------------------------------
# API Endpoints
# -----------------------------------------------------------------------------
@app.get("/", summary="Get API Metadata")
async def get_index() -> Dict[str, Any]:
    """
    Returns basic application details and status.
    """
    return {
        "project": "AI Document Classifier",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health", summary="Check API Health")
async def get_health() -> Dict[str, Any]:
    """
    Returns status variables, model loaded check, and service uptime.
    """
    uptime = time.time() - API_START_TIME
    model_loaded = service.classifier.is_ready()
    
    return {
        "status": "healthy" if model_loaded else "unhealthy",
        "model_loaded": model_loaded,
        "uptime_seconds": round(uptime, 2)
    }

@app.post("/predict", summary="Classify Document PDF")
async def predict_document(file: UploadFile = File(...)) -> Dict[str, Any]:
    """
    Uploads a document PDF file, extracts its text, and classifies it.
    """
    # 1. Validate file extension
    filename = file.filename or ""
    suffix = Path(filename).suffix.lower()
    if suffix != ".pdf":
        logger.warning(f"File upload rejected. Unsupported format: {suffix}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. This API only accepts PDF uploads."
        )

    # Generate a unique path for temporary storage inside workspace Cwd
    temp_file_path = TMP_DIR / f"{uuid.uuid4()}{suffix}"
    
    try:
        # Read content stream and validate size
        content = await file.read()
        if not content:
            logger.warning("File upload rejected: Uploaded file is empty.")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty. Please upload a valid document."
            )

        # Write data to the temp file on disk
        with open(temp_file_path, "wb") as f:
            f.write(content)

        # 2. Run classification prediction
        result = service.predict(temp_file_path)

        # 3. Format response as requested
        return {
            "category": result["category"],
            "confidence": round(result["confidence"] * 100, 2),  # 0.0 - 100.0
            "processing_time_ms": int(result["processing_time"] * 1000)
        }

    finally:
        # Always clean up temporary files
        if temp_file_path.exists():
            try:
                temp_file_path.unlink()
                logger.debug(f"Temporary file deleted: {temp_file_path}")
            except Exception as e:
                logger.error(f"Failed to delete temp file {temp_file_path}: {e}")
