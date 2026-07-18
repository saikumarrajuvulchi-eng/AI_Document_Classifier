import logging
from pathlib import Path
import random
import yaml
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

from src.document.parser import DocumentParser
from src.utils.logger import setup_logger

logger = setup_logger("train_pipeline")

CATEGORIES = ["Resume", "Invoice", "Receipt", "Medical"]

CATEGORY_LABELS = {
    "Resume": "Resume",
    "Invoice": "Invoice",
    "Receipt": "Receipt",
    "Medical": "Medical Report"
}

# Base sentences to construct distinct dataset files dynamically
RESUME_SENTENCES = [
    "John Doe Professional Resume CV",
    "Objective: Seeking a challenging role as a Python Software Engineer.",
    "Education: Bachelor of Science in Computer Science, State University, GPA 3.8.",
    "Skills: Python, FastAPI, Django, PostgreSQL, Git, scikit-learn, Machine Learning.",
    "Experience: Senior Developer at Tech Solutions Inc. Designed REST APIs and led team.",
    "Experience: Software Engineer Intern at CodeCorp. Wrote unit tests and maintained software.",
    "Certifications: Certified AWS Cloud Practitioner, Google TensorFlow Developer.",
    "Projects: Personal portfolio website, AI Document Classifier GitHub project.",
    "Interests: Open source development, deep learning research, marathon running."
]

INVOICE_SENTENCES = [
    "INVOICE - Service Provider Ltd - Document # INV-2026-901",
    "Date: 2026-07-18 | Due Date: 2026-08-18 | Payment Terms: Net 30",
    "Bill To: Client Corporation, 100 Main St, Suite 500, New York, NY",
    "Line Item 1: Python API Backend Development Services - 80 hours @ $120.00/hr = $9600.00",
    "Line Item 2: Database Optimization and Query Tuning - 10 hours @ $150.00/hr = $1500.00",
    "Line Item 3: Project Architecture Consulting Fee = $2000.00",
    "Subtotal Amount: $13100.00 | Tax (8.25%): $1080.75",
    "Total Balance Due: $14180.75 USD",
    "Please remit payment via wire transfer to Account # 998822334455 at Global Bank."
]

RECEIPT_SENTENCES = [
    "STORE RECEIPT - SuperMart Store #4051 - Boston, MA",
    "Transaction # TX-88992211 | Date: 2026-07-18 14:35 | Cashier: Sarah H.",
    "1x Organic Whole Milk - $4.99",
    "2x Fresh Avocados @ $1.50 = $3.00",
    "1x Whole Wheat Bread - $3.49",
    "1x Greek Yogurt (5-pack) - $6.50",
    "Subtotal: $17.98 | Sales Tax (6%): $1.08",
    "TOTAL AMOUNT PAID: $19.06",
    "Paid via Visa Card ending in *4242. Auth Code: 001239. Thank you for shopping with us!"
]

MEDICAL_SENTENCES = [
    "CONFIDENTIAL MEDICAL REPORT & PATIENT DIAGNOSIS RECORD",
    "Patient Name: Jane A. Miller | DOB: 1988-04-12 | Age: 38 | Gender: Female",
    "Attending Physician: Dr. Elizabeth Adams, MD | Clinic: City General Hospital",
    "Chief Complaint: Patient reports persistent dry cough, moderate fever, and fatigue.",
    "Vital Signs: BP 118/75 mmHg, Pulse 72 bpm, Temp 100.2 F, SpO2 98% on room air.",
    "Clinical Assessment: Physical examination shows clear lungs, slightly inflamed throat.",
    "Lab Tests Ordered: Complete Blood Count (CBC) and Respiratory Panel PCR.",
    "Diagnosis Summary: Mild upper respiratory tract infection.",
    "Treatment Plan & Prescription: Advised rest, increased fluid intake, and ibuprofen 400mg every 6 hours."
]

def create_dummy_pdf(output_path: Path, text: str):
    """
    Generates a valid, minimal 1-page PDF file with text layout
    using only raw Python binary formatting.
    """
    lines = text.split('\n')
    stream_content = 'BT\n/F1 12 Tf\n50 750 Td\n'
    first = True
    for line in lines:
        if not line.strip():
            continue
        safe_line = line.replace('(', '\\(').replace(')', '\\)')
        if first:
            stream_content += f'({safe_line}) Tj\n'
            first = False
        else:
            stream_content += f'0 -15 Td\n({safe_line}) Tj\n'
    stream_content += 'ET\n'

    stream_bytes = stream_content.encode('utf-8')
    length = len(stream_bytes)

    pdf_content = (
        b'%PDF-1.4\n'
        b'1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n'
        b'2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n'
        b'3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>\nendobj\n'
        b'4 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n'
    ) + f'5 0 obj\n<< /Length {length} >>\nstream\n'.encode('utf-8') + stream_bytes + (
        b'endstream\nendobj\n'
        b'xref\n0 6\n0000000000 65535 f \n'
        b'trailer\n<< /Size 6 /Root 1 0 R >>\n'
        b'startxref\n100\n%%EOF\n'
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(pdf_content)

def make_synthetic_text(category: str, index: int) -> str:
    """
    Assembles unique synthetic texts to populate testing datasets.
    """
    if category == "Resume":
        sentences = list(RESUME_SENTENCES)
        names = ["Alice", "Bob", "Charlie", "David", "Emma", "Frank", "Grace", "Henry"]
        roles = ["Developer", "Data Scientist", "Analyst", "Project Manager", "Architect"]
        sentences[0] = f"Resume - {random.choice(names)} Smith - {random.choice(roles)} CV"
    elif category == "Invoice":
        sentences = list(INVOICE_SENTENCES)
        sentences[0] = f"INVOICE - Document # INV-2026-{1000 + index}"
        sentences[7] = f"Total Balance Due: ${1000 + index * 50}.00 USD"
    elif category == "Receipt":
        sentences = list(RECEIPT_SENTENCES)
        sentences[1] = f"Transaction # TX-{990000 + index} | Date: 2026-07-18 | Cashier: Cashier_{index}"
        sentences[7] = f"TOTAL AMOUNT PAID: ${5.00 + index * 2.50:.2f}"
    else:  # Medical
        sentences = list(MEDICAL_SENTENCES)
        patient_names = ["Robert Miller", "Sarah Connor", "Bruce Wayne", "Clark Kent", "Peter Parker"]
        sentences[1] = f"Patient Name: {random.choice(patient_names)} | DOB: 1980-01-01 | Case #{10000 + index}"

    header = sentences[0:2]
    body = sentences[2:]
    random.shuffle(body)
    return "\n".join(header + body)

def check_or_create_dataset(dataset_dir: Path):
    """
    Ensures categories subfolders contain PDFs. If not, alerts the user
    and automatically populates them with synthetic test data.
    """
    needs_generation = False
    if not dataset_dir.exists():
        logger.warning(f"Dataset directory '{dataset_dir}' does not exist.")
        needs_generation = True
    else:
        for cat in CATEGORIES:
            cat_dir = dataset_dir / cat
            if not cat_dir.exists() or not list(cat_dir.glob("*.pdf")):
                logger.warning(f"Category folder '{cat}' is missing or has no PDF files.")
                needs_generation = True
                break

    if needs_generation:
        print("\n" + "="*80)
        print("WARNING: Dataset is empty or incomplete! Model training cannot continue.")
        print("We will automatically generate synthetic placeholder PDFs for testing and training.")
        print("Please replace these placeholder documents with a real dataset before production.")
        print("="*80 + "\n")

        logger.info("Generating synthetic placeholder dataset...")
        for cat in CATEGORIES:
            cat_dir = dataset_dir / cat
            cat_dir.mkdir(parents=True, exist_ok=True)
            for i in range(1, 16):  # 15 placeholder PDFs per category
                text = make_synthetic_text(cat, i)
                pdf_path = cat_dir / f"placeholder_{i}.pdf"
                create_dummy_pdf(pdf_path, text)
        logger.info("Synthetic placeholder dataset generated successfully.")

def run_training_pipeline():
    """
    Main machine learning training orchestration function.
    """
    # Load configuration settings
    config_path = Path("config/config.yaml")
    try:
        with open(config_path, "r") as f:
            config = yaml.safe_load(f) or {}
    except Exception as e:
        logger.error(f"Failed to load config: {e}. Utilizing defaults.")
        config = {}

    dataset_dir = Path(config.get("classifier", {}).get("dataset_dir", "dataset"))

    # Ensure dataset is ready
    check_or_create_dataset(dataset_dir)

    logger.info("Loading document content from dataset directories...")
    parser = DocumentParser()
    texts = []
    labels = []

    for cat in CATEGORIES:
        cat_dir = dataset_dir / cat
        pdf_files = list(cat_dir.glob("*.pdf"))
        logger.info(f"Category '{cat}': found {len(pdf_files)} PDF files.")
        
        for pdf_file in pdf_files:
            try:
                text = parser.parse(pdf_file)
                if text.strip():
                    texts.append(text)
                    labels.append(CATEGORY_LABELS[cat])
                else:
                    logger.warning(f"Extracted text from {pdf_file} is blank. Skipping.")
            except Exception as e:
                logger.error(f"Failed parsing file '{pdf_file}': {e}")

    if not texts:
        raise RuntimeError("No document text was successfully extracted. Training aborted.")

    logger.info(f"Successfully loaded {len(texts)} document texts for training.")

    # Train / Test split (80/20) stratified by labels
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    logger.info(f"Split data: {len(X_train)} training samples, {len(X_test)} testing samples.")

    # Featurization via TF-IDF Vectorizer
    logger.info("Fitting TF-IDF Vectorizer...")
    vectorizer = TfidfVectorizer(stop_words='english', max_features=1000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    # Train Naive Bayes Classifier
    logger.info("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)

    # Evaluation
    logger.info("Running test predictions & evaluation...")
    y_pred = model.predict(X_test_vec)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=list(model.classes_))

    print("\n" + "="*60)
    print("MACHINE LEARNING MODEL EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print("-"*60)
    print("Confusion Matrix:")
    print(f"Classes: {list(model.classes_)}")
    print(cm)
    print("="*60 + "\n")

    # Paths to save serialized assets
    ml_config = config.get("classifier", {}).get("ml", {})
    model_path = Path(ml_config.get("model_path", "models/classifier.joblib"))
    vectorizer_path = Path(ml_config.get("vectorizer_path", "models/vectorizer.joblib"))

    # Ensure output model folders exist
    model_path.parent.mkdir(parents=True, exist_ok=True)

    # Serialize vectorizer and model
    try:
        logger.info(f"Saving Naive Bayes classifier model to {model_path}")
        joblib.dump(model, model_path)

        logger.info(f"Saving TF-IDF vectorizer to {vectorizer_path}")
        joblib.dump(vectorizer, vectorizer_path)
        logger.info("Assets successfully serialized to disk.")
    except Exception as e:
        logger.error(f"Failed to serialize training assets: {e}")
        raise

    # Verification checks
    logger.info("Running sanity checks on reloaded assets...")
    try:
        reloaded_model = joblib.load(model_path)
        reloaded_vec = joblib.load(vectorizer_path)
        
        # Run test inference on sample invoice description
        test_text = "This is a sample document for invoice billing details. Amount $500."
        test_vec = reloaded_vec.transform([test_text])
        prediction = reloaded_model.predict(test_vec)[0]
        prob = reloaded_model.predict_proba(test_vec)[0]
        cls_idx = list(reloaded_model.classes_).index(prediction)
        confidence = prob[cls_idx]
        
        logger.info(f"Reload verification successful. Sample text categorized as: {prediction} (Confidence: {confidence:.4f})")
    except Exception as e:
        logger.error(f"Reload validation failed: {e}")
        raise

if __name__ == "__main__":
    run_training_pipeline()
