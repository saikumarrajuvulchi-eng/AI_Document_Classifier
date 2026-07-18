"""
AI Document Classifier Entry Point
This script orchestrates the loading, parsing, and classification of documents.
It accepts a path to a PDF file, parses it, runs model predictions, and displays the category.
"""

import argparse
import sys
from pathlib import Path

from src.classifier.service import DocumentPredictionService, PredictionServiceError

def main():
    # Setup argparse CLI
    parser = argparse.ArgumentParser(
        description="AI Document Classifier CLI. Predicts the category of PDF documents."
    )
    parser.add_argument(
        "file_path",
        type=str,
        help="Path to the PDF file to classify."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to the configuration YAML file. (Default: config/config.yaml)"
    )

    args = parser.parse_args()
    file_path = Path(args.file_path)
    config_path = Path(args.config)

    try:
        # Initialize and run prediction service
        service = DocumentPredictionService(config_path)
        result = service.predict(file_path)

        # Print output in the exact requested layout
        print("\n" + "="*40)
        print(f"Predicted Category: {result['category']}")
        print(f"Confidence: {result['confidence'] * 100:.1f}%")
        print(f"Processing Time: {result['processing_time']:.2f} seconds")
        print("="*40 + "\n")

    except PredictionServiceError as e:
        print(f"\nPrediction Pipeline Error: {e}\n", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"\nAn unexpected error occurred: {e}\n", file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    main()
