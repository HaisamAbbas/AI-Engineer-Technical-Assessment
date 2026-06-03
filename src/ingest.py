"""
ingest.py — PDF Document Ingestion & Text Extraction

Reads all PDF files from a given folder, extracts text content using pdfminer.six,
and handles corrupt/invalid PDFs gracefully by marking them as unreadable.
"""

import os
import logging
from typing import Dict, Optional
from pdfminer.high_level import extract_text
from pdfminer.pdfparser import PDFSyntaxError

logger = logging.getLogger(__name__)


def ingest_documents(folder_path: str) -> Dict[str, Optional[str]]:
    """
    Read all PDF files from the given folder and extract their text content.

    Args:
        folder_path: Path to the folder containing PDF files.

    Returns:
        A dictionary mapping filename → extracted text (or None if the file
        is corrupt / unreadable).
    """
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Input folder not found: {folder_path}")

    documents: Dict[str, Optional[str]] = {}
    supported_extensions = (".pdf", ".txt")
    doc_files = sorted(
        f for f in os.listdir(folder_path)
        if f.lower().endswith(supported_extensions)
    )

    if not doc_files:
        logger.warning("No PDF or text files found in %s", folder_path)
        return documents

    logger.info("Found %d document files in %s", len(doc_files), folder_path)

    for filename in doc_files:
        filepath = os.path.join(folder_path, filename)
        try:
            if filename.lower().endswith(".txt"):
                # Read plain text files directly
                with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read().strip()
            else:
                # Use pdfminer for PDF files
                text = extract_text(filepath)
                text = text.strip()

            if text:
                documents[filename] = text
                logger.info("✓ Extracted text from %s (%d chars)", filename, len(text))
            else:
                # Empty text — treat as unreadable
                documents[filename] = None
                logger.warning("⚠ Empty text extracted from %s", filename)
        except (PDFSyntaxError, Exception) as e:
            # Corrupt or invalid file
            documents[filename] = None
            logger.warning("✗ Failed to read %s: %s", filename, str(e))

    readable = sum(1 for v in documents.values() if v is not None)
    logger.info(
        "Ingestion complete: %d/%d files readable", readable, len(documents)
    )

    return documents


def clean_text(text: str) -> str:
    """
    Clean extracted text by normalizing whitespace and removing artifacts.

    Args:
        text: Raw extracted text.

    Returns:
        Cleaned text string.
    """
    # Remove form-feed characters
    text = text.replace("\f", "")
    # Normalize multiple newlines
    lines = [line.strip() for line in text.splitlines()]
    lines = [line for line in lines if line]  # Remove empty lines
    return "\n".join(lines)
