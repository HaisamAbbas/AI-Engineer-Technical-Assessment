"""
extract.py — Structured Data Extraction

Extracts structured fields from classified documents using regex patterns.
Each document type has its own extraction logic tailored to the expected format.

Extraction mappings:
  Invoice      → invoice_number, date, company, total_amount
  Resume       → name, email, phone, experience_years
  Utility Bill → account_number, date, usage_kwh, amount_due
  Other        → no extraction
  Unclassifiable → no extraction
"""

import re
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)


def _extract_invoice(text: str) -> Dict[str, Any]:
    """Extract structured fields from an invoice document."""
    fields = {}

    # Invoice number: "Invoice #1001" or "Invoice #INV-1001"
    match = re.search(r"Invoice\s*#\s*(\S+)", text, re.IGNORECASE)
    if match:
        invoice_num = match.group(1)
        # Prepend "INV-" if it's just a number
        if invoice_num.isdigit():
            fields["invoice_number"] = f"INV-{invoice_num}"
        else:
            fields["invoice_number"] = invoice_num
    else:
        fields["invoice_number"] = None

    # Date: "Date: 2025-06-16"
    match = re.search(r"Date:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    fields["date"] = match.group(1).strip() if match else None

    # Company: "Company: Pioneer Ltd"
    match = re.search(r"Company:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
    fields["company"] = match.group(1).strip() if match else None

    # Total Amount: "Total Amount: $2073.00"
    match = re.search(
        r"Total\s*Amount:\s*\$?([\d,]+\.?\d*)", text, re.IGNORECASE
    )
    if match:
        amount_str = match.group(1).replace(",", "")
        try:
            fields["total_amount"] = float(amount_str)
        except ValueError:
            fields["total_amount"] = None
    else:
        fields["total_amount"] = None

    return fields


def _extract_resume(text: str) -> Dict[str, Any]:
    """Extract structured fields from a resume document."""
    fields = {}

    # Name: First non-empty line of the resume
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        # The name is typically the first line (before "Email:")
        name_line = lines[0]
        # Remove any "Email:" prefix if accidentally on the same line
        if "email" not in name_line.lower():
            fields["name"] = name_line
        else:
            fields["name"] = None
    else:
        fields["name"] = None

    # Email: "Email: john.doe@example.com"
    match = re.search(
        r"Email:\s*([\w.+-]+@[\w-]+\.[\w.]+)", text, re.IGNORECASE
    )
    fields["email"] = match.group(1).strip() if match else None

    # Phone: "Phone: +1-555-799-6125"
    match = re.search(
        r"Phone:\s*([\+\d\-\(\)\s]+)", text, re.IGNORECASE
    )
    if match:
        fields["phone"] = match.group(1).strip()
    else:
        fields["phone"] = None

    # Experience years: "Experience: 5 years"
    match = re.search(
        r"Experience:\s*(\d+)\s*years?", text, re.IGNORECASE
    )
    if match:
        fields["experience_years"] = int(match.group(1))
    else:
        fields["experience_years"] = None

    return fields


def _extract_utility_bill(text: str) -> Dict[str, Any]:
    """Extract structured fields from a utility bill document."""
    fields = {}

    # Account Number: "Account Number: ACC-49575"
    match = re.search(
        r"Account\s*Number:\s*(\S+)", text, re.IGNORECASE
    )
    fields["account_number"] = match.group(1).strip() if match else None

    # Date: "Billing Date: 2025-05-24"
    match = re.search(
        r"Billing\s*Date:\s*(.+?)(?:\n|$)", text, re.IGNORECASE
    )
    fields["date"] = match.group(1).strip() if match else None

    # Usage kWh: "Usage: 406 kWh"
    match = re.search(
        r"Usage:\s*([\d,]+\.?\d*)\s*kWh", text, re.IGNORECASE
    )
    if match:
        try:
            fields["usage_kwh"] = int(match.group(1).replace(",", ""))
        except ValueError:
            fields["usage_kwh"] = None
    else:
        fields["usage_kwh"] = None

    # Amount Due: "Amount Due: $193.00"
    match = re.search(
        r"Amount\s*Due:\s*\$?([\d,]+\.?\d*)", text, re.IGNORECASE
    )
    if match:
        amount_str = match.group(1).replace(",", "")
        try:
            fields["amount_due"] = float(amount_str)
        except ValueError:
            fields["amount_due"] = None
    else:
        fields["amount_due"] = None

    return fields


# Extraction dispatcher
_EXTRACTORS = {
    "Invoice": _extract_invoice,
    "Resume": _extract_resume,
    "Utility Bill": _extract_utility_bill,
}


def extract_fields(
    documents: Dict[str, Optional[str]],
    classifications: Dict[str, str],
) -> Dict[str, Dict[str, Any]]:
    """
    Extract structured fields from all classified documents.

    Args:
        documents: Dict mapping filename → extracted text (None = corrupt).
        classifications: Dict mapping filename → class label.

    Returns:
        Dict mapping filename → { "class": ..., ...extracted fields }.
    """
    results: Dict[str, Dict[str, Any]] = {}

    for filename in sorted(documents.keys()):
        doc_class = classifications.get(filename, "Unclassifiable")
        text = documents.get(filename)

        entry: Dict[str, Any] = {"class": doc_class}

        if text and doc_class in _EXTRACTORS:
            extractor = _EXTRACTORS[doc_class]
            fields = extractor(text)
            entry.update(fields)
            logger.info(
                "  %s → Extracted %d fields", filename, len(fields)
            )
        else:
            logger.info(
                "  %s → No extraction needed (%s)", filename, doc_class
            )

        results[filename] = entry

    return results
