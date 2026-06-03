# AI Document Processing System

A **fully local AI system** that ingests PDF documents, classifies them into categories, extracts structured data, and provides semantic search capabilities — all using **open-source tools only**. No paid or hosted AI APIs are used.

## Features

- **Document Ingestion**: Reads all PDF and text files from a folder, extracts text, handles corrupt files gracefully
- **Document Classification**: Two-tier approach — keyword matching + zero-shot transformer classification
- **Structured Data Extraction**: Regex-based field extraction tailored to each document type
- **Semantic Search**: Natural language document search using sentence-transformers + FAISS
- **(Bonus) Local QA**: Question-answering using a local open-source LLM (TinyLlama)

## Supported Document Types

| Type | Extracted Fields |
|---|---|
| Invoice | `invoice_number`, `date`, `company`, `total_amount` |
| Resume | `name`, `email`, `phone`, `experience_years` |
| Utility Bill | `account_number`, `date`, `usage_kwh`, `amount_due` |
| Other | No extraction |
| Unclassifiable | No extraction (corrupt/unreadable files) |

---

## Prerequisites

- **Python 3.11 or higher** — [Download Python](https://www.python.org/downloads/)
- **pip** (comes with Python)
- **No internet required** — the embedding model (`all-MiniLM-L6-v2`) is pre-bundled in `models/`

---

## Quick Start (Step-by-Step)

### Step 1: Open a Terminal

- **Windows**: Open PowerShell or Command Prompt
- **Linux/Mac**: Open Terminal

Navigate to the project folder:

```bash
cd "AI Engineer — Technical Assessment"
```

### Step 2: Create a Virtual Environment

```bash
python -m venv asses-env
```

### Step 3: Activate the Virtual Environment

**Windows (PowerShell):**
```powershell
.\asses-env\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
asses-env\Scripts\activate.bat
```

**Linux / Mac:**
```bash
source asses-env/bin/activate
```

> You should see `(asses-env)` appear at the beginning of your terminal prompt.

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs all required libraries: `pdfminer.six`, `sentence-transformers`, `faiss-cpu`, `torch`, `transformers`, `scikit-learn`, etc.

### Step 5: Run the Pipeline

You're all set! See the **Usage** section below for commands.

---

## Usage

### Command 1: Process Documents (Classify + Extract → output.json)

This is the **main command**. It reads all PDFs and text files, classifies them, extracts structured data, and saves everything to `output.json`.

```bash
python main.py process --input ./Ai-engineer-dataset-generated
```

**Expected Output:**
```
============================================================
  STEP 1: Document Ingestion
============================================================
  ✓ Extracted text from invoice_1.pdf (107 chars)
  ✓ Extracted text from resume_1.pdf (156 chars)
  ...

============================================================
  STEP 2: Document Classification
============================================================
  invoice_1.pdf → Invoice (keyword match)
  resume_1.pdf  → Resume (keyword match)
  ...

============================================================
  STEP 3: Structured Data Extraction
============================================================
  invoice_1.pdf → Extracted 4 fields
  resume_1.pdf  → Extracted 4 fields
  ...

============================================================
  SUMMARY
============================================================
  Invoice             : 5 documents
  Other               : 3 documents
  Resume              : 5 documents
  Unclassifiable      : 2 documents
  Utility Bill        : 5 documents
  TOTAL               : 20 documents

  Output written to: output.json
============================================================
```

**Optional Flags:**

| Flag | Description |
|---|---|
| `--output results.json` or `-o results.json` | Save output to a custom file (default: `output.json`) |
| `--zero-shot` | Enable zero-shot transformer classification (requires model download on first use) |
| `--verbose` or `-v` | Show detailed debug logs |

**Example with all flags:**
```bash
python main.py process --input ./Ai-engineer-dataset-generated --output results.json --zero-shot --verbose
```

---

### Command 2: Semantic Search

Search documents by meaning using natural language queries. Uses SentenceTransformers (`all-MiniLM-L6-v2`) + FAISS.

```bash
python main.py search --input ./Ai-engineer-dataset-generated --query "Find all documents mentioning payments due in January"
```

**Expected Output:**
```
============================================================
  Search Results for: "Find all documents mentioning payments due in January"
============================================================

  [1] utilitybill_2.pdf (score: 0.3588)
      Account Number: ACC-55530 Billing Date: 2025-02-12 Usage (kWh): 855 Amount Due: $622.00 ...

  [2] utilitybill_4.pdf (score: 0.3426)
      Account Number: ACC-77424 Billing Date: 2025-04-25 Usage (kWh): 384 Amount Due: $402.00 ...

  [3] utilitybill_3.pdf (score: 0.3360)
      ...
============================================================
```

**More search examples:**
```bash
python main.py search --input ./Ai-engineer-dataset-generated --query "invoices from Acme"
python main.py search --input ./Ai-engineer-dataset-generated --query "resumes with Python experience"
python main.py search --input ./Ai-engineer-dataset-generated --query "electricity usage bills" --top-k 3
```

**Optional Flags:**

| Flag | Description |
|---|---|
| `--top-k 3` or `-k 3` | Number of results to return (default: 5) |

---

### Command 3: (Bonus) Question Answering with Local LLM

Uses a local LLM (TinyLlama-1.1B) to answer questions based on document content. This is **optional** and requires downloading the TinyLlama model (~2GB) on first run.

```bash
python main.py qa --input ./Ai-engineer-dataset-generated --query "What is the total amount of invoice 1003?"
```

---

## Libraries & Methods

| Library | Purpose |
|---|---|
| `pdfminer.six` | PDF text extraction — robust pure-Python parser |
| `sentence-transformers` | Document embeddings using `all-MiniLM-L6-v2` model (384-dim vectors) |
| `faiss-cpu` | Fast vector similarity search (FAISS IndexFlatIP for cosine similarity) |
| `torch` | Deep learning backend for transformer models |
| `transformers` | Zero-shot classification (`bart-large-mnli`) and QA (`TinyLlama`) |
| `scikit-learn` | Machine learning utilities |
| `numpy` | Numerical operations for embeddings |

### Classification Strategy

**Two-tier approach** for robust classification:

1. **Tier 1 — Keyword/Pattern Matching**: Fast, deterministic matching using regex patterns specific to each document type (e.g., "Invoice #", "Account Number", "Experience:"). Handles well-structured documents with high confidence.

2. **Tier 2 — Zero-Shot Classification**: Falls back to `facebook/bart-large-mnli` for documents that don't match keyword patterns. Uses natural language inference to classify into candidate categories.

### Semantic Search

Uses `all-MiniLM-L6-v2` (90MB model, bundled locally) to generate 384-dimensional embeddings for each document. Embeddings are indexed using FAISS with inner-product similarity (equivalent to cosine similarity when vectors are normalized).

---

## Project Structure

```
AI Engineer — Technical Assessment/
├── main.py                      # CLI entry point (all commands)
├── src/
│   ├── __init__.py
│   ├── ingest.py                # PDF ingestion & text extraction
│   ├── classify.py              # Document classification (keyword + zero-shot)
│   ├── extract.py               # Structured data extraction (regex)
│   ├── search.py                # Semantic search engine (SentenceTransformers + FAISS)
│   └── qa.py                    # (Bonus) Local LLM question answering
├── models/
│   └── all-MiniLM-L6-v2/       # Pre-bundled embedding model (works offline)
├── Ai-engineer-dataset-generated/
│   ├── invoice_1.pdf ... invoice_5.pdf
│   ├── resume_1.pdf ... resume_5.pdf
│   ├── utilitybill_1.pdf ... utilitybill_5.pdf
│   ├── other_1.pdf ... other_3.pdf
│   └── unclassifiable_1.pdf, unclassifiable_2.pdf
├── requirements.txt             # Python dependencies
├── output.json                  # Generated output (after running process)
└── README.md                    # This file
```

---

## Output Format

The `output.json` file contains classifications and extracted fields for each document:

```json
{
  "invoice_1.pdf": {
    "class": "Invoice",
    "invoice_number": "INV-1001",
    "date": "2025-06-16",
    "company": "Pioneer Ltd",
    "total_amount": 2073.0
  },
  "resume_1.pdf": {
    "class": "Resume",
    "name": "John Doe",
    "email": "john.doe@example.com",
    "phone": "+1-555-799-6125",
    "experience_years": 5
  },
  "utilitybill_1.pdf": {
    "class": "Utility Bill",
    "account_number": "ACC-49575",
    "date": "2025-05-24",
    "usage_kwh": 406,
    "amount_due": 193.0
  },
  "other_1.pdf": {
    "class": "Other"
  },
  "unclassifiable_1.pdf": {
    "class": "Unclassifiable"
  }
}
```

---

## Technical Notes

- All processing runs **100% offline** by default — the embedding model is bundled in `models/`, no internet required
- Supports both **PDF and plain text (.txt) files** as input
- Corrupt/invalid files are gracefully handled and classified as "Unclassifiable"
- The optional `--zero-shot` flag enables transformer-based classification using `bart-large-mnli` (requires model download on first use, ~1.6GB)
- The QA feature is **optional** and requires additional model download (~2GB)
- Uses CPU-only inference for maximum compatibility (no GPU required)
