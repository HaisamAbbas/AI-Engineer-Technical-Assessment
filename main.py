#!/usr/bin/env python3
"""
main.py — AI Document Processing System (CLI Entry Point)

A local AI system that ingests PDF documents, classifies them,
extracts structured data, and provides semantic search capabilities.

Usage:
    python main.py process --input <folder>     # Process documents → output.json
    python main.py search  --query <text>        # Semantic search
    python main.py qa      --query <text>        # (Bonus) Local QA

All processing runs locally using open-source tools only.
No paid/hosted AI APIs are used.
"""

import argparse
import json
import logging
import sys
import os

from src.ingest import ingest_documents, clean_text
from src.classify import classify_documents
from src.extract import extract_fields
from src.search import SemanticSearchEngine

# ---------------------------------------------------------------------------
# Logging Configuration
# ---------------------------------------------------------------------------

def setup_logging(verbose: bool = False) -> None:
    """Configure logging with colored-style output."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_process(args: argparse.Namespace) -> None:
    """
    Process all documents: ingest → classify → extract → save output.json
    """
    logger = logging.getLogger("process")

    input_folder = args.input
    output_file = args.output
    use_zero_shot = args.zero_shot

    # Step 1: Ingest documents
    print("\n" + "=" * 60)
    print("  STEP 1: Document Ingestion")
    print("=" * 60)
    documents = ingest_documents(input_folder)

    if not documents:
        logger.error("No documents found. Exiting.")
        sys.exit(1)

    # Clean text
    cleaned_documents = {}
    for filename, text in documents.items():
        if text is not None:
            cleaned_documents[filename] = clean_text(text)
        else:
            cleaned_documents[filename] = None

    # Step 2: Classify documents
    print("\n" + "=" * 60)
    print("  STEP 2: Document Classification")
    print("=" * 60)
    classifications = classify_documents(
        cleaned_documents, use_zero_shot=use_zero_shot
    )

    # Step 3: Extract structured data
    print("\n" + "=" * 60)
    print("  STEP 3: Structured Data Extraction")
    print("=" * 60)
    results = extract_fields(cleaned_documents, classifications)

    # Step 4: Save output
    print("\n" + "=" * 60)
    print("  STEP 4: Saving Output")
    print("=" * 60)

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    logger.info("Output saved to: %s", output_file)

    # Print summary
    print("\n" + "=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    class_counts = {}
    for cls in classifications.values():
        class_counts[cls] = class_counts.get(cls, 0) + 1

    for cls, count in sorted(class_counts.items()):
        print(f"  {cls:20s}: {count} documents")
    print(f"  {'TOTAL':20s}: {len(documents)} documents")
    print(f"\n  Output written to: {output_file}")
    print("=" * 60 + "\n")


def cmd_search(args: argparse.Namespace) -> None:
    """
    Semantic search over processed documents.
    """
    logger = logging.getLogger("search")

    input_folder = args.input
    query = args.query
    top_k = args.top_k

    # Ingest documents
    print("\n" + "=" * 60)
    print("  Loading & Indexing Documents")
    print("=" * 60)
    documents = ingest_documents(input_folder)

    # Clean text
    cleaned_documents = {}
    for filename, text in documents.items():
        if text is not None:
            cleaned_documents[filename] = clean_text(text)
        else:
            cleaned_documents[filename] = None

    # Build search index
    engine = SemanticSearchEngine()
    engine.build_index(cleaned_documents)

    # Search
    print("\n" + "=" * 60)
    print(f"  Search Results for: \"{query}\"")
    print("=" * 60)

    results = engine.search(query, top_k=top_k)

    if not results:
        print("  No results found.")
        return

    for i, (filename, score, snippet) in enumerate(results, 1):
        print(f"\n  [{i}] {filename} (score: {score:.4f})")
        print(f"      {snippet}")

    print("\n" + "=" * 60 + "\n")


def cmd_qa(args: argparse.Namespace) -> None:
    """
    (Bonus) Question-answering over documents using a local LLM.
    """
    from src.qa import answer_question

    logger = logging.getLogger("qa")

    input_folder = args.input
    question = args.query

    # Ingest documents
    print("\n" + "=" * 60)
    print("  Loading Documents & Models for QA")
    print("=" * 60)
    documents = ingest_documents(input_folder)

    # Clean text
    cleaned_documents = {}
    for filename, text in documents.items():
        if text is not None:
            cleaned_documents[filename] = clean_text(text)
        else:
            cleaned_documents[filename] = None

    # Build search index
    engine = SemanticSearchEngine()
    engine.build_index(cleaned_documents)

    # Answer question
    print("\n" + "=" * 60)
    print(f"  Question: {question}")
    print("=" * 60)

    answer = answer_question(question, engine, top_k=args.top_k)
    print(f"\n  Answer: {answer}")
    print("\n" + "=" * 60 + "\n")


# ---------------------------------------------------------------------------
# CLI Argument Parser
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="AI Document Processor",
        description=(
            "A local AI system for document classification, "
            "data extraction, and semantic search."
        ),
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Enable verbose/debug logging.",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # --- process command ---
    proc_parser = subparsers.add_parser(
        "process",
        help="Ingest, classify, and extract data from PDF documents.",
    )
    proc_parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the folder containing PDF files.",
    )
    proc_parser.add_argument(
        "--output", "-o", default="output.json",
        help="Path for the output JSON file (default: output.json).",
    )
    proc_parser.add_argument(
        "--zero-shot", action="store_true",
        help="Enable zero-shot classification using bart-large-mnli (requires model download on first use).",
    )

    # --- search command ---
    search_parser = subparsers.add_parser(
        "search",
        help="Semantic search over documents.",
    )
    search_parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the folder containing PDF files.",
    )
    search_parser.add_argument(
        "--query", "-q", required=True,
        help="Search query (natural language).",
    )
    search_parser.add_argument(
        "--top-k", "-k", type=int, default=5,
        help="Number of results to return (default: 5).",
    )

    # --- qa command (bonus) ---
    qa_parser = subparsers.add_parser(
        "qa",
        help="(Bonus) Answer questions using local LLM.",
    )
    qa_parser.add_argument(
        "--input", "-i", required=True,
        help="Path to the folder containing PDF files.",
    )
    qa_parser.add_argument(
        "--query", "-q", required=True,
        help="Question to answer.",
    )
    qa_parser.add_argument(
        "--top-k", "-k", type=int, default=3,
        help="Number of context documents to retrieve (default: 3).",
    )

    return parser


# ---------------------------------------------------------------------------
# Main Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    setup_logging(verbose=getattr(args, "verbose", False))

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "process": cmd_process,
        "search": cmd_search,
        "qa": cmd_qa,
    }

    cmd_func = commands.get(args.command)
    if cmd_func:
        cmd_func(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
