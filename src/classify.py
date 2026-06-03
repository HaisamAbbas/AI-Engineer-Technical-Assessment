"""
classify.py — Document Classification

Two-tier classification strategy:
  Tier 1: Fast keyword/pattern matching (deterministic, reliable)
  Tier 2: Zero-shot transformer classification (fallback for ambiguous docs)

Categories: Invoice, Resume, Utility Bill, Other, Unclassifiable
"""

import re
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

# Valid document classes
CLASSES = ["Invoice", "Resume", "Utility Bill", "Other", "Unclassifiable"]

# ---------------------------------------------------------------------------
# Tier 1 — Keyword / Pattern Matching
# ---------------------------------------------------------------------------

# Each rule is a tuple of (pattern, weight) — higher weight = more distinctive
KEYWORD_RULES = {
    "Invoice": [
        (r"\binvoice\b", 3),
        (r"\btotal\s*amount\b", 2),
        (r"\bINV[-#]\d+", 3),
        (r"\bthank you for your business\b", 2),
        (r"\bcompany\b", 1),
        (r"\bdate\b", 1),
    ],
    "Resume": [
        (r"\bemail\s*:", 2),
        (r"\bphone\s*:", 2),
        (r"\bexperience\s*:", 3),
        (r"\bsummary\s*:", 2),
        (r"\bskills?\b", 2),
        (r"\beducation\b", 2),
        (r"[\w.+-]+@[\w-]+\.[\w.]+", 2),  # email address pattern
    ],
    "Utility Bill": [
        (r"\baccount\s*number\b", 3),
        (r"\bkwh\b", 3),
        (r"\bamount\s*due\b", 3),
        (r"\bbilling\s*date\b", 2),
        (r"\butility\s*provider\b", 3),
        (r"\busage\b", 1),
    ],
}

# Minimum weighted score to classify confidently
MIN_SCORE_THRESHOLD = 4


def _keyword_classify(text: str) -> Optional[str]:
    """
    Classify document using weighted keyword pattern matching.

    Returns the class label if confident, or None if ambiguous.
    """
    text_lower = text.lower()
    scores = {}

    for label, patterns in KEYWORD_RULES.items():
        total_score = 0
        for pattern, weight in patterns:
            if re.search(pattern, text_lower):
                total_score += weight
        scores[label] = total_score

    # Find the best match
    best_label = max(scores, key=scores.get)
    best_score = scores[best_label]

    # Check confidence threshold
    if best_score >= MIN_SCORE_THRESHOLD:
        # Ensure clear winner (best score > second best)
        second_best = sorted(scores.values(), reverse=True)[1]
        if best_score > second_best:
            return best_label

    return None  # Not confident enough


# ---------------------------------------------------------------------------
# Tier 2 — Zero-Shot Transformer Classification
# ---------------------------------------------------------------------------

_zero_shot_pipeline = None


def _get_zero_shot_pipeline():
    """Lazy-load the zero-shot classification pipeline."""
    global _zero_shot_pipeline
    if _zero_shot_pipeline is None:
        try:
            from transformers import pipeline
            logger.info("Loading zero-shot classification model...")
            _zero_shot_pipeline = pipeline(
                "zero-shot-classification",
                model="facebook/bart-large-mnli",
                device=-1,  # CPU
            )
            logger.info("Zero-shot model loaded successfully.")
        except Exception as e:
            logger.warning(
                "Could not load zero-shot model: %s. "
                "Falling back to keyword-only classification.", str(e)
            )
            _zero_shot_pipeline = False  # Mark as unavailable
    return _zero_shot_pipeline


def _zero_shot_classify(text: str) -> str:
    """
    Classify document using zero-shot transformer model.

    Returns the class label.
    """
    classifier = _get_zero_shot_pipeline()
    if not classifier:
        return "Other"

    candidate_labels = ["invoice", "resume", "utility bill", "other"]

    # Truncate text to avoid token limits
    truncated_text = text[:512]

    result = classifier(truncated_text, candidate_labels)
    best_label = result["labels"][0]
    best_score = result["scores"][0]

    logger.debug(
        "Zero-shot result: %s (%.2f)", best_label, best_score
    )

    if best_score < 0.4:
        return "Other"

    # Map to our standard labels
    label_map = {
        "invoice": "Invoice",
        "resume": "Resume",
        "utility bill": "Utility Bill",
        "other": "Other",
    }
    return label_map.get(best_label, "Other")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def classify_documents(
    documents: Dict[str, Optional[str]],
    use_zero_shot: bool = True,
) -> Dict[str, str]:
    """
    Classify all documents into categories.

    Args:
        documents: Dict mapping filename → extracted text (None = corrupt).
        use_zero_shot: Whether to use zero-shot classification as fallback.

    Returns:
        Dict mapping filename → class label.
    """
    classifications: Dict[str, str] = {}

    for filename, text in documents.items():
        # Handle unreadable/corrupt files
        if text is None:
            classifications[filename] = "Unclassifiable"
            logger.info("  %s → Unclassifiable (corrupt/unreadable)", filename)
            continue

        # Tier 1: Keyword matching
        keyword_result = _keyword_classify(text)
        if keyword_result:
            classifications[filename] = keyword_result
            logger.info(
                "  %s → %s (keyword match)", filename, keyword_result
            )
            continue

        # Tier 2: Zero-shot classification (if enabled)
        if use_zero_shot:
            zs_result = _zero_shot_classify(text)
            classifications[filename] = zs_result
            logger.info(
                "  %s → %s (zero-shot)", filename, zs_result
            )
        else:
            classifications[filename] = "Other"
            logger.info("  %s → Other (no confident match)", filename)

    return classifications
