"""
search.py — Semantic Search Engine

Builds a FAISS vector index over document embeddings using sentence-transformers.
Supports natural language queries to find documents by meaning.

Model: all-MiniLM-L6-v2 (80MB, fast, high-quality 384-dim embeddings)
Index: FAISS IndexFlatIP (inner product / cosine similarity)
"""

import logging
import numpy as np
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Embedding Model
# ---------------------------------------------------------------------------

_model = None


def _get_embedding_model():
    """Lazy-load the sentence-transformers model (local-first, offline-safe)."""
    global _model
    if _model is None:
        import os
        from sentence_transformers import SentenceTransformer

        # Try local bundled model first (offline support)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        local_model_path = os.path.join(project_root, "models", "all-MiniLM-L6-v2")

        if os.path.isdir(local_model_path):
            logger.info("Loading embedding model from local path...")
            _model = SentenceTransformer(local_model_path, device="cpu")
        else:
            logger.info("Local model not found, downloading all-MiniLM-L6-v2...")
            _model = SentenceTransformer("all-MiniLM-L6-v2", device="cpu")

        logger.info("Embedding model loaded.")
    return _model


# ---------------------------------------------------------------------------
# FAISS Index
# ---------------------------------------------------------------------------

class SemanticSearchEngine:
    """
    A semantic search engine over a collection of documents.

    Uses sentence-transformers for embeddings and FAISS for fast
    similarity search.
    """

    def __init__(self):
        self.index = None
        self.filenames: List[str] = []
        self.texts: List[str] = []
        self.embeddings: Optional[np.ndarray] = None

    def build_index(self, documents: Dict[str, Optional[str]]) -> None:
        """
        Build the FAISS index from document texts.

        Args:
            documents: Dict mapping filename → text (None entries are skipped).
        """
        import faiss

        model = _get_embedding_model()

        # Filter out unreadable documents
        self.filenames = []
        self.texts = []
        for filename, text in sorted(documents.items()):
            if text is not None:
                self.filenames.append(filename)
                self.texts.append(text)

        if not self.texts:
            logger.warning("No readable documents to index.")
            return

        logger.info("Embedding %d documents...", len(self.texts))
        self.embeddings = model.encode(
            self.texts,
            show_progress_bar=True,
            normalize_embeddings=True,  # For cosine similarity via inner product
        )

        # Build FAISS index (inner product = cosine similarity when normalized)
        dimension = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(self.embeddings.astype(np.float32))

        logger.info(
            "FAISS index built: %d documents, %d dimensions",
            self.index.ntotal, dimension,
        )

    def search(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[Tuple[str, float, str]]:
        """
        Search for documents matching the query.

        Args:
            query: Natural language search query.
            top_k: Number of results to return.

        Returns:
            List of (filename, score, text_snippet) tuples, sorted by relevance.
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("Index is empty. Build the index first.")
            return []

        model = _get_embedding_model()

        # Embed the query
        query_embedding = model.encode(
            [query],
            normalize_embeddings=True,
        ).astype(np.float32)

        # Search
        scores, indices = self.index.search(query_embedding, min(top_k, len(self.texts)))

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue  # FAISS returns -1 for empty slots
            filename = self.filenames[idx]
            # Create a snippet (first 200 chars)
            snippet = self.texts[idx][:200].replace("\n", " ").strip()
            if len(self.texts[idx]) > 200:
                snippet += "..."
            results.append((filename, float(score), snippet))

        return results
