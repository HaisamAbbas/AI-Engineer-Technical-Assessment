"""
qa.py — (Bonus) Local Question-Answering with Open-Source LLM

Retrieval-Augmented Generation (RAG) pipeline:
  1. User asks a question
  2. Retrieve relevant documents via semantic search (FAISS)
  3. Feed retrieved context + question into a local LLM
  4. Return generated/extracted answer

Primary model: TinyLlama-1.1B-Chat (open-source generative LLM, ~2.2GB).
Fallback: deepset/minilm-uncased-squad2 (extractive QA, ~130MB) for
machines with limited RAM.
"""

import logging
from typing import Optional
from src.search import SemanticSearchEngine

logger = logging.getLogger(__name__)

_qa_pipeline = None
_qa_mode = None  # "generative" or "extractive"


def _get_qa_pipeline():
    """Lazy-load a local question-answering pipeline."""
    global _qa_pipeline, _qa_mode
    if _qa_pipeline is None:
        from transformers import pipeline as hf_pipeline

        # Primary: TinyLlama-1.1B-Chat (generative LLM, requires 8GB+ RAM)
        try:
            logger.info("Loading local QA model (TinyLlama-1.1B-Chat)...")
            _qa_pipeline = hf_pipeline(
                "text-generation",
                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                device=-1,  # CPU
                max_new_tokens=256,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
            )
            _qa_mode = "generative"
            logger.info("TinyLlama loaded successfully.")
            return _qa_pipeline
        except Exception as e:
            logger.warning(
                "TinyLlama could not be loaded (likely insufficient RAM): %s",
                str(e),
            )

        # Fallback: Extractive QA — tiny model (~130MB), works on any machine
        try:
            logger.info(
                "Falling back to extractive QA (minilm-squad2, ~130MB)..."
            )
            _qa_pipeline = hf_pipeline(
                "question-answering",
                model="deepset/minilm-uncased-squad2",
                device=-1,  # CPU
            )
            _qa_mode = "extractive"
            logger.info("Extractive QA model loaded successfully.")
        except Exception as e:
            logger.error("All QA models failed to load: %s", str(e))
            _qa_pipeline = False
    return _qa_pipeline


def answer_question(
    question: str,
    search_engine: SemanticSearchEngine,
    top_k: int = 3,
) -> Optional[str]:
    """
    Answer a question using retrieved document context and a local model.

    Uses TinyLlama-1.1B (generative) if the system has sufficient RAM,
    otherwise falls back to extractive QA (minilm-squad2).

    Args:
        question: The user's question.
        search_engine: A built SemanticSearchEngine instance.
        top_k: Number of documents to retrieve for context.

    Returns:
        Answer string, or error message if QA is unavailable.
    """
    # Step 1: Retrieve relevant documents
    results = search_engine.search(question, top_k=top_k)
    if not results:
        return "No relevant documents found to answer the question."

    # Step 2: Build context from retrieved documents
    context_parts = []
    for filename, score, snippet in results:
        idx = search_engine.filenames.index(filename)
        full_text = search_engine.texts[idx]
        context_parts.append(f"[{filename}]:\n{full_text}")

    context = "\n\n".join(context_parts)

    # Step 3: Load QA model
    qa_model = _get_qa_pipeline()
    if not qa_model:
        return (
            "QA model could not be loaded. "
            "Ensure 'transformers' and 'torch' are installed."
        )

    # Step 4: Answer using the loaded model
    try:
        if _qa_mode == "extractive":
            # Extractive QA — returns a span from the context
            result = qa_model(
                question=question,
                context=context[:4000],
            )
            answer = result["answer"]
            confidence = result["score"]
            source_files = [f for f, _, _ in results]
            return (
                f"{answer}\n"
                f"  (confidence: {confidence:.2%})\n"
                f"  Sources: {', '.join(source_files)}"
            )
        else:
            # Generative QA — TinyLlama with chat template
            prompt = (
                "<|system|>\n"
                "You are a helpful assistant. Answer the question based ONLY on "
                "the provided document context. If the answer is not in the context, "
                "say so.\n"
                "</s>\n"
                "<|user|>\n"
                f"Context:\n{context[:2000]}\n\n"
                f"Question: {question}\n"
                "</s>\n"
                "<|assistant|>\n"
            )
            output = qa_model(prompt)
            generated_text = output[0]["generated_text"]
            if "<|assistant|>" in generated_text:
                answer = generated_text.split("<|assistant|>")[-1].strip()
            else:
                answer = generated_text[len(prompt):].strip()
            return answer

    except Exception as e:
        logger.error("QA failed: %s", str(e))
        return f"Error generating answer: {str(e)}"
