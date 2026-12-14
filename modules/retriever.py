"""Similarity retrieval using FAISS IndexFlatIP and configurable thresholds."""

from typing import Dict, List, Optional

import faiss
from sentence_transformers import SentenceTransformer

from modules.embeddings import EmbeddingError, generate_query_embedding

DEFAULT_TOP_K = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.30

_FOLLOW_UP_PRONOUNS = {
    "it",
    "its",
    "they",
    "them",
    "their",
    "this",
    "that",
    "these",
    "those",
}


class RetrievalError(Exception):
    """Raised when retrieval cannot be executed due to invalid state or inputs."""


def build_contextual_query(
    question: str,
    chat_history: Optional[List[Dict[str, object]]] = None,
) -> str:
    """Augment short or pronoun-based follow-up questions with the previous user question."""
    cleaned_question = (question or "").strip()
    if not cleaned_question or not chat_history:
        return cleaned_question

    tokens = [token.strip(".,?!:;\"'()").lower() for token in cleaned_question.split()]
    uses_pronoun = any(token in _FOLLOW_UP_PRONOUNS for token in tokens)
    is_very_short_follow_up = len(tokens) <= 4 and (
        uses_pronoun or cleaned_question.lower().startswith(("what about", "how about", "and "))
    )

    if not uses_pronoun and not is_very_short_follow_up:
        return cleaned_question

    # Find the most recent user message prior to the current question.
    for message in reversed(chat_history):
        if message.get("role") == "user":
            prev_text = str(message.get("content", "")).strip()
            if prev_text and prev_text.lower() != cleaned_question.lower():
                return f"{prev_text} {cleaned_question}"

    return cleaned_question


def retrieve_relevant_chunks(
    question: str,
    index: Optional[faiss.IndexFlatIP],
    chunks: Optional[List[Dict[str, object]]],
    model: Optional[SentenceTransformer] = None,
    top_k: int = DEFAULT_TOP_K,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> List[Dict[str, object]]:
    """Search FAISS for top-k chunks exceeding the similarity threshold.

    Returns a list of dicts containing text, source metadata, URL, and similarity score.
    Returns an empty list when no chunks meet the similarity threshold.
    """
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise RetrievalError("Question cannot be empty.")

    if index is None or int(index.ntotal) == 0:
        raise RetrievalError(
            "Knowledge base is not indexed yet. Click 'Process Healthcare Knowledge' first."
        )

    if not chunks:
        raise RetrievalError("No processed knowledge chunks are available for retrieval.")

    if top_k <= 0:
        raise RetrievalError("top_k must be a positive integer.")

    try:
        query_embedding = generate_query_embedding(cleaned_question, model=model)
    except EmbeddingError as exc:
        raise RetrievalError(str(exc)) from exc

    search_k = min(top_k, int(index.ntotal))
    try:
        scores, indices = index.search(query_embedding, search_k)
    except Exception as exc:
        raise RetrievalError(f"FAISS similarity search failed: {exc}") from exc

    if scores.size == 0 or indices.size == 0:
        return []

    results: List[Dict[str, object]] = []
    for raw_score, raw_idx in zip(scores[0], indices[0]):
        idx = int(raw_idx)
        score = float(raw_score)

        # FAISS returns -1 for missing slots if fewer than k vectors exist.
        if idx < 0 or idx >= len(chunks):
            continue

        if score < similarity_threshold:
            continue

        chunk = chunks[idx]
        results.append(
            {
                "chunk_id": chunk.get("chunk_id", f"chunk_{idx}"),
                "text": str(chunk.get("text", "")),
                "source_file": str(chunk.get("source_file", "Unknown file")),
                "topic": str(chunk.get("topic", "Healthcare Education")),
                "source_name": str(chunk.get("source_name", "Unknown Source")),
                "source_url": str(chunk.get("source_url", "")),
                "last_reviewed": str(chunk.get("last_reviewed", "")),
                "score": round(score, 4),
            }
        )

    return results
