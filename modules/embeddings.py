"""Embedding generation using Sentence Transformers (all-MiniLM-L6-v2)."""

from functools import lru_cache
from typing import Dict, List, Optional

import numpy as np
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Raised when loading the embedding model or encoding text fails."""


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    """Safely L2-normalize a 2D array of embeddings row-wise."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Avoid division by zero if any vector has zero norm.
    norms = np.where(norms == 0.0, 1.0, norms)
    return (vectors / norms).astype(np.float32)


@lru_cache(maxsize=1)
def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load and cache the SentenceTransformer model once per process."""
    try:
        # Prefer the local Hugging Face cache first for instant offline startup.
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        try:
            return SentenceTransformer(model_name)
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to load embedding model '{model_name}'. "
                "If this is the first run, ensure internet access is available to download "
                f"the model from Hugging Face, or verify local model cache. Details: {exc}"
            ) from exc


def generate_chunk_embeddings(
    chunks: List[Dict[str, object]],
    model: Optional[SentenceTransformer] = None,
) -> np.ndarray:
    """Generate normalized float32 embeddings for processed text chunks."""
    if not chunks:
        raise EmbeddingError("Cannot generate embeddings for an empty chunk list.")

    texts = [str(chunk.get("text", "")).strip() for chunk in chunks]
    if any(not text for text in texts):
        raise EmbeddingError(
            "Encountered one or more empty text chunks while generating embeddings."
        )

    active_model = model if model is not None else load_embedding_model()

    try:
        raw_embeddings = active_model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to encode document chunks into embeddings: {exc}"
        ) from exc

    embeddings = np.asarray(raw_embeddings, dtype=np.float32)
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    return np.ascontiguousarray(_l2_normalize(embeddings), dtype=np.float32)


def generate_query_embedding(
    query: str,
    model: Optional[SentenceTransformer] = None,
) -> np.ndarray:
    """Generate a normalized float32 embedding vector (shape 1 x D) for a user question."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise EmbeddingError("Please enter a non-empty question before searching.")

    active_model = model if model is not None else load_embedding_model()

    try:
        raw_embedding = active_model.encode(
            [cleaned_query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to generate an embedding for your question: {exc}"
        ) from exc

    embedding = np.asarray(raw_embedding, dtype=np.float32)
    if embedding.ndim == 1:
        embedding = embedding.reshape(1, -1)

    return np.ascontiguousarray(_l2_normalize(embedding), dtype=np.float32)
