"""FAISS vector store utilities using IndexFlatIP for cosine similarity search."""

import faiss
import numpy as np


class VectorStoreError(Exception):
    """Raised when creating or querying the FAISS index fails."""


def create_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatIP:
    """Create and populate a FAISS IndexFlatIP index from normalized float32 vectors."""
    if embeddings is None:
        raise VectorStoreError("Cannot build FAISS index: embeddings are missing.")

    vector_array = np.asarray(embeddings, dtype=np.float32)
    if vector_array.ndim != 2 or vector_array.shape[0] == 0 or vector_array.shape[1] == 0:
        raise VectorStoreError(
            "Cannot build FAISS index: embeddings must be a non-empty 2D array."
        )

    vector_array = np.ascontiguousarray(vector_array, dtype=np.float32)
    dimension = int(vector_array.shape[1])

    try:
        index = faiss.IndexFlatIP(dimension)
        index.add(vector_array)
    except Exception as exc:
        raise VectorStoreError(f"Failed to build FAISS vector index: {exc}") from exc

    return index


def get_index_vector_count(index: faiss.IndexFlatIP | None) -> int:
    """Return the number of vectors currently stored in the FAISS index."""
    if index is None:
        return 0
    return int(index.ntotal)
