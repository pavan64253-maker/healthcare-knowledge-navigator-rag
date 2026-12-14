"""Core RAG modules for the Healthcare Knowledge Navigator."""

from modules.text_processing import (
    DocumentProcessingError,
    load_and_process_documents,
)
from modules.embeddings import (
    EmbeddingError,
    load_embedding_model,
    generate_chunk_embeddings,
    generate_query_embedding,
)
from modules.vector_store import (
    VectorStoreError,
    create_faiss_index,
    get_index_vector_count,
)
from modules.retriever import (
    RetrievalError,
    build_contextual_query,
    retrieve_relevant_chunks,
)
from modules.answer_generator import (
    DEFAULT_MODEL_NAME,
    MEDICAL_DISCLAIMER,
    AnswerGenerationError,
    check_ollama_status,
    is_emergency_query,
    generate_answer,
)

__all__ = [
    "DocumentProcessingError",
    "load_and_process_documents",
    "EmbeddingError",
    "load_embedding_model",
    "generate_chunk_embeddings",
    "generate_query_embedding",
    "VectorStoreError",
    "create_faiss_index",
    "get_index_vector_count",
    "RetrievalError",
    "build_contextual_query",
    "retrieve_relevant_chunks",
    "DEFAULT_MODEL_NAME",
    "MEDICAL_DISCLAIMER",
    "AnswerGenerationError",
    "check_ollama_status",
    "is_emergency_query",
    "generate_answer",
]
