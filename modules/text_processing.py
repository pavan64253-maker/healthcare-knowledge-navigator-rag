"""Document loading, metadata extraction, cleaning, and chunking utilities."""

from pathlib import Path
import re
from typing import Dict, List, Tuple


class DocumentProcessingError(Exception):
    """Raised when healthcare documents cannot be loaded or processed."""


def _parse_metadata_and_body(raw_text: str, filename: str) -> Tuple[Dict[str, str], str]:
    """Extract structured metadata header and body text from a document."""
    default_topic = Path(filename).stem.replace("_", " ").title()
    metadata: Dict[str, str] = {
        "topic": default_topic,
        "source_name": "Unknown Source",
        "source_url": "",
        "last_reviewed": "Marked for editorial review",
    }

    # Documents use '---' to separate the metadata header from the body.
    if "\n---" in raw_text:
        header_block, body_text = raw_text.split("\n---", maxsplit=1)
        for line in header_block.splitlines():
            if ":" not in line:
                continue
            key, value = line.split(":", maxsplit=1)
            normalized_key = key.strip().lower()
            cleaned_value = value.strip()
            if normalized_key == "topic" and cleaned_value:
                metadata["topic"] = cleaned_value
            elif normalized_key == "source name" and cleaned_value:
                metadata["source_name"] = cleaned_value
            elif normalized_key == "source url" and cleaned_value:
                metadata["source_url"] = cleaned_value
            elif normalized_key == "last reviewed" and cleaned_value:
                metadata["last_reviewed"] = cleaned_value
    else:
        body_text = raw_text

    return metadata, body_text


def clean_text(text: str) -> str:
    """Normalize line breaks and excessive whitespace while preserving readability."""
    if not text:
        return ""

    # Normalize Windows/Mac line endings and collapse repeated spaces/newlines.
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{2,}", " ", normalized)
    normalized = re.sub(r"\s+", " ", normalized)
    return normalized.strip()


def chunk_text(text: str, chunk_size: int = 100, overlap: int = 20) -> List[str]:
    """Split cleaned text into overlapping word-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size.")

    words = text.split()
    if not words:
        return []

    if len(words) <= chunk_size:
        return [" ".join(words)]

    chunks: List[str] = []
    step = chunk_size - overlap
    start = 0

    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words).strip()
        if chunk_str:
            chunks.append(chunk_str)

        if end >= len(words):
            break
        start += step

    return chunks


def load_and_process_documents(
    data_dir: str | Path = "data",
    chunk_size: int = 100,
    overlap: int = 20,
) -> Dict[str, object]:
    """Load all .txt files from data_dir, clean them, and split into metadata-rich chunks.

    Returns a dictionary containing:
        - chunks: List of chunk dicts with text and preserved source metadata.
        - total_documents: Count of non-empty documents processed.
        - total_chunks: Total number of valid chunks created.
        - warnings: List of non-fatal warnings (e.g., empty files skipped).
    """
    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        raise DocumentProcessingError(
            f"Knowledge base folder '{data_path}' was not found. "
            "Please make sure the 'data/' directory exists and contains .txt files."
        )

    txt_files = sorted(data_path.glob("*.txt"))
    if not txt_files:
        raise DocumentProcessingError(
            f"No .txt files were found in '{data_path}'. "
            "Add healthcare educational .txt files to the data folder."
        )

    all_chunks: List[Dict[str, object]] = []
    warnings: List[str] = []
    processed_doc_count = 0

    for file_path in txt_files:
        try:
            raw_content = file_path.read_text(encoding="utf-8")
        except OSError as exc:
            warnings.append(f"Could not read '{file_path.name}': {exc}")
            continue
        except UnicodeDecodeError:
            warnings.append(
                f"Skipped '{file_path.name}' because it is not valid UTF-8 text."
            )
            continue

        if not raw_content.strip():
            warnings.append(f"Skipped empty document '{file_path.name}'.")
            continue

        metadata, body_text = _parse_metadata_and_body(raw_content, file_path.name)
        cleaned_body = clean_text(body_text)

        if not cleaned_body:
            warnings.append(
                f"Skipped '{file_path.name}' because it contains no body text."
            )
            continue

        doc_chunks = chunk_text(cleaned_body, chunk_size=chunk_size, overlap=overlap)
        if not doc_chunks:
            warnings.append(
                f"Skipped '{file_path.name}' because no valid text chunks were produced."
            )
            continue

        processed_doc_count += 1
        for idx, text_segment in enumerate(doc_chunks):
            all_chunks.append(
                {
                    "chunk_id": f"{file_path.name}::chunk_{idx}",
                    "text": text_segment,
                    "source_file": file_path.name,
                    "topic": metadata["topic"],
                    "source_name": metadata["source_name"],
                    "source_url": metadata["source_url"],
                    "last_reviewed": metadata["last_reviewed"],
                    "chunk_index": idx,
                    "word_count": len(text_segment.split()),
                }
            )

    if processed_doc_count == 0 or not all_chunks:
        raise DocumentProcessingError(
            "No usable healthcare content could be extracted from the .txt files in "
            f"'{data_path}'. Please ensure the files contain non-empty educational text."
        )

    return {
        "chunks": all_chunks,
        "total_documents": processed_doc_count,
        "total_chunks": len(all_chunks),
        "warnings": warnings,
    }
