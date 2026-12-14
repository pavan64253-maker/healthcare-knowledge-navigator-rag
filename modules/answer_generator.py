"""Local LLM answer generation via Ollama (Llama 3.2) with strict healthcare safety."""

import re
from typing import Dict, List, Optional, Tuple

import ollama

DEFAULT_MODEL_NAME = "llama3.2"

MEDICAL_DISCLAIMER = (
    "This assistant provides general healthcare educational information only. "
    "It does not provide medical diagnosis or treatment. Consult a qualified "
    "healthcare professional for personal medical concerns."
)

_EMERGENCY_PATTERNS = [
    r"\bchest pain\b",
    r"\bpressure in (?:my|the) chest\b",
    r"\bcan(?:'t| not) breathe\b",
    r"\bdifficulty breathing\b",
    r"\bshortness of breath\b",
    r"\bheart attack\b",
    r"\bstroke\b",
    r"\bunconscious\b",
    r"\bpassed out\b",
    r"\bseizure\b",
    r"\bsevere bleeding\b",
    r"\bsuicid(?:e|al)\b",
    r"\boverdose\b",
    r"\bemergency\b",
    r"\b911\b",
]

_SYSTEM_PROMPT = """You are the Healthcare Knowledge Navigator, an educational healthcare assistant.
Follow these strict rules without exception:
1. Answer ONLY using the Retrieved Context provided below. Do not use outside medical claims or invent facts.
2. Do NOT diagnose diseases, prescribe medications, or recommend changing any medication dosage.
3. Explain healthcare concepts in clear, simple, beginner-friendly language.
4. Clearly distinguish general educational information from personal medical advice.
5. Do NOT claim that your answers are medically verified.
6. If the retrieved context does not contain enough information to answer the question, clearly state that the information is not available in the knowledge base.
7. Include the source document names (e.g., diabetes.txt, CDC) used to form your answer.
8. If the question involves urgent or emergency warning signs, remind the user to seek immediate help from local emergency services or a nearby medical facility."""


class AnswerGenerationError(Exception):
    """Raised when local Ollama inference fails."""


def is_emergency_query(question: str) -> bool:
    """Detect whether the user's question mentions emergency or urgent warning signs."""
    lowered = (question or "").lower()
    return any(re.search(pattern, lowered) for pattern in _EMERGENCY_PATTERNS)


def _extract_model_names(models_response: object) -> List[str]:
    """Normalize Ollama list() output across ollama-python versions."""
    raw_models = []
    if isinstance(models_response, dict):
        raw_models = models_response.get("models", []) or []
    elif hasattr(models_response, "models"):
        raw_models = getattr(models_response, "models") or []

    names: List[str] = []
    for item in raw_models:
        if isinstance(item, dict):
            name = item.get("model") or item.get("name") or ""
        else:
            name = getattr(item, "model", None) or getattr(item, "name", "") or ""
        if name:
            names.append(str(name))
    return names


def check_ollama_status(model_name: str = DEFAULT_MODEL_NAME) -> Tuple[bool, str]:
    """Check whether local Ollama is reachable and whether the target model is installed."""
    try:
        client = ollama.Client(timeout=5.0)
        response = client.list()
    except Exception as exc:
        return (
            False,
            f"Ollama is not reachable ({exc}). Start the Ollama app or run 'ollama serve'.",
        )

    installed_models = _extract_model_names(response)
    base_target = model_name.split(":")[0].lower()
    has_model = any(
        m.lower() == model_name.lower() or m.split(":")[0].lower() == base_target
        for m in installed_models
    )
    if not has_model:
        return (
            False,
            f"Ollama is running, but '{model_name}' is not installed. "
            f"Run 'ollama pull {model_name}' in a terminal.",
        )

    return True, f"Ollama is ready with model '{model_name}'."


def _build_context_block(retrieved_chunks: List[Dict[str, object]]) -> str:
    """Format retrieved chunks and their source metadata into a grounded prompt block."""
    sections: List[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        source_file = chunk.get("source_file", "unknown.txt")
        source_name = chunk.get("source_name", "Unknown Source")
        source_url = chunk.get("source_url", "")
        score = chunk.get("score", 0.0)
        text = chunk.get("text", "")
        sections.append(
            f"[Passage {idx}]\n"
            f"Source Document: {source_file}\n"
            f"Source Organization: {source_name}\n"
            f"Source URL: {source_url}\n"
            f"Similarity Score: {score}\n"
            f"Content: {text}"
        )
    return "\n\n".join(sections)


def _build_messages(
    question: str,
    retrieved_chunks: List[Dict[str, object]],
    chat_history: Optional[List[Dict[str, object]]] = None,
) -> List[Dict[str, str]]:
    """Construct chat messages for Ollama using system rules, recent turns, and RAG context."""
    messages: List[Dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]

    # Include up to the last 2 prior exchanges (4 messages) for follow-up continuity.
    if chat_history:
        recent = [
            msg
            for msg in chat_history[-4:]
            if msg.get("role") in {"user", "assistant"} and msg.get("content")
        ]
        for msg in recent:
            messages.append(
                {
                    "role": str(msg["role"]),
                    "content": str(msg["content"]),
                }
            )

    context_block = _build_context_block(retrieved_chunks)
    user_prompt = (
        "Use ONLY the following Retrieved Context to answer the user's question.\n\n"
        f"Retrieved Context:\n{context_block}\n\n"
        f"User Question: {question}\n\n"
        "Provide a clear, concise educational answer grounded strictly in the retrieved context, "
        "and mention the relevant source document(s)."
    )
    messages.append({"role": "user", "content": user_prompt})
    return messages


def generate_answer(
    question: str,
    retrieved_chunks: List[Dict[str, object]],
    chat_history: Optional[List[Dict[str, object]]] = None,
    model_name: str = DEFAULT_MODEL_NAME,
) -> Dict[str, object]:
    """Generate a grounded educational response using local Ollama (Llama 3.2)."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise AnswerGenerationError("Please enter a valid question.")

    emergency_detected = is_emergency_query(cleaned_question)
    emergency_banner = (
        "**Important Safety Notice:** If you or someone else is experiencing severe or "
        "life-threatening symptoms (such as chest pain, severe shortness of breath, sudden "
        "weakness, or loss of consciousness), please seek immediate help from local emergency "
        "services (such as 911) or go to the nearest medical facility right away.\n\n"
    )

    # Hard retrieval gate: never call the LLM without relevant retrieved context.
    if not retrieved_chunks:
        out_of_scope_msg = (
            "I could not find sufficiently relevant information in the current healthcare "
            "knowledge base to answer your question.\n\n"
            "This assistant only answers questions covered by the included educational documents: "
            "**Diabetes**, **High Blood Pressure (Hypertension)**, **Nutrition & Balanced Diet**, "
            "**Heart Health & Physical Activity**, and **Respiratory Health**.\n\n"
            "Try rephrasing your question around one of those topics, or consult a qualified "
            "healthcare professional for personalized information."
        )
        if emergency_detected:
            out_of_scope_msg = emergency_banner + out_of_scope_msg
        return {
            "answer": out_of_scope_msg,
            "sources": [],
            "grounded": False,
            "emergency_notice": emergency_detected,
        }

    messages = _build_messages(
        question=cleaned_question,
        retrieved_chunks=retrieved_chunks,
        chat_history=chat_history,
    )

    try:
        client = ollama.Client()
        response = client.chat(
            model=model_name,
            messages=messages,
            options={"temperature": 0.2},
        )
    except Exception as exc:
        err_text = str(exc).lower()
        if "not found" in err_text or "pull" in err_text or "404" in err_text:
            raise AnswerGenerationError(
                f"The '{model_name}' model is not installed in Ollama. "
                f"Please run `ollama pull {model_name}` in your terminal and try again."
            ) from exc
        if (
            "connect" in err_text
            or "refused" in err_text
            or "11434" in err_text
            or "timeout" in err_text
        ):
            raise AnswerGenerationError(
                "Could not connect to the local Ollama service at http://localhost:11434. "
                "Please ensure Ollama is installed and running (`ollama serve`), then try again."
            ) from exc
        raise AnswerGenerationError(
            f"An error occurred while generating an answer with Ollama: {exc}"
        ) from exc

    if isinstance(response, dict):
        answer_text = str(response.get("message", {}).get("content", "")).strip()
    else:
        message_obj = getattr(response, "message", None)
        answer_text = str(getattr(message_obj, "content", "")).strip()

    if not answer_text:
        raise AnswerGenerationError(
            "Ollama returned an empty response. Please try asking your question again."
        )

    if emergency_detected and "emergency" not in answer_text.lower():
        answer_text = emergency_banner + answer_text

    return {
        "answer": answer_text,
        "sources": retrieved_chunks,
        "grounded": True,
        "emergency_notice": emergency_detected,
    }
