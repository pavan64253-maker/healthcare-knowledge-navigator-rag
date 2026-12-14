# Healthcare Knowledge Navigator – RAG Assistant

An educational, privacy-first **Retrieval-Augmented Generation (RAG)** assistant built with **Python**, **Streamlit**, **Sentence Transformers (`all-MiniLM-L6-v2`)**, **FAISS**, and **Ollama (`llama3.2`)**.

> **Healthcare Safety Disclaimer:** This assistant provides general healthcare educational information only. It does not provide medical diagnosis or treatment. Consult a qualified healthcare professional for personal medical concerns.

---

## 1. Project Overview

The **Healthcare Knowledge Navigator** enables users to explore curated educational healthcare topics through semantic document search and locally hosted LLM responses. Instead of sending queries to external cloud APIs, all embeddings, vector indexing, and text generation run locally on your machine.

---

## 2. Project Objectives

- Build a clean, beginner-friendly, end-to-end RAG application from scratch without heavy orchestration frameworks.
- Ground every generated answer strictly in trusted public educational `.txt` documents stored in `data/`.
- Enforce retrieval thresholds and safety guardrails to reject out-of-scope queries and handle emergency keywords responsibly.
- Present transparent source citations (document name, source URL, review status, retrieved passage, and similarity score) beneath every response.

---

## 3. Technology Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core application logic |
| **Frontend** | Streamlit | Interactive chat and knowledge base UI |
| **Embeddings** | Sentence Transformers (`all-MiniLM-L6-v2`) | Convert text chunks and questions into dense vectors |
| **Vector Store** | FAISS (`IndexFlatIP`) | Fast cosine similarity search on normalized vectors |
| **Local LLM** | Ollama (`llama3.2`) | Local context-grounded answer generation |
| **Numerics** | NumPy | `float32` array formatting and vector L2 normalization |

---

## 4. RAG Architecture

```mermaid
flowchart TD
    subgraph Phase1["Phase 1: Knowledge Processing"]
        A["data/*.txt Documents"] --> B["text_processing.py<br/>Clean & Chunk (~100 words, 20 overlap)"]
        B --> C["embeddings.py<br/>all-MiniLM-L6-v2 + L2 Normalize (float32)"]
        C --> D["vector_store.py<br/>FAISS IndexFlatIP (In-Memory)"]
    end

    subgraph Phase2["Phase 2: Question Processing & Generation"]
        E["User Question (Streamlit Chat)"] --> F["retriever.py<br/>Follow-up Context + Query Embedding"]
        F --> G["FAISS Similarity Search (Top-3)"]
        G --> H{"Similarity >= Threshold?"}
        H -- "No" --> I["Safe Out-of-Scope Message<br/>(No LLM Hallucination)"]
        H -- "Yes" --> J["answer_generator.py<br/>Safety Rules + Grounded Prompt"]
        J --> K["Local Ollama (Llama 3.2)"]
        K --> L["Display Answer + Source Cards"]
    end

    D --> G
```

---

## 5. Complete Project Workflow

1. **Launch App**: The user opens the Streamlit application (`streamlit run app.py`).
2. **Process Knowledge Base**: Clicking **Process Healthcare Knowledge** loads the `.txt` files from `data/`, extracts metadata, cleans text, and splits each document into ~100-word overlapping chunks (20-word overlap).
3. **Embed & Index**: `all-MiniLM-L6-v2` encodes chunks into L2-normalized NumPy `float32` vectors, which are stored in a FAISS `IndexFlatIP` index.
4. **Ask Questions**: The user submits a question or selects an example question from the sidebar.
5. **Retrieve Context**: The question is embedded and searched against FAISS to retrieve the top 3 chunks meeting the configured similarity threshold.
6. **Safety & Threshold Gate**: If no chunk meets the threshold, the assistant informs the user that the topic is unavailable in the knowledge base. Emergency-related phrases trigger an urgent care notice.
7. **Generate Grounded Answer**: Retrieved chunks and safety instructions are sent to local Ollama running `llama3.2`.
8. **Display Results**: Streamlit renders the answer alongside expandable source cards showing the exact retrieved passages, URLs, and similarity scores.

---

## 6. Folder Structure

```text
Health-Care-Rag-Project/
├── data/
│   ├── diabetes.txt
│   ├── blood_pressure.txt
│   ├── nutrition.txt
│   ├── heart_health.txt
│   └── respiratory_health.txt
├── modules/
│   ├── __init__.py
│   ├── text_processing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   └── answer_generator.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 7. Module Descriptions

- **`modules/text_processing.py`**: Loads `.txt` files from `data/`, parses metadata headers (`Topic`, `Source Name`, `Source URL`, `Last Reviewed`), cleans text, and creates ~100-word chunks with 20-word overlap while preserving metadata.
- **`modules/embeddings.py`**: Loads and caches `all-MiniLM-L6-v2`, encodes chunks and user queries, L2-normalizes vectors, and returns contiguous NumPy `float32` arrays.
- **`modules/vector_store.py`**: Builds a FAISS `IndexFlatIP` vector index from normalized embeddings and handles empty/invalid inputs safely.
- **`modules/retriever.py`**: Handles follow-up context enrichment, embeds the search query, searches FAISS for the top 3 matches, filters by similarity threshold, and returns structured source results.
- **`modules/answer_generator.py`**: Checks local Ollama availability, builds grounded safety-focused prompts, detects emergency queries, enforces the empty-retrieval gate, and calls `llama3.2` via Ollama.
- **`app.py`**: Integrates all modules into a clean white-and-light-blue Streamlit UI with hero section, disclaimer banner, knowledge base metrics, chat history, follow-up support, and source cards.

---

## 8. Installation Instructions (Windows / VS Code)

1. Open the project folder in **VS Code**.
2. Open a PowerShell terminal in VS Code and create a virtual environment:
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```
3. Install Python dependencies:
   ```powershell
   pip install -r requirements.txt
   ```

---

## 9. Ollama Installation

1. Download and install Ollama for Windows from [https://ollama.com/download](https://ollama.com/download).
2. Verify installation in PowerShell:
   ```powershell
   ollama --version
   ```
3. Start the Ollama service (or launch the Ollama desktop app):
   ```powershell
   ollama serve
   ```

---

## 10. Llama 3.2 Setup

Pull the `llama3.2` model locally (only required once):

```powershell
ollama pull llama3.2
```

Verify the model is available:

```powershell
ollama list
```

---

## 11. Application Execution Instructions

With your virtual environment activated and Ollama running, start Streamlit:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal (usually `http://localhost:8501`), click **Process Healthcare Knowledge**, and start asking questions.

---

## 12. Example Questions

Supported knowledge-base questions:
- *What is diabetes?*
- *What is the role of insulin?*
- *What is hypertension?*
- *What are common risk factors for high blood pressure?*
- *What is a balanced diet?*
- *Why is physical activity important?*
- *What are common respiratory health concerns?*
- *What are healthy habits for heart health?*

Out-of-scope test questions (should be rejected politely when below the similarity threshold):
- *What is the capital of France?*
- *Write Python code to sort a list.*
- *What dosage of metformin should I take?*

---

## 13. Features

- 100% local RAG pipeline (no cloud LLM API keys required).
- Clean white and light-blue healthcare interface built in Streamlit.
- Cached `all-MiniLM-L6-v2` model loading and duplicate-processing guard for unchanged files.
- Configurable cosine similarity threshold slider in the sidebar.
- Session chat history with follow-up question support and **Clear Chat** button.
- Transparent source cards showing document name, source URL, review status, passage text, and similarity score.
- Built-in healthcare safety rules, emergency notice detection, and clear error messages without Python tracebacks.

---

## 14. Limitations

- **In-Memory Vector Index**: The FAISS index is stored in session memory only; restarting the Streamlit app requires clicking **Process Healthcare Knowledge** again.
- **Educational Scope**: Only the 5 `.txt` documents in `data/` are indexed. Questions outside those topics will not be answered.
- **Source Verification Status**: The sample documents summarize public educational guidance and are marked for editorial verification against live source pages before clinical or public deployment.
- **Local Hardware Speed**: Response generation speed with `llama3.2` depends on your local CPU/GPU resources.

---

## 15. Healthcare Safety Disclaimer

> This assistant provides general healthcare educational information only. It does not provide medical diagnosis or treatment. Consult a qualified healthcare professional for personal medical concerns.

For urgent or emergency symptoms, always contact local emergency services or visit the nearest medical facility immediately.

---

## 16. Future Improvements

- Persist the FAISS index and chunk metadata to disk so reprocessing is not needed across restarts.
- Add automated unit and integration tests for retrieval thresholds and safety gates.
- Support additional curated, peer-reviewed public health `.txt` topics.
- Add streaming token output from Ollama for faster perceived response times.
