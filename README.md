# PIF RAG Chatbot

Simple Streamlit chatbot over the PIF Annual Report PDF using LangChain + Ollama + Chroma.

## Current Stack

- UI: `streamlit`
- LLM + embeddings: `langchain-ollama` (`ChatOllama`, `OllamaEmbeddings`)
- Vector store: `langchain-chroma` (`Chroma`)
- PDF loading: `langchain-community` (`PyPDFLoader`)

## Project Files

- `app.py`: Streamlit chatbot UI
- `src/rag_pipeline.py`: retrieval + prompt + generation chain
- `src/vectorstore.py`: builds Chroma collection from PDF chunks
- `src/text_splitter.py`: chunking logic
- `src/pdf_processong.py`: PDF loading + text cleaning

## Models Used

- Chat model: `llama3.1:8b`
- Embedding model: `nomic-embed-text-v2-moe:latest`
- Chroma collection name: `pif_rag`

## Prerequisites

- Python 3.11 (recommended)
- [Ollama](https://ollama.com/) installed

## Setup

1. Create virtual environment:

```bash
py -3.11 -m venv .venv
```

2. Activate it (PowerShell):

```bash
.\.venv\Scripts\Activate.ps1
```

3. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

4. Pull required Ollama models:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text-v2-moe:latest
```

5. Start Ollama server:

```bash
ollama serve
```

6. Build or rebuild the vector DB:

```bash
python src/vectorstore.py
```

## Run App

```bash
streamlit run app.py
```

## Troubleshooting

- If you see embedding dimension mismatch errors, rebuild the index:

```bash
python src/vectorstore.py
```

- If the app cannot answer, verify Ollama is running and both models are available:

```bash
ollama list
```

## Quick Checks

```bash
python -m compileall -q .
pytest -q
```

Note: current `tests/test_pdf_processing.py` is empty, so `pytest` may report no tests collected.
