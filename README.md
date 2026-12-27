# Enterprise AI Agent Platform

An AI-powered platform built with FastAPI, designed to support document processing, semantic search, and Retrieval-Augmented Generation (RAG).

The project follows a modular architecture that separates API routes, services, LLM providers, embedding providers, document processing, and vector storage.

## Features

- **LLM text generation** using configurable prompts.
- **Prompt templates** with version management.
- **Structured output generation** using JSON Schema validation.
- **Document ingestion** from TXT and PDF files.
- **Document chunking** with configurable chunk size and overlap.
- **Text embeddings** using Sentence Transformers.
- **Semantic search** over document chunks.
- **Persistent vector storage** using Chroma.
- **Retrieval-Augmented Generation (RAG)** for context-based question answering.
- **Retrieval evaluation** with a dataset and retrieval metrics.
- **API documentation** provided by FastAPI and Swagger UI.
- **Unit tests** using pytest.

## Architecture

The application separates responsibilities into modular components:

```text
app/
├── api/
│   └── routes/
│       ├── ai.py
│       ├── documents.py
│       ├── embeddings.py
│       ├── rag.py
│       └── search.py
├── core/
│   └── config.py
├── documents/
│   ├── chunker.py
│   └── loaders/
├── embeddings/
│   ├── embedding_service.py
│   └── providers/
├── evaluation/
│   ├── evaluate_rag.py
│   ├── retrieval_dataset.json
│   ├── retrieval_evaluator.py
│   └── retrieval_metrics.py
├── llm/
│   ├── providers/
│   ├── errors.py
│   ├── schemas.py
│   └── validation.py
├── prompts/
│   ├── evaluation.py
│   ├── prompt_registry.py
│   └── templates.py
├── services/
│   ├── ai_service.py
│   ├── document_service.py
│   ├── rag_service.py
│   └── search_service.py
├── vectorstores/
│   ├── base.py
│   └── chroma.py
└── main.py
```

### Main components

| Component | Responsibility |
|---|---|
| API Routes | Expose application functionality through REST endpoints. |
| AIService | Coordinate LLM generation and prompt templates. |
| LLM Provider | Abstract the language model integration. |
| EmbeddingService | Generate embeddings for documents and queries. |
| DocumentService | Extract, chunk, embed, and ingest documents. |
| SearchService | Perform semantic search over stored chunks. |
| RAGService | Retrieve context and generate context-based answers. |
| ChromaVectorStore | Persist and retrieve document embeddings. |
| Prompt Registry | Manage registered prompt templates and versions. |
| Retrieval Evaluation | Evaluate retrieval quality using a dataset and metrics. |

## Tech Stack

- **Python**
- **FastAPI**
- **Uvicorn**
- **Pydantic**
- **LangChain**
- **LangChain Chroma**
- **ChromaDB**
- **Sentence Transformers**
- **Hugging Face**
- **Ollama**
- **Pytest**
- **HTTPX**

## Requirements

Before running the application, install:

- Python
- Ollama
- Git

The default language model is:

```text
qwen2.5:1.5b
```

The default embedding model is:

```text
intfloat/multilingual-e5-small
```

The embedding model is loaded through Hugging Face and may be downloaded on the first execution.

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/Santiagofer4/enterprise-ai-agent-platform.git
cd enterprise-ai-agent-platform
```

### 2. Create a virtual environment

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Start Ollama

Make sure Ollama is installed and running.

Pull the default model:

```bash
ollama pull qwen2.5:1.5b
```

## Configuration

The application uses environment variables to configure the LLM and embedding model.

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama API base URL. |
| `OLLAMA_MODEL` | `qwen2.5:1.5b` | Language model used for generation. |
| `OLLAMA_TIMEOUT` | `120` | LLM request timeout in seconds. |
| `DEFAULT_LLM_TEMPERATURE` | `0.7` | Default generation temperature. |
| `DEFAULT_LLM_MAX_TOKENS` | `512` | Default maximum generation tokens. |
| `DEFAULT_SYSTEM_PROMPT` | Application default | Default system prompt for generation. |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Embedding model used for documents and queries. |

## Running the Application

Start the FastAPI application from the project root:

```bash
python -m uvicorn app.main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

### API Documentation

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

ReDoc:

```text
http://127.0.0.1:8000/redoc
```

Health check:

```http
GET /health
```

## API Endpoints

### AI Generation

| Method | Endpoint