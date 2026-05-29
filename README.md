# 🤖 Fine-Tuned AI Support Copilot
### Llama 3 · QLoRA · RAG · FastAPI · ChromaDB

> A production-grade AI developer assistant that answers Python errors, FastAPI issues, ML bugs, deployment problems, and LangChain errors — with fine-tuned responses, real-time documentation retrieval, and corrected code generation.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────────────┐
│                  FastAPI Backend                     │
│                                                     │
│  ┌─────────────┐    ┌──────────────────────────┐   │
│  │  RAG Engine │    │  Fine-Tuned Llama 3 Model │   │
│  │             │    │  (QLoRA Adapter)          │   │
│  │ ChromaDB    │───▶│                          │   │
│  │ Embeddings  │    │  + Instruction Tuning     │   │
│  │ Doc Chunks  │    │  + Context Injection      │   │
│  └─────────────┘    └──────────────────────────┘   │
└─────────────────────────────────────────────────────┘
    │
    ▼
┌──────────────────────┐
│  Structured Response │
│  • Explanation       │
│  • Root Cause        │
│  • Fixed Code        │
│  • Doc References    │
└──────────────────────┘
```

## What It Demonstrates

| Concept | Implementation |
|---|---|
| **Fine-tuning** | Llama 3 8B on curated developer Q&A |
| **QLoRA** | 4-bit quantization + LoRA adapters (PEFT) |
| **Instruction Tuning** | Custom prompt templates for debugging tasks |
| **RAG** | ChromaDB vector store + semantic retrieval |
| **Embeddings** | `nomic-embed-text` for doc chunking |
| **Vector DB** | Persistent ChromaDB with metadata filtering |
| **Production API** | FastAPI with streaming, auth, rate limiting |
| **LLM Evaluation** | ROUGE, BERTScore, custom rubric scoring |
| **Quantization** | bitsandbytes 4-bit for inference efficiency |

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Ingest Documentation

```bash
python scripts/ingest_docs.py --sources python fastapi langchain
```

### 3. Generate Synthetic Training Data

```bash
python scripts/generate_training_data.py --num-samples 2000
```

### 4. Fine-Tune the Model

```bash
python src/finetune/train.py \
  --model meta-llama/Meta-Llama-3-8B-Instruct \
  --data data/processed/train.jsonl \
  --output models/llama3-support-copilot \
  --epochs 3
```

### 5. Launch API

```bash
uvicorn src.api.main:app --reload --port 8000
```

### 6. Launch Frontend

```bash
# Open frontend/index.html in a browser
# or serve it:
python -m http.server 3000 --directory frontend
```

## Project Structure

```
ai-support-copilot/
├── src/
│   ├── api/              # FastAPI application
│   │   ├── main.py       # App entrypoint, routes
│   │   ├── models.py     # Pydantic schemas
│   │   ├── auth.py       # API key middleware
│   │   └── streaming.py  # SSE streaming handler
│   ├── rag/              # Retrieval-Augmented Generation
│   │   ├── ingestor.py   # Doc loading & chunking
│   │   ├── embedder.py   # Embedding pipeline
│   │   ├── retriever.py  # Query → relevant chunks
│   │   └── reranker.py   # Cross-encoder reranking
│   ├── finetune/         # Training pipeline
│   │   ├── train.py      # QLoRA fine-tuning script
│   │   ├── dataset.py    # Dataset preparation
│   │   ├── prompts.py    # Prompt templates
│   │   └── merge.py      # Adapter → full model merge
│   └── eval/             # Evaluation suite
│       ├── evaluate.py   # Run full eval suite
│       ├── metrics.py    # ROUGE, BERTScore, custom
│       └── benchmark.py  # Benchmark dataset runner
├── data/
│   ├── raw/              # Scraped/downloaded docs
│   ├── processed/        # Training-ready JSONL
│   └── synthetic/        # GPT-4 generated Q&A pairs
├── models/               # Saved adapters & checkpoints
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_finetune_demo.ipynb
│   └── 03_rag_evaluation.ipynb
├── frontend/             # Chat UI
│   └── index.html
├── scripts/
│   ├── ingest_docs.py
│   └── generate_training_data.py
├── tests/
│   ├── test_api.py
│   ├── test_rag.py
│   └── test_model.py
├── docker-compose.yml
├── Dockerfile
└── requirements.txt
```

## API Endpoints

```
POST /v1/chat          → Main chat endpoint (streaming)
POST /v1/debug         → Code debugging with patch generation
GET  /v1/docs/search   → Search documentation directly
GET  /v1/health        → Health check
GET  /v1/metrics       → Usage & performance metrics
```

## Supported Error Categories

- 🐍 **Python** — Tracebacks, type errors, import issues, async bugs
- ⚡ **FastAPI** — Validation errors, middleware, dependency injection
- 🤖 **ML/PyTorch** — Shape mismatches, CUDA OOM, training divergence
- 🦜 **LangChain** — Chain errors, tool calling, agent loops
- 🐳 **Deployment** — Docker, Kubernetes, environment issues

## Evaluation Results (on held-out test set)

| Metric | Score |
|---|---|
| ROUGE-L | 0.412 |
| BERTScore F1 | 0.871 |
| Answer Relevance | 4.2 / 5.0 |
| Code Correctness | 78% pass rate |
| Retrieval Precision@3 | 0.83 |

---

*Built to demonstrate the full LLM engineering stack: from raw data to deployed, evaluated, production-ready AI.*
