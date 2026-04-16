# Veridion Company Qualification System

A four-stage cascade pipeline that determines whether companies truly match a user's search query — balancing accuracy, speed, cost, and scalability.

## How It Works

```
User Query
    │
    ▼
Stage 0 — Query Analyzer        (1 LLM call — understands intent)
    │
    ▼
Stage 1 — Hard Filter Engine    (0 AI cost — pure field logic)
    │
    ▼
Stage 2 — Semantic Ranker       (1 embedding call — cosine similarity)
    │
    ▼
Stage 3 — LLM Qualifier         (N/8 LLM calls — batched scoring)
    │
    ▼
Ranked & qualified company list
```

See [WRITEUP.md](WRITEUP.md) for full architecture explanation, tradeoffs, error analysis, and scaling notes.

---

## Prerequisites

### 1. Python 3.10+

### 2. Ollama (local LLM inference)
Download and install from [ollama.com](https://ollama.com).

Then pull the two required models:
```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
```

Start the Ollama server (if not already running):
```bash
ollama serve
```

### 3. Python dependencies
```bash
pip install -r requirements.txt
```

---

## Setup

**Run once** to process the company data and pre-compute embeddings:

```bash
python prepare_data.py
```

This reads `companies.jsonl`, builds text representations, and saves:
- `data/companies_processed.json` — cleaned company records
- `data/embeddings.npy` — pre-computed embedding vectors

> Pre-computed files are already included in this repo — you can skip this step and go straight to running queries.

---

## Running Queries

### Run all 12 test queries
```bash
python solution.py
```

### Run a single custom query
```bash
python solution.py --query "B2B SaaS HR companies in Europe"
```

### Run without LLM qualification (faster, embedding-only)
```bash
python solution.py --no-llm
```

### Adjust how many candidates go to Stage 3
```bash
python solution.py --top-n 30
```

Results are saved to:
- `results/results.json` — full structured output
- `results/summary.txt` — human-readable summary

---

## Project Structure

```
├── solution.py          # Main pipeline orchestrator
├── query_analyzer.py    # Stage 0 — LLM query understanding
├── hard_filter.py       # Stage 1 — deterministic field filters
├── semantic_ranker.py   # Stage 2 — embedding similarity ranking
├── llm_qualifier.py     # Stage 3 — batched LLM qualification
├── prepare_data.py      # One-time data preparation + embedding
├── WRITEUP.md           # Architecture writeup
├── requirements.txt     # Python dependencies
├── companies.jsonl      # Raw company dataset
├── data/
│   ├── companies_processed.json   # Processed company records
│   └── embeddings.npy             # Pre-computed embeddings
└── results/
    ├── results.json     # Full results for all 12 queries
    └── summary.txt      # Human-readable results summary
```

---

## Running Individual Stages (for testing)

Each stage can be run standalone:

```bash
python query_analyzer.py    # Test Stage 0 on all 12 queries
python hard_filter.py       # Test Stage 1 filter logic
python semantic_ranker.py   # Test Stage 2 ranking
python llm_qualifier.py     # Test Stage 3 on one query end-to-end
```
