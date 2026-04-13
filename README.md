# Know Your RAG

Evaluation framework for Retrieval-Augmented Generation (RAG) systems applied to epidemiological literature, specifically the [Preventing Chronic Disease (PCD)](https://www.cdc.gov/pcd/) journal corpus.

## Goal

This project implements the **Know Your RAG** methodology (Lima et al., 2024) to generate high-quality evaluation datasets and benchmark two RAG approaches:

- **AgenticRAG** — a multi-agent workflow (search → evidence → answer) using the OpenAI Agents SDK
- **NaiveRAG** — a single-pass retrieve → rerank (ColBERT) → generate pipeline

The notebook `pcd-rag-test-gen.ipynb` covers the full pipeline:

1. **Load & chunk** PCD HTML articles using a semantic-preserving splitter
2. **Generate questions** — section-aware: `fact_single` for Results/Methods, `reasoning` for Discussion/Abstract/Conclusion
3. **Critique & filter** generated Q&A pairs using LLM-based quality metrics (groundedness, feasibility, usefulness)
4. **Index** documents into a ChromaDB vector store with HuggingFace embeddings (`allenai-specter`)
5. **Evaluate** both RAG systems using RAGAS (`AnswerCorrectness`, `Faithfulness`)
6. **Compare** results in a summary table

## Setup

### Prerequisites

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) package manager
- [Ollama](https://ollama.com/) running locally (for `llama3.2` question generation)
- OpenAI API key

### Create virtual environment and install dependencies

```bash
uv venv
source .venv/bin/activate   # macOS/Linux
# .venv\Scripts\activate    # Windows

uv sync
```

### Environment variables

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=sk-...
DEFAULT_LLM_PROVIDER=openai
DEFAULT_LLM_MODEL=gpt-4o-mini
```

### Pull the Ollama model (optional, for local generation)

```bash
ollama pull llama3.2
```

## Run the notebook

```bash
source .venv/bin/activate
jupyter lab pcd-rag-test-gen.ipynb
```

Run cells top-to-bottom. Key checkpoints:

| Section | What happens |
|---------|-------------|
| Data loading | Downloads and parses PCD HTML articles |
| Question generation | Generates fact & reasoning Q&A pairs via LLM |
| Critique & filter | Scores each question on 4 quality metrics |
| Vector store | Chunks and indexes all documents into ChromaDB |
| Eval Agentic RAG | Runs eval questions through the agentic pipeline |
| Naive RAG with rerank | Runs eval questions through ColBERT rerank pipeline |
| RAG Comparison | Side-by-side RAGAS scores for both systems |

## Project structure

```
├── pcd-rag-test-gen.ipynb   # Main notebook
├── vectorstore.py           # ChromaDB vector store + hybrid retrieval
├── rag_agent.py             # AgenticRAG (OpenAI Agents SDK)
├── rag_rerank.py            # NaiveRAG with ColBERT reranking
├── loader.py                # Data loading utilities
├── pyproject.toml           # Dependencies (managed with uv)
└── corpus-data/             # ChromaDB index (generated on first run)
```
