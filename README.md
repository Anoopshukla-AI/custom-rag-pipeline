# Custom RAG Pipeline from Scratch

A modular Retrieval-Augmented Generation (RAG) pipeline built in Python. It demonstrates end-to-end document ingestion from PDF to vector storage and semantic retrieval, supporting multiple chunking strategies and embedding providers.

## Features

- **Chunking Strategies (`chunking.py`)**:
  - **Fixed-Size Chunking**: Splits text by a fixed character count with configurable overlap.
  - **Recursive Chunking**: Recursively splits text along natural boundaries (`\n\n`, `\n`, space) to preserve paragraph and sentence structure.
  - **Semantic Chunking**: Groups sentences by semantic similarity using LangChain's `SemanticChunker` and embedding models.
- **Embedding Providers (`embeddings.py`)**:
  - **OpenAI**: Cloud-based embeddings via `text-embedding-3-small`.
  - **Sentence-Transformers (HuggingFace)**: Local, offline embeddings via `all-MiniLM-L6-v2`.
- **Vector Store (`vectorstore.py`)**:
  - **ChromaDB**: Persistent local vector database for indexing and similarity search.
- **CLI Pipeline (`pipeline.py`) & Strategy Comparison (`compare_strategies.py`)**:
  - End-to-end PDF loading, chunking, embedding, indexing, and querying from the command line.

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment variables** (optional, required only for OpenAI embeddings):
   ```bash
   cp .env.example .env
   ```
   Add your `OPENAI_API_KEY` to `.env`.

## Usage

Run the pipeline on any PDF document:

```bash
python pipeline.py --pdf path/to/document.pdf --strategy recursive --embeddings hf --query "Your question here"
```

### Options
- `--pdf`: Path to the input PDF file (required).
- `--strategy`: Chunking strategy — `fixed`, `recursive` (default), or `semantic`.
- `--embeddings`: Embedding model — `hf` (default, local HuggingFace) or `openai`.
- `--query`: Query string to retrieve the top-k relevant chunks.

### Generate Sample PDF & Compare Strategies
```bash
python generate_sample_pdf.py
python compare_strategies.py
```

## Author

**Anoop Shukla**
