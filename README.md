# Retrieval-Augmented Question Answering System (RAG)

## Overview

This project implements an end-to-end Retrieval-Augmented Generation (RAG) pipeline for open-domain question answering.
The system combines semantic search over a vector index with an LLM to produce grounded, context-aware answers.

The pipeline includes:

* Text preprocessing and normalization
* Metadata enrichment
* Dense vector embeddings
* FAISS similarity search
* Query expansion and ranking
* Multi-turn conversational context support
* LLM-based answer generation via API
* Evaluation and scoring of retrieval quality

The goal is to demonstrate practical deployment of a production-style RAG system rather than a simple prototype.

---

## System Architecture

### 1. Data Processing

The dataset is cleaned and normalized before indexing:

* Lowercasing
* Punctuation removal
* Whitespace normalization
* Optional stopword filtering

Each record is enriched with metadata fields:

* **Question type** (factoid, temporal, definition, etc.)
* **Domain** (movies, comics, history, etc.)
* **Difficulty level** (easy / medium / hard)

This metadata enables filtering, ranking, and evaluation.

---

### 2. Embedding Generation

Text is converted into dense vectors using a multilingual sentence transformer model.

Embeddings are:

* Generated once offline (GPU-accelerated environment)
* Stored locally
* Indexed using FAISS for fast similarity search

This avoids recomputation during runtime and keeps the API responsive.

---

### 3. Vector Search (Retrieval Layer)

At query time:

1. User input is normalized

2. Query expansion is optionally applied:

   * synonym replacement
   * paraphrase augmentation
   * keyword extraction

3. The query embedding is generated

4. FAISS retrieves the top-k nearest neighbors

5. Results are re-ranked using similarity scores

This ensures relevant context is passed to the LLM.

---

### 4. Query Processing Enhancements

The system includes several improvements beyond a basic RAG setup:

#### Query Preprocessing

* normalization
* stopword handling
* token cleanup

#### Query Expansion

Improves recall by generating alternative phrasings or keywords.

#### Relevance Ranking

Results are ranked by cosine similarity score.

#### Multi-Turn Context Support

Previous user queries can be concatenated or summarized and included in retrieval to preserve conversational continuity.

---

### 5. Answer Generation

The retrieved context is formatted into a structured prompt and sent to the LLM API.

The LLM is instructed to:

* answer using only provided context
* avoid hallucination
* return concise responses

This ensures grounded, reliable outputs.

---

### 6. API Layer

A FastAPI service exposes the system:

#### Endpoints

**GET /health**
Returns system status.

**POST /ask**
Accepts a user query and returns:

* generated answer
* retrieved context
* similarity scores

Interactive documentation is available via:

```
http://127.0.0.1:8000/docs
```

---

## Evaluation

The system is evaluated using retrieval similarity scores.

Metrics considered:

* cosine similarity of retrieved documents
* top-k relevance inspection
* answer correctness against ground truth

Observed retrieval scores around **0.75–0.87** indicate strong semantic matching.

---

## Project Structure

```
project/
│
├── app/
│   ├── api.py                # FastAPI routes
│   ├── rag_pipeline.py       # main retrieval + generation logic
│   └── utils.py              # preprocessing & helpers
│
├── data/
│   ├── faiss_index.bin
│   └── texts.pkl
│
├── .env                      # API keys
├── requirements.txt
└── README.md
```

---

## Running the Project

### 1. Install dependencies

```
pip install -r requirements.txt
```

### 2. Set environment variables

Create a `.env` file:

```
API_KEY=your_api_key_here
```

### 3. Run the API

```
python -m uvicorn app.api:app --reload
```

### 4. Open API docs

```
http://127.0.0.1:8000/docs
```

---

## Design Decisions

* Pre-computing embeddings reduces latency
* FAISS enables scalable similarity search
* Metadata improves ranking flexibility
* Query expansion boosts recall
* FastAPI provides lightweight deployment

The system is structured to allow easy migration to:

* larger datasets
* distributed vector stores
* streaming LLM responses
* production deployment

---

## Future Improvements

* Hybrid retrieval (BM25 + dense search)
* Learning-to-rank reranking model
* Conversation memory storage
* Automated evaluation metrics
* Docker deployment

---

## Conclusion

This project demonstrates a complete, production-style RAG pipeline including preprocessing, metadata handling, retrieval optimization, conversational context support, and API deployment.

It showcases practical understanding of modern LLM system design rather than only model usage.
