# Retrieval-Augmented Question Answering System (RAG)

A question answering service that finds relevant passages in a FAISS index and has an LLM answer from them.
It is built on the Natural Questions dataset: about 152,000 question and answer pairs, split into about 525,000 chunks.

## How it works

1. **Cleaning** (`app/data_loader.py`): takes the short answer, or the long answer when there is no short one, and drops empty rows.
2. **Chunking** (`app/chunker.py`): splits each answer into 400-character chunks with a 50-character overlap, and keeps the question with every chunk.
3. **Embedding** (`app/embeddings.py`): encodes the chunks with `paraphrase-multilingual-MiniLM-L12-v2` and stores normalized vectors in a FAISS inner-product index, so scores are cosine similarities.
4. **Retrieval** (`app/retriever.py`): returns the top 3 chunks for a question, ordered by similarity.
5. **Generation** (`app/generator.py`): an LLM served by Groq answers from the retrieved chunks, and is told to say it doesn't know when they don't contain the answer.
6. **Conversation** (`app/rag_pipeline.py`): recent turns are added to both the search and the prompt, so follow-up questions work.

The chunker also labels each chunk with a question type, domain and difficulty using simple keyword and length rules.
These labels are not saved with the index or used in search yet.

## Project structure

```
app/
  api.py             FastAPI routes
  rag_pipeline.py    conversation history, retrieval and generation
  retriever.py       FAISS search
  generator.py       LLM prompt and call
  embeddings.py      builds and saves the index
  chunker.py         splits answers into chunks
  data_loader.py     cleans the dataset
main/
  build_index.py     dataset -> FAISS index
  main.py            chat in the terminal
tests/
data/                dataset and index (not in the repository)
```

## Running it

**1. Install the packages**

```
pip install -r requirements.txt
```

**2. Add your Groq API key** in a `.env` file:

```
GROQ_API_KEY=your_key_here
```

`GROQ_MODEL` is optional and defaults to `openai/gpt-oss-20b`.

**3. Build the index.** Download the [Natural Questions dataset](https://www.kaggle.com/datasets/frankossai/natural-questions-dataset) from Kaggle, then run:

```
python main/build_index.py path/to/Natural-Questions-Base.csv
```

This writes `data/faiss.index` and `data/texts.pkl` (about 1 GB together). Use a GPU for the full dataset.

**4. Start the API**, or chat in the terminal with `python main/main.py`:

```
python -m uvicorn app.api:app
```

## API

Interactive documentation: http://127.0.0.1:8000/docs

* **GET /health** returns the service status.
* **POST /ask-question** returns the `answer`, the retrieved `sources`, the cleaned `query` and a `conversation_id`.

For a new conversation, send `{"question": "Who wrote Romeo and Juliet?"}`.
The response includes a `conversation_id`. Include that same ID with each
follow-up, for example:

```json
{"question": "Where was he born?", "conversation_id": "<ID from the first response>"}
```

Omitting the ID starts a new conversation. Recent questions and answers are
passed to the model to resolve follow-ups; retrieved documents remain the
source of factual evidence. History is held in memory for the latest six turns
per conversation and up to 100 conversations. Restarting the server clears it.
This storage supports a single server worker; multiple workers need shared
session storage. Conversation IDs are not an authentication mechanism.

## Tests

```
python -m unittest discover -s tests
```

They cover chunking, conversation history, the prompt sent to the LLM and the API, with the index and the LLM replaced by stand-ins.

## Limits and next steps

* There is no automated evaluation yet. The next step is to measure how often the right passage is retrieved, and answer accuracy, on held-out questions.
* Save the chunk labels with the index and use them to filter search.
* Query expansion, and hybrid search (BM25 with dense vectors).
* Docker deployment.
