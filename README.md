# RAG Chatbot

An asynchronous retrieval-augmented generation (RAG) application for ingesting PDF and TXT documents, storing document chunks in ChromaDB, retrieving and reranking passages, and generating answers with source references. The repository includes a FastAPI service, a browser-based chat/upload interface, and a command-line interface.

## Features

- Ingests `.pdf` and `.txt` files from the `DOC_STORE_DIR` directory when the ChromaDB collection is empty.
- Accepts multiple PDF and TXT uploads through the API and browser interface.
- Extracts PDF text with `pypdf`; reads TXT files as UTF-8.
- Uses NLTK sentence tokenization and sentence embeddings to form chunks from adjacent sentences.
- Uses cosine similarity to decide whether adjacent sentences should be grouped; invokes an Ollama-hosted reranker for lower-similarity pairs.
- Embeds final chunks and stores them in the ChromaDB collection `rag_docs` using cosine space.
- Embeds questions, retrieves up to 100 candidate records, and computes reranking scores.
- Generates answers through an OpenAI-compatible Groq chat-completions endpoint and streams tokens to the CLI or web client.
- Extracts citation markers from the generated answer and returns corresponding retrieved-document IDs as source references.

## Architecture

### Document ingestion

```mermaid

flowchart TB
   A0[PDF/TXT files]
   A1[SentenceBasedChunkNode]
   A2[FinalChunkingNode]
   A3[EmbedChunksNode]
   A4[CreateVectorDBNode]
   A5[(ChromaDB collection: rag_docs)]
   A0 -- "Text extraction (pypdf / UTF-8)" --> A1
   A1 -- "NLTK sentence tokenization<br/>Embedding each sentences" --> A2
   A2 -- "Adjacent-sentence cosine similarity<br/>Reranker for low-similarity pairs<br/>Merge sentences into chunks" --> A3
   A3 --> A4
   A4 --> A5

```

### Question answering

```mermaid

flowchart LR
   A0[Question]
   A1[EmbedQueryNode]
   A2["SearchNode (up to 100 ChromaDB results)"]
   A3["RerankingNode (score candidates)"]
   A4["AsyncGenerateAnswerNode (Groq-compatible chat model)"]
   A5["Streamed answer + source document IDs"]
   A0 --> A1
   A1 --> A2
   A2 --> A3
   A3 --> A4
   A4 --> A5

```

`flow.py` builds both pipelines with PocketFlow `AsyncFlow`: `vector_flow()` for ingestion and `async_query_flow()` for question answering.

## Technology stack

| Area | Implementation in this repository |
|---|---|
| API | FastAPI, Uvicorn |
| Workflow orchestration | PocketFlow (`AsyncFlow`, `Node`, `BatchNode`, `AsyncNode`, `AsyncBatchNode`) |
| Vector store | ChromaDB HTTP client; collection `rag_docs`; cosine space |
| Embeddings | Ollama-compatible embeddings API; `mxbai-embed-large:latest` |
| Reranking | Ollama `/api/generate`; `saihantaki/bge-reranker-v2-gemma` |
| Answer generation | OpenAI-compatible Groq chat-completions API |
| PDF parsing | `pypdf` |
| Sentence tokenization | NLTK (`punkt_tab`) |
| Similarity | scikit-learn cosine similarity |
| Frontend | Static HTML/CSS/JavaScript; Markdown rendering with `marked` |
| Deployment | Docker and Docker Compose |

## Repository structure

```text
.
├── api.py                       # FastAPI endpoints, SSE streaming, static UI hosting
├── flow.py                      # Async ingestion and query flow definitions
├── main.py                      # CLI, shared state, startup ingestion
├── nodes.py                     # Chunking, embedding, ChromaDB, retrieval, reranking, answer nodes
├── utils.py                     # Groq calls, Ollama embeddings/reranking, PDF extraction
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example                 
├── static/
│   ├── index.html                # Browser chat and document upload interface
│   └── favicon.ico
└── .github/
    └── workflows/
        └── python-test.yml
```

## Requirements

- Python 3.14 (the Dockerfile and GitHub Actions workflow specify Python 3.14).
- A reachable ChromaDB server.
- A reachable Ollama server with the embedding and reranking models listed below.
- A Groq-compatible chat-completions endpoint and API key.
- Docker and Docker Compose for the container deployment.

## Configuration

The Python application reads environment variables with `python-dotenv`. ChromaDB connection settings are read by `nodes.py`.

| Variable | Purpose | Example / guidance |
|---|---|---|
| `GROQ_BASE_URL` | OpenAI-compatible chat API base URL | Use the base URL for the configured Groq-compatible endpoint. |
| `GROQ_API_KEY` | Chat API authentication | Your API key. |
| `GROQ_MODEL` | Chat model identifier | A model supported by the configured endpoint. |
| `OLLAMA_BASE_URL` | Ollama OpenAI-compatible API base URL; also used to construct the reranker endpoint | `http://localhost:11434/v1` locally; `http://ollama:11434/v1` in Compose. |
| `CHROMA_HOST` | ChromaDB hostname | `localhost` locally; `chromadb` in Compose. |
| `CHROMA_PORT` | ChromaDB HTTP port | `7000` locally; `8000` when connecting to the container service from another container. |
| `DOC_STORE_DIR` | Documents storage path | data - is the default directory path. |

The embedding and reranking model names are hard-coded in `utils.py`.

### Ollama models

The current code uses these Ollama models:

- Embedding model: `mxbai-embed-large:latest`
- Reranking model: `saihantaki/bge-reranker-v2-gemma`


## Run locally

1. Create and activate a Python 3.14 virtual environment:

   ```bash
   python3.14 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   python3 -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`. Set `GROQ_BASE_URL`, `GROQ_API_KEY`, `GROQ_MODEL`, `OLLAMA_BASE_URL`, `CHROMA_HOST`, `CHROMA_PORT`, and `DOC_STORE_DIR` for services reachable from the local Python process.
   **Note** Make sure to maintain `CHROMA_HOST=localhost` and `CHROMA_PORT=7000`.

4. Start ChromaDB and Ollama, and make sure both of the Ollama models mentioned above are available.

   **Note:** The models will be downloaded and installed automatically, but this may take some time depending on your internet speed.

   ```bash
   docker compose up chromadb ollama-model-install -d
   ```
   
5. Put `.pdf` and `.txt` documents in the `DOC_STORE_DIR` directory.

6. Start the command-line application:

   ```bash
   python3 main.py
   ```

   The CLI calls `ensure_ingested()` before accepting questions. It ingests files from `DOC_STORE_DIR` only when the ChromaDB collection count is zero. Enter `q`, `quit`, or `exit` to leave the interactive prompt.

## Run with Docker Compose

The Compose file defines three services:

- `app`: image `devbormon/rag:1.0.0`, mapped to host port `8080`.
- `chromadb`: built from the `croma` target in `Dockerfile`, mapped to host port `7000` and container port `8000`; persists data in the `chroma_data` named volume.
- `ollama`: `ollama/ollama:latest`, mapped to port `11434`; persists model data in the `ollama_data` named volume.

1. Copy `.env.example` to `.env.docker`. Set `GROQ_BASE_URL`, `GROQ_API_KEY`, `GROQ_MODEL`, `OLLAMA_BASE_URL`, `CHROMA_HOST`, `CHROMA_PORT`, and `DOC_STORE_DIR` before running Compose.

   **Note** Make sure to maintain `CHROMA_HOST=chromadb` and `CHROMA_PORT=8000`.

   For example:

   ```dotenv
   GROQ_BASE_URL=<your Groq-compatible API base URL>
   GROQ_API_KEY=<your API key>
   GROQ_MODEL=<your chat model>
   CHROMA_HOST=chromadb
   CHROMA_PORT=8000
   DOC_STORE_DIR="data"
   ```

2. Start the application, and make sure both of the Ollama models mentioned above are available.

   **Note:** The models will be downloaded and installed automatically, but this may take some time depending on your internet speed.

   ```bash
   docker compose up chromadb ollama-model-install -d
   ```

   The `app` service uses a prebuilt image `devbormon/rag:1.0.0`; it does not build the current checkout.

3. **Open [http://localhost:8080](http://localhost:8080)**

   **Persistence note:** the supplied Compose file mounts persistent volumes for ChromaDB and Ollama, but does not mount the application's `DOC_STORE_DIR` directory.


## HTTP API

The application runs on port `8080`.


| Method | Endpoint | Behavior |
|---|---|---|
| `POST` | `/chat/stream` | Accepts JSON `{"question":"..."}` and returns Server-Sent Events containing answer tokens. |
| `POST` | `/upload` | Accepts multipart field `files` with one or more `.pdf` or `.txt` files; extracts text and runs the ingestion flow. |
| `DELETE` | `/db-clear` | Attempts to delete the `rag_docs` collection and removes files directly inside the local `DOC_STORE_DIR` directory. |
| `GET` | `/` | Serves the static browser interface. |


## Retrieval and answer-generation details

- `SentenceBasedChunkNode` tokenizes each source document into sentences and requests an embedding for each sentence.
- `FinalChunkingNode` compares adjacent sentence embeddings. It converts cosine similarity to a 0–1 score; when that score is below `0.80`, it calls the reranker to decide whether to merge the pair.
- `EmbedChunksNode` embeds the resulting text chunks.
- `CreateVectorDBNode` adds chunk text, source metadata, IDs, and embeddings to the `rag_docs` collection.
- `SearchNode` requests up to 100 results from ChromaDB.
- `RerankingNode` scores retrieved documents and selects scores at or above `0.90` for an additional append to the shared retrieved-document list.
- `AsyncGenerateAnswerNode` builds a context prompt, requests a brief answer based only on that context, streams tokens, and extracts citation numbers to map them to document IDs.

The thresholds and retrieval count are constants in `nodes.py`: `0.80` for adjacent-sentence grouping, `100` for ChromaDB retrieval, and `0.90` for the reranking threshold.

**Important implementation detail:** `RerankingNode.post_async()` currently appends qualifying documents to `shared["retrieved_document"]`; it does not replace the original candidate list with only qualifying documents. Consequently, the answer context can still contain the original candidates as well as appended qualifying documents. The code should be changed if the intended behavior is strict threshold filtering.

The reranking helper also expects particular token labels (`<unused0>` and `<unused1>`) in the Ollama response's `logprobs` data. This makes the reranking implementation dependent on the selected model's response format.

## Storing Questions, Answers, and Retrieved Chunks in Text Files

If you want to store the questions and the final retrieved chunks in text files, set shared["store_relevant_chunks"] to True in main.py.

This will automatically create a QA folder inside your application directory and save the data as text files. A separate text file will be created for each question, along with its corresponding retrieved document chunks.
