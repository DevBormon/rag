# RAG Chatbot

An asynchronous retrieval-augmented generation (RAG) application for ingesting PDF and TXT documents, storing document chunks in ChromaDB, retrieving and reranking passages, and generating answers with source references. The repository includes a FastAPI service, a browser-based chat/upload interface, and a command-line interface.

## Features

- Ingests `.pdf` and `.txt` files from the local `data/` directory when the ChromaDB collection is empty.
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

```text
PDF/TXT files
    |
    v
Text extraction (pypdf / UTF-8)
    |
    v
SentenceBasedChunkNode
  - NLTK sentence tokenization
  - embedding for each sentence
    |
    v
FinalChunkingNode
  - adjacent-sentence cosine similarity
  - reranker for low-similarity pairs
  - merge sentences into chunks
    |
    v
EmbedChunksNode
    |
    v
CreateVectorDBNode
    |
    v
ChromaDB collection: rag_docs
```

### Question answering

```text
Question
   |
   v
EmbedQueryNode
   |
   v
SearchNode (up to 100 ChromaDB results)
   |
   v
RerankingNode (score candidates)
   |
   v
AsyncGenerateAnswerNode
   |
   v
Groq-compatible chat model
   |
   v
Streamed answer + source document IDs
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
| `CHROMA_PORT` | ChromaDB HTTP port | `8000` when connecting to the container service from another container. |

The `.env.example` file also contains `OPENROUTER_*`, `OLLAMA_API_KEY`, and `OLLAMA_MODEL` entries. The current Python code does not read those variables. The embedding and reranking model names are hard-coded in `utils.py`.

### Ollama models

The current code uses these Ollama models:

- Embedding model: `mxbai-embed-large:latest`
- Reranking model: `saihantaki/bge-reranker-v2-gemma`

Pull both models into the Ollama instance used by the application:

```bash
ollama pull mxbai-embed-large:latest
ollama pull saihantaki/bge-reranker-v2-gemma
```

For the Compose deployment, run the equivalent commands inside the running Ollama container. The supplied Compose file starts Ollama but does not automatically pull either model.

## Run locally

1. Create and activate a Python 3.14 virtual environment:

   ```bash
   python3.14 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

3. Copy `.env.example` to `.env`. Set `GROQ_BASE_URL`, `GROQ_API_KEY`, `GROQ_MODEL`, `OLLAMA_BASE_URL`, `CHROMA_HOST`, and `CHROMA_PORT` for services reachable from the local Python process.
4. Start ChromaDB and Ollama separately, and make sure both Ollama models above are available.
5. Put `.pdf` and `.txt` documents in the `data/` directory.
6. Start the command-line application:

   ```bash
   python main.py
   ```

The CLI calls `ensure_ingested()` before accepting questions. It ingests files from `data/` only when the ChromaDB collection count is zero. Enter `q`, `quit`, or `exit` to leave the interactive prompt.

## Run with Docker Compose

The Compose file defines three services:

- `app`: image `devbormon/rag:1.0.0`, mapped to host port `8080`.
- `chromadb`: built from the `croma` target in `Dockerfile`, mapped to host port `7000` and container port `8000`; persists data in the `chroma_data` named volume.
- `ollama`: `ollama/ollama:latest`, mapped to port `11434`; persists model data in the `ollama_data` named volume.

The Compose file refers to `.env.docker`, but that file is not included in this repository. Create it before running Compose. For example:

```dotenv
GROQ_BASE_URL=<your Groq-compatible API base URL>
GROQ_API_KEY=<your API key>
GROQ_MODEL=<your chat model>
OLLAMA_BASE_URL=http://ollama:11434/v1
CHROMA_HOST=chromadb
CHROMA_PORT=8000
```

The `app` service uses a prebuilt image; it does not build the current checkout. To build this source into the image tag referenced by Compose, then start the services:

```bash
docker build --target build -t devbormon/rag:1.0.0 .
docker compose up -d
```

Pull the models into the Ollama container:

```bash
docker exec -it ollama ollama pull mxbai-embed-large:latest
docker exec -it ollama ollama pull saihantaki/bge-reranker-v2-gemma
```

Open [http://localhost:8080](http://localhost:8080).

**Persistence note:** the supplied Compose file mounts persistent volumes for ChromaDB and Ollama, but does not mount the application's `data/` directory. Files uploaded into the app container are therefore not configured to survive container replacement.

## HTTP API

The FastAPI application runs on port `8080` in the supplied Docker image.

| Method | Endpoint | Behavior |
|---|---|---|
| `POST` | `/chat/stream` | Accepts JSON `{"question":"..."}` and returns Server-Sent Events containing answer tokens, followed by a final event with source IDs and `done: true`. |
| `POST` | `/upload` | Accepts multipart field `files` with one or more `.pdf` or `.txt` files; extracts text and runs the ingestion flow. |
| `DELETE` | `/db-clear` | Attempts to delete the `rag_docs` collection and removes files directly inside the local `data/` directory. |
| `GET` | `/` | Serves the static browser interface. |

Example streamed question:

```bash
curl -N -X POST http://localhost:8080/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"question":"What does the document say about ...?"}'
```

Example upload:

```bash
curl -X POST http://localhost:8080/upload \
  -F "files=@./data/example.pdf" \
  -F "files=@./data/notes.txt"
```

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

## CI

`.github/workflows/python-test.yml` runs on pushes to `master`, pull requests targeting `master`, and tag pushes. It installs dependencies, runs Flake8 checks, and runs `pytest -q --maxfail=1`. For tag pushes, it logs in to Docker Hub and builds/pushes `devbormon/rag:<tag>`.

## Operational and security considerations

- `api.py` configures CORS to allow all origins, methods, and headers. Restrict this for deployment beyond local development.
- The current API has no authentication or authorization. Protect chat, upload, and database-clear endpoints before exposing the service publicly.
- ChromaDB and Ollama ports are published to the host by the supplied Compose file. Review network exposure and access controls for the deployment environment.
- API and CLI flows pass data through a module-level shared dictionary. The API also assigns each request's question and queue to that shared object; concurrent requests may interfere with one another.
- Add substantive automated tests before treating the current CI test step as validation of application behavior.
'''

out='/mnt/data/rag-dev-with-new-readme.zip'
with zipfile.ZipFile('/mnt/data/rag-dev.zip','r') as zin, zipfile.ZipFile(out,'w',compression=zipfile.ZIP_DEFLATED) as zout:
    for info in zin.infolist():
        if info.is_dir():
            zout.writestr(info,b'')
        elif info.filename == 'rag-dev/README.md':
            zout.writestr(info,readme.encode('utf-8'))
        else:
            zout.writestr(info,zin.read(info.filename))
