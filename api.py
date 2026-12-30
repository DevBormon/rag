import os, shutil, asyncio, json
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from flow import vector_flow, async_query_flow
from nodes import chroma_client
from utils import extract_text_from_pdf

from main import DOC_STORE_DIR, shared, ensure_ingested


@asynccontextmanager
async def lifespan(app: FastAPI):
    await ensure_ingested()
    yield


app = FastAPI(title="RAG Chatbot", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


class Query(BaseModel):
    question: str


@app.post("/chat/stream")
async def chat_stream(query: Query):
    """SSE streaming endpoint"""
    q = asyncio.Queue()

    shared["query"] = query.question
    shared["queue"] = q

    asyncio.create_task(async_query_flow().run_async(shared))

    async def event_generator():
        while True:
            item = await q.get()
            if item is None:
                break
            if item["type"] == "token":
                yield f"data: {json.dumps({'token': item['data']})}\n\n"
            elif item["type"] == "error":
                yield f"data: {json.dumps({'error': item['data'], 'done': True})}\n\n"

        yield f"data: {json.dumps({'sources': shared.get('sources', []), 'done': True})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.delete("/db-clear")
def clear_db():
    results = []
    try:
        # 1. Delete the Chroma collection
        try:
            chroma_client.delete_collection("rag_docs")
            shared["collection_del_status"] = True
            results.append({"msg": "Database cleared successfully"})
        except Exception as e:
            # Optional: Ignore if the collection doesn't exist yet
            print(f"Error DB Del : {e}")
            results.append({"error": "No data exiest in database"})
            pass

        # 2. Safely remove the local 'data' folder (or file if it's a file)
        if os.path.exists("data"):
            for filename in os.listdir("data"):
                file_path = os.path.join("data", filename)

                # Check if it's a file or a symbolic link, then remove
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                    results.append({"msg": "Data cleared successfully"})

    except Exception as e:
        # Catch any unexpected errors and return a clean HTTP 500 response
        results.append({"error": str(e)})

    return {"results": results}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    """Upload multiple PDF or TXT files and index them."""

    os.makedirs(DOC_STORE_DIR, exist_ok=True)

    results = []

    for file in files:
        try:
            filename = os.path.basename(file.filename or "")

            if not filename.lower().endswith((".txt", ".pdf")):
                results.append(
                    {
                        "filename": filename,
                        "error": "Only .txt and .pdf files are supported",
                    }
                )
                continue

            path = os.path.join("data", filename)

            # Save file
            with open(path, "wb") as f:
                shutil.copyfileobj(file.file, f)

            # Extract text
            if filename.lower().endswith(".txt"):
                with open(path, "r", encoding="utf-8") as f:
                    text = f.read()
            else:
                text = extract_text_from_pdf(path)

            if not text or not text.strip():
                results.append(
                    {
                        "filename": filename,
                        "error": "No text could be extracted from the file",
                    }
                )
                continue

            shared["texts"][filename] = text

            if shared["texts"]:
                await vector_flow().run_async(shared)

                print(f"✅ Upload ingestion: {len(shared['chunks'])} chunks")

            results.append({"filename": filename, "chunks": len(shared["chunks"])})

        except Exception as e:
            results.append({"filename": file.filename, "error": str(e)})

        finally:
            await file.close()

    return {"results": results}


# Serve the chat UI
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8080)
