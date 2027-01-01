import os, shutil, asyncio, json
from contextlib import asynccontextmanager

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from flow import vector_flow, async_query_flow
from nodes import chroma_client, collection_count, chroma_error
from utils import extract_text_from_pdf
from main import DOC_STORE_DIR, shared

app = FastAPI(title="RAG Chatbot")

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
            if collection_count > 0:
                chroma_client.delete_collection("rag_docs")
                shared["collection_del_status"] = True
                results.append({"msg": "Database cleared successfully"})
            else:
                results.append({"msg": "Database already clear"})
        except Exception as e:
            import traceback

            print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
            print(f"Exception Type: {type(e).__name__}")
            print(f"Exception Message: {e}")
            traceback.print_exception(type(e), e, e.__traceback__)

            print("=" * 46 + "\n")
            results.append({"error": "No data exiest in database"})
            pass

        # 2. Safely remove the local 'data' folder (or file if it's a file)
        if os.path.exists(DOC_STORE_DIR):
            total = 0
            for filename in os.listdir(DOC_STORE_DIR):
                file_path = os.path.join(DOC_STORE_DIR, filename)

                # Check if it's a file or a symbolic link, then remove
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.remove(file_path)
                    total += 1

            if total > 0:
                results.append({"msg": f"{total} file(s) deleted successfully"})

    except Exception as e:
        # Catch any unexpected errors and return a clean HTTP 500 response
        results.append({"error": str(e)})

    return {"results": results}


@app.post("/upload")
async def upload(files: list[UploadFile] = File(...)):
    q = asyncio.Queue()

    shared["queue"] = q

    os.makedirs(DOC_STORE_DIR, exist_ok=True)

    async def process_files():
        total_files = len(files)

        total = 0

        for file in files:
            try:
                filename = os.path.basename(file.filename or "")

                if not filename.lower().endswith((".txt", ".pdf")):
                    await q.put(
                        {
                            "type": "error",
                            "data": f"{filename}: Only .txt and .pdf files are supported",
                        }
                    )
                    continue

                path = os.path.join(DOC_STORE_DIR, filename)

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
                    await q.put(
                        {
                            "type": "error",
                            "data": f"{filename}: No text could be extracted",
                        }
                    )
                    continue

                shared["texts"][filename] = text
                total += 1
                percentage = (total / total_files) * 100
                
                await q.put({"type": "percentage", "data": f"{percentage:.0f}"})

            except Exception as e:
                await q.put({"type": "error", "data": str(e)})

            finally:
                await file.close()

        await q.put(
            {
                "type": "status",
                "data": f"{total} file(s) upload successfully.\nStarting vector ingestion...",
            }
        )

        if shared["texts"]:
            try:
                await asyncio.create_task(vector_flow().run_async(shared))
            except Exception as e:
                import traceback
                
                print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
                print(f"Exception Type: {type(e).__name__}")
                print(f"Exception Message: {e}")
                traceback.print_exception(type(e), e, e.__traceback__)
        
                print("=" * 46 + "\n")
        else:
            await q.put(None)

    async def event_generator():
        task = asyncio.create_task(process_files())

        try:
            while True:
                item = await q.get()
                if item is None:
                    break

                yield f"data: {json.dumps({item["type"]: item['data']})}\n\n"
                await asyncio.sleep(1)

        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(event_generator(), media_type="text/event-stream")

@app.get("/check-data")
async def check_data():
    resposn = {"msg": None}
    if chroma_error:
        resposn =  {"msg": chroma_error.upper()}
    elif collection_count == 0:
        resposn =  {"msg": "YOU HAVE TO UPLOAD DOCUMENTS FIRST"}

    return resposn
    

# Serve the chat UI
app.mount("/", StaticFiles(directory="static", html=True), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8080, reload=True)
