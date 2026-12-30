import os, asyncio
from flow import vector_flow, async_query_flow
from utils import extract_text_from_pdf
from nodes import collection

DOC_STORE_DIR = "data"

shared = {
    "texts": {},
    "chunks": [],
    "embeddings": [],
    "query": "",
    "queue": "",
    "query_embedding": None,
    "retrieved_document": [],
    "sources": [],
    "store_relevant_chunks": False,
    "collection_del_status": False,
}


async def ensure_ingested():
    os.makedirs(DOC_STORE_DIR, exist_ok=True)
    if collection.count() == 0:
        for filename in os.listdir(DOC_STORE_DIR):
            filepath = os.path.join(DOC_STORE_DIR, filename)
            if filename.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8") as f:
                    shared["texts"][filename] = f.read()
            elif filename.endswith(".pdf"):
                shared["texts"][filename] = extract_text_from_pdf(filepath)

        if shared["texts"]:
            await vector_flow().run_async(shared)
            print(f"✅ Ingested {len(shared['chunks'])} chunks")


async def ask_question(question):
    q = asyncio.Queue()

    shared["query"] = question
    shared["queue"] = q

    await async_query_flow().run_async(shared)

    first_time = True

    while True:
        item = await q.get()

        if item is None:
            break

        if first_time:
            print("🤖 ", end="", flush=True)
            first_time = False

        if item["type"] == "token":
            print(item["data"], end="", flush=True)
        elif item["type"] == "error":
            print(item["data"], end="", flush=True)
            break

    # return shared.get("generated_answer")
    return "\n".join(shared.get("sources", []))


if __name__ == "__main__":
    asyncio.run(ensure_ingested())

    while True:
        query = input("\n🧑 Question (type 'q' to terminate): ")
        if query.lower() in ("exit", "quit", "q"):
            break
        result = asyncio.run(ask_question(query))
        print(f"\n📚 {result}")
