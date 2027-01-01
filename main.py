import os, asyncio, sys
from flow import vector_flow, async_query_flow
from utils import extract_text_from_pdf
from nodes import collection_count

DOC_STORE_DIR = os.getenv("DOC_STORE_DIR")

shared = {
    "texts": {},
    "chunks": [],
    "embeddings": [],
    "query": "",
    "queue": None,
    "query_embedding": None,
    "retrieved_document": [],
    "sources": [],
    "store_relevant_chunks": False,
    "collection_del_status": False,
}


async def ensure_ingested():
    os.makedirs(DOC_STORE_DIR, exist_ok=True)
    next_call = False
    if collection_count == 0:
        for filename in os.listdir(DOC_STORE_DIR):
            filepath = os.path.join(DOC_STORE_DIR, filename)
            if filename.endswith(".txt"):
                with open(filepath, "r", encoding="utf-8") as f:
                    shared["texts"][filename] = f.read()
            elif filename.endswith(".pdf"):
                shared["texts"][filename] = extract_text_from_pdf(filepath)

        if shared["texts"]:
            await vector_flow().run_async(shared)
            next_call = True
        else:
            print(f"\n{' ERROR '.center(60,'=')}")
            print(
                f"Unable to insert data into the vector database.\nPlease place your documents in the '{DOC_STORE_DIR}' directory first.\nOnly .txt and .pdf files are supported."
            )
            print("=" * 60)

    return next_call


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
    result = asyncio.run(ensure_ingested())
    if not result:
        sys.exit(1)

    while True:
        query = input("\n🧑 Question (type 'q' to terminate): ")
        if query.lower() in ("exit", "quit", "q"):
            break
        result = asyncio.run(ask_question(query))
        print(f"\n📚 {result}")
