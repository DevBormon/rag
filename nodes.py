import chromadb, os, nltk, re
from pocketflow import Node, BatchNode, AsyncNode, AsyncBatchNode
from sklearn.metrics.pairwise import cosine_similarity

from utils import call_llm_async, get_embedding, rerank_score

NLTK_DIR = os.getenv("NLTK_DIR")

NLTK_DIR = os.getenv("NLTK_DATA", "/app/nltk_data")


chroma_error = None


def download_punkt_tab():
    try:
        nltk.data.find("tokenizers/punkt_tab/english/")
        # print("punkt_tab already exists.\n")

    except LookupError:
        print("punkt_tab not found. Downloading...")

        nltk.download("punkt_tab", download_dir=NLTK_DIR)

        nltk.data.path.append(NLTK_DIR)

        print("punkt_tab downloaded successfully.\n")
    
try:
    # Initialize ChromaDB client
    chroma_client = chromadb.HttpClient(
        host=os.environ.get("CHROMA_HOST"),
        port=int(os.environ.get("CHROMA_PORT", 8000))
    )

    print("Successfully connected to ChromaDB")

    # Get or create collection
    collection = chroma_client.get_or_create_collection(
        name="rag_docs",
        metadata={"hnsw:space": "cosine"}
    )

    # Get collection count
    collection_count = collection.count()

    print(f"Collection initialized successfully. Documents: {collection_count}")
    chroma_error = None

except Exception as e:
    chroma_client = None
    collection = None
    collection_count = 0
    chroma_error = f"ChromaDB initialization failed: {e}"

    print(chroma_error)



class SentenceBasedChunkNode(BatchNode):
    def prep(self, shared):
        download_punkt_tab()
        return shared["texts"].items()

    def exec(self, prep_res):
        file_name, text = prep_res
        sentences = nltk.sent_tokenize(text)

        embs = [get_embedding(s) for s in sentences]

        return file_name, sentences, embs

    def exec_fallback(self, prep_res, exc):
        import traceback

        print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
        print(f"Exception Type: {type(exc).__name__}")
        print(f"Exception Message: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        print("=" * 46 + "\n")

    def post(self, shared, prep_res, exec_res_list):
        shared["embeddings"] = []
        if len(exec_res_list) > 0:
            for res in exec_res_list:
                if res is None:
                    print("File processing failed!")
                    continue
                file_name, sentences, embeds = res

                shared["embeddings"].append(
                    {"source": file_name, "sentences": sentences, "embeds": embeds}
                )


class FinalChunkingNode(AsyncBatchNode):
    async def prep_async(self, shared):
        return shared.get("embeddings", [])

    async def exec_async(self, prep_res):
        sentences = prep_res["sentences"]
        embeds = prep_res["embeds"]
        current_chunk = []
        merged_chunks = []
        for i, _ in enumerate(sentences):
            if i == 0:
                current_chunk = sentences[0]
            if i + 1 < len(sentences):
                # similarity = [[0.99258333]]
                similarity = cosine_similarity(
                    embeds[i].reshape(1, -1), embeds[i + 1].reshape(1, -1)
                )[0][0]

                score = (similarity + 1) / 2

                if score < 0.80:
                    score = await rerank_score(sentences[i], sentences[i + 1])

                if score >= 0.80:
                    current_chunk += "\n" + sentences[i + 1]
                else:
                    merged_chunks.append(
                        {
                            "text": current_chunk,
                            "source": prep_res["source"],
                        }
                    )
                    current_chunk = sentences[i + 1]

        # Append the last chunk
        merged_chunks.append(
            {
                "source": prep_res["source"],
                "text": current_chunk,
            }
        )

        return tuple(merged_chunks)

    async def exec_fallback_async(self, prep_res, exc):
        import traceback

        print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
        print(f"Exception Type: {type(exc).__name__}")
        print(f"Exception Message: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        print("=" * 46 + "\n")

    async def post_async(self, shared, prep_res, exec_res_list):
        shared["embeddings"] = []

        shared["chunks"] = [
            chunk for result in exec_res_list if result is not None for chunk in result
        ]


class EmbedChunksNode(BatchNode):
    def prep(self, shared):
        return [(i, chunk) for i, chunk in enumerate(shared["chunks"])]

    def exec(self, item):
        i, chunk = item
        embedding = get_embedding(chunk["text"])
        return {
            "id": f"{chunk['source'].split('.')[0].replace(" ", "_").replace("-", "_").lower()}_chunk_{i}",
            "chunk": chunk,
            "embedding": embedding,
        }

    def exec_fallback(self, prep_res, exc):
        print(f"Error Embding Node : {exc}")
        # Provide a simple fallback instead of crashing
        raise exc

    def post(self, shared, prep_res, exec_res_list):
        for res in exec_res_list:
            shared["embeddings"].append(res)
        return "default"


class CreateVectorDBNode(AsyncNode):
    async def prep_async(self, shared):
        return shared["collection_del_status"], shared["embeddings"], shared["queue"]

    async def exec_async(self, prep_res):
        collection_del_status, embeddings, q = prep_res
        if collection_del_status:
            global collection
            collection = chroma_client.get_or_create_collection(
                name="rag_docs", metadata={"hnsw:space": "cosine"}
            )
            collection_del_status = False

        total_chunks = len(embeddings)
        total = 0

        for item in embeddings:
            collection.add(
                ids=[item["id"]],
                metadatas=[{"source": item["chunk"]["source"]}],
                documents=[item["chunk"]["text"]],
                embeddings=[item["embedding"]],
            )

            total += 1
            percentage = (total / total_chunks) * 100
            if q:
                await q.put({"type": "percentage", "data": f"{percentage:.0f}"})

        if q:
            await q.put(
                {
                    "type": "complete",
                    "data": f"✅ Added {total_chunks} chunks to vector DB",
                }
            )

        return collection_del_status

    async def exec_fallback_async(self, prep_res, exc):
        q = prep_res[2]
        import traceback

        print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
        print(f"Exception Type: {type(exc).__name__}")
        print(f"Exception Message: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        print("=" * 46 + "\n")

        if q:
            await q.put({"type": "error", "data": str(exc)})
        
        raise exc

    async def post_async(self, shared, prep_res, exec_res):
        if not isinstance(exec_res, Exception):
            q = prep_res[2]
            shared["collection_del_status"] = exec_res
            if q:
                await q.put(None)
            print(f"✅ Added {len(shared['embeddings'])} chunks to vector DB")
        return "default"


class EmbedQueryNode(Node):
    def prep(self, shared):
        return shared["query"]

    def exec(self, query):
        return get_embedding(query)

    def post(self, shared, prep_res, exec_res):
        shared["query_embedding"] = exec_res
        return "default"


class SearchNode(Node):
    def prep(self, shared):
        return shared["query_embedding"]

    def exec(self, prep_res):
        results = collection.query(query_embeddings=[prep_res], n_results=100)
        ids = results["ids"][0]
        metadatas = results["metadatas"][0]
        documents = results["documents"][0]
        return ids, metadatas, documents

    def post(self, shared, prep_res, exec_res):
        ids, metadatas, documents = exec_res
        for i, id in enumerate(ids):
            shared["retrieved_document"].append(
                {"id": id, "source": metadatas[i]["source"], "document": documents[i]}
            )

        return "default"


class RerankingNode(AsyncBatchNode):
    async def prep_async(self, shared):
        return [
            {"query": shared["query"], "doc": doc}
            for doc in shared["retrieved_document"]
        ]

    async def exec_async(self, prep_res):
        query = prep_res["query"]
        doc = prep_res["doc"]
        score = await rerank_score(query, doc["document"])

        return doc, score

    async def exec_fallback_async(self, prep_res, exc):
        import traceback

        print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
        print(f"Exception Type: {type(exc).__name__}")
        print(f"Exception Message: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        print("=" * 46 + "\n")

    async def post_async(self, shared, prep_res, exec_res_list):
        chunks = [
            {"doc": result[0], "score": result[1]}
            for result in exec_res_list
            if result is not None
        ]

        chunks.sort(key=lambda x: x["score"], reverse=True)

        shared["retrieved_document"].extend(
            c["doc"] for c in chunks if c["score"] >= 0.90
        )
        # shared["retrieved_document"].append(chunks[:3]["doc"])

        if shared.get("store_relevant_chunks", False):
            import time

            dir = "QA"
            os.makedirs(dir, exist_ok=True)
            with open(
                os.path.join(dir, f"chunk_{int(time.time())}.txt"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(f"Question: {shared['query']}\n\n")
                for i, d in enumerate(shared["retrieved_document"]):
                    f.write(f"Doc {i+1}\n")
                    f.write(f"ID: {d["id"]}\n")
                    f.write(f"Source: {d["source"]}\n")
                    f.write(f"Text: {d["document"]}\n\n")

        return "default"


class AsyncGenerateAnswerNode(AsyncNode):
    async def prep_async(self, shared):
        return shared["query"], shared["retrieved_document"], shared.get("queue")

    async def exec_async(self, inputs):
        query, documents, q = inputs

        context = "\n\n".join(f"[{i+1}] {d}" for i, d in enumerate(documents))

        prompt = f"""Answer briefly using only the context. Citations must follow the reference format, such as [1], [2]. No other citation formats are allowed.
            Context:
            {context}
            Question: {query}
            Answer:"""

        if q:

            async def on_token(tok):
                await q.put({"type": "token", "data": tok})

            try:
                answer = await call_llm_async(prompt, on_token=on_token)
            except Exception as e:
                await q.put({"type": "error", "data": str(e)})
                raise

            finally:
                await q.put(None)  # sentinel: done

        return answer, documents

    async def exec_fallback_async(self, prep_res, exc):
        import traceback

        print(f"\n{' EXEC FALLBACK '.center(46,'=')}")
        print(f"Exception Type: {type(exc).__name__}")
        print(f"Exception Message: {exc}")
        traceback.print_exception(type(exc), exc, exc.__traceback__)

        print("=" * 46 + "\n")
        return exc

    async def post_async(self, shared, prep_res, exec_res):
        if not isinstance(exec_res, Exception):
            answer, documents = exec_res
            shared["retrieved_document"] = []
            ids = []
            matches = re.findall(r"[\[【](\d+)[\]】]", answer)

            if matches:
                for matche in matches:
                    ids.append(documents[int(matche) - 1]["id"])

            shared["generated_answer"] = answer
            shared["sources"] = ids
        return "default"
