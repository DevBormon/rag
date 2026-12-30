import os, re, httpx, math, json
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, AsyncOpenAI, APIError, AuthenticationError, RateLimitError
from pypdf import PdfReader

load_dotenv()

key_name = "GROQ"

base_url = os.getenv(f"{key_name}_BASE_URL")
api_key = os.getenv(f"{key_name}_API_KEY")
model = os.getenv(f"{key_name}_MODEL")

client = OpenAI(base_url=base_url, api_key=api_key)
async_client = AsyncOpenAI(base_url=base_url, api_key=api_key)


def call_llm(prompt):
    r = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[{"role": "user", "content": prompt}],
    )
    content = r.choices[0].message.content
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
    return content


async def call_llm_async(prompt, on_token=None):
    stream = on_token is not None
    err = []
    try:
        r = await async_client.chat.completions.create(
            model=model,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}],
            stream=stream,
        )

        full = ""
        async for chunk in r:
            token = chunk.choices[0].delta.content or ""
            if token:
                full += token
                if on_token:
                    await on_token(token)
        return full
    except AuthenticationError as e:
        # err.append(json.dumps({"error": f"Bad API key: {e}"}))
        err.append(f"Bad API key: {e}")
    except RateLimitError as e:
        # err.append(json.dumps({"error": f"Rate limited: {e}"}))
        err.append(f"Rate limited: {e}")
    except APIError as e:
        # err.append(json.dumps({"error": f"API error: {e}"}))
        err.append(f"API error: {e}")

    if err:
        raise RuntimeError("LLM ERROR:\n" + "\n".join(err))


def get_embedding(text):
    ollama_client = OpenAI(base_url=os.environ.get("OLLAMA_BASE_URL"), api_key="ollama")

    response = ollama_client.embeddings.create(model="mxbai-embed-large:latest", input=text)
    embedding = response.data[0].embedding
    return np.array(embedding, dtype=np.float32)


def extract_text_from_pdf(path):
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


async def rerank_score(query, passage):
    ollama_base_url = os.getenv("OLLAMA_BASE_URL")
    url = f"{ollama_base_url.rstrip('/v1')}/api/generate"
    INSTRUCTION = (
        "Given a query A and a passage B, determine whether "
        "the passage contains an answer to the query by "
        "providing a prediction of either 'Yes' or 'No'."
    )

    prompt = f"A: {query}\n" f"B: {passage}\n" f"{INSTRUCTION}"

    payload = {
        "model": "saihantaki/bge-reranker-v2-gemma",
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "logprobs": True,
        "top_logprobs": 5,
        "options": {"num_predict": 1, "temperature": 0},
    }

    async with httpx.AsyncClient(timeout=60) as client:
        res = await client.post(url, json=payload, timeout=120)

        res.raise_for_status()

        data = res.json()

    tokens = {
        item["token"]: item["logprob"] for item in data["logprobs"][0]["top_logprobs"]
    }

    score = (tokens["<unused0>"] - tokens["<unused1>"]) / 0.5

    # Optional normalization
    normalized_score = 1 / (1 + math.exp(-score))

    return normalized_score
