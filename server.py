"""FastAPI server: SearXNG search + LM Studio streaming chat."""

import json
import uvicorn
import requests as http_requests
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from openai import OpenAI, APIConnectionError

SEARXNG_URL = "http://localhost:8080/search"
LMSTUDIO_URL = "http://localhost:1234/v1"
MODEL = "google/gemma-4-26b-a4b"

client = OpenAI(base_url=LMSTUDIO_URL, api_key="lm-studio")
app = FastAPI()

SYSTEM_PROMPT_SEARCH = (
    "You are a helpful assistant with access to web search results. "
    "Use the provided search results to answer the user's question. "
    "Cite sources by number (e.g. [1], [2]) when you use information from them. "
    "If the search results don't contain enough information, say so honestly."
)

SYSTEM_PROMPT_PLAIN = (
    "You are a helpful assistant. Answer the user's question directly "
    "using your own knowledge. Be clear and concise."
)

SEARCH_KEYWORDS = [
    "latest", "recent", "current", "today", "now", "new", "update",
    "news", "price", "cost", "weather", "stock", "score", "release",
    "who won", "who is", "when did", "when will", "where is",
    "how much", "how many", "best", "top", "review", "compare",
    "2025", "2026", "2027",
    "download", "install", "buy", "website", "official", "announce",
]

SKIP_KEYWORDS = [
    "explain", "write a", "write me", "code", "implement", "translate",
    "calculate", "solve", "prove", "describe this image", "what is in this",
    "poem", "story", "essay", "summarize this",
]


def web_search(query: str, num_results: int = 5) -> list[dict]:
    params = {"q": query, "format": "json", "categories": "general"}
    try:
        resp = http_requests.get(SEARXNG_URL, params=params, timeout=30)
        resp.raise_for_status()
    except http_requests.ConnectionError:
        return []
    except http_requests.RequestException:
        return []
    results = resp.json().get("results", [])
    return results[:num_results]


def format_context(results: list[dict]) -> str:
    if not results:
        return "No web results found."
    blocks = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "")
        url = r.get("url", "")
        snippet = r.get("content", "")
        blocks.append(f"[{i}] {title}\n    URL: {url}\n    {snippet}")
    return "\n\n".join(blocks)


def classify_needs_search(question: str) -> bool:
    q = question.lower()
    for kw in SKIP_KEYWORDS:
        if kw in q:
            return False
    for kw in SEARCH_KEYWORDS:
        if kw in q:
            return True
    if q.endswith("?"):
        return True
    return False


class ChatRequest(BaseModel):
    question: str
    image: str | None = None
    search_mode: str = "auto"


def sse_event(event: str, data: str) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def sse_event_json(event: str, data) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@app.post("/api/chat")
async def api_chat(req: ChatRequest):
    def generate():
        do_search = req.search_mode == "on"

        if req.search_mode == "auto":
            yield sse_event("status", "Deciding if search is needed...")
            do_search = classify_needs_search(req.question)

        if do_search:
            yield sse_event("status", "Searching the web...")
            results = web_search(req.question)
            sources = [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "snippet": r.get("content", ""),
                }
                for r in results
            ]
            yield sse_event_json("sources", sources)

            context = format_context(results)
            text_part = f"Web search results:\n\n{context}\n\nQuestion: {req.question}"
            system_prompt = SYSTEM_PROMPT_SEARCH
        else:
            yield sse_event_json("sources", [])
            text_part = req.question
            system_prompt = SYSTEM_PROMPT_PLAIN

        yield sse_event("status", "Generating answer...")

        if req.image:
            user_content = [
                {"type": "text", "text": text_part},
                {"type": "image_url", "image_url": {"url": req.image}},
            ]
        else:
            user_content = text_part

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            stream = client.chat.completions.create(
                model=MODEL,
                messages=messages,
                temperature=0.3,
                max_tokens=1024,
                stream=True,
            )
            for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield sse_event("token", delta.content)
        except APIConnectionError:
            yield sse_event(
                "error",
                f"Cannot reach LLM server at {LMSTUDIO_URL}. "
                "Start LM Studio and load a model.",
            )
        except Exception as e:
            yield sse_event("error", str(e))

        yield sse_event("done", "")

    return StreamingResponse(generate(), media_type="text/event-stream")


@app.get("/")
async def index():
    return FileResponse("static/index.html")


app.mount("/static", StaticFiles(directory="static"), name="static")

if __name__ == "__main__":
    print("Starting server at http://localhost:5000")
    uvicorn.run(app, host="0.0.0.0", port=5000)
