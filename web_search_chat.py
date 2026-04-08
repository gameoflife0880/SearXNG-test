"""Search-augmented chat: SearXNG web search -> Gemma via LM Studio."""

import sys
import requests
from openai import OpenAI, APIConnectionError

SEARXNG_URL = "http://localhost:8080/search"
LMSTUDIO_URL = "http://localhost:1234/v1"
MODEL = "google/gemma-4-26b-a4b"

client = OpenAI(base_url=LMSTUDIO_URL, api_key="lm-studio")


def web_search(query: str, num_results: int = 5) -> list[dict]:
    params = {
        "q": query,
        "format": "json",
        "categories": "general",
    }
    try:
        resp = requests.get(SEARXNG_URL, params=params, timeout=30)
        resp.raise_for_status()
    except requests.ConnectionError:
        print(f"  [ERROR] Cannot reach SearXNG at {SEARXNG_URL}")
        print("  Make sure the container is running: docker compose up -d")
        return []
    except requests.RequestException as e:
        print(f"  [ERROR] SearXNG request failed: {e}")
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


SYSTEM_PROMPT = """\
You are a helpful assistant with access to web search results.
Use the provided search results to answer the user's question.
Cite sources by number (e.g. [1], [2]) when you use information from them.
If the search results don't contain enough information, say so honestly.\
"""


def chat(question: str, num_results: int = 5) -> str:
    print(f"Searching: {question}")
    results = web_search(question, num_results)
    context = format_context(results)
    print(f"  -> {len(results)} results fetched\n")

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Web search results:\n\n{context}\n\nQuestion: {question}",
        },
    ]

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1024,
        )
    except APIConnectionError:
        return (
            f"[ERROR] Cannot reach LLM server at {LMSTUDIO_URL}\n"
            "Start LM Studio / Ollama and load a model, then try again."
        )
    except Exception as e:
        return f"[ERROR] LLM request failed: {e}"

    return response.choices[0].message.content


def main():
    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        answer = chat(question)
        print(answer)
        return

    print("Web Search Chat (SearXNG + Gemma)")
    print("Type 'quit' to exit.\n")
    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question or question.lower() in ("quit", "exit", "q"):
            break
        answer = chat(question)
        print(f"\nGemma: {answer}\n")


if __name__ == "__main__":
    main()
