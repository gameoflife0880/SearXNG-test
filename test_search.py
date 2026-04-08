"""Quick smoke test for a local SearXNG instance."""

import sys
import requests

SEARXNG_URL = "http://localhost:8080/search"


def search(query: str, categories: str = "general", page: int = 1):
    params = {
        "q": query,
        "format": "json",
        "categories": categories,
        "pageno": page,
    }
    resp = requests.get(SEARXNG_URL, params=params, timeout=30)
    resp.raise_for_status()
    return resp.json()


def main():
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "SearXNG"
    print(f"Searching for: {query}\n")

    data = search(query)

    results = data.get("results", [])
    if not results:
        print("No results found.")
        return

    print(f"Got {len(results)} results:\n")
    for i, r in enumerate(results[:10], 1):
        title = r.get("title", "(no title)")
        url = r.get("url", "")
        snippet = r.get("content", "")
        engines = ", ".join(r.get("engines", []))
        print(f"  {i}. {title}")
        print(f"     {url}")
        if snippet:
            print(f"     {snippet[:120]}")
        if engines:
            print(f"     [engines: {engines}]")
        print()


if __name__ == "__main__":
    main()
