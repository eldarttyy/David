"""Real-time web search and page fetching for Jarvis."""
import re
import urllib.parse
import requests
from bs4 import BeautifulSoup

SEARCH_TIMEOUT = 8
MAX_PAGE_CHARS = 3500
MAX_SNIPPET_RESULTS = 4

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


def _ddg_snippets(query: str) -> list[dict]:
    """Scrape DuckDuckGo HTML for top result snippets."""
    resp = requests.post(
        "https://html.duckduckgo.com/html/",
        data={"q": query},
        headers=_HEADERS,
        timeout=SEARCH_TIMEOUT,
    )
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    results = []
    for block in soup.select(".result__body")[:MAX_SNIPPET_RESULTS]:
        title_el = block.select_one(".result__title a")
        snippet_el = block.select_one(".result__snippet")
        url_el = block.select_one(".result__url")
        if not (title_el and snippet_el):
            continue
        raw_url = (url_el.get_text(strip=True) if url_el else "").strip()
        results.append({
            "title": title_el.get_text(strip=True),
            "snippet": snippet_el.get_text(strip=True),
            "url": raw_url,
        })
    return results


def _fetch_page(url: str) -> str:
    """Fetch a page and return its cleaned text content."""
    if not url.startswith("http"):
        url = "https://" + url
    resp = requests.get(url, headers=_HEADERS, timeout=SEARCH_TIMEOUT, allow_redirects=True)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "button"]):
        tag.decompose()
    # Prefer article/main body if present
    body = soup.find("article") or soup.find("main") or soup.find("body") or soup
    text = body.get_text(separator=" ", strip=True)
    text = re.sub(r"\s{2,}", " ", text)
    return text[:MAX_PAGE_CHARS]


def web_lookup(query: str) -> str:
    """Search DuckDuckGo and fetch the top result page. Returns text for LLM context."""
    snippets = _ddg_snippets(query)
    if not snippets:
        return ""

    lines = [f'Web search: "{query}"\n']
    for i, r in enumerate(snippets, 1):
        lines.append(f"{i}. {r['title']}\n   {r['snippet']}")

    # Fetch full content from the top result
    top_url = snippets[0]["url"]
    if top_url:
        try:
            page_text = _fetch_page(top_url)
            lines.append(f"\n--- Full content from {top_url} ---\n{page_text}")
        except Exception:
            pass  # snippets alone are sufficient

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "M4 MacBook Pro specs"
    print(web_lookup(q))
