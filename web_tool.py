"""Real-time web research for Jarvis — multi-source fetch + relevance extraction."""
import re
import threading
import requests
from bs4 import BeautifulSoup

SEARCH_TIMEOUT = 8
MAX_PAGE_CHARS = 2500   # per page — enough for dense facts without overwhelming the LLM
MAX_PAGES = 3           # fetch this many full pages in parallel
MAX_SNIPPET_RESULTS = 6

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}

# Domains that rarely contain useful article text — skip full fetch for these
_SKIP_FETCH_DOMAINS = {
    "reddit.com", "twitter.com", "x.com", "facebook.com",
    "instagram.com", "tiktok.com", "youtube.com", "pinterest.com",
    "amazon.com", "ebay.com",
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


def _should_fetch(url: str) -> bool:
    for domain in _SKIP_FETCH_DOMAINS:
        if domain in url:
            return False
    return bool(url)


def _fetch_page(url: str) -> str:
    """Fetch a page and return its cleaned main-body text."""
    if not url.startswith("http"):
        url = "https://" + url
    resp = requests.get(url, headers=_HEADERS, timeout=SEARCH_TIMEOUT, allow_redirects=True)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "form", "button"]):
        tag.decompose()
    body = soup.find("article") or soup.find("main") or soup.find("body") or soup
    text = body.get_text(separator=" ", strip=True)
    text = re.sub(r"\s{2,}", " ", text)
    return text[:MAX_PAGE_CHARS]


def _fetch_parallel(urls: list[str]) -> list[tuple[str, str]]:
    """Fetch multiple URLs in parallel. Returns list of (url, content)."""
    results = [None] * len(urls)

    def _worker(i: int, url: str) -> None:
        try:
            results[i] = (url, _fetch_page(url))
        except Exception:
            results[i] = None

    threads = [threading.Thread(target=_worker, args=(i, u)) for i, u in enumerate(urls)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=SEARCH_TIMEOUT + 1)

    return [r for r in results if r is not None]


def web_lookup(query: str) -> str:
    """Search DuckDuckGo, fetch the top pages in parallel, and return combined context for the LLM."""
    snippets = _ddg_snippets(query)
    if not snippets:
        return ""

    lines = [f'Web search: "{query}"\n', "Search result previews:"]
    for i, r in enumerate(snippets, 1):
        lines.append(f"{i}. {r['title']}\n   {r['snippet']}")

    # Fetch up to MAX_PAGES full pages in parallel
    fetchable = [s["url"] for s in snippets if _should_fetch(s["url"])][:MAX_PAGES]
    if fetchable:
        pages = _fetch_parallel(fetchable)
        for url, content in pages:
            lines.append(f"\n--- Source: {url} ---\n{content}")

    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "M4 MacBook Pro specs"
    print(web_lookup(q))
