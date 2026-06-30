"""Local dataset / document search for Jarvis.

Drop files into  ~/Copilot/Jarvis/data/  and Jarvis can answer questions about them.

Supported formats:  .csv  .json  .txt  .pdf (requires pypdf)
"""

import os
import re
import csv
import json
from pathlib import Path

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MAX_RESULTS = 8          # max matching records returned per file
MAX_CHUNK_CHARS = 400    # max chars shown per TXT chunk
CHUNK_WINDOW = 300       # chars around a keyword hit in plain text

# Words to ignore when scoring keyword relevance
_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "need", "dare", "ought",
    "and", "or", "but", "if", "in", "on", "at", "to", "for", "of", "with",
    "by", "from", "up", "about", "into", "through", "during", "before",
    "after", "above", "below", "between", "out", "off", "over", "under",
    "again", "then", "once", "what", "who", "which", "how", "when", "where",
    "why", "me", "my", "you", "your", "he", "she", "it", "we", "they",
    "them", "his", "her", "its", "our", "their", "this", "that", "these",
    "those", "i", "tell", "show", "find", "give", "get", "any", "all",
    "some", "there", "here", "not", "no", "so", "just", "also",
}


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"\b\w+\b", text.lower())
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 2}


def _score(record_text: str, kw: set[str]) -> int:
    record_tokens = set(re.findall(r"\b\w+\b", record_text.lower()))
    return len(kw & record_tokens)


def _data_files() -> list[Path]:
    if not os.path.isdir(DATA_DIR):
        return []
    return [
        p for p in Path(DATA_DIR).iterdir()
        if p.suffix.lower() in {".csv", ".json", ".txt", ".pdf"} and p.is_file()
    ]


def _search_csv(path: Path, kw: set[str]) -> list[str]:
    hits = []
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            rows = [(row, _score(" ".join(row.values()), kw)) for row in reader]
        rows = [(r, s) for r, s in rows if s > 0]
        rows.sort(key=lambda x: -x[1])
        for row, _ in rows[:MAX_RESULTS]:
            hits.append("  " + " | ".join(f"{k}: {v}" for k, v in row.items() if v.strip()))
    except Exception:
        pass
    return hits


def _search_json(path: Path, kw: set[str]) -> list[str]:
    hits = []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        items = data if isinstance(data, list) else (list(data.values()) if isinstance(data, dict) else [data])
        scored = []
        for item in items:
            text = json.dumps(item, ensure_ascii=False)
            s = _score(text, kw)
            if s > 0:
                scored.append((s, text[:300]))
        scored.sort(key=lambda x: -x[0])
        for _, snippet in scored[:MAX_RESULTS]:
            hits.append("  " + snippet)
    except Exception:
        pass
    return hits


def _search_txt(path: Path, kw: set[str]) -> list[str]:
    hits = []
    try:
        text = path.read_text(encoding="utf-8")
        for kw_token in kw:
            for m in re.finditer(re.escape(kw_token), text, re.IGNORECASE):
                start = max(0, m.start() - CHUNK_WINDOW // 2)
                end = min(len(text), m.end() + CHUNK_WINDOW // 2)
                chunk = text[start:end].replace("\n", " ").strip()
                if chunk not in hits:
                    hits.append(chunk[:MAX_CHUNK_CHARS])
                if len(hits) >= MAX_RESULTS:
                    return hits
    except Exception:
        pass
    return hits


def _search_pdf(path: Path, kw: set[str]) -> list[str]:
    hits = []
    try:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        for page in reader.pages:
            text = (page.extract_text() or "").replace("\n", " ")
            if _score(text, kw) > 0:
                for kw_token in kw:
                    for m in re.finditer(re.escape(kw_token), text, re.IGNORECASE):
                        start = max(0, m.start() - CHUNK_WINDOW // 2)
                        end = min(len(text), m.end() + CHUNK_WINDOW // 2)
                        chunk = text[start:end].strip()
                        if chunk and chunk not in hits:
                            hits.append(chunk[:MAX_CHUNK_CHARS])
                        if len(hits) >= MAX_RESULTS:
                            return hits
    except ImportError:
        pass
    except Exception:
        pass
    return hits


def query_data(question: str) -> str:
    """Search all data files for content relevant to the question.

    Returns a formatted context string ready to be injected into an LLM prompt,
    or an empty string if nothing relevant was found.
    """
    files = _data_files()
    if not files:
        return ""

    kw = _keywords(question)
    if not kw:
        return ""

    sections = []
    for path in files:
        ext = path.suffix.lower()
        if ext == ".csv":
            hits = _search_csv(path, kw)
        elif ext == ".json":
            hits = _search_json(path, kw)
        elif ext == ".txt":
            hits = _search_txt(path, kw)
        elif ext == ".pdf":
            hits = _search_pdf(path, kw)
        else:
            hits = []

        if hits:
            sections.append(f"[{path.name}]\n" + "\n".join(hits))

    if not sections:
        return ""

    return f'Local data search: "{question}"\n\n' + "\n\n".join(sections)


def list_datasets() -> list[str]:
    """Return names of files currently in the data directory."""
    return [p.name for p in _data_files()]


def is_available() -> bool:
    return bool(_data_files())


if __name__ == "__main__":
    import sys
    q = " ".join(sys.argv[1:]) or "test"
    result = query_data(q)
    print(result or "(no results)")
