"""
retriever.py - loads the PDFs, splits them into small passages ("chunks"),
and finds the passages most related to a question.

Search method: BM25, a classic keyword-ranking formula (the same idea search
engines used before neural search). It is free, fast, runs offline and is
easy to explain: passages that share more (and rarer) words with the
question score higher.
"""

import json
import os
import re
import unicodedata
from dataclasses import dataclass

from pypdf import PdfReader
from rank_bm25 import BM25Okapi

HERE = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(HERE, "Docs")
WEB_CACHE = os.path.join(HERE, "web_cache", "ugac.json")   # made by crawl_site.py

CHUNK_SIZE = 1000      # characters per passage
CHUNK_OVERLAP = 200    # characters shared between neighbouring passages,
                       # so a sentence cut at a boundary still appears whole once

# Very common words that carry no meaning for search
STOPWORDS = set("""
a an the is are was were be been of to in on for and or by with at from as
it this that these those what which who whom when where how why do does did
can could should would will shall may might i me my we our you your he she
they them his her its there their than then so if not no any all about into
""".split())


@dataclass
class Chunk:
    text: str
    source: str   # PDF file name, or web page title
    page: int     # page number (1-based); 0 for web pages
    url: str = "" # set for web pages


def normalise(text: str) -> str:
    """Fix odd PDF characters (fancy hyphens, ligatures) and squeeze spaces."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("‐", "-").replace("‑", "-").replace("–", "-")
    return re.sub(r"[ \t]+", " ", text)


def tokenize(text: str) -> list[str]:
    """Lower-case words and numbers, minus stopwords. '7.0' stays one token."""
    words = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", normalise(text).lower())
    return [w for w in words if w not in STOPWORDS]


def split_text(text: str) -> list[str]:
    """Cut a page into overlapping pieces of about CHUNK_SIZE characters."""
    text = text.strip()
    if len(text) <= CHUNK_SIZE:
        return [text] if text else []
    pieces, start = [], 0
    while start < len(text):
        end = min(start + CHUNK_SIZE, len(text))
        # try to end at a line break or full stop instead of mid-word
        if end < len(text):
            cut = max(text.rfind("\n", start, end), text.rfind(". ", start, end))
            if cut > start + CHUNK_SIZE // 2:
                end = cut + 1
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = end - CHUNK_OVERLAP
    return [p for p in pieces if p]


def load_chunks(docs_dir: str = DOCS_DIR) -> list[Chunk]:
    chunks = []
    for name in sorted(os.listdir(docs_dir)):
        if not name.lower().endswith(".pdf"):
            continue
        reader = PdfReader(os.path.join(docs_dir, name))
        for page_no, page in enumerate(reader.pages, start=1):
            text = normalise(page.extract_text() or "")
            for piece in split_text(text):
                chunks.append(Chunk(piece, name, page_no))
    return chunks


def load_web_chunks(cache_file: str = WEB_CACHE) -> tuple[list[Chunk], str]:
    """Web pages saved by crawl_site.py. Returns (chunks, fetched_at); empty if never crawled."""
    if not os.path.exists(cache_file):
        return [], ""
    with open(cache_file, encoding="utf-8") as f:
        data = json.load(f)
    chunks = []
    for d in data.get("documents", []):
        for piece in split_text(normalise(d["text"])):
            chunks.append(Chunk(piece, d["title"], 0, d["url"]))
    return chunks, data.get("fetched_at", "")


def title_words(file_name: str) -> str:
    """'UG_ORDINANCE_WEBSITE_IITMandi.pdf' -> 'UG ORDINANCE WEBSITE IITMandi'"""
    return re.sub(r"[_\-()]+", " ", os.path.splitext(file_name)[0])


class Retriever:
    def __init__(self, docs_dir: str = DOCS_DIR, web_cache: str = WEB_CACHE):
        self.chunks = load_chunks(docs_dir) if os.path.isdir(docs_dir) else []
        web, self.web_fetched_at = load_web_chunks(web_cache)
        self.chunks += web
        if not self.chunks:
            raise RuntimeError(f"No PDFs in {docs_dir} and no web cache. Add PDFs or run crawl_site.py.")
        # The file name is indexed too: some documents (e.g. SCEE.pdf) never
        # mention their own title inside the text.
        self.bm25 = BM25Okapi([tokenize(title_words(c.source) + " " + c.text) for c in self.chunks])

    def search(self, question: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        """Return up to top_k (chunk, score) pairs. Score 0 means no shared words."""
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(self.chunks[i], float(scores[i])) for i in ranked[:top_k] if scores[i] > 0]


if __name__ == "__main__":
    # Quick manual check:  python retriever.py "minimum attendance"
    import sys
    r = Retriever()
    print(f"Loaded {len(r.chunks)} chunks")
    q = " ".join(sys.argv[1:]) or "minimum attendance required"
    for chunk, score in r.search(q):
        print(f"\n[{score:.2f}] {chunk.source} p.{chunk.page}\n{chunk.text[:300]}")
