import json
import re
import hashlib
import pickle
from pathlib import Path
from typing import List

import requests
from bs4 import BeautifulSoup

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever

# --------------------
# Config
# --------------------
PERSIST_DIR = "bm25"
COLLECTION_NAME = "champions"
TOP_K = 12

PERSIST_PATH = Path(PERSIST_DIR)
PERSIST_PATH.mkdir(exist_ok=True)

DOCS_JSONL_PATH = PERSIST_PATH / f"{COLLECTION_NAME}_docs.jsonl"
BM25_INDEX_PATH = PERSIST_PATH / f"{COLLECTION_NAME}_bm25.pkl"

# For debugging
SCRAPED_JSON_DIR = Path("scraped_pages")
SCRAPED_JSON_DIR.mkdir(exist_ok=True)

# --------------------
# Utility functions
# --------------------
def clean_text(text: str) -> str:
    """Light cleanup: normalize whitespace but keep structure."""
    # Keep newlines (useful for chunking), but collapse excessive whitespace
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def fandom_article_to_text(html: str) -> str:
    """
    Extract only the Fandom article content (MediaWiki parser output),
    removing common UI noise.
    """
    soup = BeautifulSoup(html, "html.parser")

    # Primary selector for Fandom wiki article body
    main = soup.select_one("#mw-content-text .mw-parser-output")

    # Fallbacks (some skins/layouts)
    if not main:
        main = soup.select_one("#content") or soup.select_one("main") or soup.body

    # Remove noisy elements
    for sel in [
        "script", "style", "noscript",
        "header", "footer", "nav",
        "aside",
        ".toc",
        ".mw-editsection",
        ".reference", ".reflist",
        ".navbox", ".navigation-box",
        ".wds-global-footer",
        ".page__right-rail", ".right-rail",
        ".portable-infobox", ".pi-navigation",
        ".mw-parser-output > .thumb",  # thumbnails
        ".mw-parser-output > .gallery",  # galleries
        ".mw-parser-output > figure",
        "figure",
    ]:
        for tag in main.select(sel):
            tag.decompose()

    text = main.get_text(separator="\n", strip=True)
    return clean_text(text)


def load_page(urls: List[str]) -> List[Document]:
    """
    Loads Fandom pages using requests+BeautifulSoup and extracts article-only text.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (compatible; LoL-BM25-Scraper/1.0)"
    }

    documents: List[Document] = []
    for url in urls:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()

        article_text = fandom_article_to_text(resp.text)
        documents.append(
            Document(
                page_content=article_text,
                metadata={"source": url}
            )
        )

    return documents


def save_page_to_json(url: str, documents: List[Document]) -> Path:
    safe_name = re.sub(r"[^a-zA-Z0-9_-]", "_", url)
    output_path = SCRAPED_JSON_DIR / f"{safe_name}.json"

    data = [
        {"index": i, "page_content": doc.page_content, "metadata": doc.metadata}
        for i, doc in enumerate(documents)
    ]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return output_path


def split_text(documents: List[Document], chunk_size=400, chunk_overlap=100) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(documents)


# --------------------
# Persistence helpers
# --------------------
def stable_chunk_id(doc: Document) -> str:
    """
    Create a stable ID so we can deduplicate across scrapes.
    Uses (source URL + start_index + chunk text hash).
    """
    src = str(doc.metadata.get("source", ""))
    start = str(doc.metadata.get("start_index", ""))
    text_hash = hashlib.sha1(doc.page_content.encode("utf-8")).hexdigest()
    base = f"{src}|{start}|{text_hash}"
    return hashlib.sha1(base.encode("utf-8")).hexdigest()


def doc_to_json(doc: Document) -> dict:
    md = dict(doc.metadata or {})
    md.setdefault("chunk_id", stable_chunk_id(doc))
    return {"page_content": doc.page_content, "metadata": md}


def json_to_doc(obj: dict) -> Document:
    return Document(page_content=obj["page_content"], metadata=obj.get("metadata", {}))


def load_existing_chunk_ids() -> set[str]:
    if not DOCS_JSONL_PATH.exists():
        return set()

    ids: set[str] = set()
    with open(DOCS_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            md = obj.get("metadata", {}) or {}
            cid = md.get("chunk_id")
            if cid:
                ids.add(cid)
    return ids


def append_new_docs(new_docs: List[Document]) -> int:
    """
    Append only unseen chunks to JSONL.
    Returns number of chunks appended.
    """
    existing_ids = load_existing_chunk_ids()
    appended = 0

    with open(DOCS_JSONL_PATH, "a", encoding="utf-8") as f:
        for d in new_docs:
            cid = stable_chunk_id(d)
            if cid in existing_ids:
                continue
            d.metadata = dict(d.metadata or {})
            d.metadata["chunk_id"] = cid
            f.write(json.dumps(doc_to_json(d), ensure_ascii=False) + "\n")
            existing_ids.add(cid)
            appended += 1

    return appended


def load_all_docs() -> List[Document]:
    docs: List[Document] = []
    if not DOCS_JSONL_PATH.exists():
        return docs

    with open(DOCS_JSONL_PATH, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            docs.append(json_to_doc(json.loads(line)))
    return docs


def rebuild_bm25(docs: List[Document]) -> None:
    retriever = BM25Retriever.from_documents(docs)
    retriever.k = TOP_K
    with open(BM25_INDEX_PATH, "wb") as f:
        pickle.dump(retriever, f)


# --------------------
# Main scraping function
# --------------------
def scrape_urls(urls: List[str], chunk_size=400, chunk_overlap=100, save_debug_json: bool = False):
    print("Starting scraping (BeautifulSoup article-only, accumulating BM25)...")

    try:
        docs = load_page(urls)

        if save_debug_json:
            for url, doc in zip(urls, docs):
                save_page_to_json(url, [doc])

        chunked_docs = split_text(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)

        appended = append_new_docs(chunked_docs)
        print(f"New chunks added: {appended} (out of {len(chunked_docs)} scraped chunks)")

        all_docs = load_all_docs()
        rebuild_bm25(all_docs)
        print(f"BM25 rebuilt with total chunks: {len(all_docs)} -> {BM25_INDEX_PATH}")

        print(f"Successfully scraped {len(docs)} pages.")
    except Exception as e:
        print(f"Failed to scrape URLs: {e}")


if __name__ == "__main__":
    urls_to_scrape = [
        "https://leagueoflegends.fandom.com/wiki/Annie/LoL",
        "https://leagueoflegends.fandom.com/wiki/Ashe/LoL",
        "https://leagueoflegends.fandom.com/wiki/Amumu/LoL",
    ]
    scrape_urls(urls_to_scrape, save_debug_json=False)
