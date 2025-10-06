import json
import re
from pathlib import Path
from langchain_community.document_loaders import SeleniumURLLoader
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# --------------------
# Config
# --------------------
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "champions"
EMBEDDING_MODEL = "llama3.2"
SCRAPED_JSON_DIR = Path("scraped_pages")
SCRAPED_JSON_DIR.mkdir(exist_ok=True)


# --------------------
# Initialize embeddings & vector store
# --------------------
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings
)


# --------------------
# Utility functions
# --------------------
def clean_text(text):
    """Remove multiple newlines/spaces from Selenium text. No need to use if we are using RecursiveCharacterTextSplitter"""
    text = re.sub(r'\s+', ' ', text)
    return text.strip()


def load_page(urls):
    """Loads pages using the Selenium library"""
    loader = SeleniumURLLoader(urls=urls)
    documents = loader.load()
    # for doc in documents:
    #     doc.page_content = clean_text(doc.page_content)
    return documents


def save_page_to_json(url, documents):
    """Optional sanity check to confirm that pages have been scraped properly"""
    safe_name = re.sub(r'[^a-zA-Z0-9_-]', '_', url)
    output_path = SCRAPED_JSON_DIR / f"{safe_name}.json"

    data = [
        {
            "index": i,
            "page_content": doc.page_content,
            "metadata": doc.metadata
        }
        for i, doc in enumerate(documents)
    ]

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return output_path


def split_text(documents, chunk_size=1000, chunk_overlap=150):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True
    )
    return splitter.split_documents(documents)


def index_docs(documents):
    vector_store.add_documents(documents)


# --------------------
# Main scraping function
# --------------------
def scrape_urls(urls):
    print("Starting scraping...")
    try:
        docs = load_page(urls)
        chunked_docs = split_text(docs)
        index_docs(chunked_docs)
        print(f"Successfully scraped and indexed {len(docs)} documents.")
    except Exception as e:
        print(f"Failed to scrape URLs: {e}")


if __name__ == "__main__":
    urls_to_scrape = [
        "https://leagueoflegends.fandom.com/wiki/Annie/LoL",
        "https://leagueoflegends.fandom.com/wiki/Ashe/LoL",
        "https://leagueoflegends.fandom.com/wiki/Amumu/LoL"
    ]
    scrape_urls(urls_to_scrape)
