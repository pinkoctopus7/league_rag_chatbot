import json
import pickle
import streamlit as st
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaLLM
from langchain_community.retrievers import BM25Retriever

# --------------------
# Config
# --------------------
PERSIST_DIR = "bm25"
COLLECTION_NAME = "champions"
TOP_K = 12
LLM_MODEL = "qwen3:8b"
BM25_INDEX_PATH = Path(PERSIST_DIR) / f"{COLLECTION_NAME}_bm25.pkl"

model = OllamaLLM(model=LLM_MODEL)

# --------------------
# Load static background document
# --------------------
with open("league_facts.json", "r", encoding="utf-8") as f:
    bg_data = json.load(f)

background_doc = Document(
    page_content=bg_data["page_content"],
    metadata=bg_data["metadata"],
)

# --------------------
# Prompt template
# --------------------
template = """
You are an assistant for answering questions on the game League of Legends. 
Use only the following pieces of retrieved context to answer the question, and do not invent any information. 
If the question asks about abilities (Passive, Q, W, E, R), infer them from the context below.  
If you are not confident about an answer, say 'I don't know from the provided context'.
Use three sentences maximum and keep the answer concise. 
Question: {question} 
Context: {context} 
Answer:
"""

@st.cache_resource
def load_bm25() -> BM25Retriever:
    if not BM25_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"BM25 index not found at {BM25_INDEX_PATH}. Run scraper.py first to build it."
        )
    with open(BM25_INDEX_PATH, "rb") as f:
        retriever: BM25Retriever = pickle.load(f)
    retriever.k = TOP_K
    return retriever

def retrieve_docs(question: str, k: int = TOP_K) -> list[Document]:
    retriever = load_bm25()
    retriever.k = k
    return retriever.invoke(question)

def answer_question(question: str) -> str:
    retrieved_docs = retrieve_docs(question, k=TOP_K)
    all_docs = [background_doc] + retrieved_docs
    context = "\n\n".join(doc.page_content for doc in all_docs)

    prompt = ChatPromptTemplate.from_template(template)
    chain = prompt | model
    return chain.invoke({"question": question, "context": context})

# --------------------
# Streamlit UI
# --------------------
st.title("League of Legends Answerer⚔️🤡")

question = st.chat_input("Ask a question about a champion:")

if question:
    st.chat_message("user").write(question)
    answer = answer_question(question)
    st.chat_message("assistant").write(answer)
