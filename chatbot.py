import json
import streamlit as st
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from langchain_ollama import OllamaEmbeddings
from langchain.schema import Document
from langchain_core.prompts import ChatPromptTemplate

# --------------------
# Config
# --------------------
PERSIST_DIR = "chroma_db"
COLLECTION_NAME = "champions"
EMBEDDING_MODEL = "llama3.2"
LLM_MODEL = "llama3.2"


# --------------------
# Initialize embeddings, vector store, LLM
# --------------------
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings
)

model = OllamaLLM(model=LLM_MODEL)


# --------------------
# Load static background document
# --------------------
with open("league_facts.json", "r", encoding="utf-8") as f:
    bg_data = json.load(f)

background_doc = Document(
    page_content=bg_data["page_content"],
    metadata=bg_data["metadata"]
)


# --------------------
# Prompt template
# --------------------
template = """
You are an assistant for answering questions on the game League of Legends. 
Use only the following pieces of retrieved context to answer the question, and do not invent any information. 
If the question asks about abilities (Passive, Q, W, E, R), infer them from the context below. 
If you don't know the answer, just say that you don't know. 
Use three sentences maximum and keep the answer concise. 
Question: {question} 
Context: {context} 
Answer:
"""


# --------------------
# Functions
# --------------------
def retrieve_docs(question, k=3):
    return vector_store.similarity_search(question, k=k)


def answer_question(question):
    retrieved_docs = retrieve_docs(question)
    all_docs = [background_doc] + retrieved_docs
    context = "\n\n".join([doc.page_content for doc in all_docs])

    # Debugging: shows chunks retrieved
    # st.subheader("Retrieved Chunks (for debugging)")
    # for i, doc in enumerate(all_docs):
    #     st.markdown(f"**Chunk {i+1}:**")
    #     # show first 1000 chars
    #     st.text(doc.page_content[:1000] +
    #             ("..." if len(doc.page_content) > 1000 else ""))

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
