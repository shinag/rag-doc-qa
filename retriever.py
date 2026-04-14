"""
retriever.py
Loads the FAISS index from disk and exposes a retriever
for semantic similarity search with source attribution.
"""

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

INDEX_PATH = "data/faiss_index"


def load_retriever(k: int = 4):
    """
    Load FAISS index and return a LangChain retriever.
    k = number of chunks to retrieve per query.
    """
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.load_local(
        INDEX_PATH,
        embeddings,
        allow_dangerous_deserialization=True,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever


def retrieve_with_sources(retriever, query: str):
    """
    Run a query and return chunks with source metadata.
    """
    docs = retriever.invoke(query)
    results = []
    for i, doc in enumerate(docs):
        results.append({
            "chunk_index": i + 1,
            "source": doc.metadata.get("source", "unknown"),
            "content": doc.page_content.strip(),
        })
    return results
