"""
ingest.py
Loads documents from data/sample_docs/, chunks them, embeds them,
and saves a FAISS index to disk.
"""

import os
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

DOCS_DIR = "data/sample_docs"
INDEX_PATH = "data/faiss_index"


def load_documents(directory: str):
    docs = []
    for filename in os.listdir(directory):
        filepath = os.path.join(directory, filename)
        if filename.endswith(".txt"):
            loader = TextLoader(filepath)
        elif filename.endswith(".pdf"):
            loader = PyPDFLoader(filepath)
        else:
            continue
        docs.extend(loader.load())
    return docs


def chunk_documents(docs, chunk_size=500, chunk_overlap=50):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(docs)


def build_index(chunks):
    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(INDEX_PATH)
    print(f"Index saved to {INDEX_PATH} ({len(chunks)} chunks)")
    return vectorstore


if __name__ == "__main__":
    print("Loading documents...")
    docs = load_documents(DOCS_DIR)
    print(f"Loaded {len(docs)} documents")

    print("Chunking...")
    chunks = chunk_documents(docs)

    print("Building FAISS index...")
    build_index(chunks)
