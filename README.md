# RAG Document Q&A Agent

An agentic document Q&A system built with LangChain, FAISS, and OpenAI — enabling multi-turn conversational retrieval over custom knowledge bases.

## Architecture

```
User Query
    │
    ▼
Conversational Agent (LangChain)
    │
    ├── Memory (multi-turn context)
    │
    └── RAG Retrieval Pipeline
            │
            ├── FAISS Vector Store (semantic search)
            │
            └── LLM (context-grounded response + source attribution)
```

## Features

- **RAG pipeline** — retrieves semantically relevant document chunks before generating answers
- **Multi-turn memory** — maintains conversation history across turns
- **Source attribution** — every answer cites which document chunk it came from
- **Modular design** — ingestion, retrieval, and agent layers are fully decoupled
- **CLI + Streamlit UI** — run in terminal or browser

## Tech Stack

- Python 3.10+
- [LangChain](https://www.langchain.com/)
- [FAISS](https://github.com/facebookresearch/faiss) — vector similarity search
- [OpenAI API](https://platform.openai.com/) — LLM backend (swappable)
- Streamlit — optional web UI

## Project Structure

```
rag-doc-qa/
├── src/
│   ├── ingest.py        # Document loading, chunking, embedding, FAISS indexing
│   ├── retriever.py     # Semantic search over FAISS index
│   ├── agent.py         # LangChain conversational agent with memory
│   └── main.py          # CLI entrypoint
├── data/
│   └── sample_docs/     # Drop your .txt or .pdf files here
├── tests/
│   └── test_retriever.py
├── app.py               # Streamlit UI (optional)
├── requirements.txt
└── .gitignore
```

## Setup

```bash
# 1. Clone the repo
git clone https://github.com/shinag/rag-doc-qa.git
cd rag-doc-qa

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your OpenAI API key
export OPENAI_API_KEY=your_key_here

# 5. Add documents
# Drop .txt or .pdf files into data/sample_docs/

# 6. Ingest documents (builds FAISS index)
python src/ingest.py

# 7. Run CLI
python src/main.py

# 8. Or run Streamlit UI
streamlit run app.py
```

## Example

```
You: What is the refund policy?
Agent: Based on the documentation, refunds are processed within 5–7 business days... [Source: policy_doc.txt, chunk 3]

You: What about international orders?
Agent: Following up on refunds — for international orders, the timeline extends to 10–14 days... [Source: policy_doc.txt, chunk 5]
```

## Roadmap

- [ ] PDF ingestion support
- [ ] Swap OpenAI for local LLM (Ollama)
- [ ] Multi-document source filtering
- [ ] REST API wrapper (FastAPI)
- [ ] Dockerize for cloud deployment

## Status

> 🚧 Active development — core RAG pipeline complete, agentic memory and UI in progress.
