"""
agent.py
LangChain conversational RAG agent with multi-turn memory
and source attribution.
"""

from langchain_openai import ChatOpenAI
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from src.retriever import load_retriever


def build_agent(model: str = "gpt-3.5-turbo", k: int = 4):
    """
    Build a conversational RAG agent with memory.
    """
    llm = ChatOpenAI(model=model, temperature=0)
    retriever = load_retriever(k=k)

    memory = ConversationBufferMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
    )

    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True,
        verbose=False,
    )
    return chain


def ask(chain, question: str) -> dict:
    """
    Send a question to the agent and return answer + sources.
    """
    result = chain.invoke({"question": question})
    sources = [
        {
            "source": doc.metadata.get("source", "unknown"),
            "excerpt": doc.page_content[:200].strip(),
        }
        for doc in result.get("source_documents", [])
    ]
    return {
        "answer": result["answer"],
        "sources": sources,
    }
