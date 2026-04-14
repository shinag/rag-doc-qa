"""
app.py
Optional Streamlit UI for the RAG Document Q&A Agent.
Run: streamlit run app.py
"""

import streamlit as st
from dotenv import load_dotenv
from src.agent import build_agent, ask

load_dotenv()

st.set_page_config(page_title="RAG Q&A Agent", page_icon="🤖")
st.title("🤖 RAG Document Q&A Agent")
st.caption("Multi-turn conversational retrieval with source attribution")

if "chain" not in st.session_state:
    with st.spinner("Loading agent..."):
        st.session_state.chain = build_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question about your documents..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Retrieving..."):
            response = ask(st.session_state.chain, prompt)

        st.markdown(response["answer"])

        if response["sources"]:
            with st.expander("📄 Sources"):
                for s in response["sources"]:
                    st.markdown(f"**{s['source']}**")
                    st.caption(s["excerpt"] + "...")

    st.session_state.messages.append({
        "role": "assistant",
        "content": response["answer"],
    })
