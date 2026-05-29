import streamlit as st
from main import load_all, search, ask_llm

st.title("💬 RAG Chatbot")

chunks, vectorizer, vectors = load_all()

query = st.text_input("Ask something:")

if query:
    results = search(query, chunks, vectorizer, vectors)
    context = "\n\n".join(results)

    answer = ask_llm(query, context)

    st.write("### Answer:")
    st.write(answer)