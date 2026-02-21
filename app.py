import streamlit as st
from rag.rag_pipeline import generate_answer
import pdfplumber

st.set_page_config(
    page_title="AI Career Guidance Assistant",
    layout="centered"
)

st.title("🎓 AI Career Guidance Assistant")

st.sidebar.header("User Profile")

uploaded_file = st.sidebar.file_uploader(
    "Upload your resume (PDF or TXT)",
    type=["pdf", "txt"]
)

resume_text = ""

if uploaded_file:
    if uploaded_file.type == "text/plain":
        resume_text = uploaded_file.read().decode("utf-8")

    elif uploaded_file.type == "application/pdf":
        with pdfplumber.open(uploaded_file) as pdf:
            resume_text = "\n".join(
                page.extract_text() or "" for page in pdf.pages
            )

    st.sidebar.success("Resume uploaded successfully!")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

query = st.chat_input(
    "Ask about careers, skills, or learning paths..."
)

if query:
    st.session_state.messages.append(
        {"role": "user", "content": query}
    )
    with st.chat_message("user"):
        st.markdown(query)

    final_query = query
    if resume_text.strip():
        final_query += "\n\nUser Resume:\n" + resume_text

    answer = generate_answer(final_query)

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
    with st.chat_message("assistant"):
        st.markdown(answer)
