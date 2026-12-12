import streamlit as st
from rag_engine import extract_and_chunk, build_vector_index, answer_question

st.set_page_config(page_title="Domain-Specific RAG Chatbot", layout="wide")
st.title("Domain-Specific RAG Chatbot")
st.caption("Upload domain PDFs (course notes, manuals, policies) and ask grounded questions.")

with st.sidebar:
    st.header("Configuration")
    api_key = st.sidebar.text_input(
    "Gemini API Key",
    value=st.secrets.get("GEMINI_API_KEY", ""),
    type="password"
)
    uploaded_files = st.file_uploader("Upload PDF Documents", type=["pdf"], accept_multiple_files=True)
    process_btn = st.button("Process Documents", type="primary", use_container_width=True)

if "chunks" not in st.session_state:
    st.session_state.chunks = []
if "index" not in st.session_state:
    st.session_state.index = None
if "messages" not in st.session_state:
    st.session_state.messages = []

if process_btn:
    if not api_key:
        st.sidebar.error("Please enter your Gemini API Key.")
    elif not uploaded_files:
        st.sidebar.error("Please upload at least one PDF file.")
    else:
        with st.spinner("Extracting text and building FAISS vector index..."):
            chunks = extract_and_chunk(uploaded_files)
            if not chunks:
                st.sidebar.error("No readable text found in the uploaded PDFs.")
            else:
                index = build_vector_index(chunks, api_key)
                st.session_state.chunks = chunks
                st.session_state.index = index
                st.session_state.messages = []
                st.sidebar.success(f"Indexed {len(chunks)} chunks from {len(uploaded_files)} PDF(s)!")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("Ask a question based on your uploaded PDFs..."):
    if st.session_state.index is None:
        st.warning("Upload PDFs and click 'Process Documents' in the sidebar first.")
    elif not api_key:
        st.warning("Enter your Gemini API Key in the sidebar.")
    else:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and generating answer..."):
                answer, sources = answer_question(
                    prompt, st.session_state.chunks, st.session_state.index, api_key
                )
                st.markdown(answer)
                with st.expander("View Retrieved Source Chunks"):
                    for s in sources:
                        st.markdown(f"**{s['source']} (Page {s['page']})**")
                        st.write(s["text"])
        st.session_state.messages.append({"role": "assistant", "content": answer})
