# Domain-Specific RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot built with Python, Streamlit, FAISS, and Google Gemini (`gemini-embedding-001` & `gemini-2.5-flash`) that answers questions strictly from uploaded PDF documents with page-level citations.

## Live Demo
[Try it on Streamlit](https://domain-specific-rag-chatbot-k3twhbe2vrvjaappoc4qdxb.streamlit.app)

## How to Run Locally
1. Install dependencies: `pip install -r requirements.txt`
2. Run the app: `streamlit run app.py`
3. Enter your Gemini API key in the sidebar, upload PDFs, click **Process Documents**, and start asking questions.
