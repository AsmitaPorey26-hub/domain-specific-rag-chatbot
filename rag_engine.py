from pypdf import PdfReader
import numpy as np
from google import genai
from google.genai import types

_CLIENT_CACHE = {}

def _get_client(api_key):
    if api_key not in _CLIENT_CACHE:
        _CLIENT_CACHE[api_key] = genai.Client(api_key=api_key)
    return _CLIENT_CACHE[api_key]

def extract_and_chunk(pdf_files, chunk_size=800, overlap=150):
    """Extracts text page-by-page from uploaded PDFs and splits into overlapping chunks."""
    chunks = []
    for pdf in pdf_files:
        reader = PdfReader(pdf)
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = " ".join(text.split())
            if not text:
                continue
            start = 0
            while start < len(text):
                end = start + chunk_size
                chunk_text = text[start:end]
                chunks.append({
                    "text": chunk_text,
                    "source": pdf.name,
                    "page": page_num
                })
                start += chunk_size - overlap
    return chunks

def build_vector_index(chunks, api_key):
    """Generates normalized embeddings using gemini-embedding-001 and stores them in a NumPy vector store."""
    client = _get_client(api_key)
    texts = [c["text"] for c in chunks]
    
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=texts
    )
    
    vectors = np.array([e.values for e in response.embeddings], dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    normalized_vectors = vectors / np.maximum(norms, 1e-10)
    return normalized_vectors

def answer_question(question, chunks, index, api_key, top_k=4):
    """Retrieves top matching chunks via cosine similarity and generates a grounded answer."""
    client = _get_client(api_key)
    
    q_resp = client.models.embed_content(
        model="gemini-embedding-001",
        contents=[question]
    )
    q_vec = np.array(q_resp.embeddings[0].values, dtype="float32")
    q_vec = q_vec / max(np.linalg.norm(q_vec), 1e-10)
    
    scores = np.dot(index, q_vec)
    top_indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]
    retrieved = [chunks[i] for i in top_indices]
    
    context_blocks = [
        f"[{c['source']} | Page {c['page']}]\n{c['text']}"
        for c in retrieved
    ]
    context_str = "\n\n---\n\n".join(context_blocks)
    
    system_instruction = (
        "You are a Domain-Specific RAG Assistant. Answer the user's question using ONLY "
        "the provided document excerpts. If the answer is not contained in the excerpts, "
        "reply: 'I cannot find this information in the uploaded documents.' "
        "Always cite the document name and page number."
    )
    
    prompt = f"Document Excerpts:\n{context_str}\n\nQuestion: {question}"
    
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.2,
            thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
        )
    )
    return response.text, retrieved