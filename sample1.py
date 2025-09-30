import streamlit as st
import fitz  # PyMuPDF
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, util
import textwrap

# Streamlit UI setup
st.set_page_config(page_title="PDF Chunk-Level RAG", layout="wide")
st.title("📄 Ask Your PDF with Chunk-Level Retrieval")

# Configure Gemini
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-2.0-flash")

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Extract and chunk text from each page
def extract_chunks(doc, chunk_size=500, overlap=100):
    chunks = []
    for i in range(len(doc)):
        text = doc.load_page(i).get_text().strip()
        if text:
            wrapped = textwrap.wrap(text, width=chunk_size)
            for j in range(0, len(wrapped), chunk_size - overlap):
                chunk_text = " ".join(wrapped[j:j + chunk_size])
                if chunk_text:
                    chunks.append({
                        "page_num": i + 1,
                        "chunk_num": j // (chunk_size - overlap) + 1,
                        "text": chunk_text
                    })
    return chunks

# Embed each chunk
def embed_chunks(chunks):
    texts = [c["text"] for c in chunks]
    embeddings = embedder.encode(texts, convert_to_tensor=True)
    for i, emb in enumerate(embeddings):
        chunks[i]["embedding"] = emb
    return chunks

# Find top N matching chunks
def find_top_chunks(query, chunks, top_n=5):
    query_emb = embedder.encode(query, convert_to_tensor=True)
    scores = [util.cos_sim(query_emb, c["embedding"]).item() for c in chunks]
    top_indices = np.argsort(scores)[-top_n:][::-1]
    return [chunks[i] for i in top_indices]

# Ask Gemini using multiple chunks
def ask_llm(query, chunks):
    combined_text = "\n\n".join([c["text"][:1000] for c in chunks])
    prompt = f"""
    You are a financial analyst reviewing a Red Herring Prospectus.

    Use only the information in the section below to answer the question. Be precise, list all relevant names and details, quote facts directly if needed, and do not guess or invent anything beyond the section.

    Section:
    {combined_text}

    Question: {query}
    """
    response = model.generate_content(prompt)
    return response.text

# Upload and process PDF
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    st.success("PDF uploaded successfully!")
    st.info(f"📄 Document has {len(doc)} pages. Processing...")

    # Chunk and embed
    chunks = extract_chunks(doc, chunk_size=500, overlap=100)
    chunks = embed_chunks(chunks)
    st.success(f"{len(chunks)} chunks embedded and ready for questions!")

    # Ask a question
    query = st.text_input("🔍 Ask a question about the document")
    if query:
        top_chunks = find_top_chunks(query, chunks, top_n=5)
        chunk_refs = [f"Page {c['page_num']} Chunk {c['chunk_num']}" for c in top_chunks]
        st.markdown(f"🧠 Answering based on: {', '.join(chunk_refs)}")
        answer = ask_llm(query, top_chunks)
        st.markdown("### 💬 Answer")
        st.write(answer)

        # Optional: Show raw chunks sent to Gemini
        with st.expander("🔍 Chunks Sent to Gemini"):
            st.write("\n\n".join([c["text"][:1000] for c in top_chunks]))
