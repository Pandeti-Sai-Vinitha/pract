import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import numpy as np
import re
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="PDF Page-Level RAG", layout="wide")
st.title("📄 Ask Your PDF with Page-Level Retrieval")

# Configure Gemini
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-2.0-flash")

# Load embedding model
embedder = SentenceTransformer("all-MiniLM-L6-v2")

# Extract text from each page
def extract_pages(doc):
    pages = []
    for i in range(len(doc)):
        text = doc.load_page(i).get_text().strip()
        if text:
            pages.append({
                "page_num": i + 1,
                "text": text
            })
    return pages

# Embed each page
def embed_pages(pages):
    texts = [p["text"] for p in pages]
    embeddings = embedder.encode(texts, convert_to_tensor=True)
    for i, emb in enumerate(embeddings):
        pages[i]["embedding"] = emb
    return pages

# Find best matching page
def find_best_page(query, pages):
    query_emb = embedder.encode(query, convert_to_tensor=True)
    scores = [util.cos_sim(query_emb, p["embedding"]).item() for p in pages]
    best_idx = np.argmax(scores)
    return pages[best_idx]

# Ask Gemini using best page
def ask_llm(query, page):
    prompt = f"""
    You are a helpful assistant. Based on the following page from a financial document, answer the user's question.

    Page Number: {page['page_num']}
    Text:
    {page['text'][:4000]}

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
    pages = extract_pages(doc)
    pages = embed_pages(pages)
    st.success("Pages embedded and ready for questions!")

    # Ask a question
    query = st.text_input("🔍 Ask a question about the document")
    if query:
        best_page = find_best_page(query, pages)
        st.markdown(f"🧠 Answering based on Page {best_page['page_num']}")
        answer = ask_llm(query, best_page)
        st.markdown("### 💬 Answer")
        st.write(answer)
