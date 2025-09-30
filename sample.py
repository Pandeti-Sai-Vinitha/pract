import streamlit as st
import fitz  # PyMuPDF
import numpy as np
import google.generativeai as genai
from sentence_transformers import SentenceTransformer, util

# Streamlit UI setup
st.set_page_config(page_title="📄 PDF Analyzer with Gemini", layout="wide")
st.markdown("<h1 style='text-align: center;'>📄 Ask Your PDF with Gemini-Powered Retrieval</h1>", unsafe_allow_html=True)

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

# Find top N matching pages
def find_top_pages(query, pages, top_n=5):
    query_emb = embedder.encode(query, convert_to_tensor=True)
    scores = [util.cos_sim(query_emb, p["embedding"]).item() for p in pages]
    top_indices = np.argsort(scores)[-top_n:][::-1]
    return [pages[i] for i in top_indices]

# Ask Gemini using multiple pages
def ask_llm(query, pages):
    combined_text = "\n\n".join([p["text"][:4000] for p in pages])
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
st.sidebar.header("📁 Upload Your PDF")
uploaded_file = st.sidebar.file_uploader("Choose a PDF file", type=["pdf"])

if uploaded_file:
    st.sidebar.success("✅ File uploaded")
    doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
    st.sidebar.info(f"📄 Pages detected: {len(doc)}")

    with st.spinner("🔍 Extracting and embedding pages..."):
        pages = extract_pages(doc)
        pages = embed_pages(pages)

    st.success("✅ Document processed and embedded!")

    st.markdown("---")
    st.subheader("🔍 Ask a Question")
    query = st.text_input("Type your question about the document")

    if query:
        top_pages = find_top_pages(query, pages, top_n=5)
        page_nums = [p["page_num"] for p in top_pages]
        st.markdown(f"🧠 Gemini is analyzing Pages: **{', '.join(map(str, page_nums))}**")

        with st.spinner("Generating answer..."):
            answer = ask_llm(query, top_pages)

        st.markdown("### Answer")
        st.write(answer)

        with st.expander("📄 Preview of Pages Sent to Gemini"):
            for p in top_pages:
                st.markdown(f"**Page {p['page_num']}**")
                st.write(p["text"][:1000] + "..." if len(p["text"]) > 1000 else p["text"])
else:
    st.info("📥 Upload a PDF from the sidebar to get started.")
