import PyPDF2
import streamlit as st
from sentence_transformers import SentenceTransformer
from sklearn.neighbors import NearestNeighbors

# Load free Hugging Face embedding model
embedder = SentenceTransformer('all-MiniLM-L6-v2')


# 1️⃣ Extract text from PDF page by page
def extract_pdf_text(pdf_file):
    pdf_reader = PyPDF2.PdfReader(pdf_file)
    pages = []
    for i, page in enumerate(pdf_reader.pages):
        text = page.extract_text()
        pages.append({"page_num": i + 1, "text": text})
    return pages


# 2️⃣ Create embeddings for all pages
def create_embeddings(pages):
    texts = [p["text"] for p in pages]
    embeddings = embedder.encode(texts)
    return embeddings


# 3️⃣ Build Nearest Neighbors index
def build_index(embeddings):
    nn = NearestNeighbors(n_neighbors=1, metric='cosine')
    nn.fit(embeddings)
    return nn


# 4️⃣ Query the PDF
def query_pdf(question, pages, embeddings, nn):
    q_emb = embedder.encode([question])
    dist, idx = nn.kneighbors(q_emb, n_neighbors=1)
    best_page = pages[idx[0][0]]

    return {
        "page": best_page["page_num"],
        "context": best_page["text"]
    }


# --- Streamlit UI ---
st.title("📘 Free PDF Q&A System (No API Key Needed)")

pdf_file = st.file_uploader("Upload your PDF", type=["pdf"])

if pdf_file:
    st.info("Extracting and indexing PDF...")
    pages = extract_pdf_text(pdf_file)
    embeddings = create_embeddings(pages)
    nn = build_index(embeddings)
    st.success("✅ PDF is ready. Ask your question!")

    question = st.text_input("Enter your question:")

    if st.button("Get Answer"):
        if question.strip():
            result = query_pdf(question, pages, embeddings, nn)
            st.write(f"📄 **Page {result['page']}**")
            st.write("📜 Context (from PDF):")
            st.write(result["context"])
        else:
            st.warning("Please enter a question.")