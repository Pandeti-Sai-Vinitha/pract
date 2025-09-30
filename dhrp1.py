import streamlit as st
import fitz  # PyMuPDF
import pandas as pd
import re
import tempfile
import google.generativeai as genai
from unstructured.partition.pdf import partition_pdf

st.set_page_config(page_title="PDF Chunker + Gemini Q&A", layout="wide")
st.title("📄 Intelligent PDF Chunker with Gemini Question Answering")

# Configure Gemini
genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
model = genai.GenerativeModel("gemini-2.0-flash")

# Convert Roman numerals to integers
def roman_to_int(roman):
    roman_map = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5,
        'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10
    }
    return roman_map.get(roman.strip().upper(), None)

# Extract section headers from PDF
def extract_dynamic_toc(doc):
    toc = []
    section_pattern = re.compile(r'(SECTION\s+[IVX]+)(\s*[-–—]?\s*)(.+)', re.IGNORECASE)

    for i in range(len(doc)):
        text = doc.load_page(i).get_text()
        lines = text.split("\n")
        for line in lines[:15]:  # Check top 15 lines for section headers
            match = section_pattern.search(line.strip())
            if match:
                roman = match.group(1).split()[-1]
                section_num = roman_to_int(roman)
                title = match.group(3).strip()
                toc.append({
                    "section": f"Section {section_num}",
                    "title": title,
                    "page": i
                })
    return toc

# Chunk PDF using Unstructured
def extract_unstructured_chunks(pdf_path, toc):
    elements = partition_pdf(filename=pdf_path)
    chunks = []

    for i in range(len(toc)):
        start_page = toc[i]["page"]
        end_page = toc[i + 1]["page"] - 1 if i + 1 < len(toc) else None
        section_title = f"{toc[i]['section']} – {toc[i]['title']}"

        section_elements = [
            el for el in elements
            if el.metadata.page_number is not None and
               start_page + 1 <= el.metadata.page_number <= (end_page + 1 if end_page is not None else 9999)
        ]

        section_text = "\n".join(str(el) for el in section_elements)
        chunks.append({
            "section": section_title,
            "start_page": start_page,
            "end_page": end_page,
            "text": section_text,
            "metadata": [el.metadata.to_dict() for el in section_elements]
        })

    return chunks

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    doc = fitz.open(tmp_path)
    st.success("PDF uploaded successfully!")
    st.info(f"📄 Document has {len(doc)} pages.")

    # Extract and display ToC
    st.subheader("📚 Detected Table of Contents")
    toc = extract_dynamic_toc(doc)
    if toc:
        toc_df = pd.DataFrame(toc)
        st.dataframe(toc_df[["section", "title", "page"]])
    else:
        st.warning("No section headers detected. Try a different PDF or adjust the pattern.")

    # Chunking with Unstructured
    st.subheader("📦 Extracted Chunks")
    chunks = extract_unstructured_chunks(tmp_path, toc)

    for chunk in chunks:
        with st.expander(f"📘 {chunk['section']} (Pages {chunk['start_page'] + 1}–{chunk['end_page'] + 1 if chunk['end_page'] is not None else 'end'})"):
            st.markdown("### Text")
            st.write(chunk["text"][:2000] + "..." if len(chunk["text"]) > 2000 else chunk["text"])
            st.markdown("### Metadata")
            st.json(chunk["metadata"])

    st.success("Chunks created with Unstructured parsing!")

    # Question interface
    st.subheader("🔍 Ask a Question About the Document")
    query = st.text_input("Enter your question")

    if query:
        matched_chunk = None
        for chunk in chunks:
            if chunk["section"].lower() in query.lower():
                matched_chunk = chunk
                break
            if any(str(p) in query for p in range(chunk["start_page"] + 1, (chunk["end_page"] or chunk["start_page"]) + 2)):
                matched_chunk = chunk
                break

        if matched_chunk:
            st.markdown(f"🧠 Answering based on: **{matched_chunk['section']}** (Pages {matched_chunk['start_page'] + 1}–{(matched_chunk['end_page'] or matched_chunk['start_page']) + 1})")

            prompt = f"""
            You are a helpful assistant. Based on the following section from a financial document, answer the user's question.

            Section Title: {matched_chunk['section']}
            Pages: {matched_chunk['start_page'] + 1}–{(matched_chunk['end_page'] or matched_chunk['start_page']) + 1}
            Text:
            {matched_chunk['text'][:4000]}

            Question: {query}
            """

            try:
                response = model.generate_content(prompt)
                st.markdown("### 💬 Answer")
                st.write(response.text)
            except Exception as e:
                st.error(f"Error querying Gemini: {e}")
        else:
            st.warning("No matching section found. Try refining your query with a section title or page number.")
