import streamlit as st
import fitz  # PyMuPDF
import pdfplumber
import pandas as pd
import re

st.set_page_config(page_title="PDF Section Parser", layout="wide")
st.title("📄 PDF Section & Subsection Extractor")

# Helper to convert Roman numerals to integers
def roman_to_int(roman):
    roman_map = {
        'I': 1, 'II': 2, 'III': 3, 'IV': 4, 'V': 5,
        'VI': 6, 'VII': 7, 'VIII': 8, 'IX': 9, 'X': 10
    }
    return roman_map.get(roman.strip().upper(), None)

# Extract titles from each page using pdfplumber
def extract_titles(pdf_path):
    titles = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if not text:
                continue
            lines = text.split("\n")
            for line in lines[:10]:  # Check top 10 lines for section titles
                if len(line.strip()) > 5:
                    titles.append((i + 1, line.strip()))
                    break
    return titles

# Parse section and subsection labels
def label_sections(titles):
    parsed = []
    current_section = None
    sub_count = 0

    for page, title in titles:
        match = re.search(r'SECTION\s+([IVX]+)', title.upper())
        if match:
            roman = match.group(1)
            current_section = roman_to_int(roman)
            sub_count = 0
            label = f"Section {current_section}"
        elif current_section:
            sub_count += 1
            label = f"Section {current_section}.{sub_count}"
        else:
            label = "Unsectioned"

        parsed.append({
            "page": page,
            "title": title,
            "section": label
        })

    return pd.DataFrame(parsed)

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])
if uploaded_file:
    st.success("PDF uploaded successfully!")
    titles = extract_titles(uploaded_file)
    if titles:
        toc_df = label_sections(titles)
        st.subheader("📘 Detected Sections and Subsections")
        st.dataframe(toc_df)
    else:
        st.warning("Could not detect any section titles. Try a different PDF or adjust parsing logic.")
