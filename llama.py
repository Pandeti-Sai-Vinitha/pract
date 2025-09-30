import streamlit as st
import tempfile
import os
import nest_asyncio
from llama_parse import LlamaParse
import google.generativeai as genai

nest_asyncio.apply()

# Load API keys
LLAMA_API_KEY = st.secrets["LLAMA_API_KEY"]
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]

# Set up LlamaParse
parser = LlamaParse(api_key=LLAMA_API_KEY, result_type="text", verbose=False)

# Set up Gemini
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(model_name="gemini-2.0-flash")
chat = model.start_chat()

# Page config
st.set_page_config(page_title="PDF Q&A Assistant", layout="wide")
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .stTextInput > div > input {
        font-size: 16px;
    }
    .stButton button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Title
st.title("📄 PDF Q&A Assistant")
st.caption("Extract text from a PDF and ask questions using Gemini AI.")

# Layout
with st.container():
    col1, col2 = st.columns([1, 2])

    with col1:
        uploaded_file = st.file_uploader("Upload PDF", type="pdf")

    with col2:
        user_question = st.text_input("Ask a question about the PDF", placeholder="e.g. What is the main topic?")

# Main logic
if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    with st.spinner("🔍 Parsing your PDF…"):
        try:
            documents = parser.load_data(tmp_path)
            extracted_text = "\n".join([doc.text for doc in documents])
            os.remove(tmp_path)

            with st.expander("📄 View Extracted Text", expanded=False):
                st.write(extracted_text[:1500] + "..." if len(extracted_text) > 1500 else extracted_text)

            if user_question:
                with st.spinner("💬 Thinking with Gemini…"):
                    prompt = f"""Answer the following question based on this document:\n\n{extracted_text}\n\nQuestion: {user_question}"""
                    response = chat.send_message(prompt)
                    st.success("✅ Answer:")
                    st.write(response.text)

        except Exception as e:
            st.error(f"❌ Parsing failed: {e}")
else:
    st.info("📎 Upload a PDF to begin.")
