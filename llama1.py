from fastapi import FastAPI, File, UploadFile, Form
import tempfile, os, nest_asyncio
from llama_parse import LlamaParse
import google.generativeai as genai
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
nest_asyncio.apply()

app = FastAPI()

# Load API keys from .env
LLAMA_API_KEY = os.getenv("LLAMA_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Validate keys
if not LLAMA_API_KEY or not GEMINI_API_KEY:
    raise ValueError("Missing LLAMA_API_KEY or GEMINI_API_KEY in environment")

# Set up LlamaParse
parser = LlamaParse(api_key=LLAMA_API_KEY, result_type="text", verbose=False)

# Set up Gemini
genai.configure(api_key=GEMINI_API_KEY)
model = genai.GenerativeModel(model_name="gemini-2.0-flash")
chat = model.start_chat()

# Health check endpoint
@app.get("/")
def read_root():
    return {"message": "PDF Q&A API is running"}

# Main Q&A endpoint
@app.post("/ask")
async def ask_question(file: UploadFile = File(...), question: str = Form(...)):
    try:
        # Save uploaded PDF temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(await file.read())
            tmp_path = tmp_file.name

        # Parse PDF
        documents = parser.load_data(tmp_path)
        extracted_text = "\n".join([doc.text for doc in documents])
        os.remove(tmp_path)

        # Ask Gemini
        prompt = f"""Answer the following question based on this document:\n\n{extracted_text}\n\nQuestion: {question}"""
        response = chat.send_message(prompt)

        return {"answer": response.text}

    except Exception as e:
        return {"error": str(e)}
