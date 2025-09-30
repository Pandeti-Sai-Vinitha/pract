import os
import fitz
import pickle
import torch
from flask import Flask, request, render_template, redirect, url_for
from sentence_transformers import SentenceTransformer, util

app = Flask(__name__)
UPLOAD_FOLDER = "uploads"
CACHE_FOLDER = "cache"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(CACHE_FOLDER, exist_ok=True)

model = SentenceTransformer("all-MiniLM-L6-v2")


def chunk_text(text, page_number, max_chars=1200):
    chunks, current = [], ""
    idx = 0
    for line in text.splitlines():
        if len(current) + len(line) < max_chars:
            current += line + "\n"
        else:
            chunks.append({
                "id": idx,
                "page": page_number,
                "text": current.strip()
            })
            idx += 1
            current = line + "\n"
    if current:
        chunks.append({
            "id": idx,
            "page": page_number,
            "text": current.strip()
        })
    return chunks


def preprocess_pdf_to_cache(pdf_path, cache_path, start_page=1, end_page=469):
    doc = fitz.open(pdf_path)
    all_chunks = []
    for i in range(start_page - 1, min(end_page, len(doc))):
        page_text = doc[i].get_text()
        page_chunks = chunk_text(page_text, page_number=i + 1)
        all_chunks.extend(page_chunks)

    embeddings = model.encode([c["text"] for c in all_chunks], convert_to_tensor=True)
    for i, emb in enumerate(embeddings):
        all_chunks[i]["embedding"] = emb

    with open(cache_path, "wb") as f:
        pickle.dump(all_chunks, f)


def retrieve_top_chunks(question, cache_path, top_k=10, keywords=None, merge_keywords=True):
    print(f"[] Loading cache from: {cache_path}")
    with open(cache_path, "rb") as f:
        chunks = pickle.load(f)

    print(f"[] Total chunks loaded: {len(chunks)}")
    q_emb = model.encode(question, convert_to_tensor=True)
    print(f"[] Question embedded: {question}")

    embeddings = torch.stack([c["embedding"] for c in chunks])
    scores = util.cos_sim(q_emb, embeddings)[0]
    top_indices = scores.argsort(descending=True)[:top_k]
    print(f"[] Top {top_k} chunk indices by similarity: {top_indices.tolist()}")

    top_chunks = []
    for idx in top_indices:
        chunk = chunks[idx]
        top_chunks.append({
            "id": chunk["id"],
            "page": chunk["page"],
            "text": chunk["text"],
            "score": scores[idx].item()
        })

    keyword_hits = []
    if merge_keywords and keywords:
        print(f"\n[] Searching for keyword matches: {keywords}")
        for chunk in chunks:
            if any(kw.lower() in chunk["text"].lower() for kw in keywords):
                keyword_hits.append({
                    "id": chunk["id"],
                    "page": chunk["page"],
                    "text": chunk["text"],
                    "score": None
                })
        print(f"[] Keyword-matched chunks: {len(keyword_hits)}")

    all_chunks = {f"{c['page']}_{c['id']}": c for c in top_chunks + keyword_hits}
    return list(all_chunks.values())


def answer_question_with_context(question, chunk_list):
    import requests

    merged_text = "\n\n".join([c["text"] for c in chunk_list])
    prompt = f"""You are a financial analyst reviewing a DHRP Document.

Use only the information in the section below to answer the question. Be precise, quote facts directly if needed, and do not guess or invent anything beyond the section.

Section:
{merged_text}

Question: {question}"""

    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
    headers = {
        "Content-Type": "application/json",
        "X-goog-api-key": "AIzaSyCJt-qn-zBnp1ragHpaFuBGWzip0xmXYqM"
    }
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    }

    response = requests.post(url, headers=headers, json=payload)
    if response.status_code == 200:
        try:
            return response.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except (KeyError, IndexError):
            return "[] Unexpected response format"
    else:
        return f"[] API Error {response.status_code}"


@app.route("/", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        file = request.files["pdf"]
        if file:
            filename = file.filename
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            file.save(filepath)
            cache_name = f"embedding_cache_{filename}.pkl"
            cache_path = os.path.join(CACHE_FOLDER, cache_name)
            if not os.path.exists(cache_path):
                preprocess_pdf_to_cache(filepath, cache_path)
            return redirect(url_for("ask", cache_name=cache_name))
    return render_template("upload.html")


@app.route("/ask", methods=["GET", "POST"])
def ask():
    cache_name = request.args.get("cache_name")
    cache_path = os.path.join(CACHE_FOLDER, cache_name)

    question = None
    answer = None
    context = None

    if request.method == "POST":
        question = request.form["question"]
        keywords = ["strength", "competitive advantage", "core capability", "key differentiator"]
        context = retrieve_top_chunks(question, cache_path, top_k=10, keywords=keywords)
        answer = answer_question_with_context(question, context)

    return render_template("ask.html", question=question, answer=answer, context=context)


@app.route("/verify", methods=["POST"])
def verify():
    question = request.form["question"]
    cache_name = request.form["cache_name"]
    cache_path = os.path.join(CACHE_FOLDER, cache_name)

    keywords = ["strength", "competitive advantage", "core capability", "key differentiator"]
    context = retrieve_top_chunks(question, cache_path, top_k=1, keywords=keywords, merge_keywords=False)

    return render_template("ask.html", question=question, answer=None, context=context)


if __name__ == "__main__":
    app.run(debug=True)
