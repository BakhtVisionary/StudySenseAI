# app.py
# Streamlit RAG Study Assistant
# Features:
# - Upload PDFs, PPTX, DOCX, XLSX, TXT
# - Chunking, embeddings with sentence-transformers (open-source)
# - FAISS vector store for retrieval
# - Groq LLM for chat completions
# - Education-level aware explanations

import os
import io
import pickle
from typing import List, Tuple
from dataclasses import dataclass, field

import streamlit as st
import fitz  # PyMuPDF
import docx
import pptx
import pandas as pd
from fpdf import FPDF
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from groq import Groq
from tqdm import tqdm

# -------------------------
# Configuration
# -------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
FAISS_INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "faiss_meta.pkl"

# -------------------------
# Data class
# -------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page_number: int = None
    extra: dict = field(default_factory=dict)

# -------------------------
# File extraction
# -------------------------
def extract_text_from_pdf(file_bytes: bytes) -> List[Chunk]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_index in range(len(doc)):
        text = doc.load_page(page_index).get_text("text")
        if text.strip():
            chunks.append(Chunk(text=text, source="pdf", page_number=page_index+1))
    return chunks

def extract_text_from_docx(file_bytes: bytes) -> List[Chunk]:
    doc = docx.Document(io.BytesIO(file_bytes))
    full = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return [Chunk(text=full, source="docx")]

def extract_text_from_pptx(file_bytes: bytes) -> List[Chunk]:
    prs = pptx.Presentation(io.BytesIO(file_bytes))
    chunks = []
    for i, slide in enumerate(prs.slides):
        text = "\n".join([shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()])
        if text:
            chunks.append(Chunk(text=text, source="pptx", page_number=i+1))
    return chunks

def extract_text_from_xlsx(file_bytes: bytes) -> List[Chunk]:
    df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    text = df.astype(str).fillna("").to_csv(index=False)
    return [Chunk(text=text, source="xlsx")]

def extract_text_from_txt(file_bytes: bytes) -> List[Chunk]:
    text = file_bytes.decode(errors="ignore")
    return [Chunk(text=text, source="txt")]

# -------------------------
# Chunking
# -------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
    return chunks

# -------------------------
# Embeddings & FAISS
# -------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    return SentenceTransformer(model_name)

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))
    return index

def save_faiss_and_meta(index: faiss.IndexFlatL2, meta: List[dict], index_path=FAISS_INDEX_FILENAME, meta_path=METADATA_FILENAME):
    faiss.write_index(index, index_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)

def load_faiss_and_meta(index_path=FAISS_INDEX_FILENAME, meta_path=METADATA_FILENAME):
    if not os.path.exists(index_path) or not os.path.exists(meta_path):
        return None, None
    index = faiss.read_index(index_path)
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    return index, meta

# -------------------------
# Retrieval & Groq
# -------------------------
def retrieve_top_k(index, meta, query_embedding: np.ndarray, k: int = TOP_K) -> List[Tuple[dict, float]]:
    if index is None or len(meta) == 0:
        return []
    D, I = index.search(query_embedding.astype("float32"), k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0 or idx >= len(meta):
            continue
        results.append((meta[idx], float(dist)))
    return results

def build_system_prompt(education_level: str):
    return (
        "You are an AI study assistant. Provide clear, accurate explanations based on the provided context. "
        f"Education level: {education_level}\n"
        "Be concise, give examples when helpful."
    )

def build_user_prompt(question: str, retrieved: List[Tuple[dict, float]], education_level: str, mode: str = "answer") -> str:
    context_parts = []
    for i, (m, dist) in enumerate(retrieved):
        snippet = m.get("text", "")
        src = m.get("source", "unknown")
        page = m.get("page_number")
        ref = f"{src}" + (f":p{page}" if page else "")
        context_parts.append(f"[REF {i+1} | {ref} | dist={dist:.3f}]\n{snippet}")
    context_blob = "\n---\n".join(context_parts) if context_parts else "No context found from documents."
    if mode == "answer":
        return (
            f"Context:\n{context_blob}\n\n"
            f"Question: {question}\n\n"
            f"Instructions: Answer using ONLY the context above (if available). Adapt for {education_level}."
        )
    else:
        return (
            f"Context:\n{context_blob}\n\n"
            f"Task: Create a short, easy-to-understand summary appropriate for {education_level}. 3-8 bullet points only."
        )

def call_groq_chat(system_prompt: str, user_prompt: str, model: str = "llama-3.3-70b-versatile", groq_api_key: str = None):
    if groq_api_key is None:
        groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment.")
    client = Groq(api_key=groq_api_key)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    res = client.chat.completions.create(messages=messages, model=model)
    return res.choices[0].message.content

# -------------------------
# PDF utility
# -------------------------
def text_to_pdf_bytes(title: str, text: str) -> bytes:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 8, title)
    pdf.ln(4)
    pdf.multi_cell(0, 6, text)
    out = io.BytesIO()
    pdf.output(out)
    out.seek(0)
    return out.read()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="📚 RAG Study Assistant", layout="wide")
st.title("📚 RAG Study Assistant (Streamlit)")

# Sidebar
st.sidebar.header("Settings")
education_level = st.sidebar.selectbox(
    "Education level",
    [
        "Primary School (5-8 yrs)", "Middle School (9-12 yrs)",
        "Secondary / High School", "College / High School",
        "Undergraduate", "Graduate / Postgraduate", "Professional"
    ],
)
chunk_size_input = st.sidebar.number_input("Chunk size (chars)", value=CHUNK_SIZE)
chunk_overlap_input = st.sidebar.number_input("Chunk overlap (chars)", value=CHUNK_OVERLAP)
top_k_input = st.sidebar.number_input("Top K retrieval", value=TOP_K)

uploaded_files = st.file_uploader(
    "Upload study documents (PDF/DOCX/PPTX/XLSX/TXT)",
    type=["pdf", "docx", "pptx", "xlsx", "txt"],
    accept_multiple_files=True
)

if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None
if 'faiss_meta' not in st.session_state:
    st.session_state.faiss_meta = []
if 'emb_model' not in st.session_state:
    st.session_state.emb_model = load_embedding_model(EMBEDDING_MODEL_NAME)

# Process files
if st.button("Process & Index Uploaded Files"):
    if not uploaded_files:
        st.warning("Upload at least one file.")
    else:
        st.info("Parsing files and building embeddings...")
        all_chunks = []
        for up in tqdm(uploaded_files, desc="Parsing files"):
            try:
                b = up.read()
                if up.name.lower().endswith(".pdf"):
                    pcs = extract_text_from_pdf(b)
                elif up.name.lower().endswith(".docx"):
                    pcs = extract_text_from_docx(b)
                elif up.name.lower().endswith(".pptx"):
                    pcs = extract_text_from_pptx(b)
                elif up.name.lower().endswith((".xlsx", ".xls")):
                    pcs = extract_text_from_xlsx(b)
                elif up.name.lower().endswith(".txt"):
                    pcs = extract_text_from_txt(b)
                else:
                    pcs = []
                for p in pcs:
                    p.extra["filename"] = up.name
                all_chunks.extend(pcs)
            except Exception as e:
                st.error(f"Failed to parse {up.name}: {e}")
        # chunk text
        processed_chunks = []
        for ch in all_chunks:
            for sub in chunk_text(ch.text, int(chunk_size_input), int(chunk_overlap_input)):
                processed_chunks.append(Chunk(text=sub, source=ch.source, page_number=ch.page_number, extra=ch.extra))
        st.write(f"Created {len(processed_chunks)} chunks. Computing embeddings...")

        model = st.session_state.emb_model
        texts = [c.text for c in processed_chunks]
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        index = build_faiss_index(np.array(embeddings))
        meta = [{"id": i, "text": c.text, "source": c.extra.get("filename", c.source), "page_number": c.page_number} for i, c in enumerate(processed_chunks)]

        st.session_state.faiss_index = index
        st.session_state.faiss_meta = meta
        save_faiss_and_meta(index, meta)
        st.success("Index built! Ready to ask questions.")

# Query
st.header("Ask questions or summarize")
query = st.text_input("Enter topic or question")
if st.button("Generate Summary"):
    if not st.session_state.faiss_index:
        st.warning("Index files first.")
    elif not query.strip():
        st.warning("Enter a topic to summarize.")
    else:
        q_emb = st.session_state.emb_model.encode([query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=int(top_k_input))
        system_prompt = build_system_prompt(education_level)
        user_prompt = build_user_prompt(query, retrieved, education_level, mode="summary")
        try:
            summary = call_groq_chat(system_prompt, user_prompt)
        except Exception as e:
            st.error(f"LLM call failed: {e}")
            summary = "Error: LLM call failed."
        st.markdown("### Summary")
        st.write(summary)
