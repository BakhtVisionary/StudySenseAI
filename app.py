# app.py
# Streamlit RAG Study Assistant (Gen Z + HCI enhanced)
# Features:
# - Upload PDFs, PPTX, DOCX, XLSX, TXT
# - Chunking, embeddings with sentence-transformers
# - FAISS vector store
# - Groq LLM chat completions
# - Education-level aware explanations
# - Downloadable summaries (Markdown & PDF)
# - Interactive UI with tabs, icons, tooltips, expandable sections

import os
import io
import pickle
import time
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
# Config / Defaults
# -------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
FAISS_INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "faiss_meta.pkl"

# -------------------------
# Dataclasses
# -------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page_number: int = None
    extra: dict = field(default_factory=dict)

# -------------------------
# File Parsing Functions
# -------------------------
def extract_text_from_pdf(file_bytes: bytes) -> List[Chunk]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for i in range(len(doc)):
        text = doc[i].get_text("text")
        if text.strip():
            chunks.append(Chunk(text=text, source="pdf", page_number=i+1))
    return chunks

def extract_text_from_docx(file_bytes: bytes) -> List[Chunk]:
    doc = docx.Document(io.BytesIO(file_bytes))
    full = [para.text for para in doc.paragraphs if para.text.strip()]
    joined = "\n".join(full)
    return [Chunk(text=joined, source="docx")]

def extract_text_from_pptx(file_bytes: bytes) -> List[Chunk]:
    prs = pptx.Presentation(io.BytesIO(file_bytes))
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = [shape.text for shape in slide.shapes if hasattr(shape, "text") and shape.text.strip()]
        joined = "\n".join(texts)
        if joined.strip():
            chunks.append(Chunk(text=joined, source="pptx", page_number=i+1))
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
        if start < 0:
            start = 0
    return chunks

def make_chunks_from_file_chunks(file_chunks: List[Chunk]) -> List[Chunk]:
    out = []
    for ch in file_chunks:
        subtexts = chunk_text(ch.text)
        for sub in subtexts:
            out.append(Chunk(text=sub, source=ch.source, page_number=ch.page_number, extra=ch.extra))
    return out

# -------------------------
# Embedding & FAISS
# -------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    return SentenceTransformer(model_name)

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings.astype("float32"))
    return index

def save_faiss_and_meta(index, meta, index_path=FAISS_INDEX_FILENAME, meta_path=METADATA_FILENAME):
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
# Retrieval & Groq Prompting
# -------------------------
def retrieve_top_k(index, meta, query_embedding: np.ndarray, k: int = TOP_K) -> List[Tuple[dict, float]]:
    if index is None or len(meta) == 0:
        return []
    D, I = index.search(query_embedding.astype("float32"), k)
    results = [(meta[idx], float(dist)) for dist, idx in zip(D[0], I[0]) if 0 <= idx < len(meta)]
    return results

def build_system_prompt(education_level: str):
    return (
        f"You are an AI study assistant. Provide clear, concise explanations. "
        f"Education level: {education_level}. Use examples and cite sources (chunk/page)."
    )

def build_user_prompt(question: str, retrieved: List[Tuple[dict, float]], education_level: str, mode: str = "answer") -> str:
    context = "\n---\n".join(
        [f"[REF {i+1} | {m['source']}:{m.get('page_number','-')} | dist={dist:.3f}]\n{m['text']}" 
         for i, (m, dist) in enumerate(retrieved)]
    ) or "No context found."
    if mode=="answer":
        return f"Context:\n{context}\n\nQuestion: {question}\nInstructions: Answer using ONLY the context above for {education_level}."
    else:
        return f"Context:\n{context}\nTask: Create a short summary (3-8 bullet points) for {education_level}."

def call_groq_chat(system_prompt, user_prompt, model="llama-3.3-70b-versatile", groq_api_key=None, max_tokens=512):
    if groq_api_key is None:
        groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment.")
    client = Groq(api_key=groq_api_key)
    messages = [{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}]
    res = client.chat.completions.create(messages=messages, model=model, max_tokens=max_tokens)
    return res.choices[0].message.content

# -------------------------
# PDF from text
# -------------------------
def text_to_pdf_bytes(title, text):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Arial", size=14)
    pdf.multi_cell(0, 8, title)
    pdf.ln(4)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 6, text)
    out = io.BytesIO()
    pdf.output(out)
    out.seek(0)
    return out.read()

# -------------------------
# Streamlit UI
# -------------------------
st.set_page_config(page_title="📚 RAG Study Assistant", layout="wide")

st.markdown("""
<div style='text-align:center; padding:10px; background-color:#f5f5f5; border-radius:10px;'>
<h1 style='color:#4B0082;'>✨ RAG Study Assistant ✨</h1>
<p style='color:#555;'>Upload your study materials and get instant summaries & answers!</p>
</div>
""", unsafe_allow_html=True)

# Sidebar
st.sidebar.header("Settings")
education_level = st.sidebar.selectbox(
    "Education level", ["Primary", "Middle", "High School", "College", "Undergraduate", "Graduate", "Professional"]
)
chunk_size_input = st.sidebar.number_input("Chunk size (chars)", value=CHUNK_SIZE, min_value=200, max_value=10000)
chunk_overlap_input = st.sidebar.number_input("Chunk overlap (chars)", value=CHUNK_OVERLAP, min_value=0, max_value=2000)
top_k_input = st.sidebar.number_input("Top K retrieval", value=TOP_K, min_value=1, max_value=20)

# Load model & session state
if 'faiss_index' not in st.session_state: st.session_state.faiss_index = None
if 'faiss_meta' not in st.session_state: st.session_state.faiss_meta = []
if 'emb_model' not in st.session_state: st.session_state.emb_model = load_embedding_model()

# Tabs UI
tab1, tab2, tab3 = st.tabs(["📁 Upload & Index", "❓ Ask / Summarize", "🔍 Inspect Retrieval"])

with tab1:
    st.header("Step 1: Upload Files")
    uploaded_files = st.file_uploader("PDF/DOCX/PPTX/XLSX/TXT", type=["pdf","docx","pptx","xlsx","txt"], accept_multiple_files=True)
    if st.button("Process & Index Uploaded Files"):
        if not uploaded_files: st.warning("Upload at least one file."); st.stop()
        st.info("Processing files & embeddings...")
        all_chunks = []
        for up in uploaded_files:
            try:
                b = up.read()
                if up.name.lower().endswith(".pdf"): pcs = extract_text_from_pdf(b)
                elif up.name.lower().endswith(".docx"): pcs = extract_text_from_docx(b)
                elif up.name.lower().endswith(".pptx"): pcs = extract_text_from_pptx(b)
                elif up.name.lower().endswith((".xlsx",".xls")): pcs = extract_text_from_xlsx(b)
                elif up.name.lower().endswith(".txt"): pcs = extract_text_from_txt(b)
                else: pcs = []
                for p in pcs: p.extra["filename"] = up.name
                all_chunks.extend(pcs)
            except Exception as e: st.error(f"{up.name} failed: {e}")
        # chunk
        processed_chunks = make_chunks_from_file_chunks(all_chunks)
        st.write(f"✅ Created {len(processed_chunks)} chunks. Computing embeddings...")
        model = st.session_state.emb_model
        embeddings = model.encode([c.text for c in processed_chunks], show_progress_bar=True, convert_to_numpy=True)
        index = build_faiss_index(embeddings)
        meta = [{"id":i,"text":c.text,"source":c.extra.get("filename",c.source),"page_number":c.page_number} for i,c in enumerate(processed_chunks)]
        st.session_state.faiss_index = index
        st.session_state.faiss_meta = meta
        save_faiss_and_meta(index, meta)
        st.success("✅ Index built! You can now ask questions.")

with tab2:
    st.header("Step 2: Ask / Generate Summary")
    query = st.text_input("Enter your question or topic:")
    col1, col2 = st.columns([3,1])
    with col1:
        if st.button("Ask Question"):
            if not query.strip() or st.session_state.faiss_index is None: st.warning("Upload & index files first."); st.stop()
            q_emb = st.session_state.emb_model.encode([query], convert_to_numpy=True)
            retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=top_k_input)
            system_prompt = build_system_prompt(education_level)
            user_prompt = build_user_prompt(query, retrieved, education_level, mode="answer")
            with st.spinner("Generating answer..."):
                try: answer = call_groq_chat(system_prompt, user_prompt)
                except: answer="❌ LLM call failed."
            st.markdown("### Answer")
            st.write(answer)
    with col2:
        if st.button("Generate Summary"):
            if not query.strip() or st.session_state.faiss_index is None: st.warning("Upload & index files first."); st.stop()
            q_emb = st.session_state.emb_model.encode([query], convert_to_numpy=True)
            retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=top_k_input)
            system_prompt = build_system_prompt(education_level)
            user_prompt = build_user_prompt(query, retrieved, education_level, mode="summary")
            with st.spinner("Generating summary..."):
                try: summary = call_groq_chat(system_prompt, user_prompt)
                except: summary="❌ LLM call failed."
            with st.expander("🔽 View Summary"):
                st.write(summary)
            pdf_bytes = text_to_pdf_bytes("Study Summary", summary)
            st.download_button("Download PDF", data=pdf_bytes, file_name="summary.pdf")
            st.download_button("Download Markdown", data=summary.encode(), file_name="summary.md")

with tab3:
    st.header("Step 3: Inspect Retrieved Chunks")
    inspect_query = st.text_input("Query to inspect passages:")
    if st.button("Inspect Retrieval"):
        if not inspect_query.strip() or st.session_state.faiss_index is None: st.warning("Upload & index files first."); st.stop()
        q_emb = st.session_state.emb_model.encode([inspect_query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=top_k_input)
        if not retrieved: st.info("No passages retrieved.")
        else:
            for i,(m,dist) in enumerate(retrieved):
                st.markdown(f"**Passage {i+1} — source:** {m['source']} (page: {m['page_number']}) — dist {dist:.3f}")
                st.write(m['text'][:1000]+"..." if len(m['text'])>1000 else m['text'])

st.markdown("---")
st.caption("Built with open-source embeddings + FAISS + Groq LLM. Keep GROQ_API_KEY in the environment.")
