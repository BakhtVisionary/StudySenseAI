# app.py
# Streamlit RAG Study Assistant
# Features:
# - Upload PDFs, PPTX, DOCX, XLSX, TXT
# - Chunking, embeddings with sentence-transformers (open-source)
# - FAISS vector store for retrieval
# - Groq LLM for chat completions using your provided pattern
# - Education-level aware explanations
# - Downloadable summaries (Markdown and PDF)
# Install required libraries (run in Google Colab cell)
!pip install -U sentence-transformers faiss-cpu streamlit groq PyMuPDF python-docx python-pptx pandas openpyxl fpdf tqdm


import os
import io
import pickle
import time
from typing import List, Dict, Tuple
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
# Configuration / Defaults
# -------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"  # open-source
CHUNK_SIZE = 1000      # characters per chunk
CHUNK_OVERLAP = 200    # overlap chars
TOP_K = 5              # number of passages to retrieve
FAISS_INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "faiss_meta.pkl"

# -------------------------
# Helper dataclasses
# -------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page_number: int = None
    extra: dict = field(default_factory=dict)

# -------------------------
# File parsing functions
# -------------------------
def extract_text_from_pdf(file_bytes: bytes) -> List[Chunk]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for page_index in range(len(doc)):
        page = doc.load_page(page_index)
        text = page.get_text("text")
        if text.strip():
            chunks.append(Chunk(text=text, source="pdf", page_number=page_index + 1))
    return chunks

def extract_text_from_docx(file_bytes: bytes) -> List[Chunk]:
    doc = docx.Document(io.BytesIO(file_bytes))
    full = []
    for para in doc.paragraphs:
        if para.text.strip():
            full.append(para.text)
    joined = "\n".join(full)
    return [Chunk(text=joined, source="docx")]

def extract_text_from_pptx(file_bytes: bytes) -> List[Chunk]:
    prs = pptx.Presentation(io.BytesIO(file_bytes))
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = []
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                if shape.text and shape.text.strip():
                    texts.append(shape.text)
        joined = "\n".join(texts)
        if joined.strip():
            chunks.append(Chunk(text=joined, source="pptx", page_number=i + 1))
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
    L = len(text)
    while start < L:
        end = min(start + chunk_size, L)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == L:
            break
        start = max(end - overlap, end) - overlap if False else end - overlap
        # simpler: move ahead by chunk_size - overlap
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def make_chunks_from_file_chunks(file_chunks: List[Chunk]) -> List[Chunk]:
    out = []
    for ch in file_chunks:
        subtexts = chunk_text(ch.text, CHUNK_SIZE, CHUNK_OVERLAP)
        for sub in subtexts:
            out.append(Chunk(text=sub, source=ch.source, page_number=ch.page_number, extra=ch.extra))
    return out

# -------------------------
# Embedding & FAISS Vector Store
# -------------------------
@st.cache_resource(show_spinner=False)
def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    model = SentenceTransformer(model_name)
    return model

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
# Retrieval & Groq Prompting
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
    # guide the model how to answer
    return (
        "You are an AI study assistant. Provide clear, accurate explanations based on the provided context. "
        "Always adapt the response to the user's education level.\n"
        f"Education level: {education_level}\n"
        "Be concise, give examples when helpful, and cite which chunk (source/page) you're using in brackets."
    )

def build_user_prompt(question: str, retrieved: List[Tuple[dict, float]], education_level: str, mode: str = "answer") -> str:
    # mode: 'answer' or 'summary'
    context_parts = []
    for i, (m, dist) in enumerate(retrieved):
        snippet = m.get("text", "")
        src = m.get("source", "unknown")
        page = m.get("page_number")
        ref = f"{src}"
        if page:
            ref += f":p{page}"
        header = f"[REF {i+1} | {ref} | dist={dist:.3f}]"
        # keep snippets short
        context_parts.append(f"{header}\n{snippet}\n")
    context_blob = "\n---\n".join(context_parts) if context_parts else "No context found from documents."
    if mode == "answer":
        user_prompt = (
            f"Context:\n{context_blob}\n\n"
            f"Question: {question}\n\n"
            f"Instructions: Answer using ONLY the context above (if available). Adapt the explanation for: {education_level}. "
            "If information is missing in the context, say you couldn't find it and offer how to search or what to ask next. "
            "Keep your answer user-friendly and include short step-by-step points if appropriate."
        )
    else:
        user_prompt = (
            f"Context:\n{context_blob}\n\n"
            f"Task: Create a short, easy-to-understand summary of the context above appropriate for {education_level}. "
            "Make it 3-8 concise bullet points and a one-line title. Export only the summary content."
        )
    return user_prompt

def call_groq_chat(system_prompt: str, user_prompt: str, model: str = "llama-3.3-70b-versatile", groq_api_key: str = None, max_tokens: int = 512):
    # Use environment variable if key not explicitly provided
    if groq_api_key is None:
        groq_api_key = os.environ.get("GROQ_API_KEY")
    if not groq_api_key:
        raise ValueError("GROQ_API_KEY not found in environment. Set it before calling LLM.")
    client = Groq(api_key=groq_api_key)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    res = client.chat.completions.create(messages=messages, model=model, max_tokens=max_tokens)
    return res.choices[0].message.content

# -------------------------
# Utilities: create PDF from markdown/text
# -------------------------
def text_to_pdf_bytes(title: str, text: str) -> bytes:
    # Simple PDF via FPDF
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
st.set_page_config(page_title="RAG Study Assistant", layout="wide")
st.title("📚 RAG Study Assistant (Streamlit)")

# Sidebar: settings
st.sidebar.header("Settings")
education_level = st.sidebar.selectbox(
    "Education level (affects explanation style)",
    [
        "Primary School (5-8 yrs)", "Middle School (9-12 yrs)",
        "Secondary / High School", "College / High School",
        "Undergraduate", "Graduate / Postgraduate", "Professional"
    ],
)

st.sidebar.write("Chunk settings:")
chunk_size_input = st.sidebar.number_input("Chunk size (chars)", value=CHUNK_SIZE, min_value=200, max_value=10000, step=100)
chunk_overlap_input = st.sidebar.number_input("Chunk overlap (chars)", value=CHUNK_OVERLAP, min_value=0, max_value=2000, step=50)
top_k_input = st.sidebar.number_input("Top K retrieval", value=TOP_K, min_value=1, max_value=20)

# File uploader
st.header("1) Upload study documents")
uploaded_files = st.file_uploader(
    "Upload PDF, DOCX, PPTX, XLSX, TXT files (you can upload multiple)",
    type=["pdf", "docx", "pptx", "xlsx", "txt"],
    accept_multiple_files=True,
)

if 'faiss_index' not in st.session_state:
    st.session_state.faiss_index = None
if 'faiss_meta' not in st.session_state:
    st.session_state.faiss_meta = []
if 'emb_model' not in st.session_state:
    st.session_state.emb_model = load_embedding_model(EMBEDDING_MODEL_NAME)

# Process uploaded files button
if st.button("Process & Index Uploaded Files"):
    if not uploaded_files:
        st.warning("Please upload at least one file.")
    else:
        st.info("Parsing files and building embeddings (this may take a moment)...")
        all_chunks: List[Chunk] = []
        for up in tqdm(uploaded_files, desc="Parsing files"):
            try:
                b = up.read()
                if up.type == "application/pdf" or up.name.lower().endswith(".pdf"):
                    pcs = extract_text_from_pdf(b)
                elif up.name.lower().endswith(".docx"):
                    pcs = extract_text_from_docx(b)
                elif up.name.lower().endswith(".pptx"):
                    pcs = extract_text_from_pptx(b)
                elif up.name.lower().endswith(".xlsx") or up.name.lower().endswith(".xls"):
                    pcs = extract_text_from_xlsx(b)
                elif up.name.lower().endswith(".txt"):
                    pcs = extract_text_from_txt(b)
                else:
                    st.warning(f"Unsupported file type: {up.name}. Skipping.")
                    pcs = []
                # annotate source filename
                for p in pcs:
                    p.extra["filename"] = up.name
                all_chunks.extend(pcs)
            except Exception as e:
                st.error(f"Failed to parse {up.name}: {e}")

        # split into smaller chunks
        chunk_size = int(chunk_size_input)
        chunk_overlap = int(chunk_overlap_input)
        processed_chunks = []
        for ch in all_chunks:
            subs = chunk_text(ch.text, chunk_size, chunk_overlap)
            for s in subs:
                meta = Chunk(text=s, source=ch.source, page_number=ch.page_number, extra=ch.extra)
                processed_chunks.append(meta)

        st.write(f"Created {len(processed_chunks)} chunks. Computing embeddings...")

        # embeddings
        model = st.session_state.emb_model
        texts = [c.text for c in processed_chunks]
        embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
        # build FAISS
        index = build_faiss_index(np.array(embeddings))
        # metadata for retrieval
        meta = []
        for i, c in enumerate(processed_chunks):
            meta.append({
                "id": i,
                "text": c.text,
                "source": c.extra.get("filename", c.source),
                "page_number": c.page_number,
            })
        # save to session state
        st.session_state.faiss_index = index
        st.session_state.faiss_meta = meta
        # optionally save to disk (helpful for reuse)
        save_faiss_and_meta(index, meta)
        st.success("Index built and saved to session. You're ready to ask questions!")

# Show small index summary
if st.session_state.faiss_index is not None and len(st.session_state.faiss_meta) > 0:
    st.sidebar.success(f"Indexed chunks: {len(st.session_state.faiss_meta)}")
else:
    st.sidebar.info("No indexed documents yet.")

# Chat / Query UI
st.header("2) Ask questions about your study materials")
query = st.text_input("Enter your question here:", key="query_input")
col1, col2 = st.columns([3,1])
with col2:
    if st.button("Generate Short Summary"):
        if st.session_state.faiss_index is None:
            st.warning("Please process & index files first.")
            st.stop()
        if not query.strip():
            st.warning("Please enter a topic or question to summarize.")
            st.stop()
        # embed query
        model = st.session_state.emb_model
        q_emb = model.encode([query], convert_to_numpy=True)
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
        md_bytes = summary.encode()
        pdf_bytes = text_to_pdf_bytes("Study Summary", summary)
        st.download_button("Download summary (Markdown)", data=md_bytes, file_name="summary.md", mime="text/markdown")
        st.download_button("Download summary (PDF)", data=pdf_bytes, file_name="summary.pdf", mime="application/pdf")

with col1:
    if st.button("Ask"):
        if st.session_state.faiss_index is None:
            st.warning("Please process & index files first.")
            st.stop()
        if not query.strip():
            st.warning("Please enter a question.")
            st.stop()
        # embed query
        model = st.session_state.emb_model
        q_emb = model.encode([query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=int(top_k_input))
        # build prompt
        system_prompt = build_system_prompt(education_level)
        user_prompt = build_user_prompt(query, retrieved, education_level, mode="answer")
        try:
            answer = call_groq_chat(system_prompt, user_prompt)
        except Exception as e:
            st.error(f"LLM call failed: {e}")
            answer = "Error: LLM call failed."

        st.markdown("### Answer")
        st.write(answer)

        # Offer to produce summary from the same retrieved context
        if st.button("Create short downloadable summary of this answer"):
            summary_prompt = build_user_prompt(query, retrieved, education_level, mode="summary")
            try:
                summary = call_groq_chat(system_prompt, summary_prompt)
            except Exception as e:
                st.error(f"LLM call failed: {e}")
                summary = "Error: LLM call failed."
            st.markdown("#### Short Summary")
            st.write(summary)
            md_bytes = summary.encode()
            pdf_bytes = text_to_pdf_bytes("Study Summary", summary)
            st.download_button("Download summary (Markdown)", data=md_bytes, file_name="summary.md", mime="text/markdown")
            st.download_button("Download summary (PDF)", data=pdf_bytes, file_name="summary.pdf", mime="application/pdf")

# Small utility: show top retrieved chunks for inspection
st.header("3) Inspect retrieved passages (debug)")
inspect_query = st.text_input("Enter a query to inspect retrieved passages (optional)", key="inspect_input")
if st.button("Inspect retrieval"):
    if st.session_state.faiss_index is None:
        st.warning("Please process & index files first.")
    elif not inspect_query.strip():
        st.warning("Enter a query to inspect.")
    else:
        model = st.session_state.emb_model
        q_emb = model.encode([inspect_query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=int(top_k_input))
        if not retrieved:
            st.info("No passages retrieved.")
        else:
            for i, (m, dist) in enumerate(retrieved):
                st.markdown(f"**Passage {i+1} — source:** {m.get('source')} (page: {m.get('page_number')}) — dist {dist:.3f}")
                txt = m.get("text", "")
                st.write(txt[:1000] + ("..." if len(txt) > 1000 else ""))

st.markdown("---")
st.caption("Built with open-source embeddings + FAISS + Groq LLM. Keep GROQ_API_KEY in the environment when running.")
