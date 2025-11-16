import os, io, pickle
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
from dataclasses import dataclass, field
from typing import List, Tuple
from tqdm import tqdm

# ------------------------
# Config / Defaults
# ------------------------
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K = 5
FAISS_INDEX_FILENAME = "faiss_index.bin"
METADATA_FILENAME = "faiss_meta.pkl"

# ------------------------
# Dataclass for chunks
# ------------------------
@dataclass
class Chunk:
    text: str
    source: str
    page_number: int = None
    extra: dict = field(default_factory=dict)

# ------------------------
# File Parsing Functions
# ------------------------
def extract_text_from_pdf(file_bytes: bytes) -> List[Chunk]:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    chunks = []
    for i, page in enumerate(doc):
        t = page.get_text("text")
        if t.strip():
            chunks.append(Chunk(text=t, source="pdf", page_number=i+1))
    return chunks

def extract_text_from_docx(file_bytes: bytes) -> List[Chunk]:
    doc = docx.Document(io.BytesIO(file_bytes))
    text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
    return [Chunk(text=text, source="docx")]

def extract_text_from_pptx(file_bytes: bytes) -> List[Chunk]:
    prs = pptx.Presentation(io.BytesIO(file_bytes))
    chunks = []
    for i, slide in enumerate(prs.slides):
        texts = [s.text for s in slide.shapes if hasattr(s, "text") and s.text.strip()]
        if texts:
            chunks.append(Chunk(text="\n".join(texts), source="pptx", page_number=i+1))
    return chunks

def extract_text_from_xlsx(file_bytes: bytes) -> List[Chunk]:
    df = pd.read_excel(io.BytesIO(file_bytes), engine="openpyxl")
    text = df.astype(str).fillna("").to_csv(index=False)
    return [Chunk(text=text, source="xlsx")]

def extract_text_from_txt(file_bytes: bytes) -> List[Chunk]:
    return [Chunk(text=file_bytes.decode(errors="ignore"), source="txt")]

def extract_text(file) -> List[Chunk]:
    b = file.read()
    if file.type == "application/pdf" or file.name.lower().endswith(".pdf"):
        return extract_text_from_pdf(b)
    elif file.name.lower().endswith(".docx"):
        return extract_text_from_docx(b)
    elif file.name.lower().endswith(".pptx"):
        return extract_text_from_pptx(b)
    elif file.name.lower().endswith(".xlsx") or file.name.lower().endswith(".xls"):
        return extract_text_from_xlsx(b)
    elif file.name.lower().endswith(".txt"):
        return extract_text_from_txt(b)
    return []

# ------------------------
# Chunking
# ------------------------
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n")
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text): break
        start = end - overlap
        if start < 0: start = 0
    return chunks

# ------------------------
# FAISS + Embeddings
# ------------------------
@st.cache_resource
def load_embedding_model(model_name=EMBEDDING_MODEL_NAME):
    return SentenceTransformer(model_name)

def build_faiss_index(embeddings: np.ndarray) -> faiss.IndexFlatL2:
    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings.astype("float32"))
    return index

def save_faiss_and_meta(index, meta):
    faiss.write_index(index, FAISS_INDEX_FILENAME)
    with open(METADATA_FILENAME, "wb") as f:
        pickle.dump(meta, f)

def load_faiss_and_meta():
    if os.path.exists(FAISS_INDEX_FILENAME) and os.path.exists(METADATA_FILENAME):
        index = faiss.read_index(FAISS_INDEX_FILENAME)
        with open(METADATA_FILENAME, "rb") as f:
            meta = pickle.load(f)
        return index, meta
    return None, []

def retrieve_top_k(index, meta, query_embedding, k=TOP_K) -> List[Tuple[dict, float]]:
    if index is None or len(meta) == 0: return []
    D, I = index.search(query_embedding.astype("float32"), k)
    results = []
    for dist, idx in zip(D[0], I[0]):
        if 0 <= idx < len(meta):
            results.append((meta[idx], float(dist)))
    return results

# ------------------------
# Groq LLM
# ------------------------
def build_system_prompt(education_level):
    return f"You are a fun, smart AI study assistant. Adapt answers for: {education_level}."

def build_user_prompt(question, retrieved, education_level, mode="answer"):
    context = "\n---\n".join([f"[{i+1} | {r['source']}] {r['text']}" for i,(r,_) in enumerate(retrieved)]) if retrieved else "No context found."
    if mode=="answer":
        return f"Context:\n{context}\n\nQuestion: {question}\nInstructions: Answer for {education_level} in a fun and clear way."
    else:
        return f"Context:\n{context}\n\nTask: Summarize the context in 3-6 easy bullet points for {education_level}. Add a fun one-line title."

def call_groq_chat(system_prompt, user_prompt, model="llama-3.3-70b-versatile"):
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    messages = [{"role":"system","content":system_prompt},{"role":"user","content":user_prompt}]
    res = client.chat.completions.create(messages=messages, model=model)
    return res.choices[0].message.content

# ------------------------
# Streamlit UI
# ------------------------
st.set_page_config(page_title="StudySense AI", page_icon="🧠", layout="wide")
st.title("🧠 StudySense AI")
st.markdown("Upload your study materials and get easy summaries + fun explanations! 🎉")

education_level = st.sidebar.selectbox(
    "Education level", ["Primary School","Middle School","Secondary","College","Undergraduate","Graduate"]
)
chunk_size_input = st.sidebar.slider("Chunk size", 200, 5000, CHUNK_SIZE, step=100)
chunk_overlap_input = st.sidebar.slider("Chunk overlap", 0, 2000, CHUNK_OVERLAP, step=50)
top_k_input = st.sidebar.slider("Top-K retrieval", 1, 20, TOP_K)

uploaded_files = st.file_uploader("Upload files (PDF, DOCX, PPTX, XLSX, TXT)", type=['pdf','docx','pptx','xlsx','txt'], accept_multiple_files=True)

if 'faiss_index' not in st.session_state: st.session_state.faiss_index = None
if 'faiss_meta' not in st.session_state: st.session_state.faiss_meta = []
if 'emb_model' not in st.session_state: st.session_state.emb_model = load_embedding_model()

# Process & index files
if st.button("🚀 Process & Index Files"):
    if not uploaded_files:
        st.warning("Upload at least one file.")
    else:
        all_chunks = []
        for file in uploaded_files:
            try: pcs = extract_text(file)
            except: pcs=[]
            for p in pcs: p.extra["filename"]=file.name
            all_chunks.extend(pcs)
        processed_chunks = []
        for ch in all_chunks:
            for sub in chunk_text(ch.text, chunk_size_input, chunk_overlap_input):
                processed_chunks.append({"text":sub,"source":ch.extra.get("filename",ch.source),"page_number":ch.page_number})
        texts = [c["text"] for c in processed_chunks]
        embeddings = st.session_state.emb_model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        index = build_faiss_index(np.array(embeddings))
        st.session_state.faiss_index = index
        st.session_state.faiss_meta = processed_chunks
        save_faiss_and_meta(index, processed_chunks)
        st.success(f"Indexed {len(processed_chunks)} chunks successfully! 🎉")

# Question / Summary
st.header("Ask a question or generate summary 📖")
query = st.text_input("Enter your question or topic:")

col1,col2 = st.columns([1,1])
with col1:
    if st.button("💡 Generate Summary"):
        if not query.strip() or st.session_state.faiss_index is None: st.warning("Enter query & index files first."); st.stop()
        q_emb = st.session_state.emb_model.encode([query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=top_k_input)
        summary_prompt = build_user_prompt(query, retrieved, education_level, mode="summary")
        system_prompt = build_system_prompt(education_level)
        summary = call_groq_chat(system_prompt, summary_prompt)
        with st.expander("📄 Summary"):
            st.markdown(f"<div style='padding:10px;border:2px solid #ff758c;border-radius:10px;background-color:#fff0f5'>{summary}</div>", unsafe_allow_html=True)

with col2:
    if st.button("❓ Ask Question"):
        if not query.strip() or st.session_state.faiss_index is None: st.warning("Enter query & index files first."); st.stop()
        q_emb = st.session_state.emb_model.encode([query], convert_to_numpy=True)
        retrieved = retrieve_top_k(st.session_state.faiss_index, st.session_state.faiss_meta, q_emb, k=top_k_input)
        user_prompt = build_user_prompt(query, retrieved, education_level, mode="answer")
        system_prompt = build_system_prompt(education_level)
        answer = call_groq_chat(system_prompt, user_prompt)
        with st.expander("💡 Answer"):
            st.markdown(f"<div style='padding:10px;border:2px solid #66a6ff;border-radius:10px;background-color:#f0f8ff'>{answer}</div>", unsafe_allow_html=True)

st.markdown("---")
st.caption("Built with open-source embeddings + FAISS + Groq LLM. Keep GROQ_API_KEY in the environment.")
