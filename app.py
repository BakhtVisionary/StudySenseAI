import streamlit as st
import pandas as pd
import fitz  # PyMuPDF
import docx
from pptx import Presentation
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import os

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="StudySense AI", page_icon="🧠", layout="wide")
st.title("🧠 StudySense AI - Your AI Study Assistant")
st.markdown(
    """
Upload your study documents and get an instant summary. You can then ask questions about the material.
"""
)

# -----------------------------
# User Inputs
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload your study documents (PDF, PPTX, DOCX, XLSX, TXT)",
    accept_multiple_files=True,
    type=['pdf', 'pptx', 'docx', 'xlsx', 'txt']
)

education_level = st.selectbox(
    "Select your education level",
    ["Primary School", "Middle School", "Secondary School", "College / High School", "Undergraduate Level", "Graduate Level"]
)

user_question = st.text_input("Ask a question about your study materials (optional):")

st.markdown("---")

# -----------------------------
# File Extraction Functions
# -----------------------------
def extract_text_from_pdf(file):
    text = ""
    pdf = fitz.open(stream=file.read(), filetype="pdf")
    for page in pdf:
        text += page.get_text()
    return text

def extract_text_from_docx(file):
    doc = docx.Document(file)
    return "\n".join([p.text for p in doc.paragraphs])

def extract_text_from_pptx(file):
    prs = Presentation(file)
    text = ""
    for slide in prs.slides:
        for shape in slide.shapes:
            if hasattr(shape, "text"):
                text += shape.text + "\n"
    return text

def extract_text_from_xlsx(file):
    df = pd.read_excel(file)
    return df.to_string()

def extract_text_from_txt(file):
    return str(file.read(), "utf-8")

def extract_text(file):
    if file.type == "application/pdf":
        return extract_text_from_pdf(file)
    elif file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return extract_text_from_docx(file)
    elif file.type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        return extract_text_from_pptx(file)
    elif file.type in ["application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/vnd.ms-excel"]:
        return extract_text_from_xlsx(file)
    elif file.type == "text/plain":
        return extract_text_from_txt(file)
    else:
        return ""

# -----------------------------
# Process Uploaded Files
# -----------------------------
combined_text = ""
if uploaded_files:
    with st.spinner("Processing your documents..."):
        documents = [extract_text(f) for f in uploaded_files]
        combined_text = "\n".join(documents)

# -----------------------------
# Embedding & FAISS Setup
# -----------------------------
if combined_text:
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode([combined_text])
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

# -----------------------------
# GROQ API Setup
# -----------------------------
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

def ask_question(question, context_text, education_level):
    chat_prompt = f"""
You are an AI Study Assistant.
Education level: {education_level}
Answer the question based on the uploaded documents:
Question: {question}
Context: {context_text}
Explain in a way suitable for the user's education level.
"""
    chat_completion = client.chat.completions.create(
        messages=[{"role": "user", "content": chat_prompt}],
        model="llama-3.3-70b-versatile",
    )
    return chat_completion.choices[0].message.content

# -----------------------------
# Generate Summary Automatically
# -----------------------------
summary = ""
if combined_text:
    with st.spinner("Generating summary of your document..."):
        summary = ask_question(
            "Please generate a short, easy-to-understand summary of the uploaded material.",
            combined_text,
            education_level
        )
    st.markdown("### 📄 Document Summary")
    st.write(summary)

# -----------------------------
# Optional User Question
# -----------------------------
if user_question and combined_text:
    with st.spinner("Generating AI answer..."):
        answer = ask_question(user_question, combined_text, education_level)
    st.markdown("### 💡 AI Answer to Your Question")
    st.write(answer)
