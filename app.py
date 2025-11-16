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
# Streamlit UI Setup
# -----------------------------
st.set_page_config(
    page_title="StudySense AI",
    page_icon="🧠",
    layout="wide"
)

# Increase max upload size if needed (MB)
st.set_option('server.maxUploadSize', 300)

st.title("🧠 StudySense AI")
st.markdown(
    """
Upload your study documents and get easy-to-understand summaries per file.  
Then ask questions about the combined material.
"""
)

# -----------------------------
# User Inputs
# -----------------------------
uploaded_files = st.file_uploader(
    "Upload study documents",
    accept_multiple_files=True,
    type=['pdf', 'pptx', 'docx', 'xlsx', 'txt']
)

education_level = st.selectbox(
    "Select your education level",
    ["Primary School", "Middle School", "Secondary School", "College / High School",
     "Undergraduate Level", "Graduate Level"]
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
# Process Each File Individually
# -----------------------------
file_summaries = {}
combined_summary_text = ""
if uploaded_files:
    with st.spinner("Processing files and generating summaries..."):
        for file in uploaded_files:
            text = extract_text(file)
            if text.strip() == "":
                summary = "⚠️ No extractable text in this file."
            else:
                summary = ask_question(
                    "Please generate a short, easy-to-understand summary of this document.",
                    text,
                    education_level
                )
            file_summaries[file.name] = summary
            combined_summary_text += summary + "\n\n"

# -----------------------------
# Display Individual File Summaries
# -----------------------------
if file_summaries:
    st.markdown("### 📄 Individual File Summaries")
    for fname, summ in file_summaries.items():
        st.markdown(f"**{fname}**")
        st.markdown(
            f"<div style='padding:10px; border:1px solid #66a6ff; border-radius:8px; background-color:#f0f8ff'>{summ}</div>",
            unsafe_allow_html=True
        )

# -----------------------------
# Display Combined Summary
# -----------------------------
if combined_summary_text.strip():
    st.markdown("### 📝 Combined Summary")
    st.markdown(
        f"<div style='padding:10px; border:2px solid #ff758c; border-radius:10px; background-color:#fff0f5'>{combined_summary_text}</div>",
        unsafe_allow_html=True
    )

# -----------------------------
# Optional User Question on Combined Summary
# -----------------------------
if user_question and combined_summary_text.strip():
    with st.spinner("Generating AI answer..."):
        answer = ask_question(user_question, combined_summary_text, education_level)
    st.markdown("### 💡 AI Answer")
    st.markdown(
        f"<div style='padding:10px; border:2px solid #ff758c; border-radius:10px; background-color:#fff0f5'>{answer}</div>",
        unsafe_allow_html=True
    )
