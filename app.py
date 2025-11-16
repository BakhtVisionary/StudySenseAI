import streamlit as st
import pandas as pd
import fitz  # PyMuPDF
import docx
from pptx import Presentation
from io import BytesIO
from fpdf import FPDF
from groq import Groq
from sentence_transformers import SentenceTransformer
import faiss
import os

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="StudySense AI 📚", page_icon="🧠", layout="wide")
st.title("🧠 StudySense AI - Your AI Study Assistant")
st.markdown(
    """
Welcome! Upload your study documents, ask questions, and get summaries in a fun, easy-to-understand style 🌈✨.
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

user_question = st.text_input("Ask a question about your study materials:")

st.markdown("---")

# -----------------------------
# File Extraction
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
# Load and process all files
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
# GROQ API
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
# Display AI Answer
# -----------------------------
answer = ""
if user_question and combined_text:
    with st.spinner("Generating AI answer..."):
        answer = ask_question(user_question, combined_text, education_level)
    st.markdown("### 💡 AI Answer:")
    st.write(answer)

# -----------------------------
# PDF Summary Function (Gen-Z Friendly)
# -----------------------------
def text_to_pdf_bytes(title, text):
    class PDF(FPDF):
        def header(self):
            # Gradient header
            self.set_fill_color(92, 118, 255)
            self.rect(0, 0, 210, 12, 'F')
            self.set_fill_color(140, 98, 255)
            self.rect(0, 12, 210, 4, 'F')
            # Title
            self.set_xy(10, 16)
            self.set_font("Arial", "B", 16)
            self.set_text_color(40, 40, 40)
            self.multi_cell(0, 10, f"✨ {title} ✨", align="C")
            self.ln(5)

    pdf = PDF()
    pdf.add_page()

    # Intro bubble
    pdf.set_fill_color(245, 245, 255)
    pdf.set_draw_color(180, 180, 255)
    pdf.set_line_width(0.4)
    pdf.multi_cell(0, 10, "📘 Your AI-Generated Study Summary\n", border=1, fill=True)
    pdf.ln(2)

    # Summary box
    pdf.set_fill_color(255, 255, 255)
    pdf.set_draw_color(200, 200, 200)
    pdf.set_line_width(0.3)
    pdf.set_font("Arial", size=11)
    pdf.multi_cell(0, 8, text, border=1, fill=False)

    # Footer
    pdf.set_y(-20)
    pdf.set_font("Arial", "I", 9)
    pdf.set_text_color(120, 120, 120)
    pdf.cell(0, 10, "Generated by StudySense AI ✨", align="C")

    pdf_bytes = pdf.output(dest="S").encode("latin-1")
    return pdf_bytes

# -----------------------------
# Generate Summary Section
# -----------------------------
if answer:
    st.markdown("---")
    st.markdown("### 📄 Generate Summary PDF")
    if st.button("📥 Download Summary PDF"):
        pdf_bytes = text_to_pdf_bytes("Study Summary", answer)
        st.download_button(
            "Download PDF",
            data=pdf_bytes,
            file_name="study_summary.pdf",
            mime="application/pdf"
        )
