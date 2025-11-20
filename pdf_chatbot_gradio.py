import gradio as gr
from groq import Groq
import PyPDF2
from sentence_transformers import SentenceTransformer, util

# ---------------- GLOBALS ----------------
API_KEY = ""
PDF_CHUNKS = []
PDF_EMBEDDINGS = None

# small & fast model
embedder = SentenceTransformer("all-MiniLM-L6-v2")


# ---------------- PDF PROCESSING ----------------
def extract_text_from_pdf(path):
    reader = PyPDF2.PdfReader(path)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, chunk_size=500):
    words = text.split()
    chunks = [" ".join(words[i:i+chunk_size]) for i in range(0, len(words), chunk_size)]
    return chunks


def upload_pdfs(files):
    global PDF_CHUNKS, PDF_EMBEDDINGS

    if not files:
        return "No file uploaded."

    all_text = ""
    for f in files:
        all_text += extract_text_from_pdf(f.name)

    PDF_CHUNKS = chunk_text(all_text)
    PDF_EMBEDDINGS = embedder.encode(PDF_CHUNKS, convert_to_tensor=True)

    return f"Uploaded {len(files)} PDF(s). Extracted {len(PDF_CHUNKS)} chunks."


# ---------------- RAG RETRIEVAL + GROQ ----------------
def ask_question(q, history, api_key):
    global PDF_CHUNKS, PDF_EMBEDDINGS

    if PDF_CHUNKS and PDF_EMBEDDINGS is not None:
        q_embed = embedder.encode(q, convert_to_tensor=True)
        scores = util.cos_sim(q_embed, PDF_EMBEDDINGS)[0]
        best_idx = scores.argmax().item()
        best_chunk = PDF_CHUNKS[best_idx]
    else:
        best_chunk = ""

    if not api_key:
        return "Please enter Groq API key.", history

    client = Groq(api_key=api_key)

    prompt = f"""
Use ONLY the following document text to answer:

DOCUMENT:
{best_chunk}

QUESTION:
{q}
"""
    resp = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )

    answer = resp.choices[0].message.content
    history = history or []
    history.append([q, answer])
    return "", history


# ---------------- UI ----------------
with gr.Blocks() as demo:
    gr.Markdown("## PDF Chatbot (SentenceTransformer + Groq)")
    
    api_key = gr.Textbox(label="Groq API Key", type="password")
    pdf_files = gr.File(label="Upload PDF(s)", file_count="multiple", file_types=[".pdf"])
    upload_btn = gr.Button("Process PDFs")
    status = gr.Textbox(label="Status", interactive=False)

    chatbot = gr.Chatbot()
    user_input = gr.Textbox(label="Ask", placeholder="Ask something...")
    send = gr.Button("Send")

    upload_btn.click(upload_pdfs, [pdf_files], [status])
    send.click(ask_question, [user_input, chatbot, api_key], [user_input, chatbot])
    user_input.submit(ask_question, [user_input, chatbot, api_key], [user_input, chatbot])

demo.launch(share=True)
