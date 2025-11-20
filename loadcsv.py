import gradio as gr
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

faq_df = None
faq_index = None
faq_embeddings = None

# ---- Load CSV ----
def upload_csv(file):
    global faq_df, faq_index, faq_embeddings

    faq_df = pd.read_csv(file)

    if "question" not in faq_df.columns or "answer" not in faq_df.columns:
        return "CSV must contain 'question' and 'answer' columns."

    # Embed questions
    qs = faq_df["question"].tolist()
    faq_embeddings = model.encode(qs).astype("float32")

    # Build FAISS
    dim = faq_embeddings.shape[1]
    faq_index = faiss.IndexFlatL2(dim)
    faq_index.add(faq_embeddings)

    return "FAQ Loaded Successfully!"

# ---- Answer Query ----
def answer_question(message, history):
    global faq_df, faq_index, faq_embeddings

    if faq_index is None:
        history.append((message, "Upload CSV first."))
        return history

    # Embed user query
    q_emb = model.encode([message]).astype("float32")

    # Search FAISS
    D, I = faq_index.search(q_emb, k=1)
    idx = I[0][0]

    match_q = faq_df.iloc[idx]["question"]
    match_a = faq_df.iloc[idx]["answer"]

    bot_reply = f"**Closest Question:**\n{match_q}\n\n**Answer:**\n{match_a}"

    history.append((message, bot_reply))
    return history

# ---- UI ----
with gr.Blocks() as demo:

    gr.Markdown("# Simple FAQ Chatbot (Embeddings + FAISS)")

    upload = gr.File(label="Upload CSV")
    status = gr.Textbox(label="Status")

    chatbot = gr.Chatbot(label="FAQ Assistant")

    with gr.Row():
        msg = gr.Textbox(label="Your Question", placeholder="Type your question here...")
        send = gr.Button("Send")

    upload.upload(upload_csv, upload, status)
    send.click(answer_question, [msg, chatbot], chatbot)
    msg.submit(answer_question, [msg, chatbot], chatbot)

demo.launch()
