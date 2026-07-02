

import os
import gradio as gr
from groq import Groq

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS




client = Groq(
    api_key=os.getenv("GROQ_API_KEY")
)



embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

db = None



def process_pdf(pdf):

    global db

    if pdf is None:
        return "❌ Please upload a PDF."

    loader = PyPDFLoader(pdf)

    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100
    )

    chunks = splitter.split_documents(documents)

    db = FAISS.from_documents(
        chunks,
        embedding_model
    )

    return (
        f"✅ PDF processed successfully!\n\n"
        f"Pages : {len(documents)}\n"
        f"Chunks : {len(chunks)}"
    )



def ask_question(question):

    global db

    if db is None:
        return "❌ Please upload and process a PDF first."

    docs = db.similarity_search(
        question,
        k=4
    )

    context = "\n\n".join(
        [doc.page_content for doc in docs]
    )

    prompt = f"""
You are a helpful AI assistant.

Answer ONLY using the provided context.

If the answer is not available in the context,
reply exactly:

I don't know based on the uploaded document.

Context:
{context}

Question:
{question}
"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response.choices[0].message.content



with gr.Blocks(title="PDF RAG Assistant") as demo:

    gr.Markdown("# 📄 PDF RAG Assistant")

    pdf = gr.File(
        label="Upload PDF",
        file_types=[".pdf"],
        type="filepath"
    )

    process_btn = gr.Button("📥 Process PDF")

    status = gr.Textbox(
        label="Status"
    )

    process_btn.click(
        fn=process_pdf,
        inputs=pdf,
        outputs=status
    )

    question = gr.Textbox(
        label="Ask Question"
    )

    ask_btn = gr.Button("💬 Ask")

    answer = gr.Textbox(
        label="Answer",
        lines=8
    )

    ask_btn.click(
        fn=ask_question,
        inputs=question,
        outputs=answer
    )

demo.launch()

