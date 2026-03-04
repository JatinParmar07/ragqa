import streamlit as st
import numpy as np
import faiss
from docx import Document
from PyPDF2 import PdfReader

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import CharacterTextSplitter

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.docstore.in_memory import InMemoryDocstore

# from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough

from langchain_groq import ChatGroq


# ------------------------
# ---------------------------------
# DOCUMENT PROCESSING
# ----------------------------------------------------------



@st.cache_resource
def load_embedder():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-mpnet-base-v2",
        model_kwargs={"device": "cpu"},
    )

# def process_input(input_type, input_data):

#     if input_type == "Link":
#         docs = WebBaseLoader(input_data).load()
#         raw_text = [d.page_content for d in docs]

#     elif input_type == "PDF":
#         pdf = PdfReader(input_data)
#         text = "".join(page.extract_text() or "" for page in pdf.pages)
#         raw_text = [text]

#     elif input_type == "Text":
#         raw_text = [input_data]

#     elif input_type == "DOCX":
#         doc = Document(input_data)
#         raw_text = ["\n".join(p.text for p in doc.paragraphs)]

#     elif input_type == "TXT":
#         raw_text = [input_data.read().decode("utf-8")]

#     splitter = CharacterTextSplitter(chunk_size=800, chunk_overlap=100)
#     chunks = []
#     for txt in raw_text:
#         chunks.extend(splitter.split_text(txt))

#     embedder = load_embedder()

#     vec = embedder.embed_query("hello")
#     dim = len(vec)
#     index = faiss.IndexFlatL2(dim)

#     vectorstore = FAISS(
#         embedding_function=embedder.embed_query,
#         index=index,
#         docstore=InMemoryDocstore(),
#         index_to_docstore_id={}
#     )

#     vectorstore.add_texts(chunks)
#     return vectorstore

def process_input(input_type, input_data):

    if input_type == "Link":
        docs = WebBaseLoader(input_data).load()
        raw_text = [d.page_content for d in docs]

    elif input_type == "PDF":
        pdf = PdfReader(input_data)
        raw_text = []
        for i, page in enumerate(pdf.pages):
            text = page.extract_text() or ""
            if text.strip():
                raw_text.append(f"[Page {i+1}]\n{text}")  # ← page tagging

    elif input_type == "Text":
        raw_text = [input_data]

    elif input_type == "DOCX":
        doc = Document(input_data)
        raw_text = ["\n".join(p.text for p in doc.paragraphs)]

    elif input_type == "TXT":
        raw_text = [input_data.read().decode("utf-8")]

    splitter = RecursiveCharacterTextSplitter(   # ← better splitter
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ".", " "]
    )
    chunks = []
    for txt in raw_text:
        chunks.extend(splitter.split_text(txt))

    embedder = load_embedder()
    vec = embedder.embed_query("hello")
    dim = len(vec)
    index = faiss.IndexFlatL2(dim)

    vectorstore = FAISS(
        embedding_function=embedder.embed_query,
        index=index,
        docstore=InMemoryDocstore(),
        index_to_docstore_id={}
    )
    vectorstore.add_texts(chunks)
    return vectorstore


# ----------------------------------------------------------
# RAG ANSWERING (MODIFIED TO RETURN ONLY CONTENT)
# ----------------------------------------------------------

# @st.cache_resource
# def load_llm():
#     return ChatGroq(
#         model="llama-3.1-8b-instant",
#         groq_api_key=st.secrets["groq_api_key"],
#         temperature=0.2
#     )
@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=st.secrets["groq_api_key"],
        temperature=0.2
    )
def answer_question(vectorstore, query):

    llm = load_llm()

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 5, "fetch_k": 30}  # ← fetch more candidates
    )

    def format_docs(docs):
        combined = "\n\n".join(doc.page_content for doc in docs)
        return combined[:4000]  # ← safe cap for Groq

    prompt = PromptTemplate.from_template("""
Use the following context to answer the question.

Context:
{context}

Question: {question}

Answer:
""")

    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
    )

    response = rag_chain.invoke(query)

    return response.content

# ----------------------------------------------------------
# STREAMLIT UI
# ----------------------------------------------------------
def main():

    st.title("RAG Based Q&A App")

    input_type = st.selectbox("Input Type", ["Link", "PDF", "Text", "DOCX", "TXT"])

    if input_type == "Link":
        input_data = st.text_input("Enter URL")
    elif input_type == "Text":
        input_data = st.text_area("Enter text")
    elif input_type == "PDF":
        input_data = st.file_uploader("Upload PDF", type=["pdf"])
    elif input_type == "DOCX":
        input_data = st.file_uploader("Upload DOCX", type=["docx", "doc"])
    elif input_type == "TXT":
        input_data = st.file_uploader("Upload TXT", type=["txt"])

    if st.button("Process Document"):
        if not input_data:
            st.warning("Please provide input first.")
        else:
            st.session_state["vs"] = process_input(input_type, input_data)
            st.success("✅ Document processed successfully!")

    if "vs" in st.session_state:
        query = st.text_input("Ask your question:")
        if st.button("Submit"):
            answer = answer_question(st.session_state["vs"], query)
            st.write("### ✅ Answer:")
            st.write(answer)


if __name__ == "__main__":
    main()

