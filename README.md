# RAG-Based Question Answering App

A **Retrieval-Augmented Generation (RAG)** application built with **Streamlit, LangChain, FAISS, and Groq LLMs** that allows users to ask questions from various document sources such as PDFs, DOCX files, text files, raw text, or web links.

The system processes documents, generates embeddings, stores them in a vector database, and retrieves relevant context to generate accurate answers using an LLM.

---

# Overview

This application implements a **Retrieval-Augmented Generation pipeline** that combines document retrieval with large language models to provide context-aware answers.

Users can upload or provide content from multiple sources, and the system automatically processes the information and answers questions based on the retrieved context.

Supported document sources include:

* Web URLs
* PDF documents
* DOCX files
* TXT files
* Raw text input

---

# Features

* Multi-format document support (PDF, DOCX, TXT, URLs, raw text)
* Retrieval-Augmented Generation pipeline
* Semantic document search using embeddings
* FAISS vector database for fast similarity search
* Groq LLM integration for response generation
* Streamlit-based interactive interface
* Efficient text chunking for better retrieval
* Cached models for faster performance

---

# System Architecture

The application follows the **RAG architecture pipeline**:

User Input
→ Document Processing
→ Text Chunking
→ Embedding Generation
→ Vector Database Storage
→ Retrieval
→ LLM Answer Generation

---

# Tech Stack

| Component        | Technology                  |
| ---------------- | --------------------------- |
| UI               | Streamlit                   |
| LLM              | Groq (Llama 3.1 8B Instant) |
| Embeddings       | Sentence Transformers       |
| Vector Database  | FAISS                       |
| Framework        | LangChain                   |
| Document Parsing | PyPDF2, python-docx         |
| Retrieval        | LangChain Retriever         |

---

# Project Structure

```
ragqa/
│
├── app.py
├── requirements.txt
└── README.md
```

---

# Installation

## 1. Clone the repository

```
git clone https://github.com/JatinParmar07/ragqa.git
cd ragqa
```

---

## 2. Create a virtual environment

```
python -m venv venv
```

Activate it:

Windows

```
venv\Scripts\activate
```

Mac/Linux

```
source venv/bin/activate
```

---

## 3. Install dependencies

```
pip install -r requirements.txt
```

Dependencies include LangChain, FAISS, Streamlit, Groq API, and document parsing libraries. 

---

# API Key Setup

Create a local Streamlit secrets file.

```
.streamlit/secrets.toml
```

Add your Groq API key:

```
groq_api_key="YOUR_GROQ_API_KEY"
```

This key is used to initialize the Groq LLM inside the application. 

Do **not upload this file to GitHub**.

---

# Running the Application

Start the Streamlit server:

```
streamlit run app.py
```

The application will open in your browser at:

```
http://localhost:8501
```

---

# How It Works

## 1 Document Processing

Depending on the input type, the system loads data from:

* Web pages using a web loader
* PDFs using PyPDF2
* DOCX files using python-docx
* TXT files
* Raw text input

---

## 2 Text Chunking

Documents are split into smaller chunks using a **recursive text splitter** for better semantic retrieval.

This improves retrieval quality for long documents. 

---

## 3 Embedding Generation

Each text chunk is converted into embeddings using the model:

```
sentence-transformers/all-mpnet-base-v2
```

These embeddings capture semantic meaning for similarity search.

---

## 4 Vector Storage

Embeddings are stored in a **FAISS vector database**.

FAISS enables fast nearest-neighbor search for relevant document chunks.

---

## 5 Retrieval

When a user asks a question:

* The query is embedded
* FAISS retrieves the most relevant chunks
* Maximum Marginal Relevance (MMR) improves diversity of results

---

## 6 Answer Generation

The retrieved context is passed to the **Groq Llama 3.1 model**, which generates a final answer.

The model uses the prompt:

```
Use the following context to answer the question.
```

This ensures responses remain grounded in the provided documents.

---

# Example Workflow

1. Upload a PDF or provide a URL
2. Click **Process Document**
3. Ask a question related to the document
4. The system retrieves relevant content and generates an answer

---

# Example Use Cases

* Research paper Q&A
* Document summarization
* Knowledge base assistants
* Website question answering
* Study material exploration

---

# Future Improvements

Possible enhancements:

* Multi-document search
* Persistent vector database
* Chat history support
* Source citation display
* Hybrid retrieval (BM25 + embeddings)
* GPU acceleration for embeddings
* Deployment to cloud platforms

---

# Security Note

API keys must **never be committed to GitHub**.

Ensure `.streamlit/secrets.toml` is listed in `.gitignore`.

---


# Author

Jatin Parmar
