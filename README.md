# AI Customer Support Agent (RAG)

A production-ready, lightweight Retrieval-Augmented Generation (RAG) pipeline designed to act as an automated HR or Customer Support agent. This system ingests corporate documents (such as Employee Handbooks) and structures a precise context-aware prompt to answer user queries accurately using local semantic search.

---

## 🚀 Key Features

* **Privacy-First & Cost-Free:** Uses HuggingFace's `all-MiniLM-L6-v2` local embeddings. No API keys, zero cloud costs, and completely safe from rate-limit issues (429 errors).
* **High-Speed Retrieval:** Powered by Facebook AI Similarity Search (FAISS) vector database for fast, local vector indexing and similarity calculations.
* **Optimized Chunking:** Utilizes LangChain's `RecursiveCharacterTextSplitter` with tuned chunk sizes and overlaps to keep sentences and policies contextually intact.
* **Clean Prompt Engineering:** Automatically synthesizes a structured prompt template combining the exact retrieved context blocks with the user's input query.

---

## 📂 Project Structure

```text
├── abc_technologies_employee_handbook-v2.pdf  # Target corporate knowledge base
├── main.py                                    # Core RAG pipeline logic script
├── requirements.txt                           # Pinpoint dependencies mapping
└── README.md                                  # System documentation (This file)
