# 🚀 Advanced Natural Language Processing (NLP) Portfolio

Welcome to the master repository containing a suite of production-grade Intelligent Systems. This directory hosts two standalone, highly optimized engineering applications focusing on **Parallel Agentic Execution Frameworks** and **Native Retrieval-Augmented Generation (RAG) Architectures**.

---

## 📂 Repository Structure & Project Layout

```text
NLP/
├── Agentic_AI/                     # Project 1: Content Analysis Platform
│   ├── faiss_news_database_v2/    # Persistent Binary Vector Database Indices
│   ├── app.py                     # Streamlit Deployment Core Script
│   ├── Content_Analysis_Platform_agent.ipynb  # Main Execution Notebook Pipeline
│   └── README.md                  # Project-Specific Technical Overview
│
└── RAG/                           # Project 2: Banking Customer Service Chatbot
    ├── .gradio/                   # Interface Layer Caching Directories
    ├── chatbot.ipynb              # Main Pipeline Execution Notebook
    ├── chatbot_chat_history.log   # Persistent Telemetry Logging File Database
    └── README.md                  # Project-Specific Technical Overview
```

---

## 🛠️ Main Systems Overview

### 1. 🤖 Project 1: Agentic AI Content Analysis Platform
* **Objective:** Automatically categorizes multi-source articles, executes sub-millisecond duplicate checks, extracts emotional polarity, and executes fact-verification loops [INDEX].
* **Core Stack:** LangChain Expression Language (LCEL), `RunnableParallel` Concurrency Graph, FAISS Vector Store, `BART-Large-CNN`, `DistilBERT`, Wikipedia Knowledge Graph API, and Gradio Inline Interfaces.
* **Key Metric:** Achieved **92.00% Verification Accuracy** on unseen test data splits with a processing latency of just **528.05 milliseconds** per article via full NVIDIA CUDA GPU acceleration locks.

### 2. 🏦 Project 2: Smart Customer Service Chatbot with Native RAG
* **Objective:** An isolated banking customer support pipeline that dynamically interprets customer emotions, routes queries via intent networks, and pulls context-aware solutions [INDEX].
* **Core Stack:** PyTorch, Windows Subsystem for Linux (WSL), `scikit-learn` Classifier Engines, `all-MiniLM-L6-v2` Embeddings, and Explicit `cosine_similarity` Matrix Architectures.
* **Key Metric:** Features a "Mood Radar" subsystem and an Intent Classification engine trained on **2,096 unique banking words** hitting a verified **83.00% predictive accuracy score** on the `Banking77` benchmark dataset.

---

## ⚙️ Global Environment & Installation Setup

Both sub-systems isolate their requirements using independent Python virtual environment substacks (`venv`).

### Prerequisites
* Python 3.12+ 
* Installed NVIDIA CUDA Toolkit (Highly recommended for project 1 acceleration)
* Active WSL (Windows Subsystem for Linux) instance for native execution support (required for project 2)

### Global Quickstart Trigger
1. Clone the repository and navigate straight to your desired sub-system workspace:
   ```bash
   # To work with the Content Audit Agent:
   cd Agentic_AI
   
   # OR to work with the Smart Banking Chatbot:
   cd RAG
   ```
2. Activate the local environment and download the compiled manifest variables:
   ```bash
   source venv/bin/activate
   pip install -r requirements.txt
   ```
3. Open your environment (e.g., VS Code Jupyter Notebook) and execute all notebook pipeline cells sequentially to compile the orchestrators.

---

## 👤 Developer Notes & Portfolio Maintainer
* Deep Learning Weight Inferences handled directly via native `transformers` tensors.
* Hardware acceleration hooks configure automated switching between `CUDA` VRAM cores and standard `CPU` system buffers.
* State telemetry metrics, token inputs, and processing timestamps are saved directly into persistent append-only `.log` local files for continuous system monitoring.
# NLP-Portfolio
