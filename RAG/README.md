# 🏦 Smart Customer Service Chatbot with Native RAG Execution Pipeline

A professional, standalone banking customer support system built inside an isolated Linux sub-environment. The pipeline interprets customer emotions, routes questions to an intent classification model, and retrieves factual solutions from an embedded Vector database.

## 🛠️ Environment Specifications
- **Operating System Substack:** Ubuntu Linux via Windows Subsystem for Linux (WSL)
- **Code IDE Environment:** Visual Studio Code (VS Code) Jupyter Notebook Pipeline
- **Language Core Engine:** Python 3.12+ inside an isolated virtual environment (`venv`)

## 🧠 System Architecture & Pipelines
1. **Mood Radar Subsystem (DistilBERT):** Loads a pre-trained Hugging Face transformer pipeline (`distilbert-base-uncased-finetuned-sst-2-english`) to read incoming sentiments. A custom confidence threshold wrapper maps outputs into project-compliant states (**happy**, **neutral**, or **angry**).
2. **Intent Classification Engine (Logistic Regression):** Implements a classical `scikit-learn` classifier. Text inputs are preprocessed using `TfidfVectorizer` to strip out common stop words. The model analyzes a vocabulary matrix of **2,096 unique banking words** to hit a verified **83.00% predictive accuracy score** on the `Banking77` benchmark dataset.
3. **Semantic Retrieval Engine (Native RAG):** Vectorizes an official banking FAQ manual using a high-density sentence transformer model (`all-MiniLM-L6-v2`). Incoming search strings are embedded into 384-dimensional arrays and mathematically mapped against the database records using an explicit `cosine_similarity` matrix.
4. **State Management & Telemetry Logging:** Implements a sliding conversation tracking list containing only the last 3 user statements for persistent context tracking. Simultaneously pipes execution statistics, timestamps, inputs, and state variables directly into a local file database (`chatbot_chat_history.log`).

## 🚀 Installation & Local Execution
1. Open your terminal inside the project directory.
2. Activate your isolated virtual environment:
   ```bash
   source venv/bin/activate
   ```
3. Install all necessary dependencies compiled in the workspace manifest:
   ```bash
   pip install -r requirements.txt
   ```
4. Launch your editor environment and execute all cells sequentially within `chatbot.ipynb`.
