# 🤖 AI Agent: Content Analysis Platform

An advanced, production-grade AI Agent framework designed to ingest raw news 
articles, automate multi-class topic categorization, execute semantic duplicate 
detection, analyze sentiment tone, and cross-reference factual claims using 
real-time Wikipedia retrieval combined with Natural Language Inference (NLI) 
verification.

Built using **LangChain Expression Language (LCEL)**, this platform runs 
multiple deep learning models concurrently via a parallel execution pipeline.

---

## 📐 Platform Architecture Diagram

The diagram below illustrates how a raw text payload flows through the platform 
and is processed concurrently across all four analysis nodes:

​```text
                     [ Raw Article Text ]
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼        (RunnableParallel Execution)          ▼
┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐ ┌──────────────────────┐
│   ML Node (C2)  │ │  Vector DB (C3) │ │ Summarizer (C4) │ │  Sentiment & Fact    │
├─────────────────┤ ├─────────────────┤ ├─────────────────┤ ├──────────────────────┤
│ TF-IDF + LR     │ │ MiniLM-L6-v2   │ │ BART-Large-CNN  │ │ DistilBERT-SST-2     │
│ Topic Predict.  │ │ FAISS Search    │ │ Beam Search     │ │ Sentiment Classifier │
│                 │ │ (0.0–1.0 score) │ │ (20–60 tokens)  │ │ bert-base-NER        │
└────────┬────────┘ └────────┬────────┘ └────────┬────────┘ │ NER Entity Extract.  │
         │                   │                   │           │ Wikipedia Retrieval  │
         │                   │                   │           │ BART-Large-MNLI      │
         │                   │                   │           │ NLI Fact Verif.      │
         └───────────────────┼───────────────────┴───────────┴──────────┬───────────┘
                             ▼                                           │
            [ Smart Agent Routing & Duplicate Cache Logic ]             │
                             │◄──────────────────────────────────────────┘
                             ▼
            [ Final Gradio Inline Audit UI (C8) ]
​```

---

## 📁 Detailed Cell-by-Cell Breakdown

### 📊 CELL 1: Raw Ingestion & Validation
**What it does:** Downloads and structures the official `ag_news` dataset from 
the Hugging Face Hub.

**Details:** Converts both train and test splits into Pandas DataFrames and maps 
integer class labels (0–3) to human-readable topic names: `World News`, `Sports`,
`Business & Finance`, and `Sci/Tech`.

---

### 🎬 CELL 2: Topic Classification Model
**What it does:** Trains the core text categorization model on the AG News 
training split.

**Details:** Fits a TF-IDF Vectorizer (15,000-feature vocabulary, English 
stop-words removed) to extract numeric representations from raw article text, 
then trains a multi-class Logistic Regression model (`max_iter=1000`, 
`random_state=42`). A `predict_text_topic()` helper wraps the trained model 
for single-article inference. The accuracy reported here reflects the standalone 
classifier evaluated against the full test set.

---

### 📦 CELL 3: Persistent FAISS Vector Database
**What it does:** Builds (or loads from disk) the platform's long-term semantic 
memory layer.

**Details:** Embeds 20,000 training articles using 
`sentence-transformers/all-MiniLM-L6-v2` with normalized embeddings, then 
stores the resulting vectors in a FAISS index saved locally to disk 
(`faiss_news_database_v2/`). Each document retains its topic label in metadata. 
Duplicate detection converts FAISS L2 distance to a 0–1 similarity score using 
the formula `cosine_sim = 1 − (L2² / 2)`, valid for unit-normalized vectors. 
When a duplicate is found, the cached category label is returned directly, 
bypassing the classifier entirely.

---

### 📝 CELL 4: Text Summarization (BART-Large-CNN)
**What it does:** Compresses long articles into short, readable summaries.

**Details:** Loads `facebook/bart-large-cnn` onto the available device and 
generates summaries via beam search (4 beams, 20–60 token output range, 
`early_stopping=True`). Articles under 30 words are returned as-is.

---

### ⚖️ CELL 5: Sentiment Analysis & NLI-Based Fact Verification
**What it does:** Two-part audit — emotional tone classification and real 
fact-checking via NLI (Natural Language Inference).

**Details:**

**Part A — Sentiment Classification:** A `distilbert-base-uncased-finetuned-sst-2-english` 
model classifies the article's emotional tone as POSITIVE or NEGATIVE if 
confidence exceeds 0.85, otherwise returns Neutral / Balanced. This measures 
tone only — it does not detect factual inaccuracies or framing bias.

**Part B — Entity Extraction + Fact Verification:**
1. A `dslim/bert-base-NER` model automatically extracts all named entities from 
   the article text, prioritizing ORG (organization) entities.
2. For each entity, the platform queries the Wikipedia API and retrieves the top 
   page snippet (retrieval step only — not verification).
3. Each (snippet, article) pair is fed into `facebook/bart-large-mnli`, an NLI 
   model that classifies the relationship as `SUPPORT`, `CONTRADICT`, or 
   `INSUFFICIENT EVIDENCE` with a confidence score.
4. The entity producing the strongest decisive signal (SUPPORT or CONTRADICT) 
   is selected as the final fact-check result. If no entity yields a decisive 
   result, the best available INSUFFICIENT EVIDENCE result is returned.

No manual keyword input is required from the user — entity extraction is fully 
automatic from the raw article text.

---

### 🦜 CELL 6: LangChain LCEL Orchestration Pipeline
**What it does:** Wires all analysis functions into a unified parallel execution 
pipeline.

**Details:** Wraps each analysis function into a `RunnableLambda` node and maps 
them across a `RunnableParallel` graph, processing all four nodes simultaneously 
from a single input payload (`text`, optional `keyword`, `threshold`). The 
`run_langchain_content_audit()` function invokes the chain and formats the 
combined output into a structured audit report.

---

### 📊 CELL 7: End-to-End Pipeline Evaluation
**What it does:** Benchmarks the full pipeline against 100 unseen articles from 
the AG News test split.

**Details:** Routes each article through the complete `RunnableParallel` graph. 
When a near-duplicate is detected, the cached category label from the vector 
database is used; otherwise the topic classifier's prediction is used. Reports 
end-to-end pipeline accuracy, average per-article latency, and a full per-class 
precision/recall breakdown. Note that this accuracy reflects the complete routing 
pipeline, not the standalone Logistic Regression accuracy reported separately 
in Cell 2.

---

### 🎨 CELL 8: Gradio Interactive Dashboard
**What it does:** Provides an interactive UI for running live audits inside the 
Jupyter Notebook.

**Details:** Spawns a Gradio web interface inline within the notebook. Users 
paste article text, optionally specify a fact-check keyword override, adjust the 
duplicate detection threshold via a slider, and receive a fully formatted audit 
report covering topic, duplication status, sentiment tone, fact-verification 
verdict, and article summary — all updated in real time.

---

## 📈 Performance Summary

| Metric | Value |
|---|---|
| Logistic Regression Accuracy (Cell 2, full test set) | reported at runtime |
| End-to-End Pipeline Accuracy (Cell 7, 100-article sample) | reported at runtime |
| Average Latency per Article | reported at runtime |
| Hardware Execution | GPU (CUDA) / CPU fallback |
| Persistent Memory | FAISS binary vector store (local disk) |
| Model Downloads | One-time only — cached locally via Hugging Face cache (`~/.cache/huggingface/`) |