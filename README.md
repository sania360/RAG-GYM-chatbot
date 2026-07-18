# 🏋️ Gym Business RAG Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot for a gym business, built with **LangChain**, **ChromaDB**, **Sentence-Transformers**, the **Hugging Face Inference API**, and a **Streamlit** frontend.

The chatbot answers questions **strictly from uploaded PDF documents** (pricing, membership policy, services, trainer profiles, FAQs, etc.). If the answer isn't in the documents, it replies:

> "I don't know based on the provided documents."

No hallucinations. No made-up facts.

---

## 📋 Table of Contents

1. [Project Overview](#-project-overview)
2. [Architecture](#-architecture)
3. [Folder Structure](#-folder-structure)
4. [Installation](#-installation)
5. [Environment Variables](#-environment-variables)
6. [Google Colab Setup](#-google-colab-setup)
7. [Local Setup](#-local-setup)
8. [Running the Streamlit App](#-running-the-streamlit-app)
9. [Sample Documents](#-sample-documents)
10. [Sample Questions](#-sample-questions-30)
11. [Testing](#-testing)
12. [Screenshots](#-screenshots)
13. [Future Improvements](#-future-improvements)
14. [License](#-license)

---

## 🎯 Project Overview

This project implements a full end-to-end RAG pipeline for a fictional gym, **IronCore Gym**:

- **Ingestion**: Upload one or more PDFs (pricing, policies, services, trainers, FAQ, etc.)
- **Chunking**: Documents are split into overlapping text chunks using `RecursiveCharacterTextSplitter`
- **Embeddings**: Chunks are embedded locally using `sentence-transformers/all-MiniLM-L6-v2` (no API cost, runs on CPU)
- **Vector Store**: Embeddings are persisted in **ChromaDB** on disk, so you never have to re-embed the same documents twice
- **Retrieval**: Top-k most relevant chunks are retrieved via cosine similarity
- **Generation**: Retrieved chunks + question are sent to an LLM via the **Hugging Face Inference API**, constrained by a strict system prompt to answer only from context
- **Frontend**: A clean, modern **Streamlit** chat interface with source citations, confidence scores, and full chat history

---

## 🏗 Architecture

```
                 ┌──────────────┐
   PDFs  ───────▶│  rag.py      │  load_pdfs() → split_documents()
                 │ (Pipeline)   │
                 └──────┬───────┘
                        │ chunks
                        ▼
                 ┌──────────────┐
                 │embeddings.py │  all-MiniLM-L6-v2 (local, free)
                 └──────┬───────┘
                        │ vectors
                        ▼
                 ┌──────────────┐
                 │vector_store.py│ ChromaDB (persisted to disk)
                 └──────┬───────┘
                        │ top-k chunks
                        ▼
   Question ──▶  ┌──────────────┐
                 │   llm.py     │  HF Inference API + strict system prompt
                 └──────┬───────┘
                        │ grounded answer
                        ▼
                 ┌──────────────┐
                 │   app.py     │  Streamlit chat UI + citations
                 └──────────────┘
```

---

## 📁 Folder Structure

```
gym-rag-chatbot/
│
├── app.py                     # Streamlit frontend (chat UI)
├── rag.py                     # Core RAG pipeline orchestration
├── vector_store.py            # ChromaDB persistence & retrieval
├── embeddings.py              # Sentence-Transformers embedding wrapper
├── llm.py                     # Hugging Face Inference API wrapper
├── utils.py                   # Logging, env vars, text cleaning helpers
├── test_rag.py                # Test suite (ingestion, retrieval, fallback)
│
├── requirements.txt           # Python dependencies
├── README.md                  # This file
├── .env.example                # Environment variable template
│
├── data/                      # Sample gym PDFs + generator script
│   ├── generate_sample_pdfs.py
│   ├── gym_pricing.pdf
│   ├── membership_policy.pdf
│   ├── gym_services.pdf
│   ├── trainer_profiles.pdf
│   ├── workout_plans.pdf
│   ├── nutrition_services.pdf
│   └── faq.pdf
│
└── chroma_db/                 # Persisted vector database (auto-created)
```

---

## ⚙️ Installation

### Prerequisites

- Python **3.11+**
- A free [Hugging Face account](https://huggingface.co/join) and [access token](https://huggingface.co/settings/tokens)
- ~2 GB free disk space (for the embedding model + vector DB)

```bash
git clone <your-repo-url> gym-rag-chatbot
cd gym-rag-chatbot
pip install -r requirements.txt
```

---

## 🔑 Environment Variables

Copy the example file and fill in your Hugging Face token:

```bash
cp .env.example .env
```

Edit `.env`:

```ini
HF_TOKEN=hf_your_token_here
HF_LLM_MODEL=meta-llama/Llama-3.1-8B-Instruct
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHROMA_PERSIST_DIR=./chroma_db
CHROMA_COLLECTION_NAME=gym_knowledge_base
CHUNK_SIZE=800
CHUNK_OVERLAP=120
RETRIEVAL_TOP_K=4
LLM_TEMPERATURE=0.1
LLM_MAX_NEW_TOKENS=512
```

> ⚠️ **Never commit your real `.env` file.** It's already covered by `.gitignore` convention — only `.env.example` should be committed.

---

## 🧪 Google Colab Setup

1. Upload the project files to Colab (or clone from GitHub):

```python
!git clone <your-repo-url>
%cd gym-rag-chatbot
!pip install -r requirements.txt -q
```

2. Set your Hugging Face token as a Colab secret or environment variable:

```python
import os
os.environ["HF_TOKEN"] = "hf_your_token_here"
```

3. Generate the sample PDFs (or upload your own to `data/`):

```python
!python data/generate_sample_pdfs.py
```

4. Run the pipeline directly in a notebook cell (without Streamlit):

```python
from embeddings import EmbeddingModel
from rag import GymRAGPipeline
from llm import GymLLM

pipeline = GymRAGPipeline(embedding_model=EmbeddingModel())
pipeline.build_knowledge_base([
    "data/gym_pricing.pdf",
    "data/membership_policy.pdf",
    "data/gym_services.pdf",
    "data/trainer_profiles.pdf",
    "data/faq.pdf",
])
pipeline.llm = GymLLM()

response = pipeline.ask("How much does the monthly membership cost?")
print(response.answer)
for src in response.sources:
    print(f"- {src.source_file} (page {src.page}) — {src.relevance_score:.0%} relevant")
```

5. To launch the Streamlit UI from Colab, use `localtunnel` or `ngrok`:

```python
!streamlit run app.py &>/content/logs.txt &
!npx localtunnel --port 8501
```

---

## 💻 Local Setup

```bash
# 1. Create a virtual environment
python3.11 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
cp .env.example .env
# edit .env and add your HF_TOKEN

# 4. Generate sample PDFs (optional — or use your own)
python data/generate_sample_pdfs.py

# 5. Run the app
streamlit run app.py
```

---

## 🚀 Running the Streamlit App

```bash
streamlit run app.py
```

Then open your browser to **http://localhost:8501**.

**Workflow in the UI:**

1. Upload PDF(s) using the sidebar file uploader.
2. Click **"🔧 Build Knowledge Base"** (or **"♻️ Reload Existing Vector DB"** if you've already built one before — this skips re-embedding entirely).
3. Ask a question in the chat input at the bottom.
4. View the answer, confidence score, and expandable source citations (PDF name + page number + relevance %).

---

## 📄 Sample Documents

Run `python data/generate_sample_pdfs.py` to generate 7 ready-to-use sample PDFs for **IronCore Gym**:

| File | Contents |
|---|---|
| `gym_pricing.pdf` | Monthly membership, annual membership, student discounts, pricing table |
| `membership_policy.pdf` | Cancellation policy, freezing membership, guest passes, code of conduct |
| `gym_services.pdf` | Cardio area, weight training, group classes, personal training |
| `trainer_profiles.pdf` | Trainer names, specializations, working hours, bios |
| `workout_plans.pdf` | Beginner, intermediate, and fat-loss workout programs |
| `nutrition_services.pdf` | Nutrition consultations, coaching packages, supplement store |
| `faq.pdf` | Parking, locker rooms, gym hours, childcare, payment methods |

---

## ❓ Sample Questions (30+)

**Pricing**
1. How much does the monthly membership cost?
2. What is the annual membership price?
3. Is there a registration fee?
4. Do you offer student discounts?
5. How much do students save on an annual membership?

**Membership Policy**
6. What is the cancellation policy?
7. How much notice do I need to give before canceling?
8. Can I freeze my membership?
9. What's the maximum freeze duration per year?
10. How many guest passes do I get per month?
11. Can non-members buy a day pass?
12. What is the early termination fee for annual members?

**Services**
13. What cardio equipment do you have?
14. How many treadmills are available?
15. What does the weight training floor include?
16. How many group classes are offered per week?
17. What types of group classes can I take?
18. How much does personal training cost per session?
19. Do you offer discounted personal training packages?

**Trainers**
20. Who specializes in yoga?
21. What are Marcus Reed's working hours?
22. Which trainer focuses on HIIT and fat loss?
23. Does any trainer specialize in prenatal fitness?
24. What is Sophia Lin's certification?

**Workout Plans**
25. What does the beginner full-body plan look like?
26. How many days a week is the fat loss HIIT program?

**Nutrition**
27. How much does a nutrition consultation cost?
28. What's included in the monthly nutrition coaching package?

**FAQ**
29. Is parking free?
30. What are the gym's operating hours?
31. Do you offer childcare?
32. What payment methods do you accept?
33. Can I rent a private locker?

**Out-of-scope (should trigger fallback)**
34. What is the capital of France?
35. Who won the last World Cup?

---

## 🧪 Testing

`test_rag.py` covers:

- ✅ Single PDF ingestion
- ✅ Multiple PDF ingestion
- ✅ Retrieval quality (relevant chunks returned for known facts)
- ✅ Source document metadata / citation correctness
- ✅ Unknown/out-of-scope questions → fallback response
- ✅ Known questions → grounded answer with sources

Run all tests:

```bash
python test_rag.py
```

Or with pytest:

```bash
python -m pytest test_rag.py -v
```

> Note: Tests that call the LLM (`test_unknown_question_fallback`, `test_known_question_answer`) are skipped gracefully if `HF_TOKEN` is not set — retrieval-only tests still run.

---

## 📸 Screenshots

> _Add screenshots after running the app locally:_

- `screenshots/01_upload_pdfs.png` — Sidebar PDF uploader
- `screenshots/02_build_kb.png` — Knowledge base build success message
- `screenshots/03_chat_answer.png` — Chat answer with source citations
- `screenshots/04_fallback.png` — Fallback response for an unknown question

---

## 🔮 Future Improvements

- [ ] Add re-ranking (e.g. Cohere Rerank or a cross-encoder) for higher retrieval precision
- [ ] Support streaming token-by-token responses in the Streamlit UI
- [ ] Add multi-turn conversational memory (follow-up question resolution)
- [ ] Add authentication for multi-tenant gym deployments
- [ ] Support OCR for scanned/image-based PDFs
- [ ] Add a feedback (👍/👎) mechanism per answer to track answer quality
- [ ] Deploy via Docker + docker-compose for one-command setup
- [ ] Add automated CI pipeline running `test_rag.py` on every push

---

## 📜 License

This project is provided as an educational/reference implementation. Adapt freely for your own gym or business RAG chatbot.
