# 🔬 ScholarlyRAG — Multi-Paper AI Research Assistant

> **Citation-Grounded Academic Synthesis with IBM Docling, Hybrid RRF Qdrant, FlashRank Cross-Encoder, and Groq/Ollama.**

ScholarlyRAG is an open-source, layout-aware multi-paper research assistant. It ingests complex scientific PDFs, parses multi-column layouts, tables, and mathematical formulas using **IBM Docling**, captions diagrams using Vision LLMs (**LLaVA via Ollama**), and synthesizes evidence-backed answers with **clickable verbatim inline citations**, real-time PDF page viewing, and literature comparison matrices.

---

## ⚡ Key Highlights & Architecture

- **Multi-Modal Document Parsing**: IBM Docling extracts layout, columns, tables, and OCR without scrambling. Architecture diagrams are visually captioned via Ollama (`llava`).
- **Element-Aware Hierarchical Chunking**: Atomic tables and figures are preserved. Prose is chunked using Parent-Child architecture with contextual section headers.
- **Hybrid Dense + Sparse Search**: BGE-M3 semantic embeddings combined with exact lexical matching via Reciprocal Rank Fusion (RRF) in **Qdrant**.
- **Multi-Paper Query Router**: Automatically decomposes comparative questions into per-paper sub-queries to guarantee 100% source parity across all uploaded papers.
- **Cross-Encoder Reranking**: Ultra-fast **FlashRank** MiniLM re-scores candidate passages before synthesis to eliminate noise.
- **Citation-Grounded Synthesis**: Deterministic resolution ensures every claim maps to `[idx: Paper_ID, p.Page_No]` with supporting verbatim evidence cards and direct PDF page viewing.
- **Interactive Modern Frontend**: Glassmorphic UI with KaTeX math formula rendering, Markdown tables, direct diagram preview, BibTeX export, and multi-turn follow-up chat.

---

## 🛠️ Quick Start

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/<your-username>/scholarly-rag.git
cd scholarly-rag

python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy the example file and add your free [Groq API Key](https://console.groq.com):

```bash
cp .env.example .env
```

Edit `.env`:
```ini
GROQ_API_KEY="gsk_..."
EXECUTION_MODE="HYBRID_CLOUD"
DEVICE="mps"  # Use "mps" on Apple Silicon, "cuda" on NVIDIA, or "cpu"
```

### 3. Run the Studio Server

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Open your browser at: **`http://127.0.0.1:8000`**

---

## 💻 Optional: Local Vision Model (Ollama)

To enable offline diagram and figure captioning:

```bash
# In a separate terminal
ollama serve

# Pull LLaVA model
ollama pull llava
```

---

## 📂 Project Structure

```text
scholarly_rag/
├── app/
│   ├── config.py             # Hardware detection & model configuration
│   ├── ingestion/            # Docling PDF parsing & vision diagram captioning
│   ├── indexing/             # Parent-child chunking & Qdrant hybrid vector store
│   ├── retrieval/            # Multi-paper query router & FlashRank reranker
│   ├── synthesis/            # Citation engine & literature review matrix generator
│   └── main.py               # FastAPI backend & static assets serving
├── frontend/
│   └── index.html            # Glassmorphic UI, KaTeX math rendering, SPA
├── data/                     # Local storage (gitignored: vectors, cache, figures)
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```

---

## 📜 License

MIT License. Built for researchers, engineers, and students.
