import sys
from pathlib import Path

# Ensure root directory is in PYTHONPATH when running Streamlit
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st
from app.config import RAW_PDF_DIR, settings
from app.main import ScholarlyRAGService

st.set_page_config(
    page_title="ScholarlyRAG — Multi-Paper Research Assistant",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_rag_service() -> ScholarlyRAGService:
    return ScholarlyRAGService()


service = get_rag_service()

# --- SIDEBAR: PAPER UPLOAD & REGISTRY ---
with st.sidebar:
    st.title("📚 Corpus Manager")
    st.caption(f"Mode: `{settings.EXECUTION_MODE}` | Device: `{settings.DEVICE}`")

    uploaded_files = st.file_uploader(
        "Upload Academic Papers (PDF)",
        type=["pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("⚡ Parse & Index Papers", type="primary", use_container_width=True):
        for uf in uploaded_files:
            pdf_path = RAW_PDF_DIR / uf.name
            pdf_path.write_bytes(uf.getbuffer())
            with st.spinner(f"Ingesting & Indexing {uf.name}..."):
                info = service.ingest_pdf(pdf_path)
                st.success(f"Indexed **{info['paper_id']}**: {info['title'][:45]}... ({info['num_children']} chunks)")

    st.divider()
    st.subheader("🗂️ Indexed Papers in Workspace")
    registry = service.get_registry()
    if not registry:
        st.info("No papers indexed yet. Upload PDFs above or click below to index sample.pdf.")
        sample_pdf = RAW_PDF_DIR / "sample.pdf"
        if sample_pdf.exists() and st.button("Index Existing sample.pdf"):
            with st.spinner("Indexing sample.pdf..."):
                service.ingest_pdf(sample_pdf)
                st.rerun()
    else:
        for pid, meta in registry.items():
            with st.expander(f"**{pid}**: {meta['title'][:38]}...", expanded=True):
                st.write(f"📄 **File:** `{meta['file_name']}`")
                st.write(f"📑 **Pages:** {meta['total_pages']} | **Parents:** {meta['num_parents']} | **Vectors:** {meta['num_children']}")

# --- MAIN WORKBENCH ---
st.title("🔬 Multi-Paper Citation-Grounded Research Assistant")
st.markdown(
    "Ask questions across single or multiple papers. Every claim is backed by **hybrid dense+sparse retrieval**, "
    "**cross-encoder reranking**, and **verbatim supporting passages with exact page citations**."
)

tab_qa, tab_matrix = st.tabs([
    "💬 Evidence-Based Cross-Paper Q&A",
    "📊 Literature Review Comparison Matrix (Methodologies, Datasets, Limitations)",
])

with tab_qa:
    preset_col1, preset_col2, preset_col3 = st.columns(3)
    default_q = ""
    if preset_col1.button("🔍 Compare Methodologies & Architecture", use_container_width=True):
        default_q = "Compare the core methodologies and model architectures proposed across the uploaded papers."
    if preset_col2.button("📊 Compare Datasets & Key Metrics", use_container_width=True):
        default_q = "What datasets, benchmarks, and evaluation metrics are used, and what are the key quantitative findings?"
    if preset_col3.button("⚠️ Identify Stated Limitations", use_container_width=True):
        default_q = "What are the limitations, computational bottlenecks, or future work directions discussed in the papers?"

    user_query = st.text_input(
        "Enter your research question:",
        value=default_q,
        placeholder="e.g., How does Scaled Dot-Product Attention work, and what BLEU scores were achieved on WMT 2014?",
    )
    top_k = st.slider("Number of Evidence Passages to Retrieve (Top-K)", min_value=3, max_value=12, value=6)

    if st.button("🚀 Synthesize Cited Answer", type="primary") and user_query.strip():
        papers_map = service.get_available_papers_map()
        with st.spinner("Routing query -> Hybrid Qdrant RRF Search -> Cross-Encoder Reranking -> Grounded Synthesis..."):
            result = service.engine.answer_question(user_query.strip(), papers_map, top_k=top_k)

        col_ans, col_ev = st.columns([1.25, 1])

        with col_ans:
            st.subheader("📝 Synthesized Evidence-Backed Answer")
            if result.is_comparative:
                st.caption("🔀 **Multi-Paper Comparative Routing Activated** (Balanced per-paper retrieval)")
            st.markdown(result.synthesized_answer)

        with col_ev:
            st.subheader(f"📌 Supporting Passages & Verbatim Citations ({len(result.citations)})")
            for idx, cit in enumerate(result.citations, start=1):
                with st.expander(
                    f"[{idx}] {cit.paper_id} (Page {cit.page_no}) — {cit.canonical_section} [{cit.element_type.upper()}]",
                    expanded=(idx <= 2),
                ):
                    st.markdown(f"**Paper Title:** {cit.paper_title}")
                    st.markdown(f"**Section Heading:** `{cit.raw_section_heading}` | **Chunk ID:** `{cit.citation_id}`")
                    st.divider()
                    st.markdown(cit.verbatim_passage)

with tab_matrix:
    st.subheader("📊 Automated Multi-Paper Comparison Matrix")
    st.write(
        "Extracts and aligns **Methodology**, **Datasets**, **Key Findings**, and **Limitations** across every uploaded paper."
    )
    if st.button("✨ Generate Literature Comparison Table", type="primary"):
        papers_map = service.get_available_papers_map()
        if not papers_map:
            st.warning("Please upload and index at least one PDF in the sidebar first.")
        else:
            with st.spinner("Extracting structured evidence across all papers..."):
                matrix_rows = service.engine.generate_literature_matrix(papers_map)
                df = pd.DataFrame([r.model_dump() for r in matrix_rows])
                df.columns = ["Paper ID", "Paper Title", "Methodology", "Datasets & Setup", "Key Findings & Metrics", "Limitations & Future Work"]
                st.table(df)