"""
Financial & SEC 10-K Hybrid RAG Analyst - Streamlit Application
Interactive dashboard providing verifiable financial question answering with
Hybrid Retrieval (BM25 + Dense Vector RRF), SEC section filtering, and citation auditing.
"""

from __future__ import annotations

import tempfile

import streamlit as st

import config
from src.rag_engine import FinancialRAGEngine

st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .reportview-container, .main { background-color: #0b0f19; }
    .metric-badge {
        display: inline-block;
        padding: 4px 10px;
        background: rgba(0, 255, 65, 0.12);
        color: #00ff41;
        border: 1px solid rgba(0, 255, 65, 0.3);
        border-radius: 4px;
        font-family: monospace;
        font-size: 12px;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_rag_engine() -> FinancialRAGEngine:
    engine = FinancialRAGEngine()
    if config.SAMPLE_FILING_PATH.exists():
        engine.index_document(str(config.SAMPLE_FILING_PATH))
    return engine


engine = get_rag_engine()

with st.sidebar:
    st.title("FinVec — C11 RAG")
    st.caption("Engineered by **Gaurav Chaudhary** (`github.com/grvv-vv/finvec`)")

    st.markdown("---")
    st.subheader("Filing Ingestion")
    data_source = st.radio(
        "Document Source:",
        ["Sample SEC 10-K (Nova Dynamics 2025)", "Upload Custom Filing (PDF/TXT)"],
    )

    if data_source == "Upload Custom Filing (PDF/TXT)":
        uploaded_file = st.file_uploader("Upload SEC Filing", type=["pdf", "txt"])
        if uploaded_file is not None:
            suffix = f".{uploaded_file.name.split('.')[-1]}"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            if st.button("Index Uploaded Filing"):
                with st.spinner("Extracting SEC sections and indexing hybrid store..."):
                    res = engine.index_document(tmp_path)
                    st.success(f"Indexed {res['chunks_created']} chunks in {res['indexing_time_ms']} ms!")

    st.markdown("---")
    st.subheader("Hybrid Retrieval Controls")
    retrieval_mode = st.selectbox("Retrieval Strategy", ["hybrid", "bm25", "dense"], index=0)
    sections = ["All Sections", *engine.vector_store.available_sections()]
    selected_section = st.selectbox("SEC Section Filter", sections, index=0)
    top_k = st.slider("Top-K Chunks", min_value=1, max_value=5, value=config.DEFAULT_TOP_K)

    st.markdown("---")
    st.subheader("Sample Analyst Queries")
    presets = {
        "FY25 Revenue & Operating Income": "What was total consolidated revenue and operating income in fiscal 2025?",
        "Foundry & Supply Chain Risks": "What are the semiconductor foundry concentration risks and substrate lead times?",
        "AI R&D & FY26 CapEx Guidance": "How much was spent on R&D and what is the fiscal 2026 CapEx guidance?",
        "EU AI Act Penalties": "What regulatory penalties does the company face under the EU AI Act?",
    }
    selected_preset = None
    for label, prompt in presets.items():
        if st.button(label, use_container_width=True):
            selected_preset = prompt

st.title(config.APP_TITLE)
st.caption(config.APP_SUBTITLE)

query_text = st.text_input(
    "Enter your financial inquiry:",
    value=selected_preset or "",
    placeholder="e.g. What was total consolidated revenue and gross margin in FY 2025?",
)
search_triggered = st.button("Run Hybrid RAG Analysis", type="primary")

if search_triggered or (selected_preset and query_text):
    if not query_text.strip():
        st.warning("Please enter a financial question or click a sample query.")
    else:
        sec_filter = None if selected_section == "All Sections" else selected_section
        with st.spinner("Running hybrid BM25 + dense RRF retrieval and citation audit..."):
            result = engine.answer_query(
                query_text,
                top_k=top_k,
                retrieval_mode=retrieval_mode,
                section_filter=sec_filter,
            )

        audit = result["citation_audit"]
        st.markdown(
            f'<div style="margin: 12px 0;">'
            f'<span class="metric-badge">Mode: {result["retrieval_mode"].upper()}</span>'
            f'<span class="metric-badge">Engine: {result["vector_backend"]}</span>'
            f'<span class="metric-badge">Retrieval: {result["retrieval_time_ms"]} ms</span>'
            f'<span class="metric-badge">Synthesis: {result["synthesis_backend"]}</span>'
            f'<span class="metric-badge">Citation Validity: {audit["citation_validity_pct"]}%</span>'
            f"</div>",
            unsafe_allow_html=True,
        )

        st.subheader("Synthesized Financial Analysis")
        st.info(result["answer"])

        st.subheader("Verifiable Source Citations")
        if not result["citations"]:
            st.warning("No matching financial disclosures found.")
        else:
            for c in result["citations"]:
                label = (
                    f"Citation {c['citation_id']} | {c['section']} (Page {c['page']}) "
                    f"— Score: {c['similarity_score'] * 100:.1f}% [{c['retriever']}]"
                )
                with st.expander(label):
                    st.markdown(f"**Source:** `{c['source']}` | **Section:** `{c['section']}` | **Page:** `{c['page']}`")
                    st.markdown(f'> *"{c["snippet"]}"*')
