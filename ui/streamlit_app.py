"""
FinRAGX Streamlit UI — Enterprise RAG Chat Interface.

Features:
- Conversational memory with configurable history window
- PDF upload + live ingestion
- Structured answer display with confidence, citations, and provenance
- Retrieval trace inspection (optional debug mode)
"""

import os
import subprocess
import sys
from pathlib import Path

import streamlit as st

# --------------------------------------------------
# FIX PYTHON PATH
# --------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

from app.rag import RAGPipeline  # noqa: E402

DATA_DIR = ROOT_DIR / "data"

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="FinRAGX – Enterprise RAG",
    page_icon="📄",
    layout="wide",
)

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------
st.markdown(
    """
<style>
body { background-color: #0e1117; }
h1, h2, h3 { color: #ffffff; }
.block-container { padding-top: 2rem; }

.card {
    background: #161b22;
    padding: 1.5rem;
    border-radius: 12px;
    border: 1px solid #30363d;
    margin-bottom: 1.2rem;
}

.user-msg {
    background: #0d1117;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #58a6ff;
    margin-bottom: 0.8rem;
}

.assistant-msg {
    background: #0d1117;
    padding: 1rem;
    border-radius: 8px;
    border-left: 4px solid #3fb950;
    margin-bottom: 1.2rem;
}

.citation-box {
    background: #161b22;
    padding: 0.8rem;
    border-radius: 6px;
    border: 1px solid #30363d;
    font-size: 0.85em;
    margin-top: 0.5rem;
}

.confidence-high { color: #3fb950; font-weight: bold; }
.confidence-mid  { color: #d29922; font-weight: bold; }
.confidence-low  { color: #f85149; font-weight: bold; }

.metric-badge {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 12px;
    font-size: 0.8em;
    margin-right: 0.5rem;
}
</style>
""",
    unsafe_allow_html=True,
)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.title("⚙️ FinRAGX Controls")

TOP_K = st.sidebar.slider("Top Chunks Retrieved", 3, 15, 5)
MEMORY_TURNS = st.sidebar.slider("Conversation Memory Turns", 1, 6, 3)
SHOW_TRACE = st.sidebar.checkbox("Show Retrieval Trace", False)

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.chat_history = []
    st.rerun()

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
### 🧠 Pipeline Features
- ✅ Hybrid Retrieval (Dense + BM25)
- ✅ Cross-Encoder Reranking
- ✅ Multi-Agent Validation
- ✅ Query Routing
- ✅ Prompt Injection Guard
- ✅ Provenance Citations
- ✅ Chat Memory
"""
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------------------------
# LOAD RAG
# --------------------------------------------------
@st.cache_resource
def load_rag(top_k: int) -> RAGPipeline:
    return RAGPipeline(top_k=top_k)


rag = load_rag(TOP_K)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("# 📄 FinRAGX – Enterprise RAG System")
st.markdown(
    "Hybrid Retrieval · Multi-Agent Validation · Provenance Tracking · "
    "Query Routing · Guardrails"
)
st.markdown("---")

# --------------------------------------------------
# PDF UPLOAD
# --------------------------------------------------
st.markdown("## 📤 Upload Documents")

uploaded_files = st.file_uploader(
    "Upload PDF files",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    os.makedirs(DATA_DIR, exist_ok=True)

    for file in uploaded_files:
        with open(DATA_DIR / file.name, "wb") as f:
            f.write(file.getbuffer())

    st.success(f"Uploaded {len(uploaded_files)} file(s).")

    if st.button("🔄 Ingest Documents"):
        with st.spinner("Ingesting documents & building indexes..."):
            subprocess.run(
                [sys.executable, "-m", "scripts.ingest", "--dir", str(DATA_DIR)],
                cwd=str(ROOT_DIR),
            )
            st.cache_resource.clear()
            st.success("✅ Ingestion complete — FAISS + BM25 indexes rebuilt.")

st.markdown("---")

# --------------------------------------------------
# CHAT HISTORY DISPLAY
# --------------------------------------------------
st.markdown("## 💬 Conversation")

for turn in st.session_state.chat_history:
    # User message
    st.markdown(
        f"<div class='user-msg'><b>🧑 You:</b> {turn['question']}</div>",
        unsafe_allow_html=True,
    )

    # Assistant response
    result = turn.get("result", {})
    answer = result.get("answer", turn.get("answer", ""))

    if result.get("rejected"):
        st.markdown(
            f"<div class='assistant-msg'>⚠️ <b>Rejected:</b> "
            f"{result.get('reason', 'Unknown reason')}</div>",
            unsafe_allow_html=True,
        )
    else:
        # Confidence badge
        confidence = result.get("confidence", 0)
        if confidence >= 0.7:
            conf_class = "confidence-high"
        elif confidence >= 0.4:
            conf_class = "confidence-mid"
        else:
            conf_class = "confidence-low"

        intent = result.get("intent", "")
        latency = result.get("latency_ms", 0)

        meta_line = (
            f"<span class='{conf_class}'>Confidence: {confidence:.0%}</span>"
            f" · Intent: {intent}"
            f" · Latency: {latency:.0f}ms"
        )

        st.markdown(
            f"<div class='assistant-msg'>"
            f"<b>🤖 Assistant:</b><br>{answer}<br><br>"
            f"<small>{meta_line}</small>"
            f"</div>",
            unsafe_allow_html=True,
        )

        # Citations
        citations = result.get("citations", [])
        if citations and SHOW_TRACE:
            with st.expander(f"📎 {len(citations)} Citation(s)"):
                for c in citations:
                    st.markdown(
                        f"<div class='citation-box'>"
                        f"<b>{c.get('ref', '')}</b> {c.get('document', '')} "
                        f"(score: {c.get('score', 0):.4f})<br>"
                        f"<i>\"{c.get('excerpt', '')[:200]}...\"</i>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# --------------------------------------------------
# USER INPUT
# --------------------------------------------------
query = st.chat_input("Ask a question about your financial/compliance documents...")

if query:
    # Build memory context from recent turns
    memory_context = ""
    for turn in st.session_state.chat_history[-MEMORY_TURNS:]:
        prev_answer = turn.get("result", {}).get("answer", turn.get("answer", ""))
        memory_context += f"User: {turn['question']}\nAssistant: {prev_answer}\n"

    full_query = query
    if memory_context.strip():
        full_query = (
            f"Conversation so far:\n{memory_context}\n"
            f"Current question:\n{query}"
        )

    with st.spinner("🔍 Thinking..."):
        result = rag.run(full_query)

    # Save to memory with full structured result
    st.session_state.chat_history.append(
        {
            "question": query,
            "result": result,
        }
    )

    st.rerun()

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.markdown("---")
st.markdown(
    "<center>🚀 FinRAGX v2.0 — Hybrid RAG · Multi-Agent · Provenance</center>",
    unsafe_allow_html=True,
)
