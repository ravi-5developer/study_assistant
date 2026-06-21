# ============================================================
# app.py
# Phase 4: Web UI Framework - Streamlit Frontend
# ============================================================
# Drives user visibility through a server-side Streamlit
# interface panel containing file-drop configurations,
# canvas-based visualization rendering views, and
# state-retaining recall assessment panels.
# ============================================================

import streamlit as st
import time
import logging
import os
import sys
import re

# ── Ensure project root is on the Python path ──
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.ingestion import PDFIngestionEngine
from core.rag_store import RAGStore
from core.llm_engine import LLMEngine
from core.visualizer import FlowchartVisualizer
from prompts.templates import PromptTemplates
from telemetry.telemetry_manager import TelemetryManager

# ── Configure Logging ──
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger(__name__)

# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Mentora",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# CUSTOM CSS STYLING — Premium UI
# ============================================================
st.markdown("""
<style>
    /* ── Typography ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@600;700;800&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* ══════════════════════════════════════════
       ANIMATED GRADIENT HEADER
    ══════════════════════════════════════════ */
    @keyframes gradientShift {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    .main-header {
        background: linear-gradient(135deg, #667eea, #764ba2, #f093fb, #667eea);
        background-size: 300% 300%;
        animation: gradientShift 8s ease infinite;
        padding: 2.5rem 3rem;
        border-radius: 20px;
        margin-bottom: 2rem;
        box-shadow: 0 12px 40px rgba(102, 126, 234, 0.35);
        position: relative;
        overflow: hidden;
    }
    .main-header::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.08) 0%, transparent 70%);
        animation: gradientShift 12s ease infinite;
    }
    .main-header h1 {
        color: #ffffff;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.02em;
        text-shadow: 0 2px 10px rgba(0,0,0,0.15);
        position: relative;
    }
    .main-header p {
        color: rgba(255,255,255,0.9);
        font-size: 1.08rem;
        margin-top: 0.6rem;
        font-weight: 400;
        position: relative;
    }

    /* ── Subtitle Chip ── */
    .header-chips {
        display: flex; gap: 0.6rem; margin-top: 1rem; flex-wrap: wrap;
        position: relative;
    }
    .header-chip {
        background: rgba(255,255,255,0.18);
        backdrop-filter: blur(6px);
        color: #fff;
        padding: 0.32rem 0.9rem;
        border-radius: 50px;
        font-size: 0.78rem;
        font-weight: 500;
        border: 1px solid rgba(255,255,255,0.22);
    }

    /* ══════════════════════════════════════════
       PIPELINE PROGRESS STEPPER
    ══════════════════════════════════════════ */
    .pipeline-bar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0;
        margin: 1.5rem 0;
        padding: 0.8rem 1.2rem;
        background: rgba(102,126,234,0.06);
        border-radius: 14px;
        border: 1px solid rgba(102,126,234,0.10);
    }
    .pipe-step {
        display: flex;
        align-items: center;
        gap: 0.5rem;
        font-size: 0.82rem;
        font-weight: 500;
        color: #a0aec0;
        transition: all 0.3s ease;
    }
    .pipe-step.done {
        color: #38a169;
        font-weight: 600;
    }
    .pipe-step.done .pipe-icon {
        background: linear-gradient(135deg, #38a169, #48bb78);
        color: #fff;
        box-shadow: 0 2px 8px rgba(56,161,105,0.35);
    }
    .pipe-step .pipe-icon {
        width: 28px; height: 28px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 0.82rem;
        background: #e2e8f0;
        color: #a0aec0;
        transition: all 0.3s ease;
    }
    .pipe-connector {
        flex: 1;
        height: 2px;
        background: #e2e8f0;
        margin: 0 0.3rem;
        border-radius: 2px;
    }
    .pipe-connector.done {
        background: linear-gradient(90deg, #38a169, #48bb78);
    }

    /* ══════════════════════════════════════════
       FEATURE CARDS — Glassmorphism
    ══════════════════════════════════════════ */
    .feature-card {
        background: rgba(255,255,255,0.72);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid rgba(102,126,234,0.12);
        border-radius: 16px;
        padding: 2rem;
        margin-bottom: 1.2rem;
        transition: all 0.35s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 16px rgba(0,0,0,0.04);
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 12px 32px rgba(102,126,234,0.18);
        border-color: rgba(102,126,234,0.30);
    }
    .feature-card h3 {
        color: #2d3748;
        font-weight: 700;
        font-size: 1.15rem;
        margin-bottom: 0.5rem;
    }
    .feature-card p {
        color: #718096;
        font-size: 0.9rem;
        line-height: 1.55;
    }

    /* ══════════════════════════════════════════
       METRIC CARDS
    ══════════════════════════════════════════ */
    .metric-card {
        background: rgba(255,255,255,0.85);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(102,126,234,0.10);
        border-radius: 16px;
        padding: 1.5rem 1rem;
        text-align: center;
        transition: all 0.3s ease;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(102,126,234,0.12);
    }
    .metric-card h2 {
        background: linear-gradient(135deg, #667eea, #764ba2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2rem;
        font-weight: 800;
        margin: 0;
    }
    .metric-card p {
        color: #718096;
        font-size: 0.82rem;
        font-weight: 500;
        margin: 0.4rem 0 0 0;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }

    /* ══════════════════════════════════════════
       SIDEBAR
    ══════════════════════════════════════════ */
    .sidebar-brand {
        background: linear-gradient(160deg, rgba(102,126,234,0.15) 0%, rgba(118,75,162,0.20) 50%, rgba(240,147,251,0.10) 100%);
        border: 1px solid rgba(102,126,234,0.25);
        border-radius: 18px;
        padding: 1.8rem 1.2rem 1.5rem;
        margin-bottom: 1.4rem;
        text-align: center;
        position: relative;
        overflow: hidden;
        box-shadow: 0 4px 24px rgba(102,126,234,0.15), inset 0 1px 0 rgba(255,255,255,0.08);
    }
    .sidebar-brand::before {
        content: '';
        position: absolute;
        top: 0; left: -100%;
        width: 200%; height: 100%;
        background: linear-gradient(90deg, transparent 0%, rgba(255,255,255,0.05) 50%, transparent 100%);
        animation: sidebarShimmer 4s ease-in-out infinite;
    }
    @keyframes sidebarShimmer {
        0%   { left: -100%; }
        100% { left: 100%; }
    }
    .sidebar-brand-icon {
        width: 52px; height: 52px;
        border-radius: 16px;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 60%, #f093fb 100%);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 1.6rem;
        margin: 0 auto 0.9rem;
        box-shadow: 0 6px 20px rgba(102,126,234,0.40);
        position: relative;
    }
    .sidebar-brand h3 {
        font-family: 'Poppins', 'Inter', sans-serif;
        color: #ffffff;
        font-weight: 800;
        font-size: 1.5rem;
        margin: 0 0 0.35rem 0;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        background: linear-gradient(135deg, #ffffff 0%, #c4b5fd 50%, #f0abfc 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        position: relative;
    }
    .sidebar-brand p {
        color: rgba(255,255,255,0.60);
        font-size: 0.80rem;
        font-weight: 400;
        font-style: italic;
        letter-spacing: 0.04em;
        margin: 0;
        position: relative;
    }
    .sidebar-section {
        background: rgba(102,126,234,0.04);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 0.8rem;
        border: 1px solid rgba(102,126,234,0.08);
    }
    .sidebar-section h4 {
        font-size: 0.78rem;
        font-weight: 600;
        color: #667eea;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 0 0 0.6rem 0;
    }
    .sidebar-doc-name {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: #fff;
        padding: 0.6rem 1rem;
        border-radius: 10px;
        font-size: 0.85rem;
        font-weight: 500;
        margin-bottom: 0.8rem;
        word-break: break-all;
    }
    .sidebar-stat {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 0.45rem 0;
        border-bottom: 1px solid rgba(102,126,234,0.08);
    }
    .sidebar-stat:last-child { border-bottom: none; }
    .sidebar-stat-label {
        font-size: 0.82rem;
        color: #718096;
        font-weight: 500;
    }
    .sidebar-stat-value {
        font-size: 0.88rem;
        font-weight: 700;
        color: #2d3748;
    }
    .sidebar-badge-row {
        display: flex; gap: 0.5rem; margin-top: 0.8rem; flex-wrap: wrap;
    }
    .sidebar-badge {
        font-size: 0.70rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 50px;
        background: rgba(102,126,234,0.10);
        color: #667eea;
    }

    /* ══════════════════════════════════════════
       QUIZ — Question Cards
    ══════════════════════════════════════════ */
    .quiz-question-card {
        background: rgba(255,255,255,0.80);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(102,126,234,0.10);
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-bottom: 1.2rem;
        transition: all 0.3s ease;
    }
    .quiz-question-card:hover {
        border-color: rgba(102,126,234,0.25);
        box-shadow: 0 4px 16px rgba(102,126,234,0.08);
    }
    .quiz-q-header {
        display: flex;
        align-items: center;
        gap: 0.8rem;
        margin-bottom: 0.8rem;
    }
    .quiz-q-num {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: #fff;
        font-size: 0.82rem;
        font-weight: 700;
        width: 32px; height: 32px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        flex-shrink: 0;
    }
    .quiz-q-text {
        font-size: 1rem;
        font-weight: 600;
        color: #2d3748;
        line-height: 1.5;
    }

    /* ══════════════════════════════════════════
       Q&A — Chat Bubbles (fixed alignment)
    ══════════════════════════════════════════ */
    .qa-chat-container {
        display: flex;
        flex-direction: column;
        width: 100%;
    }
    .qa-entry {
        display: flex;
        flex-direction: column;
        width: 100%;
        margin-bottom: 1.5rem;
    }
    .qa-question-bubble {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: #fff;
        padding: 0.9rem 1.3rem;
        border-radius: 16px 16px 4px 16px;
        font-weight: 500;
        font-size: 0.95rem;
        margin-bottom: 0.8rem;
        max-width: 85%;
        margin-left: auto;
        word-wrap: break-word;
        box-sizing: border-box;
    }
    .qa-answer-bubble {
        background: rgba(102,126,234,0.06);
        border: 1px solid rgba(102,126,234,0.10);
        padding: 1rem 1.3rem;
        border-radius: 16px 16px 16px 4px;
        font-size: 0.92rem;
        color: #2d3748;
        line-height: 1.6;
        margin-bottom: 0.6rem;
        max-width: 90%;
        margin-right: auto;
        word-wrap: break-word;
        box-sizing: border-box;
    }
    .qa-sources {
        margin-bottom: 0.5rem;
    }

    /* ══════════════════════════════════════════
       FLOWCHART CONTAINER
    ══════════════════════════════════════════ */
    .flowchart-container {
        background: rgba(255,255,255,0.90);
        backdrop-filter: blur(12px);
        border: 1px solid rgba(102,126,234,0.10);
        border-radius: 16px;
        padding: 1.8rem;
        text-align: center;
        box-shadow: 0 4px 16px rgba(0,0,0,0.04);
    }

    /* ══════════════════════════════════════════
       TAB STYLING
    ══════════════════════════════════════════ */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background: rgba(102,126,234,0.04);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px;
        padding: 10px 22px;
        font-weight: 500;
        font-size: 0.88rem;
    }
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        font-weight: 600;
    }

    /* ══════════════════════════════════════════
       STATUS BADGES
    ══════════════════════════════════════════ */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        padding: 0.35rem 1rem;
        border-radius: 50px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .status-connected {
        background: linear-gradient(135deg, #d4edda, #c3e6cb);
        color: #155724;
        box-shadow: 0 2px 8px rgba(56,161,105,0.15);
    }
    .status-disconnected {
        background: linear-gradient(135deg, #f8d7da, #f5c6cb);
        color: #721c24;
        box-shadow: 0 2px 8px rgba(220,53,69,0.15);
    }

    /* ══════════════════════════════════════════
       UPLOAD ZONE
    ══════════════════════════════════════════ */
    .upload-zone {
        border: 2px dashed rgba(102,126,234,0.30);
        border-radius: 18px;
        padding: 2.5rem;
        text-align: center;
        background: rgba(102,126,234,0.03);
        transition: all 0.3s ease;
        margin: 1rem 0;
    }
    .upload-zone:hover {
        border-color: rgba(102,126,234,0.50);
        background: rgba(102,126,234,0.06);
    }
    .upload-zone-icon {
        font-size: 3rem;
        margin-bottom: 0.5rem;
    }
    .upload-zone p {
        color: #718096;
        font-size: 0.92rem;
    }

    /* ── Score Display ── */
    .score-display {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        padding: 1.8rem;
        border-radius: 16px;
        text-align: center;
        font-size: 2rem;
        font-weight: 800;
        box-shadow: 0 8px 28px rgba(102,126,234,0.35);
    }

    /* ── Section Titles ── */
    .section-title {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin-bottom: 0.3rem;
    }
    .section-title-icon {
        font-size: 1.6rem;
    }
    .section-title h2 {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2d3748;
        margin: 0;
    }
    .section-subtitle {
        color: #718096;
        font-size: 0.92rem;
        margin-bottom: 1.5rem;
    }

    /* ── Footer ── */
    .footer-text {
        text-align: center;
        font-size: 0.75rem;
        color: #a0aec0;
        padding: 1.5rem 0;
        border-top: 1px solid rgba(0,0,0,0.05);
        margin-top: 3rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# SESSION STATE INITIALIZATION
# ============================================================
def init_session_state():
    """Initialize all Streamlit session state variables."""
    defaults = {
        # ── Pipeline Components ──
        "ingestion_engine": None,
        "rag_store": None,
        "llm_engine": None,
        "visualizer": None,
        "telemetry": None,
        # ── Document State ──
        "document_loaded": False,
        "document_name": "",
        "document_chunks": [],
        "document_id": None,
        "num_pages": 0,
        # ── Feature Results ──
        "summary_notes": "",
        "flowchart_dot": "",
        "flowchart_image": None,
        "qa_history": [],
        "quiz_questions_raw": "",
        "quiz_questions": "",
        "parsed_questions": [],
        "answer_key": {},
        "user_answers": {},
        "quiz_submitted": False,
        "quiz_feedback": "",
        # ── UI State ──
        "active_tab": "upload",
        "processing": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def initialize_components():
    """Lazy-initialize all pipeline components."""
    if st.session_state.ingestion_engine is None:
        st.session_state.ingestion_engine = PDFIngestionEngine(
            chunk_size=500, chunk_overlap=50
        )
    if st.session_state.rag_store is None:
        st.session_state.rag_store = RAGStore(
            model_name="all-MiniLM-L6-v2",
            cache_dir="cache"
        )
    if st.session_state.llm_engine is None:
        st.session_state.llm_engine = LLMEngine(model_name="llama3.2:1b")
    if st.session_state.visualizer is None:
        st.session_state.visualizer = FlowchartVisualizer(output_dir="cache")
    if st.session_state.telemetry is None:
        st.session_state.telemetry = TelemetryManager()


# ============================================================
# SIDEBAR
# ============================================================
def render_sidebar():
    """Render the application sidebar with info and controls."""
    with st.sidebar:
        # ── Brand Header ──
        st.markdown("""
        <div class="sidebar-brand">
            <div class="sidebar-brand-icon">🎓</div>
            <h3>Mentora</h3>
            <p>Your Personal Study Buddy</p>
        </div>
        """, unsafe_allow_html=True)

        # ── System Status ──
        llm = st.session_state.llm_engine
        is_connected = llm and llm._check_connection()
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<h4>⚡ System Status</h4>', unsafe_allow_html=True)
        if is_connected:
            st.markdown(
                '<span class="status-badge status-connected">● Ollama Connected</span>',
                unsafe_allow_html=True
            )
            st.caption(f"Model: `{llm.model_name}`")
        else:
            st.markdown(
                '<span class="status-badge status-disconnected">● Disconnected</span>',
                unsafe_allow_html=True
            )
            st.caption("Run `ollama serve` then `ollama pull llama3.2:1b`")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Document Info ──
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<h4>📄 Document</h4>', unsafe_allow_html=True)
        if st.session_state.document_loaded:
            st.markdown(
                f'<div class="sidebar-doc-name">📎 {st.session_state.document_name}</div>',
                unsafe_allow_html=True
            )
            st.markdown(f"""
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">Pages</span>
                <span class="sidebar-stat-value">{st.session_state.num_pages}</span>
            </div>
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">Chunks</span>
                <span class="sidebar-stat-value">{len(st.session_state.document_chunks)}</span>
            </div>
            """, unsafe_allow_html=True)
            if st.button("🗑️ Clear Document", use_container_width=True):
                reset_document_state()
                st.rerun()
        else:
            st.caption("No document loaded. Upload a PDF to get started.")
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Study Progress ──
        st.markdown('<div class="sidebar-section">', unsafe_allow_html=True)
        st.markdown('<h4>📊 Study Progress</h4>', unsafe_allow_html=True)
        telemetry = st.session_state.telemetry
        if telemetry:
            total_docs = telemetry.get_total_documents()
            avg_score = telemetry.get_average_quiz_score()
            st.markdown(f"""
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">Documents Studied</span>
                <span class="sidebar-stat-value">{total_docs}</span>
            </div>
            <div class="sidebar-stat">
                <span class="sidebar-stat-label">Avg Quiz Score</span>
                <span class="sidebar-stat-value">{avg_score:.0f}%</span>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # ── Footer Badges ──
        st.markdown("""
        <div class="sidebar-badge-row">
            <span class="sidebar-badge">🔒 Offline</span>
            <span class="sidebar-badge">🦙 Llama 3.2</span>
            <span class="sidebar-badge">⚡ FAISS</span>
        </div>
        """, unsafe_allow_html=True)


def reset_document_state():
    """Reset all document-related session state."""
    st.session_state.document_loaded = False
    st.session_state.document_name = ""
    st.session_state.document_chunks = []
    st.session_state.document_id = None
    st.session_state.num_pages = 0
    st.session_state.summary_notes = ""
    st.session_state.flowchart_dot = ""
    st.session_state.flowchart_image = None
    st.session_state.qa_history = []
    st.session_state.quiz_questions_raw = ""
    st.session_state.quiz_questions = ""
    st.session_state.parsed_questions = []
    st.session_state.answer_key = {}
    st.session_state.user_answers = {}
    st.session_state.quiz_submitted = False
    st.session_state.quiz_feedback = ""
    if st.session_state.rag_store:
        st.session_state.rag_store.clear()


# ============================================================
# HEADER
# ============================================================
def render_header():
    """Render the main application header."""
    st.markdown("""
    <div class="main-header">
        <h1>🎓 Mentora</h1>
        <p>Transform your PDF textbooks into interactive learning roadmaps — 
        completely offline, completely private.</p>
        <div class="header-chips">
            <span class="header-chip">📄 PDF Parsing</span>
            <span class="header-chip">📝 Smart Notes</span>
            <span class="header-chip">🗺️ Study Roadmaps</span>
            <span class="header-chip">💬 Q&A</span>
            <span class="header-chip">📝 Quizzes</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# PHASE 1: PDF UPLOAD & INGESTION
# ============================================================
def render_upload_tab():
    """Render the PDF upload and processing interface."""
    st.markdown("""
    <div class="section-title">
        <span class="section-title-icon">📤</span>
        <h2>Upload Your Document</h2>
    </div>
    <p class="section-subtitle">Drop a PDF to start your study session. It will be parsed, chunked, and indexed locally for instant retrieval.</p>
    """, unsafe_allow_html=True)

    if not st.session_state.document_loaded:
        st.markdown("""
        <div class="upload-zone">
            <div class="upload-zone-icon">📄</div>
            <p>Drag & drop your PDF below, or click Browse Files</p>
        </div>
        """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload any PDF textbook, research paper, or study material.",
        key="pdf_uploader",
        label_visibility="collapsed"
    )

    if uploaded_file is not None and not st.session_state.document_loaded:
        if st.button("🚀 Process Document", type="primary", use_container_width=True):
            process_document(uploaded_file)

    if st.session_state.document_loaded:
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.markdown("""
            <div class="metric-card">
                <h2>{}</h2>
                <p>Pages Extracted</p>
            </div>
            """.format(st.session_state.num_pages), unsafe_allow_html=True)
        with col2:
            st.markdown("""
            <div class="metric-card">
                <h2>{}</h2>
                <p>Text Chunks</p>
            </div>
            """.format(len(st.session_state.document_chunks)), unsafe_allow_html=True)
        with col3:
            st.markdown("""
            <div class="metric-card">
                <h2>✅</h2>
                <p>Ready to Study</p>
            </div>
            """, unsafe_allow_html=True)

        st.success(f"**{st.session_state.document_name}** is processed and indexed. "
                   f"Navigate to the tabs above to start studying!")


def process_document(uploaded_file):
    """Process the uploaded PDF through Phase 1 & 2 pipeline."""
    start_time = time.time()
    progress_bar = st.progress(0, text="Starting document processing...")

    try:
        # ── Phase 1: Ingestion & Parsing ──
        progress_bar.progress(10, text="📖 Extracting text from PDF...")
        engine = st.session_state.ingestion_engine
        pdf_bytes = uploaded_file.read()

        progress_bar.progress(30, text="✂️ Chunking text into context blocks...")
        chunks = engine.process_pdf(pdf_bytes)

        if not chunks:
            st.error("❌ No text could be extracted from this PDF. "
                     "The document may be image-only or corrupted.")
            return

        # ── Count unique pages ──
        unique_pages = set(c["page_num"] for c in chunks)
        st.session_state.num_pages = len(unique_pages)

        # ── Phase 2: RAG Store Indexing ──
        progress_bar.progress(60, text="🔢 Computing vector embeddings...")
        rag = st.session_state.rag_store
        rag.clear()
        rag.add_documents(chunks)

        progress_bar.progress(85, text="💾 Saving index to disk cache...")
        rag.save_index(filename=uploaded_file.name.replace(".pdf", ""))

        # ── Update Session State ──
        st.session_state.document_loaded = True
        st.session_state.document_name = uploaded_file.name
        st.session_state.document_chunks = chunks

        # ── Phase 5: Telemetry Logging ──
        processing_time = (time.time() - start_time) * 1000
        doc_id = st.session_state.telemetry.log_document_upload(
            filename=uploaded_file.name,
            file_size_bytes=len(pdf_bytes),
            num_pages=st.session_state.num_pages,
            num_chunks=len(chunks),
            processing_time_ms=processing_time
        )
        st.session_state.document_id = doc_id

        progress_bar.progress(100, text="✅ Document processed successfully!")
        time.sleep(0.5)
        progress_bar.empty()

        logger.info(f"Document processed: {uploaded_file.name} → "
                    f"{len(chunks)} chunks in {processing_time:.0f}ms")
        st.rerun()

    except Exception as e:
        progress_bar.empty()
        st.error(f"❌ Error processing document: {str(e)}")
        logger.error(f"Document processing error: {e}", exc_info=True)


# ============================================================
# FEATURE 1: SUMMARY NOTES & FLOWCHARTS
# ============================================================
def render_summary_tab():
    """Render the Summary Notes & Flowchart generation interface."""
    if not st.session_state.document_loaded:
        st.warning("⚠️ Please upload a PDF document first.")
        return

    st.markdown("""
    <div class="section-title">
        <span class="section-title-icon">📝</span>
        <h2>Summary Notes & Study Roadmap</h2>
    </div>
    <p class="section-subtitle">Generate comprehensive study notes and a visual learning roadmap from your document.</p>
    """, unsafe_allow_html=True)

    col_notes, col_flow = st.columns(2)

    with col_notes:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("#### 📋 Summary Notes")
        st.caption("AI-powered notes covering every topic in your PDF")
        if st.button("✨ Generate Summary Notes", type="primary",
                      use_container_width=True, key="btn_summary"):
            generate_summary_notes()
        st.markdown('</div>', unsafe_allow_html=True)

        if st.session_state.summary_notes:
            st.markdown("---")
            st.markdown(st.session_state.summary_notes)

    with col_flow:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        st.markdown("#### 🗺️ Study Roadmap")
        st.caption("Visual learning path: what to study and in what order")
        if st.button("✨ Generate Roadmap", type="primary",
                      use_container_width=True, key="btn_flowchart"):
            generate_flowchart()
        st.markdown('</div>', unsafe_allow_html=True)

        if st.session_state.flowchart_image:
            st.markdown("---")
            st.markdown('<div class="flowchart-container">', unsafe_allow_html=True)
            st.image(st.session_state.flowchart_image, caption="📍 Study Roadmap",
                     use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            st.download_button(
                label="📥 Download Roadmap",
                data=st.session_state.flowchart_image,
                file_name="study_roadmap.png",
                mime="image/png",
                use_container_width=True
            )


def generate_summary_notes():
    """Generate summary notes from chunks spread across the entire document.
    
    Samples chunks evenly from start to end so ALL topics are represented,
    then makes a single LLM call for fast generation.
    """
    start_time = time.time()

    with st.spinner("🤖 Generating summary notes..."):
        try:
            all_chunks = st.session_state.document_chunks
            llm = st.session_state.llm_engine
            
            # ── Sample chunks spread across the entire PDF ──
            # Take up to 25 chunks, evenly spaced, to cover all topics
            max_chunks = 25
            if len(all_chunks) > max_chunks:
                step = len(all_chunks) / max_chunks
                selected = [all_chunks[int(i * step)] for i in range(max_chunks)]
            else:
                selected = all_chunks
            
            context = "\n\n".join([c["text"] for c in selected])

            # ── Single LLM call ──
            system_prompt, user_prompt = PromptTemplates.get_summary_prompt(context)
            response = llm.generate(prompt=user_prompt, system_prompt=system_prompt)
            
            st.session_state.summary_notes = response

            # ── Telemetry ──
            elapsed = (time.time() - start_time) * 1000
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="summary_notes",
                response_time_ms=elapsed,
                success=True
            )
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error generating summary: {str(e)}")
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="summary_notes",
                response_time_ms=(time.time() - start_time) * 1000,
                success=False,
                error_message=str(e)
            )


def generate_flowchart():
    """Generate a Graphviz DOT study roadmap flowchart."""
    start_time = time.time()

    with st.spinner("🤖 Generating study roadmap flowchart..."):
        try:
            # ── Use more chunks for better topic coverage ──
            all_chunks = st.session_state.document_chunks
            # Take chunks spread across the document for full coverage
            if len(all_chunks) > 20:
                step = max(1, len(all_chunks) // 20)
                selected = all_chunks[::step][:20]
            else:
                selected = all_chunks
            context = "\n\n".join([c["text"] for c in selected])

            # ── Get prompt templates ──
            system_prompt, user_prompt = PromptTemplates.get_flowchart_prompt(context)

            # ── Generate DOT via LLM ──
            llm = st.session_state.llm_engine
            response = llm.generate(prompt=user_prompt, system_prompt=system_prompt)

            # ── Extract and sanitize DOT code ──
            dot_code = llm._extract_dot_code(response)
            visualizer = st.session_state.visualizer
            dot_code = visualizer.sanitize_dot_source(dot_code)

            # ── Validate DOT syntax ──
            is_valid, error_msg = visualizer.validate_dot_syntax(dot_code)
            if not is_valid:
                logger.warning(f"Invalid DOT from LLM: {error_msg}. Using fallback.")
                dot_code = visualizer.create_default_flowchart(
                    title=st.session_state.document_name
                )

            # ── Render to PNG ──
            png_bytes = visualizer.render_dot_to_png(dot_code, filename="flowchart")
            if png_bytes:
                st.session_state.flowchart_dot = dot_code
                st.session_state.flowchart_image = png_bytes

            # ── Telemetry ──
            elapsed = (time.time() - start_time) * 1000
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="flowchart",
                response_time_ms=elapsed,
                success=True
            )
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error generating flowchart: {str(e)}")
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="flowchart",
                response_time_ms=(time.time() - start_time) * 1000,
                success=False,
                error_message=str(e)
            )


# ============================================================
# FEATURE 2: CONTEXTUAL Q&A
# ============================================================
def render_qa_tab():
    """Render the Contextual Q&A interface with RAG retrieval."""
    if not st.session_state.document_loaded:
        st.warning("⚠️ Please upload a PDF document first.")
        return

    st.markdown("""
    <div class="section-title">
        <span class="section-title-icon">💬</span>
        <h2>Contextual Q&A</h2>
    </div>
    <p class="section-subtitle">Ask any question about your document. Answers are grounded in the actual content using retrieval-augmented generation.</p>
    """, unsafe_allow_html=True)

    # ── Question Input ──
    question = st.text_input(
        "Ask a question about your document:",
        placeholder="e.g., What are the main topics covered in this chapter?",
        key="qa_input"
    )

    if st.button("🔍 Get Answer", type="primary",
                  disabled=not question, key="btn_qa"):
        answer_question(question)

    # ── Chat History ──
    if st.session_state.qa_history:
        st.markdown("---")
        # Build all Q&A entries as a single HTML block for stable alignment
        chat_html = '<div class="qa-chat-container">'
        for entry in reversed(st.session_state.qa_history):
            source_chips = " ".join([
                f'<span class="sidebar-badge">📄 Page {s["page_num"]}</span>'
                for s in entry["sources"]
            ])
            chat_html += (
                f'<div class="qa-entry">'
                f'<div class="qa-question-bubble">❓ {entry["question"]}</div>'
                f'<div class="qa-answer-bubble">{entry["answer"]}</div>'
                f'<div class="qa-sources"><div class="sidebar-badge-row">{source_chips}</div></div>'
                f'</div>'
            )
        chat_html += '</div>'
        st.markdown(chat_html, unsafe_allow_html=True)


def answer_question(question: str):
    """Answer a question using RAG retrieval + LLM generation."""
    start_time = time.time()

    with st.spinner("🔍 Searching document and generating answer..."):
        try:
            # ── RAG Retrieval (Phase 2) ──
            rag = st.session_state.rag_store
            results = rag.search(query=question, top_k=5)

            if not results:
                st.warning("No relevant context found in the document for this question.")
                return

            # ── Build context from retrieved chunks ──
            context = "\n\n".join([
                f"[Page {r['page_num']}]: {r['text']}" for r in results
            ])

            # ── Get prompt templates ──
            system_prompt, user_prompt = PromptTemplates.get_qa_prompt(question, context)

            # ── Generate answer via LLM (Phase 3) ──
            llm = st.session_state.llm_engine
            answer = llm.generate(prompt=user_prompt, system_prompt=system_prompt)

            # ── Store in history ──
            st.session_state.qa_history.append({
                "question": question,
                "answer": answer,
                "sources": results
            })

            # ── Telemetry ──
            elapsed = (time.time() - start_time) * 1000
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="qa",
                response_time_ms=elapsed,
                success=True
            )
            st.session_state.telemetry.log_qa_session(
                document_id=st.session_state.document_id,
                question=question,
                answer_length=len(answer)
            )
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error generating answer: {str(e)}")
            logger.error(f"Q&A error: {e}", exc_info=True)


# ============================================================
# FEATURE 3: REVISION QUIZ & FEEDBACK
# ============================================================

def parse_quiz_questions(quiz_text: str) -> list[dict]:
    """Parse LLM quiz output into structured question dicts.
    
    Each dict has:
        - 'number': int
        - 'question': str
        - 'options': dict like {'a': 'text', 'b': 'text', 'c': 'text', 'd': 'text'}
    """
    questions = []
    # Split by question numbers (1., 2., etc.)
    parts = re.split(r'\n\s*(?=\d+[\.\)]\s)', quiz_text.strip())
    
    for part in parts:
        part = part.strip()
        if not part:
            continue
        
        # Extract question number and text
        q_match = re.match(r'(\d+)[\.\)]\s*(.*)', part, re.DOTALL)
        if not q_match:
            continue
        
        q_num = int(q_match.group(1))
        q_body = q_match.group(2).strip()
        
        # Extract options (a/b/c/d)
        options = {}
        # Try to find options in various formats
        option_pattern = r'(?:^|\n)\s*([a-d])[\.\)\:]\s*(.*?)(?=(?:\n\s*[a-d][\.\)\:])|$)'
        opt_matches = re.findall(option_pattern, q_body, re.DOTALL | re.IGNORECASE)
        
        if opt_matches:
            for letter, text in opt_matches:
                options[letter.lower()] = text.strip()
        
        # Get question text (before the first option)
        q_text = re.split(r'\n\s*[a-dA-D][\.\)\:]', q_body)[0].strip()
        
        # Remove any "Answer:" lines that might have leaked through
        q_text = re.sub(r'\n*\s*Answer\s*:.*$', '', q_text, flags=re.IGNORECASE).strip()
        
        if q_text and len(options) >= 2:
            questions.append({
                'number': q_num,
                'question': q_text,
                'options': options
            })
    
    return questions


def clean_quiz_output(quiz_text: str) -> str:
    """Remove any answer keys or solutions the LLM might have generated."""
    # Remove everything after "Answer Key", "Answers:", "Solutions:" etc.
    patterns = [
        r'\n\s*#{1,3}\s*Answer\s*Key.*$',
        r'\n\s*Answer\s*Key\s*:?.*$',
        r'\n\s*#{1,3}\s*Answers\s*:?.*$',
        r'\n\s*#{1,3}\s*Solutions?\s*:?.*$',
        r'\n\s*Correct\s*Answers?\s*:?.*$',
    ]
    cleaned = quiz_text
    for pattern in patterns:
        cleaned = re.sub(pattern, '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    
    # Remove inline "Answer: X" lines
    cleaned = re.sub(r'\n\s*Answer\s*:\s*[a-dA-D]?\)?.*', '', cleaned, flags=re.IGNORECASE)
    
    return cleaned.strip()


def render_quiz_tab():
    """Render the Revision Quiz & Feedback interface with interactive MCQ."""
    if not st.session_state.document_loaded:
        st.warning("⚠️ Please upload a PDF document first.")
        return

    st.markdown("""
    <div class="section-title">
        <span class="section-title-icon">📝</span>
        <h2>Revision Quiz</h2>
    </div>
    <p class="section-subtitle">Test your understanding with auto-generated MCQ questions. Select your answer for each, then submit for instant feedback.</p>
    """, unsafe_allow_html=True)

    # ── Quiz Generation ──
    if not st.session_state.parsed_questions:
        st.markdown('<div class="feature-card">', unsafe_allow_html=True)
        col1, col2 = st.columns([3, 1])
        with col1:
            num_questions = st.slider("Number of questions", 3, 10, 5, key="quiz_num")
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            if st.button("🎯 Generate Quiz", type="primary",
                          use_container_width=True, key="btn_quiz"):
                generate_quiz(num_questions)
        st.markdown('</div>', unsafe_allow_html=True)
    else:
        # ── Display Quiz with Interactive Radio Buttons ──
        if not st.session_state.quiz_submitted:
            total_q = len(st.session_state.parsed_questions)
            answered = len(st.session_state.user_answers)
            st.markdown(
                f"<p style='color:#718096; font-size:0.88rem; margin-bottom:1rem;'>"
                f"📋 <b>{total_q} questions</b> generated &nbsp;•&nbsp; "
                f"✏️ <b>{answered}/{total_q}</b> answered</p>",
                unsafe_allow_html=True
            )
            
            for q in st.session_state.parsed_questions:
                st.markdown(
                    f'<div class="quiz-question-card">'
                    f'<div class="quiz-q-header">'
                    f'<span class="quiz-q-num">{q["number"]}</span>'
                    f'<span class="quiz-q-text">{q["question"]}</span>'
                    f'</div></div>',
                    unsafe_allow_html=True
                )
                
                if q['options']:
                    option_labels = []
                    for letter in sorted(q['options'].keys()):
                        option_labels.append(f"{letter}) {q['options'][letter]}")
                    
                    selected = st.radio(
                        f"Select your answer for Q{q['number']}:",
                        options=option_labels,
                        key=f"quiz_q_{q['number']}",
                        index=None,
                        label_visibility="collapsed"
                    )
                    
                    if selected:
                        selected_letter = selected[0]
                        st.session_state.user_answers[q['number']] = selected_letter
                
                st.markdown("<div style='margin-bottom:0.5rem;'></div>", unsafe_allow_html=True)
            
            # ── Submit & New Quiz buttons ──
            col1, col2 = st.columns(2)
            with col1:
                all_answered = len(st.session_state.user_answers) == len(st.session_state.parsed_questions)
                if st.button("📤 Submit Answers", type="primary",
                              use_container_width=True, key="btn_submit_quiz"):
                    if st.session_state.user_answers:
                        grade_quiz_interactive()
                    else:
                        st.warning("⚠️ Please select an answer for at least one question.")
                
                if not all_answered and st.session_state.user_answers:
                    st.caption(f"✏️ Answered {len(st.session_state.user_answers)} of "
                              f"{len(st.session_state.parsed_questions)} questions")
            with col2:
                if st.button("🔄 New Quiz", use_container_width=True, key="btn_new_quiz"):
                    reset_quiz_state()
                    st.rerun()

        # ── Display Feedback After Submission ──
        if st.session_state.quiz_submitted and st.session_state.quiz_feedback:
            st.markdown("---")
            st.markdown("### 📊 Your Results & Feedback")
            st.markdown(st.session_state.quiz_feedback)

            if st.button("🔄 Take Another Quiz", type="primary",
                          use_container_width=True, key="btn_retake"):
                reset_quiz_state()
                st.rerun()


def reset_quiz_state():
    """Reset all quiz-related session state."""
    st.session_state.quiz_questions_raw = ""
    st.session_state.quiz_questions = ""
    st.session_state.parsed_questions = []
    st.session_state.answer_key = {}
    st.session_state.user_answers = {}
    st.session_state.quiz_submitted = False
    st.session_state.quiz_feedback = ""


def generate_quiz(num_questions: int):
    """Generate quiz questions (without answers) from document content."""
    start_time = time.time()

    with st.spinner("🤖 Generating quiz questions..."):
        try:
            # ── Gather context from across the whole document ──
            all_chunks = st.session_state.document_chunks
            if len(all_chunks) > 20:
                step = max(1, len(all_chunks) // 20)
                selected = all_chunks[::step][:20]
            else:
                selected = all_chunks
            context = "\n\n".join([c["text"] for c in selected])

            # ── Get prompt templates (questions only, no answers) ──
            system_prompt, user_prompt = PromptTemplates.get_quiz_prompt(
                context, num_questions
            )

            # ── Generate via LLM ──
            llm = st.session_state.llm_engine
            quiz_raw = llm.generate(prompt=user_prompt, system_prompt=system_prompt)

            # ── Clean: remove any answer key the LLM might have included ──
            quiz_clean = clean_quiz_output(quiz_raw)
            
            # ── Parse into structured questions ──
            parsed = parse_quiz_questions(quiz_clean)
            
            if not parsed:
                st.error("❌ Could not parse quiz questions. Please try again.")
                return
            
            st.session_state.quiz_questions_raw = quiz_raw
            st.session_state.quiz_questions = quiz_clean
            st.session_state.parsed_questions = parsed
            st.session_state.user_answers = {}
            
            # ── Generate answer key internally (hidden from user) ──
            try:
                ak_system, ak_user = PromptTemplates.get_answer_key_prompt(
                    quiz_clean, context
                )
                answer_key_raw = llm.generate(prompt=ak_user, system_prompt=ak_system)
                # Parse answer key: "1. b\n2. c\n..."
                ak = {}
                for line in answer_key_raw.strip().split("\n"):
                    m = re.match(r'(\d+)[\.\)]\s*([a-dA-D])', line.strip())
                    if m:
                        ak[int(m.group(1))] = m.group(2).lower()
                st.session_state.answer_key = ak
            except Exception:
                st.session_state.answer_key = {}

            # ── Telemetry ──
            elapsed = (time.time() - start_time) * 1000
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="quiz_generation",
                response_time_ms=elapsed,
                success=True
            )
            st.rerun()

        except Exception as e:
            st.error(f"❌ Error generating quiz: {str(e)}")


def grade_quiz_interactive():
    """Grade quiz answers from interactive radio buttons."""
    start_time = time.time()

    with st.spinner("🤖 Grading your answers..."):
        try:
            # ── Build answer string from user selections ──
            user_answers = st.session_state.user_answers
            parsed_qs = st.session_state.parsed_questions
            answer_key = st.session_state.answer_key
            
            # Format user answers for the LLM grader
            answers_text = ""
            for q in parsed_qs:
                user_choice = user_answers.get(q['number'], 'not answered')
                if user_choice != 'not answered' and user_choice in q['options']:
                    answers_text += f"{q['number']}. {user_choice}) {q['options'][user_choice]}\n"
                else:
                    answers_text += f"{q['number']}. Not answered\n"
            
            # Format answer key for grader
            ak_text = ""
            for q in parsed_qs:
                correct = answer_key.get(q['number'], '?')
                if correct in q['options']:
                    ak_text += f"{q['number']}. {correct}) {q['options'][correct]}\n"
                else:
                    ak_text += f"{q['number']}. {correct}\n"

            # ── Gather context ──
            all_chunks = st.session_state.document_chunks
            if len(all_chunks) > 20:
                step = max(1, len(all_chunks) // 20)
                selected = all_chunks[::step][:20]
            else:
                selected = all_chunks
            context = "\n\n".join([c["text"] for c in selected])

            # ── Get grading prompt ──
            system_prompt, user_prompt = PromptTemplates.get_grading_prompt(
                questions=st.session_state.quiz_questions,
                answers=answers_text,
                context=context,
                answer_key=ak_text
            )

            # ── Generate via LLM ──
            llm = st.session_state.llm_engine
            feedback = llm.generate(prompt=user_prompt, system_prompt=system_prompt)

            st.session_state.quiz_feedback = feedback
            st.session_state.quiz_submitted = True

            # ── Telemetry ──
            elapsed = (time.time() - start_time) * 1000
            st.session_state.telemetry.log_feature_usage(
                document_id=st.session_state.document_id,
                feature_name="quiz_grading",
                response_time_ms=elapsed,
                success=True
            )

            # ── Try to extract score for telemetry ──
            try:
                score_match = re.search(r'(\d+)\s*%', feedback)
                if score_match:
                    score = float(score_match.group(1))
                    st.session_state.telemetry.log_quiz_result(
                        document_id=st.session_state.document_id,
                        num_questions=len(parsed_qs),
                        score_percent=score,
                        weak_areas=""
                    )
            except Exception:
                pass

            st.rerun()

        except Exception as e:
            st.error(f"❌ Error grading quiz: {str(e)}")


# ============================================================
# MAIN APPLICATION LAYOUT
# ============================================================
def main():
    """Main application entry point."""
    # ── Initialize ──
    init_session_state()
    initialize_components()

    # ── Render Layout ──
    render_sidebar()
    render_header()

    # ── Pipeline Progress Indicator ──
    if st.session_state.document_loaded:
        steps = [
            ("PDF Uploaded", True),
            ("Summary & Roadmap", bool(st.session_state.summary_notes)),
            ("Q&A", bool(st.session_state.qa_history)),
            ("Quiz Complete", st.session_state.quiz_submitted),
        ]
        step_icons = ["📄", "📝", "💬", "🎯"]
        html_parts = []
        for i, ((label, done), icon) in enumerate(zip(steps, step_icons)):
            cls = "pipe-step done" if done else "pipe-step"
            icon_cls = "pipe-icon"
            checkmark = "✓" if done else str(i + 1)
            html_parts.append(
                f'<div class="{cls}">'
                f'<span class="{icon_cls}">{checkmark}</span>'
                f'{label}</div>'
            )
            if i < len(steps) - 1:
                conn_cls = "pipe-connector done" if done else "pipe-connector"
                html_parts.append(f'<div class="{conn_cls}"></div>')
        st.markdown(
            f'<div class="pipeline-bar">{" ".join(html_parts)}</div>',
            unsafe_allow_html=True
        )

    # ── Main Tabs ──
    tab_upload, tab_summary, tab_qa, tab_quiz = st.tabs([
        "📤 Upload",
        "📝 Notes & Roadmap",
        "💬 Q&A",
        "🎯 Quiz"
    ])

    with tab_upload:
        render_upload_tab()

    with tab_summary:
        render_summary_tab()

    with tab_qa:
        render_qa_tab()

    with tab_quiz:
        render_quiz_tab()

    # ── Footer ──   
    st.markdown(
        '<div class="footer-text">'
        '🎓 Mentora &nbsp;•&nbsp; Powered by Llama 3.2 &nbsp;•&nbsp; '
        '100% Offline &nbsp;•&nbsp; Your Data Stays Private'
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# RUN APPLICATION
# ============================================================
if __name__ == "__main__":
    main()
