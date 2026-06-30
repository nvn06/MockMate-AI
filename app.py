import streamlit as st
import random
import re
import os
import time
import sys

# Import local processing modules
import pdf_processor
import chunking
import topic_detector
import summary_generator
import vector_store
import retrieval
import question_generator
from evaluation import evaluate_answer, parse_eval_response
from utils import get_logger

# Configure logger
logger = get_logger("MockMate.app")

st.set_page_config(
    page_title="MockMate AI - Advanced Mock Interview Platform",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────
#               CUSTOM CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&family=Lora:wght@600;700&display=swap');

:root {
    --bg:         #f8fafc;
    --white:      #ffffff;
    --border:     #e2e8f0;
    --accent:     #3b82f6;
    --accent-lt:  #eff6ff;
    --success:    #10b981;
    --success-lt: #ecfdf5;
    --warning:    #f59e0b;
    --warning-lt: #fffbeb;
    --danger:     #ef4444;
    --danger-lt:  #fef2f2;
    --text:       #0f172a;
    --text-2:     #475569;
    --muted:      #94a3b8;
    --shadow-sm:  0 1px 2px rgba(0,0,0,0.05);
    --shadow:     0 4px 6px -1px rgba(0,0,0,0.1), 0 2px 4px -2px rgba(0,0,0,0.1);
    --r:          12px;
    --r-sm:       8px;
}

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    background-color: var(--bg);
    color: var(--text);
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 1.5rem 2rem 4rem; max-width: 1000px; margin: auto; }
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg); }
::-webkit-scrollbar-thumb { background: var(--border); border-radius: 99px; }

/* ────── SIDEBAR ────── */
[data-testid="stSidebar"] {
    background: var(--white) !important;
    border-right: 1px solid var(--border) !important;
    min-width: 280px !important;
    max-width: 280px !important;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

.sb-logo {
    font-family: 'Lora', serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--accent);
    padding-bottom: 1rem;
    margin-bottom: 1.2rem;
    border-bottom: 1px solid var(--border);
}

.sb-label {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
    margin: 1.2rem 0 0.5rem;
}

.stat-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 0.55rem 0.75rem;
    background: #f8fafc;
    border: 1px solid var(--border);
    border-radius: var(--r-sm);
    margin-bottom: 0.4rem;
}
.stat-row .sl { font-size: 0.78rem; color: var(--text-2); }
.stat-row .sv { font-family: 'Lora', serif; font-size: 0.92rem; font-weight: 700; color: var(--text); }
.sv.blue  { color: var(--accent);  }
.sv.green { color: var(--success); }

.diff-pill {
    display: inline-block;
    padding: 0.2rem 0.6rem;
    border-radius: 99px;
    font-size: 0.7rem;
    font-weight: 600;
    margin-top: 0.35rem;
}
.dp-beginner     { background: var(--success-lt); color: var(--success); }
.dp-intermediate { background: var(--warning-lt); color: var(--warning); }
.dp-advanced     { background: var(--danger-lt);  color: var(--danger);  }

/* ────── CARD METRICS ────── */
.metric-card {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 1.2rem;
    text-align: center;
    box-shadow: var(--shadow-sm);
}
.metric-val {
    font-family: 'Lora', serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--accent);
}
.metric-lbl {
    font-size: 0.72rem;
    font-weight: 600;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 0.2rem;
}

/* ────── PAGE HEADER ────── */
.page-header {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: var(--r);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 1rem;
    box-shadow: var(--shadow-sm);
}
.ph-icon  { font-size: 2.2rem; flex-shrink: 0; }
.ph-title {
    font-family: 'Lora', serif;
    font-size: 1.5rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 0.1rem;
}
.ph-sub   { font-size: 0.84rem; color: var(--muted); margin: 0; }

/* ────── UPLOAD ZONE ────── */
.upload-box {
    background: var(--white);
    border: 2px dashed var(--border);
    border-radius: var(--r);
    padding: 2.2rem 1.8rem;
    text-align: center;
    margin-bottom: 1rem;
    transition: border-color 0.2s;
}
.upload-box:hover { border-color: var(--accent); }
.upload-box .ub-icon { font-size: 2rem; margin-bottom: 0.5rem; }
.upload-box h3 {
    font-family: 'Lora', serif;
    font-size: 1rem;
    font-weight: 700;
    color: var(--text);
    margin: 0 0 0.2rem;
}
.upload-box p { font-size: 0.8rem; color: var(--muted); margin: 0; }

/* ────── QUESTION CARD ────── */
.q-card {
    background: var(--white);
    border: 1px solid var(--border);
    border-left: 4px solid var(--accent);
    border-radius: var(--r);
    padding: 1.4rem 1.6rem;
    margin-bottom: 1.2rem;
    box-shadow: var(--shadow-sm);
}
.q-meta {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--accent);
    margin-bottom: 0.5rem;
}
.tag {
    background: var(--accent-lt);
    color: var(--accent);
    border-radius: 99px;
    font-size: 0.64rem;
    font-weight: 700;
    padding: 0.15rem 0.5rem;
}
.q-text {
    font-family: 'Lora', serif;
    font-size: 1.05rem;
    font-weight: 600;
    color: var(--text);
    line-height: 1.55;
    margin: 0;
}

/* ────── STYLING BUTTONS ────── */
.stButton > button {
    background: var(--accent) !important;
    color: #fff !important;
    border: none !important;
    border-radius: var(--r-sm) !important;
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.2rem !important;
    box-shadow: 0 2px 6px rgba(59,130,246,0.18) !important;
    transition: opacity 0.15s !important;
}
.stButton > button:hover { opacity: 0.9 !important; }
.btn-danger > div > button {
    background: transparent !important;
    color: var(--danger) !important;
    border: 1px solid #fca5a5 !important;
    box-shadow: none !important;
}
.btn-danger > div > button:hover { background: var(--danger-lt) !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#         1 & 2. SESSION STATE
# ─────────────────────────────────────────
# Ensure they are initialized ONLY ONCE. Never overwrite existing values during reruns.
state_defaults = {
    "uploaded_document": None,
    "detected_topic": None,
    "interview_started": False,
    "current_question": 0,
    "current_context": None,
    "retrieved_chunks": [],
    "user_answer": "",
    "evaluation_result": None,
    "score": 0,
    "total_score": 0,
    "questions_answered": 0,
    "interview_history": [],
    "chat_history": [],
    "current_difficulty": "Medium",
    "questions": [],
    "questions_metadata": [],
    "active_doc_name": None,
    "processed_hashes": set(),
    "indexed": False,
    "indexing_metrics": None,
    "active_doc_summary": None
}

for key, val in state_defaults.items():
    if key not in st.session_state:
        st.session_state[key] = val

def render_feedback_html(fb_raw, title):
    """Parse JSON evaluation response and render a premium styled feedback card."""
    parsed = parse_eval_response(fb_raw)
    
    score = parsed.get("score", 0)
    tech = parsed.get("technical_accuracy", "N/A")
    comm = parsed.get("communication", "N/A")
    strengths = parsed.get("strengths", [])
    weaknesses = parsed.get("weaknesses", [])
    suggestions = parsed.get("suggestions", [])
    
    score_icon = "✓" if score >= 8 else "~" if score >= 5 else "✗"
    
    strengths_html = "".join([f"<li>{s}</li>" for s in strengths]) if strengths else "<li>No specific strengths noted.</li>"
    weaknesses_html = "".join([f"<li>{w}</li>" for w in weaknesses]) if weaknesses else "<li>No specific weaknesses noted.</li>"
    suggestions_html = "".join([f"<li>{s}</li>" for s in suggestions]) if suggestions else "<li>No specific suggestions noted.</li>"
    
    html = f"""
    <div style="margin-top: 1.1rem; border-left: 4px solid var(--accent); background-color: #f8fafc; border: 1px solid var(--border); border-radius: var(--r); padding: 1.2rem; box-shadow: var(--shadow-sm);">
        <div style="font-size: 0.85rem; font-weight: 700; border-bottom: 1px solid var(--border); padding-bottom: 0.5rem; margin-bottom: 0.8rem; text-transform: uppercase; color: var(--accent);">📋 {title}</div>
        
        <div style="margin-bottom: 0.8rem;">
            <span class="diff-pill dp-advanced" style="background-color: var(--accent-lt); color: var(--accent); margin-right: 10px;">Technical Accuracy</span>
            <span style="font-size: 0.88rem; color: var(--text-2);">{tech}</span>
        </div>
        
        <div style="margin-bottom: 1rem;">
            <span class="diff-pill dp-beginner" style="background-color: var(--success-lt); color: var(--success); margin-right: 10px;">Communication</span>
            <span style="font-size: 0.88rem; color: var(--text-2);">{comm}</span>
        </div>
        
        <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 15px; margin-bottom: 1rem;">
            <div style="background: white; border: 1px solid var(--border); border-radius: var(--r-sm); padding: 0.8rem;">
                <strong style="font-size: 0.82rem; color: var(--success);">💪 Strengths</strong>
                <ul style="margin: 5px 0 0 0; padding-left: 1.2rem; font-size: 0.8rem; color: var(--text-2);">
                    {strengths_html}
                </ul>
            </div>
            <div style="background: white; border: 1px solid var(--border); border-radius: var(--r-sm); padding: 0.8rem;">
                <strong style="font-size: 0.82rem; color: var(--danger);">⚠️ Weaknesses</strong>
                <ul style="margin: 5px 0 0 0; padding-left: 1.2rem; font-size: 0.8rem; color: var(--text-2);">
                    {weaknesses_html}
                </ul>
            </div>
        </div>
        
        <div style="background: white; border: 1px solid var(--border); border-radius: var(--r-sm); padding: 0.8rem; margin-bottom: 1rem;">
            <strong style="font-size: 0.82rem; color: var(--warning);">💡 Suggestions for Improvement</strong>
            <ul style="margin: 5px 0 0 0; padding-left: 1.2rem; font-size: 0.8rem; color: var(--text-2);">
                {suggestions_html}
            </ul>
        </div>
        
        <div class="diff-pill {'dp-beginner' if score >= 8 else 'dp-intermediate' if score >= 5 else 'dp-advanced'}">{score_icon} Score: {score} / 10</div>
    </div>
    """
    return html

# Check if API key is configured and alert user if missing
api_key_configured = False
try:
    if "GROQ_API_KEY" in st.secrets and st.secrets["GROQ_API_KEY"].strip():
        api_key_configured = True
except Exception:
    pass

if not api_key_configured and not os.environ.get("GROQ_API_KEY"):
    st.warning("⚠️ **GROQ_API_KEY is not configured!** Please create a `.streamlit/secrets.toml` file in the root of the project with: `GROQ_API_KEY = \"your_api_key_here\"` or set it as an environment variable to activate AI question generation and evaluation.")

# Load active indexed documents
indexed_docs = vector_store.get_indexed_documents()

# ─────────────────────────────────────────
#            SIDEBAR
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sb-logo">🎯 MockMate AI</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="sb-label">Knowledge Base Status</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="stat-row">
        <span class="sl">Indexed PDFs</span>
        <span class="sv blue">{len(indexed_docs)}</span>
    </div>""", unsafe_allow_html=True)
    
    # Show detected topics globally
    all_topics = set()
    for d in indexed_docs:
        all_topics.update(d["topics"])
        
    if all_topics:
        st.markdown('<div class="sb-label">Detected Topics</div>', unsafe_allow_html=True)
        for t in sorted(list(all_topics))[:12]:
            st.markdown(f"✔ `{t}`")
        if len(all_topics) > 12:
            st.markdown(f"*And {len(all_topics)-12} more...*")
            
    # Session Stats using persisted session state keys
    st.markdown('<div class="sb-label">Session Stats</div>', unsafe_allow_html=True)
    total_q    = len(st.session_state.questions)
    answered_n = st.session_state.questions_answered
    avg_sc     = (
        round(st.session_state.total_score / answered_n, 1)
        if answered_n > 0 else "—"
    )

    st.markdown(f"""
    <div class="stat-row">
        <span class="sl">Total Questions</span>
        <span class="sv blue">{total_q}</span>
    </div>
    <div class="stat-row">
        <span class="sl">Answered</span>
        <span class="sv">{answered_n}</span>
    </div>
    <div class="stat-row">
        <span class="sl">Avg Score</span>
        <span class="sv green">{avg_sc}</span>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.interview_history:
        st.markdown('<div class="sb-label">Score History</div>', unsafe_allow_html=True)
        for idx, entry in enumerate(st.session_state.interview_history):
            color = (
                "var(--success)" if entry["score"] >= 8
                else "var(--warning)" if entry["score"] >= 5
                else "var(--danger)"
            )
            short_q = entry["question"][:30] + "…" if len(entry["question"]) > 30 else entry["question"]
            st.markdown(f"""
            <div class="hist-row" style="display:flex; justify-content:space-between; font-size:0.75rem; border-bottom:1px solid var(--border); padding:0.35rem 0;">
                <span style="color:var(--text-2); overflow:hidden; text-overflow:ellipsis; white-space:nowrap;">Q{idx+1}. {short_q}</span>
                <span style="font-weight:700; color:{color}; flex-shrink:0;">{entry['score']}/10</span>
            </div>""", unsafe_allow_html=True)
            
    # 11. Cleanup Button
    st.markdown("---")
    st.info("💡 Stale database index? Use the button below to purge ChromaDB cache and rebuild the index safely.")
    st.markdown('<div class="btn-danger">', unsafe_allow_html=True)
    if st.button("Clear Knowledge Base", use_container_width=True):
        try:
            vector_store.clear_database()
            for k, v in state_defaults.items():
                st.session_state[k] = v
            st.toast("Database purged successfully!")
            st.rerun()
        except Exception as e:
            st.error(f"Error purging database: {e}")
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────
#            PAGE HEADER
# ─────────────────────────────────────────
st.markdown("""
<div class="page-header">
    <div class="ph-icon">🎯</div>
    <div>
        <div class="ph-title">MockMate AI</div>
        <p class="ph-sub">Advanced textbook cleaning · Smart semantic chunking · Re-ranked queries · Personalized prep</p>
    </div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
#            TABS NAVIGATION
# ─────────────────────────────────────────
tab_interview, tab_search = st.tabs(["🎯 Mock Interview", "🔍 Search Inside PDF"])

# ============================================================================
# TAB 1: MOCK INTERVIEW
# ============================================================================
with tab_interview:
    # 6 & 7. Wrap indexing in conditionals to index only once
    if not st.session_state.interview_started:
        st.markdown("""
        <div class="upload-box">
            <div class="ub-icon">📄</div>
            <h3>Ingest textbook or study material</h3>
            <p>Advanced PDF cleaning, section detection, and incremental batch indexing</p>
        </div>
        """, unsafe_allow_html=True)

        uploaded_files = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            label_visibility="collapsed",
            key="pdf_uploader"
        )
        
        # Reset indexed flag if user clears uploader
        if not uploaded_files:
            st.session_state.indexed = False

        if uploaded_files and not st.session_state.get("indexed", False):
            files_to_process = []
            for file in uploaded_files:
                file_bytes = file.read()
                file.seek(0)
                file_hash = pdf_processor.calculate_sha256(file_bytes)
                if file_hash not in st.session_state.processed_hashes:
                    files_to_process.append((file, file_hash))
                    
            if files_to_process:
                for file, file_hash in files_to_process:
                    if vector_store.is_hash_indexed(file_hash):
                        st.warning(f"⚠️ Document already exists: '{file.name}' has already been indexed in ChromaDB.")
                        st.session_state.processed_hashes.add(file_hash)
                        continue

                    with st.status(f"Ingesting structured document: {file.name}...", expanded=True) as status:
                        start_time = time.time()
                        
                        status.write("1/5 📖 Reading file and cleaning text layout...")
                        t0 = time.time()
                        pages = pdf_processor.extract_document_pages(file)
                        total_pages = len(pages)
                        total_words = sum(len(p["text"].split()) for p in pages)
                        t_clean = time.time() - t0
                        
                        status.write("2/5 🔍 Detecting global document profile & chapters...")
                        t1 = time.time()
                        intro_sample = "\n".join([p["text"] for p in pages[:3]])
                        full_text = "\n".join([p["text"] for p in pages])
                        profile = topic_detector.detect_document_profile(intro_sample, full_text, file.name)
                        t_profile = time.time() - t1
                        
                        status.write("3/5 ✂️ Creating paragraph-level semantic chunks...")
                        t2 = time.time()
                        chunks = chunking.create_semantic_chunks(pages, profile)
                        t_chunk = time.time() - t2
                        
                        status.write("4/5 🧠 Generating embeddings and saving to ChromaDB...")
                        t3 = time.time()
                        vector_store.store_chunks_data(chunks)
                        t_vector = time.time() - t3
                        
                        status.write("5/5 💾 Cataloging database statistics...")
                        t4 = time.time()
                        stats = {
                            "document_title": profile.get("document_title", file.name),
                            "total_pages": total_pages,
                            "word_count": total_words,
                            "chunks_count": len(chunks),
                            "topics": profile.get("topics", []),
                            "sections": profile.get("chapters", [])
                        }
                        summary_text = summary_generator.generate_document_summary(stats, intro_sample)
                        t_summary = time.time() - t4
                        
                        processing_time = time.time() - start_time
                        
                        # Store in session state
                        st.session_state.active_doc_summary = {
                            "title": stats["document_title"],
                            "pages": total_pages,
                            "words": total_words,
                            "chunks": len(chunks),
                            "topics": stats["topics"],
                            "sections": stats["sections"],
                            "summary": summary_text
                        }
                        
                        st.session_state.indexing_metrics = {
                            "file_name": file.name,
                            "pages": total_pages,
                            "words": total_words,
                            "chunks": len(chunks),
                            "topics": len(stats["topics"]),
                            "sections": len(stats["sections"]),
                            "processing_time": f"{processing_time:.2f}s",
                            "t_clean": f"{t_clean:.2f}s",
                            "t_profile": f"{t_profile:.2f}s",
                            "t_chunk": f"{t_chunk:.2f}s",
                            "t_vector": f"{t_vector:.2f}s",
                            "t_summary": f"{t_summary:.2f}s",
                            "embedding_status": "Success"
                        }
                        
                        st.session_state.uploaded_document = file.name
                        st.session_state.active_doc_name = file.name
                        st.session_state.detected_topic = profile["topics"][0] if profile["topics"] else "General"
                        st.session_state.processed_hashes.add(file_hash)
                        
                        status.update(label="Document Ingested and Indexed Successfully!", state="complete")
                
            st.session_state.indexed = True
            st.success("All selected documents processed!")
            st.rerun()

        # Display document metrics if recently uploaded
        if st.session_state.indexing_metrics:
            m = st.session_state.indexing_metrics
            with st.expander("📊 Document Indexing Statistics & Performance", expanded=True):
                col_m1, col_m2, col_m3, col_m4 = st.columns(4)
                col_m1.metric("File Name", m["file_name"])
                col_m2.metric("Cleaned Pages", m["pages"])
                col_m3.metric("Word Count", f"{m['words']:,}")
                col_m4.metric("Generated Chunks", m["chunks"])
                
                col_m5, col_m6, col_m7, col_m8 = st.columns(4)
                col_m5.metric("Detected Topics", m["topics"])
                col_m6.metric("Document Sections", m["sections"])
                col_m7.metric("Processing Duration", m["processing_time"])
                col_m8.metric("Embedding Status", m["embedding_status"])
                
                st.markdown("### ⏱️ Ingestion Time Breakdown")
                col_t1, col_t2, col_t3, col_t4, col_t5 = st.columns(5)
                col_t1.metric("Text Cleaning", m.get("t_clean", "0.00s"))
                col_t2.metric("Profile Detection", m.get("t_profile", "0.00s"))
                col_t3.metric("Semantic Chunking", m.get("t_chunk", "0.00s"))
                col_t4.metric("ChromaDB Storage", m.get("t_vector", "0.00s"))
                col_t5.metric("Summary Gen", m.get("t_summary", "0.00s"))

        # Display active document summary
        if st.session_state.active_doc_summary:
            s = st.session_state.active_doc_summary
            with st.expander("📄 Active Document Profile & Summary", expanded=False):
                st.markdown(f"#### {s['title']}")
                st.write(s["summary"])
                st.markdown(f"**Detected Topics:** " + ", ".join([f"`{t}`" for t in s["topics"]]))

        # Setup interview configuration form
        if indexed_docs:
            st.markdown("### Configure Mock Interview Scope")
            
            # Setup active document name fallback if empty
            if st.session_state.active_doc_name is None:
                st.session_state.active_doc_name = indexed_docs[-1]["file_name"]
                st.session_state.uploaded_document = indexed_docs[-1]["file_name"]
                st.session_state.detected_topic = indexed_docs[-1]["topics"][0] if indexed_docs[-1]["topics"] else "General"
                
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                difficulty_opt = st.selectbox(
                    "Difficulty Level",
                    ["Beginner", "Intermediate", "Advanced"],
                    index=1
                )
                st.session_state.current_difficulty = difficulty_opt
                
                style_opt = st.selectbox(
                    "Interview Question Style",
                    [
                        "Placement Interview", "Technical Interview", "HR", 
                        "MCQ", "Conceptual", "Scenario Based", "Coding Discussion", "Viva"
                    ],
                    index=1
                )
                
                scope_mode = st.radio(
                    "Document Search Mode",
                    ["Current Document Only", "All Indexed Documents"],
                    index=0,
                    horizontal=True,
                    help="Current Document restricts retrieval strictly to the uploaded file."
                )
            
            with col_c2:
                doc_options = ["All Documents"] + [d["file_name"] for d in indexed_docs]
                selected_doc = st.selectbox(
                    "Select Target Document", 
                    doc_options, 
                    index=0 if not st.session_state.active_doc_name else (doc_options.index(st.session_state.active_doc_name) if st.session_state.active_doc_name in doc_options else 0)
                )
                
                scope_type = st.selectbox("RAG Selection Scope", ["Entire PDF", "Selected Topic", "Selected Chapter"])
                
                scope_filter = None
                if scope_type == "Selected Topic":
                    topics_list = set()
                    for d in indexed_docs:
                        if selected_doc == "All Documents" or d["file_name"] == selected_doc:
                            topics_list.update(d["topics"])
                    scope_filter = st.selectbox("Choose Target Topic", sorted(list(topics_list)))
                    
                elif scope_type == "Selected Chapter":
                    chapters_list = set()
                    for d in indexed_docs:
                        if selected_doc == "All Documents" or d["file_name"] == selected_doc:
                            chapters_list.update(d["sections"])
                    scope_filter = st.selectbox("Choose Target Chapter/Section", sorted(list(chapters_list)))

            # 11. Generate Question button is independent and doesn't interfere
            if st.button("Generate Question", use_container_width=True):
                with st.spinner("Executing RAG retrieval and generating custom mock questions..."):
                    filter_dict = {}
                    
                    if scope_mode == "Current Document Only" and st.session_state.active_doc_name:
                        filter_dict["file_name"] = st.session_state.active_doc_name
                    else:
                        if selected_doc != "All Documents":
                            filter_dict["file_name"] = selected_doc
                    
                    # Fetch dominant topic
                    dominant_topic = "General"
                    active_doc = st.session_state.active_doc_name if scope_mode == "Current Document Only" else (selected_doc if selected_doc != "All Documents" else None)
                    if active_doc:
                        for d in indexed_docs:
                            if d["file_name"] == active_doc:
                                dominant_topic = d["topics"][0] if d["topics"] else "General"
                    
                    if scope_type == "Selected Topic" and scope_filter:
                        filter_dict["topic"] = scope_filter
                        query_topic = scope_filter
                    elif scope_type == "Selected Chapter" and scope_filter:
                        filter_dict["section"] = scope_filter
                        query_topic = scope_filter
                    else:
                        query_topic = dominant_topic
                        
                    # Rerank and retrieve matching chunks
                    search_query = f"{query_topic} {style_opt} conceptual questions"
                    retrieved_results = retrieval.retrieve_and_rerank(
                        search_query, 
                        n_results=5, 
                        where_filter=filter_dict if filter_dict else None,
                        active_doc_name=st.session_state.active_doc_name,
                        detected_topic=dominant_topic
                    )
                    
                    # Verify all retrieved chunks belong strictly to the current document
                    if scope_mode == "Current Document Only" and st.session_state.active_doc_name:
                        filtered_results = []
                        for item in retrieved_results:
                            if item["file_name"] == st.session_state.active_doc_name:
                                filtered_results.append(item)
                            else:
                                st.warning(f"⚠️ Integrity Check ignored chunk from unrelated document: {item['file_name']}")
                        retrieved_results = filtered_results
                    
                    questions = []
                    questions_metadata = []
                    
                    if not retrieved_results:
                        st.error("No relevant reference context was found matching the selected scope.")
                    else:
                        for item in retrieved_results:
                            q = question_generator.generate_question(
                                context=item["chunk"],
                                difficulty=difficulty_opt,
                                interview_type=style_opt,
                                candidate_topic=dominant_topic
                            )
                            if q.strip() == "NO_CONTEXT_AVAILABLE":
                                continue
                            questions.append(q)
                            questions_metadata.append(item)
                            
                        if not questions:
                            st.error("⚠️ No relevant technical context matches your selected topic in this document. Please check your document scope.")
                        else:
                            paired = list(zip(questions, questions_metadata))
                            random.shuffle(paired)
                            questions, questions_metadata = zip(*paired)
                            
                            # Persist generated questions in session state
                            st.session_state.questions = list(questions)
                            st.session_state.questions_metadata = list(questions_metadata)
                            
                            # Initialize interview state values
                            st.session_state.interview_started = True
                            st.session_state.current_question = 0
                            st.session_state.current_context = st.session_state.questions_metadata[0]["chunk"]
                            st.session_state.retrieved_chunks = list(st.session_state.questions_metadata)
                            st.session_state.user_answer = ""
                            st.session_state.evaluation_result = None
                            st.session_state.score = 0
                            st.session_state.total_score = 0
                            st.session_state.questions_answered = 0
                            st.session_state.interview_history = []
                            st.session_state.chat_history = []
                            
                            st.toast("Interview generated! Starting session...")
                            st.rerun()

    # active interview session panel
    else:
        # Progress bar
        total   = len(st.session_state.questions)
        current = st.session_state.current_question
        pct     = min(int((current / total) * 100), 100)

        st.markdown(f"""
        <div class="prog-wrap" style="margin-bottom:1rem;">
            <div class="prog-meta" style="display:flex; justify-content:space-between; font-size:0.75rem; color:var(--muted); font-weight:600;">
                <span>Progress</span>
                <span>{min(current + 1, total)} of {total} questions</span>
            </div>
            <div class="prog-track" style="height:6px; background:var(--border); border-radius:99px; overflow:hidden;">
                <div class="prog-fill" style="width:{pct}%; height:100%; background:var(--accent); transition:width 0.4s;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        question_text = st.session_state.questions[current]
        
        st.markdown(f"""
        <div class="q-card">
            <div class="q-meta">
                Question {current + 1} of {total}
            </div>
            <p class="q-text">{question_text}</p>
        </div>
        """, unsafe_allow_html=True)

        # RAG Debug Panel
        with st.expander("🔍 Expanded Retrieved Context (RAG Debug Panel)"):
            metadata = st.session_state.questions_metadata[current]
            col_d1, col_d2, col_d3 = st.columns(3)
            col_d1.markdown(f"**Source File:** `{metadata.get('file_name', 'Unknown')}`")
            col_d1.markdown(f"**Page:** `{metadata.get('page', 1)}`")
            col_d2.markdown(f"**Blended Score:** `{metadata.get('blended_score', metadata.get('score', 0.0))}`")
            col_d2.markdown(f"**Rank:** `{metadata.get('rank', 1)}`")
            col_d3.markdown(f"**Word Count:** `{metadata.get('word_count', 0)}`")
            st.markdown("**Retrieved Text Chunk:**")
            st.info(metadata.get('chunk', 'N/A'))

        # User answer text area linked to session state
        st.markdown('<div class="ans-label" style="font-size:0.75rem; font-weight:700; color:var(--muted); margin:1rem 0 0.3rem;">Your Answer</div>', unsafe_allow_html=True)
        
        # Capture keystrokes dynamically
        user_ans = st.text_area(
            "Answer Input", 
            value=st.session_state.user_answer,
            placeholder="Write your response here. Try to use technical vocabulary from the text...",
            key=f"answer_box_{current}",
            label_visibility="collapsed"
        )
        st.session_state.user_answer = user_ans

        # Display evaluation result if evaluated
        if st.session_state.evaluation_result:
            st.html(render_feedback_html(st.session_state.evaluation_result, "AI Feedback Report"))

        # Button Panel
        col_btn1, col_btn2, _ = st.columns([1.5, 1.5, 5])
        
        # 11. Evaluate Answer button is independent and doesn't interfere
        with col_btn1:
            if st.session_state.evaluation_result is None:
                if st.button("Evaluate Answer", use_container_width=True):
                    if not user_ans.strip():
                        st.warning("Please enter your answer before evaluating.")
                    else:
                        st.markdown("🔄 *Evaluating Answer... Calling Groq API...*")
                        logger.info("Evaluation Called: Starting Groq evaluator execution...")
                        try:
                            # Step 2 & 3: Call evaluation.py and receive JSON evaluation
                            eval_output = evaluate_answer(user_ans)
                            logger.info(f"Evaluation Response: Received raw evaluation payload.")
                            
                            # Step 3: Validate API success
                            parsed = parse_eval_response(eval_output)
                            
                            # 13. Confirm API response received successfully before updating UI state
                            st.session_state.evaluation_result = eval_output
                            st.session_state.score = parsed.get("score", 0)
                            
                            # Step 5: Append result to interview history
                            st.session_state.interview_history.append({
                                "question": question_text,
                                "answer": user_ans,
                                "score": st.session_state.score,
                                "feedback": eval_output
                            })
                            
                            # Step 6: Increment questions_answered
                            st.session_state.questions_answered += 1
                            
                            # Step 7: Update cumulative score
                            st.session_state.total_score += st.session_state.score
                            
                            st.toast("Answer evaluated successfully!")
                            st.rerun()
                        except Exception as e:
                            # 10. Show st.exception(e) instead of silently restarting
                            st.exception(e)
            else:
                st.button("Evaluate Answer", disabled=True, use_container_width=True)

        # Next Question / Finish Interview Buttons
        with col_btn2:
            if st.session_state.evaluation_result is not None:
                is_last = (current == total - 1)
                button_lbl = "Finish Interview" if is_last else "Next Question"
                
                # 11. Next Question button is independent and doesn't interfere
                if st.button(button_lbl, use_container_width=True):
                    if is_last:
                        # Display Final score card report
                        st.session_state.interview_started = False
                        # Keep questions in memory for statistics rendering but close session
                    else:
                        # Step 8: Generate the next question ONLY after successful evaluation.
                        # Do NOT regenerate the interview from the beginning.
                        st.session_state.current_question += 1
                        st.session_state.evaluation_result = None
                        st.session_state.user_answer = ""
                        # Shift context reference to next chunk
                        next_c = st.session_state.current_question
                        st.session_state.current_context = st.session_state.questions_metadata[next_c]["chunk"]
                        
                    st.rerun()
            else:
                st.button("Next Question", disabled=True, use_container_width=True)

        # Show final report card if interview ended
        if not st.session_state.interview_started and st.session_state.questions_answered > 0:
            st.markdown("---")
            total_done = st.session_state.questions_answered
            avg = st.session_state.total_score / total_done if total_done > 0 else 0
            
            if avg >= 8:
                icon, msg = "🏆", "Excellent performance! Ready for technical placements."
            elif avg >= 5:
                icon, msg = "📈", "Good effort. Address the weaknesses and try again."
            else:
                icon, msg = "📚", "Topic coverage requires review. Practice more chapters."

            st.markdown(f"""
            <div class="report-wrap" style="background:#fff; border:1px solid var(--border); border-radius:var(--r); padding:2rem; text-align:center; box-shadow:var(--shadow);">
                <div style="font-size:2.8rem; margin-bottom:0.4rem;">{icon}</div>
                <div style="font-family:'Lora',serif; font-size:2.5rem; font-weight:700; color:var(--accent);">{round(avg, 1)} / 10</div>
                <div style="font-size:0.8rem; color:var(--muted); margin-bottom:1.5rem;">Average score across {total_done} questions</div>
                <div style="border-radius:var(--r-sm); padding:0.8rem; font-size:0.85rem; font-weight:500; text-align:center; background:#eff6ff; color:var(--accent);">{msg}</div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("↺ Restart Mock Session"):
                for k, v in state_defaults.items():
                    st.session_state[k] = v
                st.rerun()

# ============================================================================
# TAB 2: SEARCH INSIDE PDF (Semantic Search Page)
# ============================================================================
with tab_search:
    st.markdown("### Semantic Document Search")
    st.write("Search concepts, definitions, and code blocks inside your indexed textbook catalog.")

    if not indexed_docs:
        st.info("Please upload and index documents first to search inside them.")
    else:
        col_s1, col_s2 = st.columns([3, 1])
        with col_s1:
            search_query = st.text_input("Enter your concept search query:", placeholder="e.g., deadlocks prevention scheduling algorithm", key="search_query_box")
        with col_s2:
            search_doc = st.selectbox("Filter Document Source", ["All Documents"] + [d["file_name"] for d in indexed_docs], key="search_doc_select")
            
        if st.button("Search Index", use_container_width=True):
            if not search_query.strip():
                st.warning("Please type a search query.")
            else:
                with st.spinner("Searching and re-ranking matching passages..."):
                    filter_dict = {}
                    if search_doc != "All Documents":
                        filter_dict["file_name"] = search_doc
                        
                    search_results = retrieval.retrieve_and_rerank(
                        search_query, 
                        n_results=5, 
                        where_filter=filter_dict if filter_dict else None,
                        active_doc_name=st.session_state.active_doc_name,
                        detected_topic=st.session_state.detected_topic
                    )
                    
                    if not search_results:
                        st.write("No matching passages found. Try a different query.")
                    else:
                        st.markdown(f"**Found {len(search_results)} relevant passages:**")
                        for item in search_results:
                            st.markdown(f"""
                            <div style="background: white; border: 1px solid var(--border); border-radius: var(--r); padding: 1.2rem; margin-bottom: 1rem; box-shadow: var(--shadow-sm);">
                                <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: var(--muted); border-bottom: 1px solid var(--border); padding-bottom: 0.4rem; margin-bottom: 0.6rem;">
                                    <span>📄 <strong>File:</strong> {item.get('file_name', 'Unknown')} (Page {item.get('page', 1)})</span>
                                    <span>🎯 <strong>Score:</strong> {item.get('blended_score', 0.0)} (Rank #{item.get('rank', 1)})</span>
                                </div>
                                <div style="font-size:0.75rem; font-weight:700; color:var(--accent); margin-bottom:0.4rem;">📁 Section: {item.get('section', 'General Content')} | Topic: {item.get('topic', 'General')}</div>
                                <div style="font-size: 0.85rem; line-height: 1.6; color: var(--text-2); white-space: pre-wrap;">{item.get('chunk')}</div>
                            </div>
                            """, unsafe_allow_html=True)

# ─────────────────────────────────────────
#         9. ADVANCED DEBUG PANEL
# ─────────────────────────────────────────
st.markdown("---")
with st.expander("🛠️ Advanced Session State Debugger", expanded=False):
    st.write(f"**Current Question Index:** `{st.session_state.current_question}`")
    st.write(f"**Questions Answered:** `{st.session_state.questions_answered}`")
    st.write(f"**Current Score:** `{st.session_state.score}`")
    st.write(f"**Total Score:** `{st.session_state.total_score}`")
    st.write(f"**Interview Started:** `{st.session_state.interview_started}`")
    st.write(f"**Evaluation Active:** `{st.session_state.evaluation_result is not None}`")
    st.write(f"**Current Difficulty:** `{st.session_state.current_difficulty}`")
    st.write(f"**Active Document:** `{st.session_state.active_doc_name}`")
    st.write(f"**Detected Topic:** `{st.session_state.detected_topic}`")
    
    # Clean output dictionary to avoid massive printouts of binary objects
    clean_state = {k: v for k, v in st.session_state.items() if k not in ["processed_hashes", "questions_metadata", "questions"]}
    st.write("**Current Session State Details:**", clean_state)