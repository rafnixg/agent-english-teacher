import streamlit as st
import uuid
import base64
from datetime import datetime

from domain.levels import (
    LEVEL_OPTIONS,
    LEVEL_DESCRIPTIONS,
    FUTURE_FEATURES,
    ENGLISH_GREETINGS,
    get_level_color,
    format_level_badge,
    get_certification_info,
)
from application.teaching import process_question
from application.export import get_chat_history_markdown
from infrastructure.rag import RAGManager
from infrastructure.files import process_uploaded_file
from infrastructure.logger import setup_logging

setup_logging()

# ─────────────────────────────────────────────────────────────
# Page configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="English Teacher AI - Inglés Americano",
    page_icon="🇺🇸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    .main { background-color: #f8f9fa; }
    .stApp { max-width: 1200px; margin: 0 auto; }

    /* Chat messages */
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.8rem;
        margin-bottom: 1rem;
        display: flex;
        flex-direction: row;
        align-items: flex-start;
        gap: 0.75rem;
        box-shadow: 0 2px 5px rgba(0,0,0,0.05);
    }
    .chat-message.user {
        background-color: #e6f7ff;
        margin-left: 2rem;
    }
    .chat-message.assistant {
        background-color: #f0f2f5;
        margin-right: 2rem;
    }
    .chat-message .avatar {
        width: 40px; height: 40px;
        border-radius: 50%;
        display: flex; align-items: center; justify-content: center;
        font-size: 20px;
    }
    .chat-message .message { flex: 1; }

    /* Inputs */
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea {
        border-radius: 10px; border: 1px solid #ddd;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        padding: 0.5rem 1rem;
        background-color: #1a73e8;
        color: white;
        font-weight: bold;
        width: 100%; height: 44px;
        display: flex; align-items: center; justify-content: center;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        background-color: #0d5cbf;
        transform: translateY(-2px);
    }

    /* Sidebar */
    .stSidebar { background-color: #f0f2f5; padding: 2rem 1rem; }
    .sidebar-title { text-align: center; font-weight: bold; margin-bottom: 2rem; color: #1a73e8; }

    /* Level badges */
    .level-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 1rem;
        font-weight: bold;
        font-size: 0.9rem;
        margin-right: 0.5rem;
        color: white;
    }
    .level-badge.A1 { background-color: #4CAF50; }
    .level-badge.A2 { background-color: #8BC34A; }
    .level-badge.B1 { background-color: #2196F3; }
    .level-badge.B2 { background-color: #3F51B5; }
    .level-badge.C1 { background-color: #9C27B0; }
    .level-badge.C2 { background-color: #F44336; }

    /* Level background tints */
    .level-bg-A1 { background-color: rgba(76,175,80,0.08); }
    .level-bg-A2 { background-color: rgba(139,195,74,0.08); }
    .level-bg-B1 { background-color: rgba(33,150,243,0.08); }
    .level-bg-B2 { background-color: rgba(63,81,181,0.08); }
    .level-bg-C1 { background-color: rgba(156,39,176,0.08); }
    .level-bg-C2 { background-color: rgba(244,67,54,0.08); }

    /* Welcome card */
    .welcome-card {
        background-color: white;
        border-radius: 16px;
        padding: 2rem;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
        margin-bottom: 2rem;
        border-top: 4px solid #1a73e8;
    }
    .welcome-header { display: flex; align-items: center; margin-bottom: 1rem; }
    .welcome-icon { font-size: 2.5rem; margin-right: 1rem; }

    /* Certification card */
    .cert-card {
        background-color: #fff8e1;
        border-radius: 10px;
        padding: 12px 16px;
        margin: 10px 0;
        border-left: 4px solid #FF9800;
        font-size: 0.88rem;
    }

    /* Tables */
    table {
        width: 100%;
        border-collapse: collapse;
        margin: 1rem 0;
        font-size: 0.9em;
        font-family: sans-serif;
        box-shadow: 0 0 20px rgba(0,0,0,0.12);
        border-radius: 8px;
        overflow: hidden;
    }
    thead tr { background-color: #1a73e8; color: #fff; text-align: left; }
    th, td { padding: 12px 15px; }
    tbody tr { border-bottom: 1px solid #ddd; }
    tbody tr:nth-of-type(even) { background-color: #f3f3f3; }
    tbody tr:last-of-type { border-bottom: 2px solid #1a73e8; }

    /* Main title */
    .main-title {
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }

    /* Coming soon cards */
    .coming-soon-container {
        background-color: #fff8e1;
        border-radius: 12px;
        padding: 20px;
        margin: 10px 0;
        text-align: center;
        border: 1px dashed #FF9800;
    }
    .coming-soon-badge {
        background-color: #FF9800;
        color: white;
        font-size: 10px;
        padding: 3px 8px;
        border-radius: 10px;
        font-weight: bold;
        text-transform: uppercase;
        display: inline-block;
    }

    /* Mobile */
    @media (max-width: 768px) {
        .chat-message { padding: 1rem; margin-left: 0.5rem; margin-right: 0.5rem; }
        .welcome-card { padding: 1.5rem; }
        .stButton > button { font-size: 14px; }
    }
</style>
""",
    unsafe_allow_html=True,
)

# ─────────────────────────────────────────────────────────────
# Session state initialization
# ─────────────────────────────────────────────────────────────
defaults = {
    "messages": [],
    "session_id": str(uuid.uuid4()),
    "chat_history": [],
    "chat_started": False,
    "greeting_added": False,
    "uploaded_file": None,
    "selected_level": "B1 (Intermedio)",
    "level_history": [],
    "user_topics": [],
    "current_level_changed": False,
    "rag_last_context": {"turns": [], "doc_chunks": [], "has_context": False},
    # ── Observability metrics ────────────────────────────────
    "llm_call_count": 0,
    "llm_total_time_ms": 0.0,
    "llm_errors": 0,
    "rag_retrieval_count": 0,
    "rag_hit_count": 0,
    # ── File tracking ───────────────────────────────────────
    "processed_files": {},
}
for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value

# Initialize RAGManager once per session (tied to session_id)
if "rag" not in st.session_state:
    st.session_state.rag = RAGManager(st.session_state.session_id)

# ─────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("<h1 class='sidebar-title'>🇺🇸 English Teacher AI</h1>", unsafe_allow_html=True)
    st.markdown("*Tu tutor de **American English** con IA*")
    st.markdown("---")

    # ── Level selection ──────────────────────────────────────
    st.markdown("### 📊 Tu nivel de inglés")

    current_level_code = st.session_state.selected_level.split()[0]
    current_level_color = get_level_color(current_level_code)

    st.markdown(
        f"""
        <div style="margin-bottom:12px;">
            <span class="level-badge {current_level_code}"
                  style="background-color:{current_level_color};">
                {current_level_code}
            </span>
            <span>{st.session_state.selected_level.split("(")[1].strip(")")}</span>
        </div>
        <div style="font-size:0.88rem; font-style:italic; padding:10px;
                    border-radius:6px; margin-bottom:12px;"
             class="level-bg-{current_level_code}">
            {LEVEL_DESCRIPTIONS.get(st.session_state.selected_level, "")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_level = st.selectbox(
        "Cambiar nivel",
        LEVEL_OPTIONS,
        index=LEVEL_OPTIONS.index(st.session_state.selected_level),
        key="level_selector",
        help="Selecciona tu nivel CEFR de inglés",
    )

    if selected_level != st.session_state.selected_level:
        st.session_state.level_history.append({
            "from": st.session_state.selected_level,
            "to": selected_level,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        st.session_state.selected_level = selected_level
        st.session_state.current_level_changed = True

        level_msg = (
            f"Has cambiado tu nivel a **{selected_level}**. "
            "Ahora adaptaré todo el contenido a este nivel."
        )
        st.session_state.messages.append({"role": "assistant", "content": level_msg})
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": level_msg,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        st.rerun()

    st.markdown("---")

    # ── Certification info ───────────────────────────────────
    cert_info = get_certification_info(current_level_code)
    if cert_info:
        certs = " | ".join(cert_info.get("certifications", []))
        ielts = cert_info.get("ielts", "—")
        toefl = cert_info.get("toefl", "—")
        toeic = cert_info.get("toeic", "—")
        st.markdown(
            f"""
            <div class="cert-card">
                <strong>🏆 Certificaciones para tu nivel:</strong><br>
                {certs}<br><br>
                <strong>IELTS:</strong> {ielts} &nbsp;|&nbsp;
                <strong>TOEFL iBT:</strong> {toefl}<br>
                <strong>TOEIC:</strong> {toeic}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── File upload ──────────────────────────────────────────
    st.markdown("### 📎 Subir archivo")
    st.markdown(
        "<small>Sube un texto en inglés, imagen, PDF o cualquier documento para analizarlo.</small>",
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Selecciona un archivo",
        type=None,
        label_visibility="collapsed",
        help="Formatos soportados con extracción de texto: TXT, CSV, JSON, Markdown, HTML, PDF",
    )

    if uploaded_file is not None:
        fname = uploaded_file.name
        already_processed = fname in st.session_state.processed_files

        if not already_processed:
            # Preview image before processing
            if uploaded_file.type and uploaded_file.type.startswith("image/"):
                st.image(uploaded_file, caption=fname, use_container_width=True)

            with st.spinner(f"Procesando '{fname}'…"):
                processed = process_uploaded_file(
                    uploaded_file, level=st.session_state.selected_level
                )
                st.session_state.uploaded_file = processed
                lvl_code = st.session_state.selected_level.split()[0]
                lvl_badge = format_level_badge(lvl_code)

                n_chunks = 0
                rag_indexed = False
                if (
                    processed
                    and processed.get("is_text_file")
                    and processed.get("text_content")
                    and "rag" in st.session_state
                ):
                    n_chunks = st.session_state.rag.add_document(
                        content=processed["text_content"],
                        filename=processed["name"],
                        level=st.session_state.selected_level,
                        mime_type=processed["type"],
                    )
                    rag_indexed = True

                # Store tracking info
                size_kb = uploaded_file.size / 1024 if uploaded_file.size else 0
                st.session_state.processed_files[fname] = {
                    "chunks": n_chunks,
                    "size_kb": size_kb,
                    "type": uploaded_file.type or "application/octet-stream",
                    "indexed": rag_indexed,
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }

                index_note = f" ({n_chunks} fragmentos indexados en RAG)" if rag_indexed else ""
                sys_msg = (
                    f"{lvl_badge} El archivo **'{fname}'** se ha subido correctamente{index_note}. "
                    f"Ahora puedes pedirme que lo analice, extraiga vocabulario, "
                    f"explique estructuras o cree ejercicios adaptados a tu nivel {lvl_code}."
                )
                st.session_state.messages.append({"role": "assistant", "content": sys_msg})
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": sys_msg,
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                })
            st.rerun()

    # ── Processed files cards ────────────────────────────────
    if st.session_state.processed_files:
        st.markdown("**Archivos en esta sesión:**")
        for pname, pinfo in st.session_state.processed_files.items():
            is_indexed = pinfo["indexed"]
            border_color = "#4CAF50" if is_indexed else "#FF9800"
            icon = "✅" if is_indexed else "🔶"
            rag_text = (
                f"RAG: {pinfo['chunks']} fragmentos" if is_indexed else "Sin indexar en RAG"
            )
            st.markdown(
                f"""
                <div style="border-left:3px solid {border_color}; padding:6px 10px;
                            border-radius:6px; margin-bottom:6px;
                            background:rgba(0,0,0,0.03); font-size:0.82rem;">
                    {icon} <strong>{pname}</strong><br>
                    <span style="color:#666;">{pinfo['size_kb']:.1f} KB · {rag_text} · {pinfo['timestamp']}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Session controls ─────────────────────────────────────
    st.markdown("### ⚙️ Controles de sesión")

    if st.button("🔄 Nueva conversación", key="new_chat", use_container_width=True):
        # Clear RAG memory for this session before creating a new one
        if "rag" in st.session_state:
            st.session_state.rag.clear_session()
        new_id = str(uuid.uuid4())
        st.session_state.messages = []
        st.session_state.chat_history = []
        st.session_state.chat_started = False
        st.session_state.greeting_added = False
        st.session_state.uploaded_file = None
        st.session_state.processed_files = {}
        st.session_state.user_topics = []
        st.session_state.session_id = new_id
        st.session_state.rag_last_context = {"turns": [], "doc_chunks": [], "has_context": False}
        st.session_state.rag = RAGManager(new_id)
        st.rerun()

    if st.button("📥 Exportar conversación", key="export_chat", use_container_width=True):
        markdown_text = get_chat_history_markdown(st.session_state)
        b64 = base64.b64encode(markdown_text.encode()).decode()
        file_name = f"english_teacher_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
        href = (
            f'<a href="data:text/markdown;base64,{b64}" download="{file_name}">'
            "⬇️ Descargar historial (Markdown)</a>"
        )
        st.markdown(href, unsafe_allow_html=True)
    # ── RAG + observability panel ─────────────────────────────
    if st.session_state.get("chat_started", False):
        with st.expander("🧠 Memoria RAG & Métricas", expanded=False):
            rag = st.session_state.get("rag")

            # ── Session metrics ───────────────────────────────
            call_count = st.session_state.get("llm_call_count", 0)
            total_ms = st.session_state.get("llm_total_time_ms", 0.0)
            errors = st.session_state.get("llm_errors", 0)
            ret_count = st.session_state.get("rag_retrieval_count", 0)
            hit_count = st.session_state.get("rag_hit_count", 0)
            avg_ms = (total_ms / call_count) if call_count else 0.0
            hit_pct = int(hit_count / ret_count * 100) if ret_count else 0

            st.markdown("**📊 Métricas de sesión**")
            col1, col2, col3 = st.columns(3)
            col1.metric("Llamadas LLM", call_count)
            col2.metric("Tiempo medio", f"{avg_ms:.0f} ms")
            col3.metric("Errores", errors)
            col1.metric("RAG hits", f"{hit_count}/{ret_count}")
            col2.metric("Tasa de hits", f"{hit_pct} %")

            st.markdown("---")

            # ── ChromaDB stats ────────────────────────────────
            if rag:
                stats = rag.get_stats()
                st.markdown("**🗄️ ChromaDB**")
                st.markdown(
                    f"Turnos indexados: **{stats['conversation_turns']}** · "
                    f"Fragmentos de archivos: **{stats['document_chunks']}** · "
                    f"Sesión: `{stats['session_id'][:16]}…`"
                )
                st.markdown("---")

            # ── Last retrieved context ────────────────────────
            ctx = st.session_state.get(
                "rag_last_context",
                {"turns": [], "doc_chunks": [], "has_context": False},
            )
            st.markdown("**🔍 Último contexto recuperado**")
            if ctx["has_context"]:
                for t in ctx["turns"]:
                    role_label = "👤" if t["role"] == "user" else "🇺🇸"
                    dist_pct = int((1 - t["distance"]) * 100)
                    st.markdown(
                        f"- {role_label} [{t['level']} · {dist_pct}% similitud] "
                        f"`{t['content'][:80]}…`"
                    )
                for c in ctx["doc_chunks"]:
                    dist_pct = int((1 - c["distance"]) * 100)
                    st.markdown(
                        f"- 📄 [{c['filename']} · {dist_pct}% similitud] "
                        f"`{c['content'][:80]}…`"
                    )
            else:
                st.markdown("*No se recuperó contexto en el último turno.*")
    # ── Level history ────────────────────────────────────────
    if st.session_state.level_history:
        st.markdown("### 📈 Tu progresión de niveles")
        history_md = ""
        for change in st.session_state.level_history[-5:]:
            from_code = change["from"].split()[0]
            to_code = change["to"].split()[0]
            from_badge = format_level_badge(from_code)
            to_badge = format_level_badge(to_code)
            date = change["timestamp"].split()[0]
            history_md += f"{from_badge} → {to_badge} el {date}<br>"
        st.markdown(
            f"<div style='font-size:0.88rem;'>{history_md}</div>",
            unsafe_allow_html=True,
        )

# ─────────────────────────────────────────────────────────────
# Main content
# ─────────────────────────────────────────────────────────────
level_code = st.session_state.selected_level.split()[0]
level_badge = format_level_badge(level_code)
level_color = get_level_color(level_code)

st.markdown(
    f"""<div class="main-title">🇺🇸 English Teacher AI - American English {level_badge}</div>""",
    unsafe_allow_html=True,
)

# ── Welcome card ─────────────────────────────────────────────
st.markdown(
    f"""
<div class="welcome-card">
    <div class="welcome-header">
        <div class="welcome-icon">🇺🇸</div>
        <h2>Bienvenido a English Teacher AI</h2>
    </div>
    <div style="text-align:left; font-size:15px; margin-top:20px; line-height:1.7;">
        <p>Soy tu tutor de <strong>inglés americano (American English)</strong> con IA,
        especializado en hispanohablantes.
        Puedo ayudarte con:</p>
        <ul style="list-style-position:inside; text-align:left; display:inline-block;">
            <li><strong>Traducciones</strong> - inglés ↔ español (escribe "T: tu texto")</li>
            <li><strong>Gramática</strong> - explicaciones en español con ejemplos en inglés</li>
            <li><strong>Ejercicios</strong> - reading, writing, vocabulary, quizzes</li>
            <li><strong>American vs British English</strong> - diferencias de vocabulario, ortografía y pronunciación</li>
            <li><strong>Phrasal verbs</strong> - los más usados en EE.UU., agrupados por tema</li>
            <li><strong>Falsas amigas</strong> - errores típicos de los hispanohablantes</li>
            <li><strong>Corrección de textos</strong> - pega un texto en inglés para que lo corrija</li>
            <li><strong>Certificaciones</strong> - preparación para IELTS, TOEFL, Cambridge</li>
            <li><strong>Archivos</strong> - sube documentos o imágenes para analizarlos</li>
        </ul>
        <div style="margin-top:15px; padding:15px; border-radius:8px;
                    border-left:4px solid {level_color};"
             class="level-bg-{level_code}">
            <p style="margin:0; font-weight:bold;">
                {level_badge} Estás en nivel {st.session_state.selected_level}
            </p>
            <p style="margin-top:8px; font-size:0.9rem;">
                {LEVEL_DESCRIPTIONS.get(st.session_state.selected_level, "")}
            </p>
        </div>
        <p style="margin-top:15px;">
            Escribe un mensaje abajo para empezar, o sube un archivo desde el menú lateral.
        </p>
    </div>
</div>
""",
    unsafe_allow_html=True,
)

# ── Certification reference table ─────────────────────────────
with st.expander("📋 Tabla de equivalencias de certificaciones CEFR (con enfoque en TOEFL/AmE)", expanded=False):
    st.markdown(
        """
| Nivel CEFR | Cambridge | IELTS | TOEFL iBT | TOEIC |
|:-----------:|:---------:|:-----:|:---------:|:-----:|
| A1 | YLE Starters | — | — | 120-220 |
| A2 | Key (KET) | — | — | 225-545 |
| B1 | Preliminary (PET) | 4.0-5.0 | 42-71 | 550-780 |
| B2 | First (FCE) | 5.5-6.5 | 72-94 | 785-940 |
| C1 | Advanced (CAE) | 7.0-8.0 | 95-120 | 945-990 |
| C2 | Proficiency (CPE) | 8.5-9.0 | — | — |

> **Nota:** El TOEFL iBT evalúa principalmente **American English** y es el estándar
> para admisiones universitarias en EE.UU. Es el examen más relevante si tu objetivo
> es estudiar o trabajar en Estados Unidos.
"""
    )

# ── Future features tabs ──────────────────────────────────────
st.markdown("<h2 style='margin-top:2rem;'>🔮 Próximas funcionalidades</h2>", unsafe_allow_html=True)

feature_tabs = st.tabs([f["title"] for f in FUTURE_FEATURES])
for i, tab in enumerate(feature_tabs):
    with tab:
        feat = FUTURE_FEATURES[i]
        st.markdown(
            f"""
            <div class="coming-soon-container">
                <div style="font-size:3rem; margin-bottom:12px;">⏳</div>
                <div style="font-size:1.1rem; font-weight:bold; margin-bottom:8px;">
                    {feat["title"]} <span class="coming-soon-badge">Próximamente</span>
                </div>
                <p style="color:#555; margin-bottom:12px;">{feat["detail"]}</p>
                <p style="font-size:0.88rem; color:#888;">
                    ¡Estamos trabajando para traerte esta función pronto!
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<hr style='margin:25px 0; opacity:0.2;'>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Chat display
# ─────────────────────────────────────────────────────────────
if st.session_state.messages:
    for i, message in enumerate(st.session_state.messages):
        if message["role"] == "user":
            with st.chat_message("user"):
                st.markdown(message["content"])
        else:
            with st.chat_message("assistant"):
                content = message["content"]
                # Add badge to system messages about level changes if not already present
                if (
                    "nivel" in content.lower() or "level" in content.lower()
                ) and not content.startswith('<span class="level-badge'):
                    if "cambiado" in content or "changed" in content or "subido" in content:
                        content = f"{level_badge} {content}"
                st.markdown(content, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Chat input
# ─────────────────────────────────────────────────────────────
user_input = st.chat_input("Escribe tu mensaje aquí… (en español o en inglés)")

if user_input:
    # First-time greeting
    if len(st.session_state.messages) == 0 and not st.session_state.greeting_added:
        hour = datetime.now().hour
        if hour < 12:
            greeting_en = ENGLISH_GREETINGS["morning"]
        elif hour < 18:
            greeting_en = ENGLISH_GREETINGS["afternoon"]
        else:
            greeting_en = ENGLISH_GREETINGS["evening"]

        lvl_badge_inner = format_level_badge(level_code)
        cert_info = get_certification_info(level_code)
        cert_names = (
            " | ".join(cert_info.get("certifications", [])) if cert_info else "—"
        )

        intro_message = (
            f"**{greeting_en}** ¡Bienvenido/a! Soy tu tutor de inglés con IA. "
            f"{lvl_badge_inner} Estás en nivel **{st.session_state.selected_level}**. "
            f"Adaptaré todos mis ejercicios, explicaciones y vocabulario a este nivel.\n\n"
            f"🏆 **Certificaciones para tu nivel:** {cert_names}\n\n"
            f"¿En qué te puedo ayudar hoy? Puedes pedirme:\n"
            f"- Una traducción: escribe **T: tu texto**\n"
            f"- Un ejercicio: **ejercicio de vocabulary**, **reading**, **writing**, **quiz**\n"
            f"- Explicar gramática: **explícame los conditionals**\n"
            f"- Phrasal verbs: **dame phrasal verbs de movimiento**\n"
            f"- Corrección: **corrige este texto:** [tu texto en inglés]"
        )
        st.session_state.messages.append({"role": "assistant", "content": intro_message})
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": intro_message,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        })
        st.session_state.greeting_added = True

    process_question(user_input, st.session_state)
    st.rerun()
