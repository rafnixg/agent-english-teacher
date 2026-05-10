"""
pages/1_📊_RAG_Explorer.py - Visual explorer for the ChromaDB RAG store.

Opens its own read-only ChromaDB client against ./rag_store/ so it never
conflicts with the live session client in app.py.

Tabs:
  📋 Documentos  - full table of all rows in a chosen collection
  🔍 Búsqueda    - semantic similarity search with adjustable n_results
  📊 Gráficas    - CEFR level distribution, top topics, session timeline
  📐 Distancias  - cosine-distance histogram from the last search
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import chromadb
from chromadb.utils import embedding_functions

from infrastructure.logger import setup_logging, get_logger

setup_logging()
_log = get_logger(__name__)

# ─────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Explorer - English Teacher AI",
    page_icon="📊",
    layout="wide",
)

_RAG_DIR = Path("./rag_store")

# ─────────────────────────────────────────────────────────────
# ChromaDB client (read-only view, separate from app.py client)
# ─────────────────────────────────────────────────────────────
@st.cache_resource
def _get_chroma_client():
    if not _RAG_DIR.exists():
        return None
    return chromadb.PersistentClient(path=str(_RAG_DIR))


@st.cache_resource
def _get_embedding_fn():
    return embedding_functions.DefaultEmbeddingFunction()


def _list_collections(client) -> list[str]:
    return sorted(c.name for c in client.list_collections())


def _collection_to_df(client, col_name: str) -> pd.DataFrame:
    """Fetch all documents from a collection and return as a DataFrame."""
    col = client.get_collection(col_name, embedding_function=_get_embedding_fn())
    result = col.get(include=["documents", "metadatas"])
    ids = result.get("ids", [])
    docs = result.get("documents", [])
    metas = result.get("metadatas", [])

    rows = []
    for doc_id, doc, meta in zip(ids, docs, metas or [{}] * len(docs)):
        row = {"id": doc_id, "content": doc}
        row.update(meta or {})
        rows.append(row)

    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    # Reorder: put content last for readability
    cols = [c for c in df.columns if c != "content"] + ["content"]
    return df[cols]


# ─────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────
st.title("📊 RAG Explorer")
st.caption("Explorador visual del almacén ChromaDB de English Teacher AI")

client = _get_chroma_client()

if client is None:
    st.warning(
        "No se encontró el directorio `rag_store/`. "
        "Inicia una conversación en la app principal para generar datos RAG."
    )
    st.stop()

collections = _list_collections(client)

if not collections:
    st.info("El almacén RAG existe pero aún no tiene colecciones. Inicia una conversación primero.")
    st.stop()

# ── Sidebar: collection picker ────────────────────────────────
st.sidebar.header("Configuración")
selected_col = st.sidebar.selectbox(
    "Colección ChromaDB",
    options=collections,
    help="conv-* = turnos de conversación · docs-* = fragmentos de archivos",
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Directorio: `{_RAG_DIR.resolve()}`")
st.sidebar.caption(f"Total colecciones: {len(collections)}")

# ─────────────────────────────────────────────────────────────
# Load selected collection into DataFrame
# ─────────────────────────────────────────────────────────────
df = _collection_to_df(client, selected_col)

tab_docs, tab_search, tab_charts, tab_hist = st.tabs(
    ["📋 Documentos", "🔍 Búsqueda", "📊 Gráficas", "📐 Distancias"]
)

# ─────────────────────────────────────────────────────────────
# Tab 1 - Full documents table
# ─────────────────────────────────────────────────────────────
with tab_docs:
    st.subheader(f"Colección: `{selected_col}`")

    if df.empty:
        st.info("Esta colección está vacía.")
    else:
        st.caption(f"{len(df)} documentos indexados")

        # Truncate content for display
        display_df = df.copy()
        display_df["content"] = display_df["content"].str[:150] + "…"
        st.dataframe(display_df, use_container_width=True, height=450)

        # Export CSV
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Exportar CSV",
            data=csv,
            file_name=f"{selected_col}.csv",
            mime="text/csv",
        )

# ─────────────────────────────────────────────────────────────
# Tab 2 - Semantic similarity search
# ─────────────────────────────────────────────────────────────
with tab_search:
    st.subheader("Búsqueda por similitud semántica")

    query = st.text_input("Consulta", placeholder="Escribe aquí para buscar documentos similares…")
    n_results = st.slider("Número de resultados", min_value=1, max_value=20, value=5)

    if st.button("🔍 Buscar", disabled=not query):
        col = client.get_collection(selected_col, embedding_function=_get_embedding_fn())
        n_available = col.count()
        if n_available == 0:
            st.info("La colección está vacía.")
        else:
            n_query = min(n_results, n_available)
            results = col.query(
                query_texts=[query],
                n_results=n_query,
                include=["documents", "metadatas", "distances"],
            )
            _log.info("RAG Explorer search | col=%s query_len=%d n=%d", selected_col, len(query), n_query)

            rows = []
            distances = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                similarity_pct = round((1 - dist) * 100, 1)
                row = {
                    "Similitud %": similarity_pct,
                    "Distancia coseno": round(dist, 4),
                    "content": doc[:200] + ("…" if len(doc) > 200 else ""),
                }
                row.update(meta or {})
                rows.append(row)
                distances.append(dist)

            result_df = pd.DataFrame(rows)
            st.dataframe(result_df, use_container_width=True, height=350)

            # Store distances for the histogram tab
            st.session_state["_explorer_distances"] = distances
            st.session_state["_explorer_query"] = query

# ─────────────────────────────────────────────────────────────
# Tab 3 - Charts
# ─────────────────────────────────────────────────────────────
with tab_charts:
    st.subheader("Análisis de la colección")

    if df.empty:
        st.info("No hay datos en esta colección.")
    else:
        # CEFR level distribution (only conversation collections have 'level')
        if "level" in df.columns:
            level_counts = (
                df["level"]
                .dropna()
                .value_counts()
                .reset_index()
                .rename(columns={"index": "level", "count": "count"})
            )
            # Handle pandas version differences
            if "level" not in level_counts.columns:
                level_counts.columns = ["level", "count"]
            fig_levels = px.bar(
                level_counts,
                x="level",
                y="count",
                title="Distribución de niveles CEFR",
                color="level",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_levels.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig_levels, use_container_width=True)

        # Topic frequency (topics field is a comma-separated string)
        if "topics" in df.columns:
            all_topics = (
                df["topics"]
                .dropna()
                .str.split(", ")
                .explode()
                .str.strip()
                .loc[lambda s: s != ""]
            )
            if not all_topics.empty:
                topic_counts = (
                    all_topics.value_counts()
                    .head(20)
                    .reset_index()
                )
                topic_counts.columns = ["topic", "count"]
                fig_topics = px.bar(
                    topic_counts,
                    x="count",
                    y="topic",
                    orientation="h",
                    title="Top 20 temas más frecuentes",
                    color="count",
                    color_continuous_scale="Blues",
                )
                fig_topics.update_layout(yaxis={"categoryorder": "total ascending"}, height=500)
                st.plotly_chart(fig_topics, use_container_width=True)

        # Session timeline (turns by timestamp)
        if "timestamp" in df.columns:
            timeline_df = df[["timestamp"]].copy().dropna()
            if not timeline_df.empty:
                try:
                    timeline_df["timestamp"] = pd.to_datetime(timeline_df["timestamp"])
                    timeline_df = timeline_df.sort_values("timestamp")
                    timeline_df["turn_index"] = range(1, len(timeline_df) + 1)
                    fig_time = px.line(
                        timeline_df,
                        x="timestamp",
                        y="turn_index",
                        title="Turnos indexados a lo largo del tiempo",
                        markers=True,
                    )
                    fig_time.update_layout(height=300)
                    st.plotly_chart(fig_time, use_container_width=True)
                except Exception:
                    pass  # If timestamp parsing fails, skip chart

        # Role distribution (for conversation collections)
        if "role" in df.columns:
            role_counts = df["role"].value_counts().reset_index()
            role_counts.columns = ["role", "count"]
            fig_roles = px.pie(
                role_counts,
                names="role",
                values="count",
                title="Distribución user / assistant",
                color_discrete_map={"user": "#2196F3", "assistant": "#4CAF50"},
            )
            fig_roles.update_layout(height=300)
            st.plotly_chart(fig_roles, use_container_width=True)

# ─────────────────────────────────────────────────────────────
# Tab 4 - Cosine distance histogram (from last search)
# ─────────────────────────────────────────────────────────────
with tab_hist:
    st.subheader("Histograma de distancias coseno")

    distances = st.session_state.get("_explorer_distances")
    last_query = st.session_state.get("_explorer_query", "")

    if not distances:
        st.info("Realiza una búsqueda en la pestaña 🔍 Búsqueda para ver el histograma de distancias.")
    else:
        st.caption(f"Última consulta: *\"{last_query}\"* · {len(distances)} resultados")

        dist_df = pd.DataFrame({"distancia_coseno": distances})
        fig_hist = px.histogram(
            dist_df,
            x="distancia_coseno",
            nbins=20,
            title="Distribución de distancias coseno",
            labels={"distancia_coseno": "Distancia coseno"},
            color_discrete_sequence=["#3F51B5"],
        )
        # Threshold line at 0.5 (the retrieval cutoff)
        fig_hist.add_vline(
            x=0.5,
            line_dash="dash",
            line_color="red",
            annotation_text="Umbral 0.5",
            annotation_position="top right",
        )
        fig_hist.update_layout(height=400)
        st.plotly_chart(fig_hist, use_container_width=True)

        st.caption(
            "Distancias por debajo del umbral rojo (< 0.5) son los fragmentos "
            "que el tutor inyecta como contexto en el prompt."
        )
