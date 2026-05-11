"""
pages/1_RAG_Explorer.py - Visual explorer for the ChromaDB RAG store.

Opens its own read-only ChromaDB client against ./rag_store/ so it never
conflicts with the live session client in app.py.

Tabs:
  📋 Documentos  - full table + role filter + chunk length column
  🔍 Búsqueda    - semantic similarity search, expandable full docs
  📊 Gráficas    - CEFR level distribution, topics, timeline, chunk-length histogram
  📐 Distancias  - cosine-distance histogram from the last search
  📈 Métricas    - LLM & RAG metrics aggregated across all saved workspaces
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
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
    help="conv-* = turnos de conversación · docs-* = fragmentos de archivos · methodology-library = global",
)
st.sidebar.markdown("---")
st.sidebar.caption(f"Directorio: `{_RAG_DIR.resolve()}`")
st.sidebar.markdown(f"**{len(collections)} colecciones**")
for col_name in collections:
    try:
        n = client.get_collection(col_name).count()
        if col_name == "methodology-library":
            prefix = "🌐"
        elif col_name.startswith("conv-"):
            prefix = "💬"
        else:
            prefix = "📄"
        st.sidebar.markdown(
            f"<span style='font-size:0.82rem;'>{prefix} `{col_name}` — **{n}** docs</span>",
            unsafe_allow_html=True,
        )
    except Exception:
        pass

# ─────────────────────────────────────────────────────────────
# Load selected collection into DataFrame
# ─────────────────────────────────────────────────────────────
df = _collection_to_df(client, selected_col)

tab_docs, tab_search, tab_charts, tab_hist, tab_metrics = st.tabs(
    ["📋 Documentos", "🔍 Búsqueda", "📊 Gráficas", "📐 Distancias", "📈 Métricas"]
)

# ─────────────────────────────────────────────────────────────
# Tab 1 - Full documents table
# ─────────────────────────────────────────────────────────────
with tab_docs:
    st.subheader(f"Colección: `{selected_col}`")

    if df.empty:
        st.info("Esta colección está vacía.")
    else:
        # ── Filters ────────────────────────────────────────
        filter_df = df.copy()
        fcol1, fcol2 = st.columns([2, 3])
        with fcol1:
            if "role" in filter_df.columns:
                roles = ["(todos)"] + sorted(filter_df["role"].dropna().unique().tolist())
                chosen_role = st.selectbox("Filtrar por rol", roles, key="docs_role_filter")
                if chosen_role != "(todos)":
                    filter_df = filter_df[filter_df["role"] == chosen_role]
        with fcol2:
            if "level" in filter_df.columns:
                levels = ["(todos)"] + sorted(filter_df["level"].dropna().unique().tolist())
                chosen_level = st.selectbox("Filtrar por nivel", levels, key="docs_level_filter")
                if chosen_level != "(todos)":
                    filter_df = filter_df[filter_df["level"] == chosen_level]

        st.caption(f"{len(filter_df)} / {len(df)} documentos")

        # Add chunk length column and truncate content for display
        display_df = filter_df.copy()
        display_df.insert(1, "chars", display_df["content"].str.len())
        display_df["content"] = display_df["content"].str[:150] + "…"
        st.dataframe(display_df, width='stretch', height=420)

        # Export CSV (full content, no truncation)
        export_df = filter_df.copy()
        export_df.insert(1, "chars", export_df["content"].str.len())
        csv = export_df.to_csv(index=False).encode("utf-8")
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
            st.dataframe(result_df, width='stretch', height=350)

            # Expandable full-content view
            with st.expander("📄 Ver documentos completos"):
                for i, (doc, dist) in enumerate(
                    zip(results["documents"][0], results["distances"][0])
                ):
                    sim = round((1 - dist) * 100, 1)
                    st.markdown(f"**#{i + 1} — {sim}% similitud** · {len(doc)} chars")
                    st.text_area(
                        f"doc_{i}",
                        value=doc,
                        height=120,
                        label_visibility="collapsed",
                        key=f"fulldoc_{selected_col}_{i}",
                    )
                    st.divider()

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
            st.plotly_chart(fig_levels, width='stretch')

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
                st.plotly_chart(fig_topics, width='stretch')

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
                    st.plotly_chart(fig_time, width='stretch')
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
            st.plotly_chart(fig_roles, width='stretch')

        # Chunk length distribution (all collections)
        df["_chars"] = df["content"].str.len()
        mean_chars = df["_chars"].mean()
        fig_len = px.histogram(
            df,
            x="_chars",
            nbins=40,
            title="Distribución de longitud de fragmentos (caracteres)",
            labels={"_chars": "Caracteres"},
            color_discrete_sequence=["#3F51B5"],
        )
        fig_len.add_vline(
            x=mean_chars,
            line_dash="dash",
            line_color="orange",
            annotation_text=f"Media: {mean_chars:.0f}",
            annotation_position="top right",
        )
        fig_len.update_layout(height=320)
        st.plotly_chart(fig_len, width='stretch')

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
        st.plotly_chart(fig_hist, width='stretch')

        st.caption(
            "Distancias por debajo del umbral rojo (< 0.5) son los fragmentos "
            "que el tutor inyecta como contexto en el prompt."
        )

# ─────────────────────────────────────────────────────────────
# Tab 5 - Workspace metrics (LLM & RAG aggregated from JSON files)
# ─────────────────────────────────────────────────────────────
_WORKSPACES_DIR = Path("./workspaces")
_LEVEL_ORDER = ["A1", "A2", "B1", "B2", "C1", "C2"]
_LEVEL_COLORS_MAP = {
    "A1": "#4CAF50", "A2": "#8BC34A",
    "B1": "#2196F3", "B2": "#3F51B5",
    "C1": "#9C27B0", "C2": "#F44336",
}


def _load_workspace_metrics() -> list[dict]:
    """Load persisted metrics from all workspace JSON files."""
    if not _WORKSPACES_DIR.exists():
        return []
    rows = []
    index_path = _WORKSPACES_DIR / "index.json"
    name_map: dict[str, str] = {}
    if index_path.exists():
        try:
            for entry in json.loads(index_path.read_text(encoding="utf-8")):
                name_map[entry["id"]] = entry.get("name", entry["id"])
        except Exception:
            pass

    for ws_file in sorted(_WORKSPACES_DIR.glob("*.json")):
        if ws_file.name == "index.json":
            continue
        try:
            data = json.loads(ws_file.read_text(encoding="utf-8"))
        except Exception:
            continue
        ws_id = ws_file.stem
        rows.append({
            "id": ws_id,
            "name": name_map.get(ws_id, ws_id),
            "llm_call_count": data.get("llm_call_count", 0),
            "llm_total_time_ms": data.get("llm_total_time_ms", 0.0),
            "llm_min_duration_ms": data.get("llm_min_duration_ms"),
            "llm_max_duration_ms": data.get("llm_max_duration_ms", 0.0),
            "llm_errors": data.get("llm_errors", 0),
            "llm_total_input_tokens_est": data.get("llm_total_input_tokens_est", 0),
            "llm_total_output_tokens_est": data.get("llm_total_output_tokens_est", 0),
            "llm_total_cost_usd": data.get("llm_total_cost_usd", 0.0),
            "llm_model_name": data.get("llm_model_name", "—"),
            "llm_calls_by_level": data.get("llm_calls_by_level", {}),
            "rag_retrieval_count": data.get("rag_retrieval_count", 0),
            "rag_hit_count": data.get("rag_hit_count", 0),
            "rag_distance_sum": data.get("rag_distance_sum", 0.0),
            "rag_distance_n": data.get("rag_distance_n", 0),
        })
    return rows


with tab_metrics:
    st.subheader("📈 Métricas de workspaces")
    ws_metrics = _load_workspace_metrics()

    if not ws_metrics:
        st.info(
            "No se encontraron datos de workspaces en `./workspaces/`. "
            "Inicia conversaciones en la app principal para generar métricas."
        )
    else:
        # ── Aggregate totals ──────────────────────────────────
        total_calls   = sum(w["llm_call_count"] for w in ws_metrics)
        total_time_ms = sum(w["llm_total_time_ms"] for w in ws_metrics)
        total_in_tok  = sum(w["llm_total_input_tokens_est"] for w in ws_metrics)
        total_out_tok = sum(w["llm_total_output_tokens_est"] for w in ws_metrics)
        total_cost    = sum(w["llm_total_cost_usd"] for w in ws_metrics)
        total_errors  = sum(w["llm_errors"] for w in ws_metrics)
        total_rag_ret = sum(w["rag_retrieval_count"] for w in ws_metrics)
        total_rag_hit = sum(w["rag_hit_count"] for w in ws_metrics)

        global_avg_ms = (total_time_ms / total_calls) if total_calls else 0.0
        global_hit_pct = int(total_rag_hit / total_rag_ret * 100) if total_rag_ret else 0

        st.markdown("#### Totales globales")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Llamadas LLM", f"{total_calls:,}")
        g2.metric("Tiempo medio", f"{global_avg_ms:.0f} ms")
        g3.metric("Errores", total_errors)
        g4.metric("Costo total est.", f"${total_cost:.4f}")

        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Tokens entrada ~", f"{total_in_tok:,}")
        g2.metric("Tokens salida ~", f"{total_out_tok:,}")
        g3.metric("RAG recuperaciones", total_rag_ret)
        g4.metric("RAG hit rate", f"{global_hit_pct}%")

        st.markdown("---")

        # ── Per-workspace summary table ───────────────────────
        st.markdown("#### Por workspace")
        summary_rows = []
        for w in ws_metrics:
            calls = w["llm_call_count"]
            avg_ms = (w["llm_total_time_ms"] / calls) if calls else 0.0
            dist_n = w["rag_distance_n"]
            avg_sim = int((1 - w["rag_distance_sum"] / dist_n) * 100) if dist_n else 0
            summary_rows.append({
                "Workspace": w["name"],
                "Llamadas": calls,
                "Avg latencia (ms)": round(avg_ms),
                "Tokens entrada ~": w["llm_total_input_tokens_est"],
                "Tokens salida ~": w["llm_total_output_tokens_est"],
                "Costo ($)": round(w["llm_total_cost_usd"], 5),
                "RAG hits": w["rag_hit_count"],
                "Sim. media RAG": f"{avg_sim}%",
                "Errores": w["llm_errors"],
                "Modelo": w["llm_model_name"].split("/")[-1] if "/" in w["llm_model_name"] else w["llm_model_name"],
            })
        st.dataframe(pd.DataFrame(summary_rows), width='stretch')

        st.markdown("---")

        # ── Llamadas por nivel (stacked bar) ─────────────────
        st.markdown("#### Llamadas LLM por nivel CEFR")
        level_agg: dict[str, dict[str, int]] = {}
        for w in ws_metrics:
            for lv, cnt in w["llm_calls_by_level"].items():
                level_agg.setdefault(lv, {})[w["name"]] = (
                    level_agg.get(lv, {}).get(w["name"], 0) + cnt
                )

        if level_agg:
            ws_names = [w["name"] for w in ws_metrics]
            fig_bar = go.Figure()
            for lv in _LEVEL_ORDER:
                if lv not in level_agg:
                    continue
                fig_bar.add_trace(go.Bar(
                    name=lv,
                    x=ws_names,
                    y=[level_agg[lv].get(w["name"], 0) for w in ws_metrics],
                    marker_color=_LEVEL_COLORS_MAP.get(lv, "#999"),
                ))
            fig_bar.update_layout(
                barmode="stack",
                title="Llamadas por nivel y workspace",
                height=350,
                legend_title="Nivel CEFR",
            )
            st.plotly_chart(fig_bar, width='stretch')
        else:
            st.info("Aún no hay datos de llamadas por nivel.")

        # ── Costo acumulado por workspace (bar) ───────────────
        if total_cost > 0:
            st.markdown("#### Costo estimado por workspace")
            cost_df = pd.DataFrame([
                {"Workspace": w["name"], "Costo USD": round(w["llm_total_cost_usd"], 6)}
                for w in ws_metrics
            ])
            fig_cost = px.bar(
                cost_df, x="Workspace", y="Costo USD",
                title="Costo estimado acumulado (USD)",
                color="Costo USD", color_continuous_scale="Reds",
                text_auto=".5f",
            )
            fig_cost.update_layout(height=320)
            st.plotly_chart(fig_cost, width='stretch')

        # ── Tokens por workspace ──────────────────────────────
        st.markdown("#### Tokens por workspace")
        tok_rows = []
        for w in ws_metrics:
            tok_rows.append({"Workspace": w["name"], "tipo": "Entrada", "tokens": w["llm_total_input_tokens_est"]})
            tok_rows.append({"Workspace": w["name"], "tipo": "Salida",  "tokens": w["llm_total_output_tokens_est"]})
        if tok_rows:
            fig_tok = px.bar(
                pd.DataFrame(tok_rows),
                x="Workspace", y="tokens", color="tipo", barmode="group",
                title="Tokens estimados (entrada vs salida)",
                color_discrete_map={"Entrada": "#2196F3", "Salida": "#4CAF50"},
            )
            fig_tok.update_layout(height=320)
            st.plotly_chart(fig_tok, width='stretch')
