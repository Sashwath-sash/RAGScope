"""Streamlit interface for the RAGScope retrieval workbench."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from ragscope.chunking import ChunkConfig, chunk_document
from ragscope.ingestion import IngestionError, extract_document
from ragscope.retrieval import (
    OpenAIEmbeddingProvider,
    RetrievalEngine,
    RetrievalMethod,
)
from ragscope.workbench import (
    MethodComparison,
    compare_retrieval_methods,
    find_relevant_chunk_ids,
)

SAMPLE_PATH = Path(__file__).parent / "samples" / "ragscope_handbook.md"
METHOD_LABELS = {
    RetrievalMethod.KEYWORD: "Keyword · BM25",
    RetrievalMethod.VECTOR: "Vector · cosine similarity",
    RetrievalMethod.HYBRID: "Hybrid · reciprocal rank fusion",
}
METHOD_COLORS = {
    "Keyword · BM25": "#D9785D",
    "Vector · cosine similarity": "#3D7B74",
    "Hybrid · reciprocal rank fusion": "#735D8F",
}


def main() -> None:
    st.set_page_config(
        page_title="RAGScope · Retrieval Workbench",
        page_icon="◌",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _render_header()

    with st.sidebar:
        st.markdown("### Retrieval controls")
        chunk_size = st.slider(
            "Chunk size",
            min_value=80,
            max_value=500,
            value=220,
            step=20,
            help="Maximum number of words in each passage.",
        )
        overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=min(120, chunk_size - 20),
            value=min(40, chunk_size - 20),
            step=10,
            help="Words repeated between neighbouring chunks.",
        )
        top_k = st.slider(
            "Top K results",
            min_value=1,
            max_value=10,
            value=3,
            help="How many passages each method should return.",
        )
        st.divider()
        st.markdown("**Day 1 scope**")
        st.caption(
            "This build compares retrieval. Grounded LLM answers and citation "
            "validation arrive in Day 2."
        )

    source_mode = st.radio(
        "Document source",
        ("Bundled sample", "Upload a document"),
        horizontal=True,
        label_visibility="collapsed",
    )
    filename, payload = _select_document(source_mode)
    if payload is None:
        _render_empty_state()
        return

    try:
        config = ChunkConfig(
            size=chunk_size,
            overlap=overlap,
            min_tail_words=min(30, max(10, chunk_size // 5)),
        )
        document, chunks = _prepare_document(filename, payload, config)
    except IngestionError as exc:
        st.error(str(exc))
        return

    engine = _get_engine(document.document_id, config, chunks)
    _render_document_summary(document, chunks, config)

    with st.form("retrieval-query", border=False):
        question = st.text_input(
            "Question",
            value="Which retrieval method combines keyword and semantic ranking?",
            placeholder="Ask something that is answered by the document…",
        )
        expected_phrase = st.text_input(
            "Expected evidence phrase · optional",
            value="Reciprocal Rank Fusion",
            placeholder="Paste a short phrase containing the correct evidence",
            help=(
                "When provided, RAGScope treats chunks containing this phrase as "
                "ground truth and calculates retrieval metrics."
            ),
        )
        submitted = st.form_submit_button(
            "Compare retrieval methods",
            type="primary",
            use_container_width=False,
        )

    if submitted:
        if not question.strip():
            st.warning("Enter a question before running the comparison.")
        else:
            relevant_ids = find_relevant_chunk_ids(chunks, expected_phrase)
            with st.spinner("Ranking evidence with three retrieval methods…"):
                comparisons = compare_retrieval_methods(
                    engine,
                    question,
                    top_k=top_k,
                    relevant_chunk_ids=relevant_ids or None,
                )
            st.session_state["last_comparison"] = {
                "document_id": document.document_id,
                "question": question,
                "expected_phrase": expected_phrase,
                "relevant_ids": relevant_ids,
                "comparisons": comparisons,
                "top_k": top_k,
            }

    comparison_state = st.session_state.get("last_comparison")
    if (
        comparison_state
        and comparison_state["document_id"] == document.document_id
    ):
        if (
            comparison_state["expected_phrase"].strip()
            and not comparison_state["relevant_ids"]
        ):
            st.warning(
                "The expected phrase was not found in any chunk, so formal "
                "retrieval metrics are unavailable for this run."
            )
        _render_comparison(
            comparison_state["comparisons"],
            comparison_state["top_k"],
            has_ground_truth=bool(comparison_state["relevant_ids"]),
        )
    else:
        _render_method_preview()


@st.cache_data(show_spinner=False)
def _prepare_document(filename: str, payload: bytes, config: ChunkConfig):
    document = extract_document(filename, payload)
    return document, chunk_document(document, config)


def _get_engine(document_id: str, config: ChunkConfig, chunks):
    engine_key = (document_id, config.size, config.overlap, config.min_tail_words)
    if st.session_state.get("engine_key") != engine_key:
        try:
            embedder = OpenAIEmbeddingProvider()
        except Exception:
            embedder = None
        st.session_state["retrieval_engine"] = RetrievalEngine(
            chunks,
            embedder=embedder,
        )
        st.session_state["engine_key"] = engine_key
        st.session_state.pop("last_comparison", None)
    return st.session_state["retrieval_engine"]


def _select_document(source_mode: str) -> tuple[str, bytes | None]:
    if source_mode == "Bundled sample":
        return SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()

    uploaded = st.file_uploader(
        "Upload PDF, TXT, or Markdown",
        type=["pdf", "txt", "md"],
        help="Files are processed in memory and limited to 15 MB.",
    )
    if uploaded is None:
        return "", None
    return uploaded.name, uploaded.getvalue()


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">Observable retrieval, not another PDF chatbot</div>
          <h1>RAGScope</h1>
          <p>
            Compare what keyword, vector, and hybrid search retrieve—then
            measure whether the correct evidence actually reached the top.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_summary(document, chunks, config: ChunkConfig) -> None:
    total_words = sum(chunk.word_count for chunk in chunks)
    columns = st.columns(4)
    columns[0].metric("Document", document.name)
    columns[1].metric("Pages", len(document.pages))
    columns[2].metric("Chunks", len(chunks))
    columns[3].metric("Indexed words", f"{total_words:,}")
    st.caption(
        f"Chunk configuration: {config.size} words · {config.overlap}-word overlap"
    )
    st.divider()


def _render_comparison(
    comparisons: tuple[MethodComparison, ...],
    top_k: int,
    *,
    has_ground_truth: bool,
) -> None:
    st.markdown("## Comparison")
    rows = []
    for comparison in comparisons:
        label = METHOD_LABELS[comparison.method]
        if not comparison.succeeded:
            rows.append(
                {
                    "Method": label,
                    "Status": "Unavailable",
                    f"Hit@{top_k}": None,
                    f"Precision@{top_k}": None,
                    f"Recall@{top_k}": None,
                    "MRR": None,
                    f"nDCG@{top_k}": None,
                    "Latency (ms)": None,
                }
            )
            continue

        metrics = comparison.metrics
        rows.append(
            {
                "Method": label,
                "Status": f"{len(comparison.run.results)} results",
                f"Hit@{top_k}": metrics.hit_rate_at_k if metrics else None,
                f"Precision@{top_k}": metrics.precision_at_k if metrics else None,
                f"Recall@{top_k}": metrics.recall_at_k if metrics else None,
                "MRR": metrics.mean_reciprocal_rank if metrics else None,
                f"nDCG@{top_k}": metrics.ndcg_at_k if metrics else None,
                "Latency (ms)": round(comparison.run.latency_ms, 2),
            }
        )

    frame = pd.DataFrame(rows)
    st.dataframe(
        frame,
        use_container_width=True,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%.3f")
            for column in frame.columns
            if column not in {"Method", "Status"}
        },
    )

    successful_rows = frame[frame["Latency (ms)"].notna()]
    chart_left, chart_right = st.columns(2)
    with chart_left:
        latency_chart = px.bar(
            successful_rows,
            x="Method",
            y="Latency (ms)",
            color="Method",
            color_discrete_map=METHOD_COLORS,
            title="Retrieval latency",
        )
        _style_chart(latency_chart)
        st.plotly_chart(latency_chart, use_container_width=True)

    with chart_right:
        if has_ground_truth:
            metric_name = f"nDCG@{top_k}"
            quality_rows = frame[frame[metric_name].notna()]
            quality_chart = px.bar(
                quality_rows,
                x="Method",
                y=metric_name,
                color="Method",
                color_discrete_map=METHOD_COLORS,
                title="Ranking quality",
                range_y=[0, 1],
            )
            _style_chart(quality_chart)
            st.plotly_chart(quality_chart, use_container_width=True)
        else:
            st.info(
                "Add an expected evidence phrase to calculate Hit@K, "
                "Precision@K, Recall@K, MRR, and nDCG@K."
            )

    st.markdown("## Retrieved evidence")
    tabs = st.tabs([METHOD_LABELS[item.method] for item in comparisons])
    for tab, comparison in zip(tabs, comparisons, strict=True):
        with tab:
            if comparison.error:
                st.error(comparison.error)
                continue
            if not comparison.run.results:
                st.warning("No passages matched this query.")
                continue
            for result in comparison.run.results:
                with st.expander(
                    (
                        f"#{result.rank} · score {result.score:.3f} · "
                        f"{result.chunk.citation_label}"
                    ),
                    expanded=result.rank == 1,
                ):
                    score_columns = st.columns(3)
                    score_columns[0].metric("Combined score", f"{result.score:.3f}")
                    score_columns[1].metric(
                        "Keyword",
                        (
                            f"{result.keyword_score:.3f}"
                            if result.keyword_score is not None
                            else "—"
                        ),
                    )
                    score_columns[2].metric(
                        "Vector",
                        (
                            f"{result.vector_score:.3f}"
                            if result.vector_score is not None
                            else "—"
                        ),
                    )
                    st.write(result.chunk.text)
                    st.caption(f"Chunk ID: {result.chunk.chunk_id}")

    with st.expander("How to read these metrics"):
        st.markdown(
            """
            - **Hit@K:** whether at least one correct chunk appears in the top K.
            - **Precision@K:** the fraction of retrieved positions that are correct.
            - **Recall@K:** how much of the known evidence was retrieved.
            - **MRR:** rewards placing the first correct chunk near rank one.
            - **nDCG@K:** measures whether relevant chunks appear in the best order.
            """
        )


def _render_method_preview() -> None:
    st.markdown("### Three views of the same question")
    columns = st.columns(3)
    previews = (
        (
            "01",
            "Keyword",
            "Matches exact terms with BM25. Strong for names, codes, and phrases.",
        ),
        (
            "02",
            "Vector",
            "Matches meaning with embeddings and cosine similarity.",
        ),
        (
            "03",
            "Hybrid",
            "Fuses both rankings so exact wording and semantic meaning contribute.",
        ),
    )
    for column, (number, title, copy) in zip(columns, previews, strict=True):
        column.markdown(
            f"""
            <div class="method-card">
              <span>{number}</span>
              <h3>{title}</h3>
              <p>{copy}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_empty_state() -> None:
    st.info("Upload a PDF, TXT, or Markdown document to begin.")


def _style_chart(figure) -> None:
    figure.update_layout(
        showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif", "color": "#302F2B"},
        margin={"l": 20, "r": 20, "t": 55, "b": 20},
    )
    figure.update_xaxes(title=None, showgrid=False)
    figure.update_yaxes(gridcolor="#E8E2D8")


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp { background: #F7F4EE; color: #302F2B; }
          .block-container { max-width: 1180px; padding-top: 2.5rem; }
          .hero { padding: 1.5rem 0 2.25rem; max-width: 820px; }
          .hero .eyebrow {
            color: #B6543D; font-size: .76rem; font-weight: 700;
            letter-spacing: .12em; text-transform: uppercase;
          }
          .hero h1 {
            color: #22211E; font-size: clamp(3.4rem, 8vw, 6.8rem);
            letter-spacing: -.07em; line-height: .92; margin: .45rem 0 1rem;
          }
          .hero p {
            color: #666157; font-size: 1.18rem; line-height: 1.65;
            max-width: 700px;
          }
          .method-card {
            background: #FFFDF8; border: 1px solid #E4DED3;
            border-radius: 18px; min-height: 190px; padding: 1.35rem;
          }
          .method-card span {
            color: #B6543D; font-size: .75rem; font-weight: 700;
            letter-spacing: .1em;
          }
          .method-card h3 { margin: 2rem 0 .5rem; color: #292824; }
          .method-card p { color: #706A60; line-height: 1.55; }
          [data-testid="stMetric"] {
            background: #FFFDF8; border: 1px solid #E4DED3;
            border-radius: 14px; padding: .9rem 1rem;
          }
          [data-testid="stSidebar"] { background: #EEE9E0; }
          .stButton > button, .stFormSubmitButton > button {
            border-radius: 999px; font-weight: 700;
          }
          footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
