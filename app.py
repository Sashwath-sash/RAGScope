"""Streamlit interface for the RAGScope local RAG workbench."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from ragscope.chunking import ChunkConfig, chunk_document
from ragscope.generation import (
    GroundedAnswer,
    GroundedAnswerService,
    OllamaAnswerProvider,
)
from ragscope.ingestion import IngestionError, extract_document
from ragscope.retrieval import (
    LocalCrossEncoderReranker,
    LocalEmbeddingProvider,
    RetrievalEngine,
    RetrievalMethod,
    RetrievalResult,
)
from ragscope.workbench import (
    MethodComparison,
    compare_retrieval_methods,
    find_relevant_chunk_ids,
)

SAMPLE_PATH = Path(__file__).parent / "samples" / "ragscope_handbook.md"
METHOD_LABELS = {
    RetrievalMethod.KEYWORD: "Keyword",
    RetrievalMethod.VECTOR: "Vector",
    RetrievalMethod.HYBRID: "Hybrid + reranker",
}


def main() -> None:
    st.set_page_config(
        page_title="RAGScope - Local RAG Workbench",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _render_header()

    with st.sidebar:
        st.markdown("### Pipeline controls")
        mode = st.radio(
            "Workspace",
            ("Ask", "Compare"),
            captions=(
                "Get one grounded answer",
                "Inspect retrieval methods",
            ),
        )
        chunk_size = st.slider(
            "Chunk size",
            min_value=80,
            max_value=400,
            value=180,
            step=20,
            help="Target words per sentence-aware passage.",
        )
        overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=min(100, chunk_size - 20),
            value=min(30, chunk_size - 20),
            step=10,
        )
        top_k = st.slider("Evidence passages", 1, 6, 3)
        st.divider()
        st.caption("LOCAL PIPELINE")
        st.markdown(
            """
            <div class="pipeline-list">
              <span>BM25</span><span>BGE embeddings</span>
              <span>RRF fusion</span><span>Cross-encoder</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("No API key is required for retrieval.")

    source_mode = st.radio(
        "Document source",
        ("Bundled sample", "Upload document"),
        horizontal=True,
        label_visibility="collapsed",
    )
    filename, payload = _select_document(source_mode)
    if payload is None:
        st.info("Upload a PDF, TXT, or Markdown document to begin.")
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

    if mode == "Ask":
        _render_ask_workspace(
            document.document_id,
            engine,
            top_k,
            is_sample=source_mode == "Bundled sample",
        )
    else:
        _render_compare_workspace(
            document.document_id,
            chunks,
            engine,
            top_k,
            is_sample=source_mode == "Bundled sample",
        )


@st.cache_data(show_spinner=False)
def _prepare_document(filename: str, payload: bytes, config: ChunkConfig):
    document = extract_document(filename, payload)
    return document, chunk_document(document, config)


def _get_engine(document_id: str, config: ChunkConfig, chunks):
    engine_key = (document_id, config.size, config.overlap, config.min_tail_words)
    if st.session_state.get("engine_key") != engine_key:
        st.session_state["retrieval_engine"] = RetrievalEngine(
            chunks,
            embedder=LocalEmbeddingProvider(),
            reranker=LocalCrossEncoderReranker(),
            candidate_multiplier=4,
        )
        st.session_state["engine_key"] = engine_key
        st.session_state.pop("last_answer", None)
        st.session_state.pop("last_comparison", None)
    return st.session_state["retrieval_engine"]


@st.cache_resource(show_spinner=False)
def _get_answer_service() -> GroundedAnswerService:
    return GroundedAnswerService(primary=OllamaAnswerProvider())


def _render_ask_workspace(
    document_id: str,
    engine: RetrievalEngine,
    top_k: int,
    *,
    is_sample: bool,
) -> None:
    st.markdown("## Ask the document")
    st.caption(
        "Hybrid retrieval finds evidence, a cross-encoder reranks it, and the "
        "answer is checked against real source citations."
    )
    with st.form("ask-form", border=False):
        question = st.text_input(
            "Question",
            value=(
                "How does hybrid retrieval combine lexical and semantic search?"
                if is_sample
                else ""
            ),
            placeholder="Ask a question answered by the uploaded document...",
        )
        submitted = st.form_submit_button("Find grounded answer", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            with st.spinner(
                "Retrieving, deduplicating, reranking, and checking citations..."
            ):
                run = engine.search(question, RetrievalMethod.HYBRID, top_k=top_k)
                answer = _get_answer_service().answer(question, run.results)
            st.session_state["last_answer"] = {
                "document_id": document_id,
                "run": run,
                "answer": answer,
            }

    state = st.session_state.get("last_answer")
    if state and state["document_id"] == document_id:
        _render_answer(state["answer"], state["run"].results, engine)
    else:
        _render_ask_empty_state()


def _render_answer(
    answer: GroundedAnswer,
    evidence: tuple[RetrievalResult, ...],
    engine: RetrievalEngine,
) -> None:
    st.markdown("### Answer")
    with st.container(border=True):
        status = "Insufficient evidence" if answer.refused else "Grounded response"
        st.markdown(f'<div class="answer-kicker">{status}</div>', unsafe_allow_html=True)
        st.markdown(answer.text)
        citation_labels = "  ·  ".join(
            f"[{citation.number}] {citation.label}" for citation in answer.citations
        )
        if citation_labels:
            st.caption(citation_labels)

    if answer.warning:
        st.info(
            "A local Ollama model was not available, so RAGScope used its "
            "deterministic evidence synthesizer. Retrieval and citations remain local."
        )
    if engine.last_reranker_error:
        st.warning(
            "The cross-encoder was unavailable, so hybrid results used RRF order. "
            f"{engine.last_reranker_error}"
        )

    left, middle, right = st.columns(3)
    left.metric("Sources cited", len(answer.citations))
    middle.metric("Citation validity", f"{answer.citation_validity:.0%}")
    right.metric("Answer latency", f"{answer.latency_ms:.0f} ms")

    st.markdown("### Evidence")
    for number, result in enumerate(evidence, start=1):
        _render_evidence_card(result, number=number)

    with st.expander("Technical trace"):
        st.markdown(
            f"""
            - **Answer backend:** {answer.model_name} ({answer.mode})
            - **Citation coverage:** {answer.citation_coverage:.0%}
            - **Retrieved passages:** {len(evidence)}
            - **Vector index cached:** {"yes" if engine.vector_index_ready else "no"}
            """
        )


def _render_ask_empty_state() -> None:
    st.markdown(
        """
        <div class="empty-panel">
          <div>01</div><strong>Retrieve broadly</strong>
          <p>BM25 and semantic search find candidates.</p>
          <div>02</div><strong>Rerank precisely</strong>
          <p>A local cross-encoder removes weak matches.</p>
          <div>03</div><strong>Answer with proof</strong>
          <p>Every source marker maps to real evidence.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_compare_workspace(
    document_id: str,
    chunks,
    engine: RetrievalEngine,
    top_k: int,
    *,
    is_sample: bool,
) -> None:
    st.markdown("## Retrieval laboratory")
    st.caption(
        "Use this view to understand why keyword, vector, and reranked hybrid "
        "search return different evidence."
    )
    with st.form("compare-form", border=False):
        question = st.text_input(
            "Comparison question",
            value=(
                "Which retrieval method combines keyword and semantic ranking?"
                if is_sample
                else ""
            ),
        )
        expected_phrase = st.text_input(
            "Expected evidence phrase - optional evaluation label",
            placeholder="Paste a phrase known to occur in the correct passage",
        )
        submitted = st.form_submit_button("Run comparison", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question first.")
        else:
            relevant_ids = find_relevant_chunk_ids(chunks, expected_phrase)
            with st.spinner("Running three retrieval strategies..."):
                comparisons = compare_retrieval_methods(
                    engine,
                    question,
                    top_k=top_k,
                    relevant_chunk_ids=relevant_ids or None,
                )
            st.session_state["last_comparison"] = {
                "document_id": document_id,
                "comparisons": comparisons,
                "relevant_ids": relevant_ids,
                "expected_phrase": expected_phrase,
                "top_k": top_k,
            }

    state = st.session_state.get("last_comparison")
    if state and state["document_id"] == document_id:
        _render_comparison(
            state["comparisons"],
            state["top_k"],
            has_ground_truth=bool(state["relevant_ids"]),
        )
        if state["expected_phrase"].strip() and not state["relevant_ids"]:
            st.warning("The expected phrase was not found; metrics were not calculated.")
    else:
        st.info("Run a comparison to inspect each method's top evidence.")


def _render_comparison(
    comparisons: tuple[MethodComparison, ...],
    top_k: int,
    *,
    has_ground_truth: bool,
) -> None:
    columns = st.columns(len(comparisons))
    for column, comparison in zip(columns, comparisons, strict=True):
        with column, st.container(border=True):
            st.markdown(f"#### {METHOD_LABELS[comparison.method]}")
            if comparison.error:
                st.error(comparison.error)
                continue
            run = comparison.run
            st.metric("Latency", f"{run.latency_ms:.1f} ms")
            if run.results:
                top = run.results[0]
                st.caption(f"TOP SOURCE · {top.chunk.citation_label}")
                st.write(_snippet(top.chunk.text, 260))
            else:
                st.caption("No exact evidence was found.")

    if has_ground_truth:
        rows = []
        for comparison in comparisons:
            if comparison.metrics is None:
                continue
            metric = comparison.metrics
            rows.append(
                {
                    "Method": METHOD_LABELS[comparison.method],
                    f"Hit@{top_k}": metric.hit_rate_at_k,
                    f"Precision@{top_k}": metric.precision_at_k,
                    f"Recall@{top_k}": metric.recall_at_k,
                    "MRR": metric.mean_reciprocal_rank,
                    f"nDCG@{top_k}": metric.ndcg_at_k,
                }
            )
        st.markdown("### Evaluation")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            use_container_width=True,
            column_config={
                column: st.column_config.NumberColumn(format="%.3f")
                for column in rows[0]
                if column != "Method"
            }
            if rows
            else None,
        )
    else:
        st.caption(
            "Add an expected evidence phrase when you want formal Hit@K, "
            "Precision@K, Recall@K, MRR, and nDCG metrics."
        )

    tabs = st.tabs([METHOD_LABELS[item.method] for item in comparisons])
    for tab, comparison in zip(tabs, comparisons, strict=True):
        with tab:
            if comparison.error:
                st.error(comparison.error)
            elif not comparison.run.results:
                st.info("No matching passages.")
            else:
                for result in comparison.run.results:
                    _render_evidence_card(result)


def _render_evidence_card(
    result: RetrievalResult,
    *,
    number: int | None = None,
) -> None:
    prefix = f"[{number}] " if number is not None else ""
    title = f"{prefix}{result.chunk.citation_label}"
    with st.expander(title, expanded=result.rank == 1):
        st.write(result.chunk.text)
        score_parts = [f"rank {result.rank}"]
        if result.keyword_score is not None:
            score_parts.append(f"BM25 {result.keyword_score:.3f}")
        if result.vector_score is not None:
            score_parts.append(f"vector {result.vector_score:.3f}")
        if result.fusion_score is not None:
            score_parts.append(f"RRF {result.fusion_score:.3f}")
        if result.reranker_score is not None:
            score_parts.append(f"reranker relevance {result.reranker_score:.3f}")
        st.caption(" · ".join(score_parts))


def _select_document(source_mode: str) -> tuple[str, bytes | None]:
    if source_mode == "Bundled sample":
        return SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()
    uploaded = st.file_uploader(
        "Upload PDF, TXT, or Markdown",
        type=["pdf", "txt", "md"],
        help="Processed locally in memory. Maximum size: 15 MB.",
    )
    if uploaded is None:
        return "", None
    return uploaded.name, uploaded.getvalue()


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">LOCAL · INSPECTABLE · EVALUATED</div>
          <h1>RAGScope</h1>
          <p>
            Ask for a cited answer, then open the pipeline to see exactly
            what keyword, semantic, fusion, and reranking stages contributed.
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
    columns[2].metric("Passages", len(chunks))
    columns[3].metric("Indexed words", f"{total_words:,}")
    st.caption(
        f"Sentence-aware chunks · target {config.size} words · "
        f"{config.overlap}-word overlap"
    )
    st.divider()


def _snippet(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    shortened = text[:limit].rsplit(" ", 1)[0]
    return f"{shortened}..."


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
          .stApp { background: #F5F2EB; color: #272621; }
          .block-container { max-width: 1180px; padding-top: 2.3rem; }
          .hero { max-width: 860px; padding: 1.2rem 0 2rem; }
          .hero .eyebrow {
            color: #A94F38; font-size: .72rem; font-weight: 800;
            letter-spacing: .16em;
          }
          .hero h1 {
            color: #1E1E1A; font-size: clamp(3.4rem, 8vw, 6.6rem);
            letter-spacing: -.065em; line-height: .9; margin: .5rem 0 1rem;
          }
          .hero p {
            color: #625E55; font-size: 1.12rem; line-height: 1.65;
            max-width: 760px;
          }
          .pipeline-list { display: flex; flex-wrap: wrap; gap: .4rem; }
          .pipeline-list span {
            background: #FFFDF8; border: 1px solid #DCD5C9;
            border-radius: 999px; padding: .35rem .65rem; font-size: .74rem;
          }
          .answer-kicker {
            color: #A94F38; font-size: .72rem; font-weight: 800;
            letter-spacing: .12em; margin-bottom: .8rem; text-transform: uppercase;
          }
          .empty-panel {
            display: grid; grid-template-columns: 42px 150px 1fr;
            gap: .8rem 1rem; background: #FFFDF8; border: 1px solid #DED7CB;
            border-radius: 18px; padding: 1.4rem; margin-top: 1.5rem;
          }
          .empty-panel div { color: #A94F38; font-weight: 800; }
          .empty-panel strong { color: #2D2B26; }
          .empty-panel p { color: #6C675E; margin: 0; }
          [data-testid="stMetric"] {
            background: #FFFDF8; border: 1px solid #E1DACE;
            border-radius: 14px; padding: .85rem 1rem;
          }
          [data-testid="stSidebar"] { background: #ECE7DE; }
          .stButton > button, .stFormSubmitButton > button {
            border-radius: 999px; font-weight: 750;
          }
          footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
