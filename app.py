"""Streamlit interface for CiteLens document intelligence."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from citelens.chunking import ChunkConfig, chunk_document
from citelens.generation import (
    GeminiAnswerProvider,
    GroundedAnswer,
    GroundedAnswerService,
)
from citelens.ingestion import IngestionError, extract_document
from citelens.retrieval import (
    LocalCrossEncoderReranker,
    LocalEmbeddingProvider,
    RetrievalEngine,
    RetrievalMethod,
    RetrievalResult,
)
from citelens.workbench import (
    MethodComparison,
    compare_retrieval_methods,
    find_relevant_chunk_ids,
)

SAMPLE_PATH = Path(__file__).parent / "samples" / "citelens_field_guide.md"
load_dotenv(Path(__file__).parent / ".env.local")
METHOD_LABELS = {
    RetrievalMethod.KEYWORD: "Keyword",
    RetrievalMethod.VECTOR: "Vector",
    RetrievalMethod.HYBRID: "Hybrid + reranker",
}


def main() -> None:
    st.set_page_config(
        page_title="CiteLens — Evidence-first document intelligence",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _render_header()

    with st.sidebar:
        st.markdown("### Retrieval settings")
        mode = st.radio(
            "View",
            ("Answer", "Retrieval audit"),
            captions=(
                "Ask with source-backed evidence",
                "Inspect and measure retrieval quality",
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
        top_k = st.slider("Evidence limit", 1, 6, 3)
        st.divider()
        st.caption("EVIDENCE PIPELINE")
        st.markdown(
            """
            <div class="pipeline-list">
              <span>BM25</span><span>BGE embeddings</span>
              <span>RRF fusion</span><span>Cross-encoder</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption("Retrieval runs locally. Gemini sees only selected evidence.")

    source_mode = st.radio(
        "Source document",
        ("Included field guide", "Upload a document"),
        horizontal=True,
        label_visibility="collapsed",
    )
    filename, payload = _select_document(source_mode)
    if payload is None:
        st.info("Add a PDF, TXT, or Markdown file to begin.")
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

    if mode == "Answer":
        _render_ask_workspace(
            document.document_id,
            engine,
            top_k,
            is_sample=source_mode == "Included field guide",
        )
    else:
        _render_compare_workspace(
            document.document_id,
            chunks,
            engine,
            top_k,
            is_sample=source_mode == "Included field guide",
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
def _get_answer_service(api_key: str | None, model_name: str) -> GroundedAnswerService:
    primary = GeminiAnswerProvider(api_key=api_key, model_name=model_name) if api_key else None
    return GroundedAnswerService(primary=primary)


def _render_ask_workspace(
    document_id: str,
    engine: RetrievalEngine,
    top_k: int,
    *,
    is_sample: bool,
) -> None:
    st.markdown("## Ask with evidence")
    st.caption(
        "CiteLens finds the most relevant passages first. Gemini composes an answer "
        "only from that evidence, with traceable citations."
    )
    with st.form("ask-form", border=False):
        question = st.text_input(
            "What do you need to know?",
            value=(
                "How does hybrid retrieval combine lexical and semantic search?"
                if is_sample
                else ""
            ),
            placeholder="Ask a question about this document...",
        )
        submitted = st.form_submit_button("Generate cited answer", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question to continue.")
        else:
            with st.spinner(
                "Finding evidence and verifying citations..."
            ):
                run = engine.search(question, RetrievalMethod.HYBRID, top_k=top_k)
                answer = _get_answer_service(
                    _gemini_api_key(),
                    _gemini_model(),
                ).answer(question, run.results)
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
    st.markdown("### Response")
    with st.container(border=True):
        status = "Not enough evidence" if answer.refused else "Cited answer"
        st.markdown(f'<div class="answer-kicker">{status}</div>', unsafe_allow_html=True)
        st.markdown(answer.text)
        citation_labels = "  ·  ".join(
            f"[{citation.number}] {citation.label}" for citation in answer.citations
        )
        if citation_labels:
            st.caption(citation_labels)

    if answer.warning:
        st.info(
            "Gemini was unavailable, so CiteLens used its deterministic evidence "
            "fallback. Add GEMINI_API_KEY to .env.local for natural-language answers."
        )
    if engine.last_reranker_error:
        st.warning(
            "The cross-encoder was unavailable, so hybrid results used RRF order. "
            f"{engine.last_reranker_error}"
        )

    left, middle, right = st.columns(3)
    left.metric("Evidence sources", len(answer.citations))
    validity = "N/A" if answer.citation_validity is None else f"{answer.citation_validity:.0%}"
    middle.metric("Grounding validity", validity)
    right.metric("Response time", f"{answer.latency_ms:.0f} ms")

    st.markdown("### Supporting evidence")
    for number, result in enumerate(evidence, start=1):
        _render_evidence_card(result, number=number)

    with st.expander("Run details"):
        coverage = (
            "N/A"
            if answer.citation_coverage is None
            else f"{answer.citation_coverage:.0%}"
        )
        st.markdown(
            f"""
            - **Answer model:** {answer.model_name} ({answer.mode})
            - **Citation coverage:** {coverage}
            - **Retrieved passages:** {len(evidence)}
            - **Vector index cached:** {"yes" if engine.vector_index_ready else "no"}
            """
        )


def _render_ask_empty_state() -> None:
    st.markdown(
        """
        <div class="empty-panel">
          <div class="step-card"><span>01</span><strong>Find evidence</strong>
          <p>Keyword and semantic retrieval search from different angles.</p></div>
          <div class="step-card"><span>02</span><strong>Check relevance</strong>
          <p>A cross-encoder promotes passages that answer the question.</p></div>
          <div class="step-card"><span>03</span><strong>Verify the response</strong>
          <p>Every source marker opens the passage behind the answer.</p></div>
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
    st.markdown("## Retrieval audit")
    st.caption(
        "Compare lexical, semantic, and hybrid retrieval before you trust a "
        "generated answer."
    )
    with st.form("compare-form", border=False):
        question = st.text_input(
            "Evaluation question",
            value=(
                "Which retrieval method combines keyword and semantic ranking?"
                if is_sample
                else ""
            ),
        )
        expected_phrase = st.text_input(
            "Known relevant evidence phrase - optional retrieval label",
            placeholder="Paste a distinctive phrase from a passage that supports the answer",
            help=(
                "This labels relevant evidence for retrieval metrics only. "
                "It does not evaluate whether the final answer is correct."
            ),
        )
        submitted = st.form_submit_button("Run retrieval audit", type="primary")

    if submitted:
        if not question.strip():
            st.warning("Enter a question to continue.")
        else:
            relevant_ids = find_relevant_chunk_ids(chunks, expected_phrase)
            with st.spinner("Running retrieval strategies..."):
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
            st.warning("The evidence phrase was not found; metrics were not calculated.")
        elif state["relevant_ids"]:
            st.caption(
                f"{len(state['relevant_ids'])} passage(s) were labelled relevant by "
                "the evidence phrase."
            )
    else:
        st.info("Run an audit to inspect each method's top evidence.")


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
                st.caption(f"TOP EVIDENCE | {top.chunk.citation_label}")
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
        st.markdown("### Retrieval metrics")
        st.dataframe(
            pd.DataFrame(rows),
            hide_index=True,
            width="stretch",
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
            "Add a known evidence phrase to calculate Hit@K, Precision@K, Recall@K, "
            "MRR, and nDCG."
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
        st.caption(" | ".join(score_parts))


def _select_document(source_mode: str) -> tuple[str, bytes | None]:
    if source_mode == "Included field guide":
        return SAMPLE_PATH.name, SAMPLE_PATH.read_bytes()
    uploaded = st.file_uploader(
        "Upload a PDF, TXT, or Markdown file",
        type=["pdf", "txt", "md"],
        help="Processed locally in memory. Maximum size: 15 MB.",
    )
    if uploaded is None:
        return "", None
    return uploaded.name, uploaded.getvalue()


def _gemini_api_key() -> str | None:
    """Read a local development key without ever showing it in the interface."""
    from_environment = os.getenv("GEMINI_API_KEY")
    if from_environment:
        return from_environment
    try:
        configured = st.secrets.get("GEMINI_API_KEY")
    except FileNotFoundError:
        configured = None
    return str(configured) if configured else None


def _gemini_model() -> str:
    """Use the supported Flash alias and migrate an earlier local template value."""
    configured = os.getenv("GEMINI_MODEL", "").strip()
    if configured in {"", "gemini-2.5-flash"}:
        return "gemini-flash-latest"
    return configured


def _render_header() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="brand-line"><span class="brand-mark"></span> CITELENS
          <span>DOCUMENT INTELLIGENCE</span></div>
          <h1>Answers you can<br><em>trace.</em></h1>
          <p>
            Turn long documents into cited answers without treating a language model
            as a black box. Inspect the evidence, audit retrieval, and know when the
            document does not support an answer.
          </p>
          <div class="use-case-row">
            <span>Engineering specs</span><span>Runbooks &amp; SOPs</span>
            <span>Research reports</span><span>Policy documents</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_document_summary(document, chunks, config: ChunkConfig) -> None:
    total_words = sum(chunk.word_count for chunk in chunks)
    columns = st.columns(4)
    columns[0].metric("Source file", document.name)
    columns[1].metric("Pages", len(document.pages))
    columns[2].metric("Evidence passages", len(chunks))
    columns[3].metric("Indexed words", f"{total_words:,}")
    st.caption(
        f"Sentence-aware chunks | target {config.size} words | "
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
          :root { color-scheme: dark; }
          .stApp {
            background: radial-gradient(circle at 82% 0%, #182A4A 0, #0A1020 32rem, #070B14 100%);
            color: #E8EDF7;
          }
          [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background: transparent;
            color: #E8EDF7;
          }
          [data-testid="stHeader"] {
            background: #0A1020 !important;
            border-bottom: 1px solid rgba(157, 181, 220, .12);
          }
          [data-testid="stHeader"] *, [data-testid="stToolbar"] *,
          [data-testid="stHeaderActionElements"] * {
            color: #DDE7F8 !important;
          }
          [data-testid="stHeader"] button:hover,
          [data-testid="stToolbar"] button:hover {
            background: rgba(99, 212, 255, .12) !important;
          }
          .block-container { max-width: 1180px; padding-top: 2.2rem; padding-bottom: 4rem; }
          .hero { max-width: 900px; padding: .8rem 0 2.4rem; }
          .brand-line {
            align-items: center; color: #9FB6D9; display: flex; font-size: .7rem;
            font-weight: 800; gap: .55rem; letter-spacing: .18em;
          }
          .brand-line > span:last-child { color: #627596; font-weight: 700; }
          .brand-mark {
            background: #63D4FF; box-shadow: 0 0 18px rgba(99, 212, 255, .55);
            clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%); height: 10px; width: 10px;
          }
          .hero h1 {
            color: #F4F7FD; font-size: clamp(3.6rem, 8vw, 6.8rem);
            font-weight: 720; letter-spacing: -.07em; line-height: .88; margin: 1.1rem 0;
          }
          .hero h1 em { color: #63D4FF; font-style: normal; }
          .hero p {
            color: #AAB9D1; font-size: 1.08rem; line-height: 1.7; max-width: 690px;
          }
          .use-case-row { display: flex; flex-wrap: wrap; gap: .55rem; margin-top: 1.35rem; }
          .use-case-row span, .pipeline-list span {
            background: rgba(126, 153, 197, .1); border: 1px solid rgba(159, 182, 217, .19);
            border-radius: 999px; color: #C8D6EC; font-size: .72rem; padding: .38rem .7rem;
          }
          .pipeline-list { display: flex; flex-wrap: wrap; gap: .42rem; }
          .answer-kicker {
            color: #63D4FF; font-size: .7rem; font-weight: 800;
            letter-spacing: .14em; margin-bottom: .8rem; text-transform: uppercase;
          }
          .empty-panel {
            display: grid; gap: .8rem; grid-template-columns: repeat(3, minmax(0, 1fr));
            margin-top: 1.35rem;
          }
          .step-card {
            background: linear-gradient(145deg, rgba(24, 38, 64, .86), rgba(12, 19, 34, .9));
            border: 1px solid rgba(157, 181, 220, .18); border-radius: 14px; padding: 1.1rem;
          }
          .step-card span {
            color: #63D4FF; display: block; font-size: .72rem; font-weight: 800;
            letter-spacing: .1em;
          }
          .step-card strong {
            color: #F0F5FF; display: block; font-size: .95rem; margin: .55rem 0 .35rem;
          }
          .step-card p { color: #98A9C3; font-size: .85rem; line-height: 1.45; margin: 0; }
          [data-testid="stMetric"] {
            background: rgba(20, 31, 53, .84); border: 1px solid rgba(157, 181, 220, .16);
            border-radius: 12px; padding: .85rem 1rem;
          }
          [data-testid="stMetricLabel"] { color: #91A4C3 !important; }
          [data-testid="stMetricValue"] { color: #EFF6FF !important; }
          [data-testid="stRadio"] label p { color: #C8D6EC !important; }
          [data-testid="stRadio"] [data-testid="stMarkdownContainer"] p,
          [data-testid="stSlider"] [data-testid="stMarkdownContainer"] p,
          [data-testid="stFileUploader"] [data-testid="stMarkdownContainer"] p {
            color: #C8D6EC !important;
          }
          [data-testid="stSlider"] [data-testid="stThumbValue"],
          [data-testid="stSlider"] [data-testid="stTickBar"] {
            color: #DDE7F8 !important;
          }
          [data-testid="stSidebar"] {
            background: #0A1020; border-right: 1px solid rgba(157, 181, 220, .12);
          }
          [data-testid="stSidebar"] * { color: #DDE7F8; }
          [data-testid="stExpander"] {
            background: rgba(15, 24, 42, .75); border: 1px solid rgba(157, 181, 220, .16);
            border-radius: 12px;
          }
          [data-testid="stFileUploader"] {
            background: rgba(20, 31, 53, .56); border: 1px dashed rgba(99, 212, 255, .38);
            border-radius: 12px; padding: .25rem .75rem;
          }
          .stTextInput input, .stTextArea textarea {
            background: #0B1427 !important; border-color: rgba(157, 181, 220, .3) !important;
            color: #F3F7FF !important;
          }
          .stTabs [data-baseweb="tab-list"] { gap: .35rem; }
          .stTabs [data-baseweb="tab"] { background: rgba(20, 31, 53, .72); border-radius: 8px; }
          .stButton > button, .stFormSubmitButton > button {
            background: #63D4FF; border: 0; border-radius: 8px; color: #07101E; font-weight: 800;
            letter-spacing: .01em;
          }
          .stButton > button:hover, .stFormSubmitButton > button:hover {
            background: #9BE6FF; color: #07101E;
          }
          [data-testid="stDataFrame"] {
            border: 1px solid rgba(157, 181, 220, .16); border-radius: 12px; overflow: hidden;
          }
          h2, h3 { color: #F0F5FF !important; letter-spacing: -.02em; }
          [data-testid="stCaptionContainer"] { color: #8FA2C0; }
          [data-testid="stMarkdownContainer"] p,
          [data-testid="stMarkdownContainer"] li {
            color: #C8D6EC;
          }
          @media (max-width: 720px) { .empty-panel { grid-template-columns: 1fr; } }
          footer { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
