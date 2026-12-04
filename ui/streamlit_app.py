"""Streamlit chat UI. Talks to the FastAPI backend over HTTP."""

import html
import itertools
import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import requests
import streamlit as st

# 127.0.0.1 rather than localhost: on Windows, "localhost" tries IPv6 first and
# adds ~2 s to every request because uvicorn only listens on IPv4 by default.
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")

# Single-process hosts (e.g. Streamlit Community Cloud) can't run uvicorn separately,
# so with EMBEDDED_API=true the UI starts the FastAPI backend in a background thread.
EMBEDDED_API = os.getenv("EMBEDDED_API", "").lower() in {"1", "true", "yes"}

SUGGESTED_QUESTIONS = [
    "Summarize the key ideas of these documents",
    "What problem does each document address?",
    "What are the main results or conclusions?",
    "Explain the core method in simple terms",
]

st.set_page_config(page_title="DocuChat", page_icon="📄", layout="wide")
st.markdown(
    f"<style>{(Path(__file__).parent / 'styles.css').read_text(encoding='utf-8')}</style>",
    unsafe_allow_html=True,
)

if "messages" not in st.session_state:
    st.session_state.messages = []  # each: {"role", "content", "sources"}


@st.cache_resource(show_spinner="Starting the backend and loading the embedding model…")
def start_embedded_api() -> None:
    import uvicorn

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from app.main import app

    url = urlparse(API_URL)
    server = uvicorn.Server(uvicorn.Config(app, host=url.hostname, port=url.port or 8000))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        if not thread.is_alive():
            raise RuntimeError("The embedded API failed to start; check the logs.")
        time.sleep(0.5)


if EMBEDDED_API:
    start_embedded_api()


def api(method: str, path: str, timeout: float = 30, **kwargs):
    response = requests.request(method, f"{API_URL}{path}", timeout=timeout, **kwargs)
    response.raise_for_status()
    return response.json() if response.content else None


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def render_sources(sources: list[dict]) -> None:
    if not sources:
        return
    with st.expander(f"📚 {len(sources)} sources"):
        cards = []
        for s in sources:
            snippet = html.escape(" ".join(s["snippet"].split()))
            ellipsis = "…" if len(s["snippet"]) >= 300 else ""
            cards.append(
                f'<div class="dc-src"><div class="dc-src-head">'
                f'<span class="dc-src-num">{s["index"]}</span>'
                f'<span class="dc-src-file">{html.escape(s["filename"])}</span>'
                f'<span class="dc-src-page">p. {s["page"]}</span></div>'
                f'<div class="dc-src-snippet">{snippet}{ellipsis}</div></div>'
            )
        html_block("".join(cards))


def stream_answer(question: str, history: list[dict], doc_ids: list[str], sources: list[dict]):
    """Yield answer tokens from the NDJSON stream; collects sources as a side effect."""
    payload = {"question": question, "history": history, "doc_ids": doc_ids}
    with requests.post(f"{API_URL}/chat/stream", json=payload, stream=True, timeout=300) as response:
        response.raise_for_status()
        for line in response.iter_lines(decode_unicode=True):
            if not line:
                continue
            event = json.loads(line)
            if event["type"] == "sources":
                sources.extend(event["data"])
            elif event["type"] == "token":
                yield event["data"]
            elif event["type"] == "error":
                yield f"\n\n⚠️ Error: {event['data']}"


def set_all_selected(doc_ids: list[str], value: bool) -> None:
    for doc_id in doc_ids:
        st.session_state[f"select_{doc_id}"] = value


def ask(question: str) -> None:
    st.session_state.pending_question = question


# ---------------- Test case generator (LangGraph agent) ----------------

CHAT_MODE, TESTGEN_MODE = "💬 Chat", "🧪 Test case generator"
DECISIONS = ["Undecided", "Approve", "Reject"]


def error_detail(exc: requests.RequestException) -> str:
    try:
        return exc.response.json()["detail"]
    except Exception:
        return str(exc)


def numbered(items: list[str]) -> str:
    return "\n".join(f"{i}. {item}" for i, item in enumerate(items, start=1))


def set_all_decisions(run: dict, value: str) -> None:
    st.session_state.testgen_default = value
    st.session_state.testgen_editor_version = st.session_state.get("testgen_editor_version", 0) + 1


def render_review(run: dict) -> None:
    pending = [c for c in run["test_cases"] if c["status"] == "pending"]
    approved = [c for c in run["test_cases"] if c["status"] == "approved"]
    req_text = {r["id"]: r["text"] for r in run["requirements"]}

    if approved:
        with st.expander(f"✅ {len(approved)} already approved"):
            st.dataframe(
                [{"ID": c["id"], "Requirement": c["requirement_id"], "Title": c["title"]} for c in approved],
                hide_index=True, width="stretch",
            )

    if not pending:
        st.info("No drafts are left to review. Click **Submit review** to finish with the approved test cases.")
        if st.button("Submit review", type="primary", icon=":material/fact_check:", key="finish_review"):
            try:
                st.session_state.testgen_run = api(
                    "POST", f"/agents/test-cases/{run['run_id']}/review", json={}, timeout=120
                )
            except requests.RequestException as exc:
                st.error(f"Review failed: {error_detail(exc)}")
                return
            st.rerun()
        return

    html_block(f'<div class="dc-section-title">Review {len(pending)} draft test case(s)</div>')
    left, right, _ = st.columns([1, 1, 3])
    left.button("Approve all", on_click=set_all_decisions, args=(run, "Approve"), type="tertiary")
    right.button("Clear", on_click=set_all_decisions, args=(run, "Undecided"), type="tertiary")

    default = st.session_state.get("testgen_default", "Undecided")
    rows = [
        {
            # Only the requirement ID here; the full text is in the "requirements extracted" expander.
            "Decision": default, "ID": c["id"], "Req": c["requirement_id"],
            "Title": c["title"], "Type": c["type"], "Priority": c["priority"],
            "Expected result": c["expected_result"], "Steps": " → ".join(c["steps"]),
        }
        for c in pending
    ]
    edited = st.data_editor(
        rows,
        key=f"testgen_editor_{run['run_id']}_{run['revisions']}_{st.session_state.get('testgen_editor_version', 0)}",
        hide_index=True,
        width="stretch",
        disabled=[k for k in (rows[0] if rows else {}) if k != "Decision"],
        column_config={
            "Decision": st.column_config.SelectboxColumn(options=DECISIONS, required=True, width="small"),
            "ID": st.column_config.TextColumn(width=70),
            "Req": st.column_config.TextColumn(width=60),
            "Title": st.column_config.TextColumn(width="large"),
            "Type": st.column_config.TextColumn(width=75),
            "Priority": st.column_config.TextColumn(width=70),
            "Expected result": st.column_config.TextColumn(width="large"),
            "Steps": st.column_config.TextColumn(width="large"),
        },
    )

    with st.expander("🔎 Full details of each draft test case"):
        for c in pending:
            st.markdown(
                f"**{c['id']} · {html.escape(c['title'])}**  \n"
                f"<small>{c['requirement_id']}: {html.escape(req_text.get(c['requirement_id'], ''))} · "
                f"{c['type']} · {c['priority']} priority</small>",
                unsafe_allow_html=True,
            )
            if c["preconditions"]:
                st.markdown("*Preconditions:* " + "; ".join(c["preconditions"]))
            st.markdown(numbered(c["steps"]).replace("\n", "  \n"))
            st.markdown(f"*Expected:* {c['expected_result']}")
            st.divider()

    with st.form("review"):
        feedback = st.text_area(
            "Feedback for rejected test cases (optional)",
            key=f"feedback_{run['run_id']}_{run['revisions']}",  # new box for each review round
            placeholder="e.g. Add boundary values and the error message text from the spec",
            help="With feedback, the agent rewrites the rejected test cases and sends them back for review. "
            "Without it, rejected test cases are simply removed.",
        )
        submitted = st.form_submit_button("Submit review", type="primary", icon=":material/fact_check:")
    if submitted:
        decision = {
            "approve": [r["ID"] for r in edited if r["Decision"] == "Approve"],
            "reject": [r["ID"] for r in edited if r["Decision"] == "Reject"],
            "feedback": feedback or None,
        }
        undecided = len(edited) - len(decision["approve"]) - len(decision["reject"])
        # Without a rewrite round this review is final, so every draft needs an explicit decision.
        if undecided and not (decision["reject"] and feedback):
            st.warning(f"Approve or reject the {undecided} undecided test case(s) before finishing the review.")
            return
        with st.spinner("Applying your review…"):
            try:
                st.session_state.testgen_run = api(
                    "POST", f"/agents/test-cases/{run['run_id']}/review", json=decision, timeout=900
                )
            except requests.RequestException as exc:
                if getattr(exc.response, "status_code", None) == 404:
                    # The API no longer has this run (e.g. its data folder was cleared); start over.
                    st.session_state.pop("testgen_run", None)
                    st.error("This draft no longer exists on the server. Generate the test cases again.")
                else:
                    st.error(f"Review failed: {error_detail(exc)}")
                return
        st.session_state.testgen_default = "Undecided"
        st.rerun()


def render_approved(run: dict) -> None:
    cases = run["test_cases"]
    st.success(f"Review complete: {len(cases)} approved test case(s) ready to export.")
    st.dataframe(
        [
            {"ID": c["id"], "Requirement": c["requirement_id"], "Title": c["title"], "Type": c["type"],
             "Priority": c["priority"], "Steps": numbered(c["steps"]), "Expected result": c["expected_result"]}
            for c in cases
        ],
        hide_index=True, width="stretch",
    )
    if not cases:
        return
    cols = st.columns(2)
    for col, fmt, mime in ((cols[0], "csv", "text/csv"), (cols[1], "json", "application/json")):
        try:
            response = requests.get(
                f"{API_URL}/agents/test-cases/{run['run_id']}/export", params={"format": fmt}, timeout=30
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            col.error(f"Export failed: {error_detail(exc)}")
            continue
        col.download_button(
            f"Download {fmt.upper()}", response.content, file_name=f"test_cases_{run['run_id']}.{fmt}",
            mime=mime, icon=":material/download:", width="stretch",
        )


def render_test_generator(selected_ids: list[str]) -> None:
    html_block(
        '<div class="dc-eyebrow">🧪 LangGraph agent · human in the loop</div>'
        '<div class="dc-title">Generate <span class="dc-grad">test cases</span></div>'
        '<p class="dc-sub">The agent reads your requirement documents, extracts testable requirements and drafts '
        "positive, negative and edge test cases. You approve or reject each one; only approved tests can be exported.</p>"
    )
    if not selected_ids:
        st.info("Upload a requirements document (PDF) and select it in the sidebar.")
        return

    with st.form("testgen"):
        focus = st.text_input(
            "Focus (optional)", placeholder="e.g. login and account lockout",
            help="Leave empty to cover the whole document (up to the context budget).",
        )
        generate = st.form_submit_button("Generate test cases", type="primary", icon=":material/science:")
    if generate:
        with st.spinner("The agent is reading the documents and drafting test cases…"):
            try:
                st.session_state.testgen_run = api(
                    "POST", "/agents/test-cases", json={"doc_ids": selected_ids, "focus": focus or None}, timeout=900
                )
                st.session_state.testgen_default = "Undecided"
            except requests.RequestException as exc:
                st.error(f"Generation failed: {error_detail(exc)}")

    run = st.session_state.get("testgen_run")
    if not run:
        return

    if run["requirements"]:
        with st.expander(f"📋 {len(run['requirements'])} requirements extracted"):
            for r in run["requirements"]:
                st.markdown(f"**{r['id']}** {r['text']}  \n<small>{html.escape(r['filename'])} · p. {r['page']}</small>",
                            unsafe_allow_html=True)
    if run["issues"]:
        with st.expander(f"⚠️ {len(run['issues'])} agent note(s)"):
            for issue in run["issues"]:
                st.markdown(f"- {issue}")

    if run["status"] == "failed":
        st.error("The agent could not draft test cases from these documents. See the notes above.")
    elif run["status"] == "awaiting_review":
        render_review(run)
    elif run["status"] == "approved":
        render_approved(run)


# ---------------- Sidebar: brand, upload, documents ----------------
with st.sidebar:
    html_block(
        '<div class="dc-brand"><div class="dc-logo">📄</div><div>'
        '<div class="dc-brand-name">DocuChat</div>'
        '<div class="dc-brand-sub">Multi-PDF RAG assistant</div></div></div>'
    )

    try:
        health = api("GET", "/health", timeout=5)
    except requests.RequestException:
        html_block('<div class="dc-status down"><span class="dc-dot"></span>API offline</div>')
        st.error(f"Cannot reach the API at {API_URL}. Start it with `uvicorn app.main:app`.")
        st.button("Retry", icon=":material/refresh:")
        st.stop()
    html_block('<div class="dc-status"><span class="dc-dot"></span>API connected</div>')

    st.divider()
    html_block('<div class="dc-side-label">Upload</div>')
    with st.form("upload", clear_on_submit=True):
        uploads = st.file_uploader(
            "Choose PDF files", type="pdf", accept_multiple_files=True, label_visibility="collapsed"
        )
        submitted = st.form_submit_button("Upload & index", type="primary", icon=":material/upload:")
    if submitted and uploads:
        files = [("files", (f.name, f.getvalue(), "application/pdf")) for f in uploads]
        with st.spinner(f"Indexing {len(files)} file(s)…"):
            try:
                results = api("POST", "/documents", files=files, timeout=900)
            except requests.RequestException as exc:
                st.error(f"Upload failed: {exc}")
                results = []
        for r in results:
            if r["status"] == "indexed":
                st.toast(f"Indexed **{r['filename']}** ({r['document']['chunks']} chunks)", icon="✅")
            elif r["status"] == "duplicate":
                st.toast(f"**{r['filename']}** is already indexed", icon="ℹ️")
            else:
                st.error(f"{r['filename']}: {r['error']}")

    try:
        documents = api("GET", "/documents")
    except requests.RequestException as exc:
        st.error(f"Could not load documents from the API: {exc}")
        st.button("Retry", icon=":material/refresh:")
        st.stop()

    all_ids = [d["doc_id"] for d in documents]
    for doc_id in all_ids:
        st.session_state.setdefault(f"select_{doc_id}", True)

    html_block(f'<div class="dc-side-label">Documents · {len(documents)}</div>')
    if documents:
        left, right = st.columns(2)
        left.button("Select all", on_click=set_all_selected, args=(all_ids, True), type="tertiary")
        right.button("Select none", on_click=set_all_selected, args=(all_ids, False), type="tertiary")

    selected_ids = []
    for doc in documents:
        with st.container(key=f"doc_{doc['doc_id']}"):
            name_col, delete_col = st.columns([6, 1], vertical_alignment="center")
            if name_col.checkbox(doc["filename"], key=f"select_{doc['doc_id']}"):
                selected_ids.append(doc["doc_id"])
            if delete_col.button(
                "", icon=":material/delete:", key=f"delete_{doc['doc_id']}", type="tertiary", help="Delete"
            ):
                try:
                    api("DELETE", f"/documents/{doc['doc_id']}")
                except requests.RequestException as exc:
                    st.error(f"Delete failed: {exc}")
                else:
                    st.session_state.pop(f"select_{doc['doc_id']}", None)
                    st.rerun()
            name_col.caption(f"{doc['pages']} pages · {doc['chunks']} chunks")

    st.divider()
    html_block('<div class="dc-side-label">Mode</div>')
    mode = st.radio("Mode", [CHAT_MODE, TESTGEN_MODE], key="mode", label_visibility="collapsed")

    st.divider()
    if st.button("New chat", icon=":material/add_comment:", disabled=not st.session_state.messages):
        st.session_state.messages = []
        st.rerun()
    html_block('<div class="dc-footer">FastAPI · LangChain · ChromaDB · Streamlit</div>')


# ---------------- Main: hero, stats, chat ----------------
if mode == TESTGEN_MODE:
    render_test_generator(selected_ids)
    st.stop()

html_block(
    '<div class="dc-eyebrow">⚡ Retrieval-Augmented Generation</div>'
    '<div class="dc-title">Chat with your <span class="dc-grad">PDFs</span></div>'
    '<p class="dc-sub">Ask questions across multiple documents and get answers with page-level citations.</p>'
    '<div class="dc-chips">'
    f'<span class="dc-chip">🧠 LLM · <b>{html.escape(health["llm_model"])}</b></span>'
    f'<span class="dc-chip">🔎 Embeddings · <b>{html.escape(health["embedding_model"].split("/")[-1])}</b></span>'
    f'<span class="dc-chip">☁️ Provider · <b>{html.escape(health["llm_provider"])}</b></span>'
    "</div>"
)

if not documents:
    html_block(
        '<div class="dc-steps">'
        '<div class="dc-step"><div class="dc-step-num">1</div><div class="dc-step-title">Upload PDFs</div>'
        '<div class="dc-step-text">Add one or more PDFs from the sidebar. They are chunked, embedded and stored in ChromaDB.</div></div>'
        '<div class="dc-step"><div class="dc-step-num">2</div><div class="dc-step-title">Pick documents</div>'
        '<div class="dc-step-text">Tick the documents you want to search. Untick any to leave them out.</div></div>'
        '<div class="dc-step"><div class="dc-step-num">3</div><div class="dc-step-title">Ask anything</div>'
        '<div class="dc-step-text">Get grounded answers with citations to the exact file and page.</div></div>'
        "</div>"
    )
    st.stop()

selected_docs = [d for d in documents if d["doc_id"] in selected_ids]
stats = [
    ("Documents", len(documents)),
    ("Selected", len(selected_docs)),
    ("Pages", sum(d["pages"] for d in selected_docs)),
    ("Chunks", sum(d["chunks"] for d in selected_docs)),
]
html_block(
    '<div class="dc-stats">'
    + "".join(
        f'<div class="dc-stat"><div class="dc-stat-label">{label}</div><div class="dc-stat-value">{value:,}</div></div>'
        for label, value in stats
    )
    + "</div>"
)

prompt = st.chat_input("Ask a question about your documents…")
question = prompt or st.session_state.pop("pending_question", None)

if not st.session_state.messages and not question:
    html_block('<div class="dc-section-title">Try asking</div>')
    with st.container(key="suggestions"):
        cols = st.columns(2)
        for i, suggestion in enumerate(SUGGESTED_QUESTIONS):
            cols[i % 2].button(suggestion, key=f"suggest_{i}", on_click=ask, args=(suggestion,))

for message in st.session_state.messages:
    with st.chat_message(message["role"], avatar="🧑‍💻" if message["role"] == "user" else "✨"):
        st.markdown(message["content"])
        render_sources(message.get("sources", []))

if question:
    if not selected_ids:
        st.warning("Select at least one document in the sidebar.")
        st.stop()

    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑‍💻"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="✨"):
        sources: list[dict] = []
        try:
            tokens = stream_answer(question, history, selected_ids, sources)
            # Retrieval happens before the first token arrives, so show progress until then.
            with st.spinner("Searching your documents…"):
                first = next(tokens, "")
            answer = st.write_stream(itertools.chain([first], tokens))
        except requests.RequestException as exc:
            answer = f"⚠️ Request failed: {exc}"
            st.error(answer)
        render_sources(sources)

    st.session_state.messages.append({"role": "assistant", "content": answer, "sources": sources})
