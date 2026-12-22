import streamlit as st
import pymupdf, time
from pathlib import Path
from html import escape
from evaluate import QUESTIONS, run
from rag_engine import answer, REFUSAL, read_config
from hybrid_retriever import Search
from pdf_processor import PDF, extract

st.set_page_config(page_title="Rulewise AI • KLH", page_icon="📘", layout="wide")
ROOT = Path(__file__).parent
css = (ROOT / "styles.css").read_text()
st.html(f"<style>{css}</style>")


@st.cache_resource
def index(data, dense):
    return Search(extract(data), dense)


def preview(page):
    with pymupdf.open(PDF) as doc:
        st.image(doc[page - 1].get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5)).tobytes())


data = PDF.read_bytes()
state = st.session_state
state.setdefault("history", [])
with st.sidebar:
    st.markdown(
        '<div class="brand"><span>≋</span> Rulewise</div>', unsafe_allow_html=True
    )
    view = st.radio(
        "Workspace",
        ["Ask Rulewise", "Document library", "Evaluation"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("HANDBOOK")
    st.write("**KLH University**  \nB.Tech · AI & Data Science")
    dense = False
    config = read_config()
    llm = config is not None
    st.caption(
        "AI enabled · Questions and excerpts are sent to the configured provider."
        if llm
        else "Handbook search · Offline model-free mode"
    )
    if state.history and st.button("Clear conversation", use_container_width=True):
        state.history = []
    if state.history:
        st.caption("RECENT QUESTIONS")
    for j, entry in enumerate(state.history[::-1][:5]):
        if st.button(entry[0][:45] + "…", key=f"recent{j}"):
            state.history.append(state.history.pop(-1 - j))
            view = "Ask Rulewise"

try:
    search = index(data, dense)
except Exception as error:
    st.warning(f"Semantic search unavailable ({type(error).__name__}). Using BM25.")
    search = index(data, False)
if view == "Document library":
    st.title("Document library")
    upload = st.file_uploader(
        "Verify the original KLH PDF before re-indexing", type="pdf"
    )
    valid = not upload or upload.getvalue() == data
    if not valid:
        st.error("This file differs from the authorized edition.")
    if st.button("Rebuild index", disabled=not valid):
        index.clear()
        index(data, search.model is not None)
        st.success("Index rebuilt")
    st.download_button("Download regulations", data, "KLH_Document.pdf")
    term = st.text_input("Find a phrase in the handbook", placeholder="Try condonation")
    pages = list(range(1, 29))
    if term.strip():
        pages = sorted(
            {
                page
                for page, title, body in search.rows
                if " ".join(term.casefold().split())
                in " ".join(f"{title} {body}".casefold().split())
            }
        )
    if pages:
        preview(st.selectbox("PDF page", pages))
    else:
        st.info("No matching pages. Try a shorter phrase.")
elif view == "Evaluation":
    st.title("Evaluation")
    st.write("Extractive mode · 10 regulation questions and 4 unsupported requests")
    st.caption(
        "Checks expected page inclusion and key phrases. Review meaning and completeness manually."
    )
    if st.button("Run 14 checks"):
        state.results = list(run(search))
    if state.get("results"):
        passed = sum(
            r["coverage"] and r["citations"] and r["retrieval"] for r in state.results
        )
        st.metric("Checks passed", f"{passed} / {len(state.results)}")
    for r in state.get("results", []):
        ok = r["coverage"] and r["citations"]
        with st.expander(("✓ " if ok else "Review · ") + r["question"]):
            st.json(
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("answer", "question", "evidence")
                }
            )
            st.write(r["answer"] or REFUSAL)
else:
    if not state.history:
        st.html("""<div class="cover"><div class="eyebrow">Y25 &nbsp; / &nbsp; ACADEMIC HANDBOOK</div>
        <div class="headline">Ask <em>Rulewise.</em></div>
        <div class="lede">Get answers with section names and original PDF pages.</div>
        <div class="books" aria-hidden="true"><i></i><i></i><i></i></div></div>""")
    else:
        st.subheader("Ask Rulewise")
    with st.form("ask", clear_on_submit=True):
        a, b = st.columns([5, 1.25], vertical_alignment="center")
        q = a.text_input(
            "Question",
            placeholder="What attendance do I need to write my exams?",
            label_visibility="collapsed",
            max_chars=800,
        )
        submit = b.form_submit_button(
            "Ask  ↗", type="primary", use_container_width=True
        )
    prompt = q.strip() if submit else state.pop("next_q", "")
    if not state.history:
        st.subheader("Explore topics")
        for col, label, i, icon in zip(
            st.columns(4),
            ["Attendance", "Grading", "Credits", "Transfers"],
            [0, 3, 6, 9],
            ["event_available", "school", "layers", "swap_horiz"],
        ):
            if col.button(
                label,
                icon=f":material/{icon}:",
                key=f"topic_{i}",
                use_container_width=True,
            ):
                prompt = QUESTIONS[i]
        st.subheader("All 10 test questions")
        for i in range(len(QUESTIONS)):
            if st.button(
                f"{i + 1:02}   {QUESTIONS[i]}",
                key=f"sample_{i}",
                use_container_width=True,
            ):
                prompt = QUESTIONS[i]
    if prompt:
        with st.spinner("Checking regulations…"):
            start = time.perf_counter()
            result = answer(prompt, search, llm, config)
            state.history.append((prompt, *result, time.perf_counter() - start))
            del state.history[:-20]
        st.rerun()
    for j, (question, items, rows, mode, elapsed) in enumerate(state.history[::-1]):
        st.divider()
        st.html(f'<div class="question">{escape(question)}</div>')
        st.caption(f"{mode} · {elapsed:.2f} s · {len(rows)} passages retrieved")
        if not items:
            st.write(REFUSAL)
            continue
        left, right = st.columns([3, 2])
        right.caption("SOURCE PAGES")
        lines = []
        for k, item in enumerate(items):
            p, h, body = rows[item["source"]]
            if item.get("condition"):
                left.caption("FROM THE HANDBOOK")
            left.html(f'<div class="answer">{escape(item["text"])}</div>')
            left.caption(f"[{k + 1}] {h} · PDF p. {p}")
            lines.append(f"{item['text']} [{h}, PDF p. {p}]")
            with right.expander(f"[{k + 1}]  {h} · p. {p}"):
                st.text(item.get("quote", body))
                if st.checkbox(
                    "Show original page", key=f"pdf{j}-{k}-{len(state.history)}"
                ):
                    preview(p)
        left.download_button(
            "Save answer with citations",
            question + "\n\n" + "\n\n".join(lines),
            file_name="Rulewise-answer.txt",
            key=f"save_{j}",
        )
        with left.expander("Copy answer with citations"):
            st.code("\n\n".join(lines), language=None, wrap_lines=True)
        if j == 0:
            follow = max(
                (x for x in QUESTIONS if x != question),
                key=lambda x: len(
                    set(x.lower().split()).intersection(question.lower().split())
                ),
            )
            st.caption("SUGGESTED FOLLOW-UP")
            if st.button(follow, key="follow"):
                state.next_q = follow
                st.rerun()
