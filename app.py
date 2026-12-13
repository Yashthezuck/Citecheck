"""A small web UI for CiteCheck, for demos.

Run:  streamlit run app.py     (opens http://localhost:8501 in your browser)
"""
import time

import streamlit as st

from agent import NO_EVIDENCE, build

st.set_page_config(page_title="CiteCheck", layout="centered")
st.title("CiteCheck")
st.caption("Ask a research question. The agent finds papers, writes a cited answer, and checks every citation.")

question = st.text_input("Research question", "What methods reduce hallucination in retrieval-augmented generation?")
verify_on = st.toggle("Check citations before answering", value=True)

if st.button("Ask", type="primary") and question.strip():
    start = {"question": question, "steps": 0, "trace": [], "tokens": 0, "feedback": "", "bad_citations": []}
    t0 = time.time()
    final = start
    labels = {
        "plan": "Planned search queries",
        "search": "Searched papers",
        "rank": "Picked the most relevant papers",
        "write": "Wrote a cited answer",
        "verify": "Checked citations",
    }

    # Show each step live as the agent works.
    with st.status("Working…", expanded=True) as status:
        try:
            for state in build(verify_on).stream(start, stream_mode="values"):
                if state.get("trace") and len(state["trace"]) > len(final.get("trace", [])):
                    step = state["trace"][-1]
                    extra = ""
                    if step["node"] == "verify":
                        n = len(step["output"])
                        extra = " — all supported" if n == 0 else f" — {n} problem(s), rewriting"
                    st.write(f"{labels.get(step['node'], step['node'])}{extra} · {step['seconds']} s")
                final = state
        except Exception as e:  # rate limits etc.: show a message instead of a traceback
            status.update(label="Stopped", state="error", expanded=True)
            st.error(str(e))
            st.stop()
        seconds = round(time.time() - t0, 1)
        status.update(label=f"Done in {seconds} s", state="complete", expanded=False)

    st.subheader("Answer")
    st.write(final.get("draft", ""))
    if final.get("bad_citations"):
        st.warning("Some citations could not be verified:\n\n- " + "\n- ".join(final["bad_citations"]))
    elif verify_on and NO_EVIDENCE[:30] not in final.get("draft", ""):
        st.success("Every citation was checked against its paper's abstract.")

    c1, c2, c3 = st.columns(3)
    c1.metric("Steps", final.get("steps", 0))
    c2.metric("Seconds", seconds)
    c3.metric("Tokens", final.get("tokens", 0))

    st.subheader("Sources")
    for p in final.get("papers", []):
        with st.expander(f"[{p['id']}] {p['title']} ({p['year']})"):
            st.write(p["abstract"])
