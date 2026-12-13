"""CiteCheck: a LangGraph research agent that checks its own citations.

Flow:  plan -> search -> rank -> write -> verify --(bad citations?)--> write again, or finish
"""
import json
import os
import re
import sys
import time
from typing import TypedDict

from langgraph.graph import StateGraph, START, END

from llm import ask
from search import SearchRateLimited, search_papers

MAX_STEPS = 9  # 5 nodes on the first pass + up to 2 rewrites. Stops endless loops.
NO_EVIDENCE = "The retrieved papers don't give enough evidence."


# ---------- STATE: everything the agent knows at any moment ----------
class State(TypedDict, total=False):
    question: str
    queries: list
    papers: list
    draft: str
    bad_citations: list
    feedback: str
    steps: int
    trace: list
    tokens: int


def log(s, node, output, t0, tokens=0):
    """Add one entry to the trace and count the step. Every node calls this."""
    entry = {"node": node, "output": output, "seconds": round(time.time() - t0, 2)}
    return {
        "trace": s.get("trace", []) + [entry],
        "tokens": s.get("tokens", 0) + tokens,
        "steps": s.get("steps", 0) + 1,
    }


# ---------- helpers shared with the evals ----------
def split_sentences(text):
    return [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if x.strip()]


def claims(draft, papers):
    """Break a draft into sentences and the paper ids each one cites."""
    known = {p["id"] for p in papers}
    out = []
    for sentence in split_sentences(draft):
        ids = re.findall(r"\[([0-9a-f]{8})\]", sentence)
        out.append({"sentence": sentence, "ids": ids, "all_known": bool(ids) and all(i in known for i in ids)})
    return out


JUDGE_PROMPT = """Abstract: {abstract}

Sentence: {sentence}

Does the abstract directly support the sentence?
PASS = the abstract states it or clearly implies it.
FAIL = it is missing, stretched, or contradicted.
Answer with PASS or FAIL on the first line, then one short reason."""


def judge(sentence, abstract, model=None):
    """LLM-as-judge: does this abstract support this sentence? Returns (passed, reason, tokens)."""
    text, tokens = ask(JUDGE_PROMPT.format(abstract=abstract, sentence=sentence), max_tokens=120, model=model)
    return text.strip().upper().startswith("PASS"), text.strip(), tokens


# ---------- NODES: each takes the state and returns only what it changed ----------
def plan(s):
    t0 = time.time()
    text, tok = ask(
        "Turn this research question into 3 short keyword search queries for an academic "
        "paper search engine. One query per line. No numbering, no quotes.\n\n"
        f"Question: {s['question']}",
        max_tokens=150,
    )
    queries = [q.strip("-•* ").strip() for q in text.splitlines() if q.strip()][:3]
    return {"queries": queries, **log(s, "plan", queries, t0, tok)}


def search(s):
    t0 = time.time()
    found, error = {}, None
    for q in s["queries"]:
        try:
            for p in search_papers(q):
                found.setdefault(p["id"], p)  # removes duplicates
        except SearchRateLimited as e:
            error = e  # keep what earlier queries found
        time.sleep(3)  # be polite to the free APIs (arXiv asks for 3 s between requests)
    if not found and error:
        raise error
    papers = list(found.values())
    return {"papers": papers, **log(s, "search", [p["title"] for p in papers], t0)}


def rank(s):
    t0 = time.time()
    if not s["papers"]:
        return {"papers": [], **log(s, "rank", [], t0)}
    listing = "\n".join(f"[{p['id']}] {p['title']} ({p['year']})" for p in s["papers"])
    text, tok = ask(
        f"Question: {s['question']}\n\nPapers:\n{listing}\n\n"
        "Return the ids of the 6 papers most relevant to the question, one id per line, ids only.",
        max_tokens=150,
    )
    chosen = re.findall(r"[0-9a-f]{8}", text)
    keep = [p for p in s["papers"] if p["id"] in chosen][:6] or s["papers"][:6]
    return {"papers": keep, **log(s, "rank", [p["id"] for p in keep], t0, tok)}


def write(s):
    t0 = time.time()
    sources = "\n\n".join(f"[{p['id']}] {p['title']} ({p['year']})\n{p['abstract']}" for p in s["papers"])
    fix = ""
    if s.get("feedback"):
        fix = f"\n\nYour previous draft had these citation problems. Fix them:\n{s['feedback']}"
    prompt = f"""Answer the research question using ONLY the sources below.
Rules:
- Write 4 to 7 sentences.
- End every sentence with the id of the one source that supports it, like [ab12cd34].
- Only cite ids listed below. Never invent papers or facts.
- If the sources don't answer the question, reply exactly: "{NO_EVIDENCE}"

Question: {s['question']}

Sources:
{sources or "(no sources found)"}{fix}"""
    text, tok = ask(prompt)
    return {"draft": text.strip(), **log(s, "write", text.strip(), t0, tok)}


def verify(s):
    t0 = time.time()
    by_id = {p["id"]: p for p in s["papers"]}
    bad, tokens = [], 0
    for c in claims(s["draft"], s["papers"]):
        if NO_EVIDENCE[:30] in c["sentence"]:
            continue
        if not c["ids"]:
            bad.append(f'No citation: "{c["sentence"]}"')
            continue
        for i in c["ids"]:
            if i not in by_id:
                bad.append(f'[{i}] is not one of the sources: "{c["sentence"]}"')
                continue
            ok, reason, tok = judge(c["sentence"], by_id[i]["abstract"])
            tokens += tok
            if not ok:
                bad.append(f'[{i}] does not support: "{c["sentence"]}" -> {reason}')
    return {"bad_citations": bad, "feedback": "\n".join(bad), **log(s, "verify", bad, t0, tokens)}


# ---------- CONDITIONAL EDGE: loop back or finish ----------
def route(s):
    if s["bad_citations"] and s["steps"] < MAX_STEPS:
        return "write"
    return END


# ---------- GRAPH ----------
def build(verify_on=True):
    g = StateGraph(State)
    for name, fn in [("plan", plan), ("search", search), ("rank", rank), ("write", write)]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    g.add_edge("plan", "search")
    g.add_edge("search", "rank")
    g.add_edge("rank", "write")
    if verify_on:
        g.add_node("verify", verify)
        g.add_edge("write", "verify")
        g.add_conditional_edges("verify", route, ["write", END])
    else:
        g.add_edge("write", END)
    return g.compile()


def run(question, verify_on=True, trace_dir="traces"):
    """Run the agent on one question and save its full trace as JSON."""
    t0 = time.time()
    out = build(verify_on).invoke(
        {"question": question, "steps": 0, "trace": [], "tokens": 0, "feedback": "", "bad_citations": []}
    )
    out["seconds"] = round(time.time() - t0, 1)
    out["verify_on"] = verify_on
    folder = os.path.join(trace_dir, "verify" if verify_on else "noverify")
    os.makedirs(folder, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", question.lower()).strip("-")[:60]
    with open(os.path.join(folder, f"{slug}.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "What methods reduce hallucination in retrieval-augmented generation?"
    out = run(q)
    print(out["draft"])
    print(f"\nSteps: {out['steps']} | Seconds: {out['seconds']} | Tokens: {out['tokens']}")
    if out["bad_citations"]:
        print("Still flagged:", *out["bad_citations"], sep="\n- ")
