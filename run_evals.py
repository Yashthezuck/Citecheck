"""Run the agent on every eval question and score it.

Usage:
    python run_evals.py noverify 6   # agent WITHOUT the verify step, first 6 questions
    python run_evals.py verify 6     # agent WITH the verify step, first 6 questions
    (leave out the number to run all 20; add "fresh" at the end to start over)

Writes results_<mode>.csv (one row per question), pairs_<mode>.csv (every sentence + cited
abstract, for you to label), summary_<mode>.json, and prints a summary table.

Results are saved after EVERY question, so a crash or a rate limit never loses finished work.
Run the same command again to resume: questions already done are skipped.

Note: grading uses EVAL_MODEL. Set it in .env to a different, stronger model than
AGENT_MODEL when you can, so the agent isn't marking its own homework.
"""
import csv
import json
import os
import sys
import traceback

from agent import NO_EVIDENCE, claims, judge, run
from llm import EVAL_MODEL

args = [a for a in sys.argv[1:] if a != "fresh"]
fresh = "fresh" in sys.argv[1:]
mode = args[0] if args else "verify"
verify_on = mode == "verify"
questions = json.load(open("eval_questions.json"))
if len(args) > 1:
    n = int(args[1])
    # keep the mix: take easy/multi/vague questions plus at least one "no evidence" question
    answerable = [q for q in questions if q["type"] != "no_evidence"]
    no_ev = [q for q in questions if q["type"] == "no_evidence"]
    questions = answerable[: max(n - 1, 1)] + no_ev[:1]

progress_path = f"progress_{mode}.json"
rows, pairs = [], []
if not fresh and os.path.exists(progress_path):
    saved = json.load(open(progress_path))
    rows, pairs = saved["rows"], saved["pairs"]
    if rows:
        print(f"Resuming: {len(rows)} question(s) already done (add 'fresh' to start over)")


def save(path, data):
    if not data:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
        w.writeheader()
        w.writerows(data)


def avg(key, done):
    vals = [r[key] for r in done if r[key] != ""]
    return round(sum(vals) / len(vals), 2) if vals else None


def save_all():
    with open(progress_path, "w") as f:
        json.dump({"rows": rows, "pairs": pairs}, f, indent=2)
    save(f"results_{mode}.csv", rows)
    save(f"pairs_{mode}.csv", pairs)
    done = [r for r in rows if not r.get("error")]
    summary = {
        "mode": mode,
        "questions_done": len(done),
        "questions_failed": len(rows) - len(done),
        "completion_rate": round(sum(r["completed"] for r in done) / len(done), 2) if done else None,
        "citation_validity": avg("citation_validity", done),
        "citation_support": avg("citation_support", done),
        "coverage": avg("coverage", done),
        "avg_steps": avg("steps", done),
        "avg_seconds": avg("seconds", done),
        "avg_tokens": avg("tokens", done),
    }
    with open(f"summary_{mode}.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary


def score(q):
    """Run one question; return (row, pairs)."""
    out = run(q["question"], verify_on=verify_on)
    by_id = {p["id"]: p for p in out["papers"]}
    said_no_evidence = NO_EVIDENCE[:30] in out["draft"]
    sentences = [c for c in claims(out["draft"], out["papers"]) if NO_EVIDENCE[:30] not in c["sentence"]]
    cited = [(c["sentence"], i) for c in sentences for i in c["ids"]]

    valid = [(s, i) for s, i in cited if i in by_id]          # CODE CHECK: cited paper was retrieved
    supported, q_pairs = 0, []
    for s, i in valid:                                          # LLM JUDGE: abstract supports sentence
        ok, reason, _ = judge(s, by_id[i]["abstract"], model=EVAL_MODEL)
        supported += ok
        q_pairs.append({
            "question_id": q["id"], "sentence": s, "paper_id": i,
            "abstract": by_id[i]["abstract"], "judge": "PASS" if ok else "FAIL",
            "judge_reason": reason, "my_label": "",
        })

    # A question counts as completed if it gave a cited answer, or correctly said "no evidence".
    if q["type"] == "no_evidence":
        completed = said_no_evidence
    else:
        completed = bool(cited) and not said_no_evidence

    row = {
        "id": q["id"],
        "type": q["type"],
        "completed": completed,
        "sentences": len(sentences),
        "citations": len(cited),
        "citation_validity": round(len(valid) / len(cited), 2) if cited else "",
        "citation_support": round(supported / len(cited), 2) if cited else "",
        "coverage": round(sum(1 for c in sentences if c["ids"]) / len(sentences), 2) if sentences else "",
        "said_no_evidence": said_no_evidence,
        "steps": out["steps"],
        "seconds": out["seconds"],
        "tokens": out["tokens"],
        "error": "",
    }
    return row, q_pairs


# Questions that errored last time are retried; finished ones are skipped.
rows = [r for r in rows if not r.get("error")]
done_ids = {r["id"] for r in rows}
for q in questions:
    if q["id"] in done_ids:
        continue
    try:
        row, q_pairs = score(q)
    except KeyboardInterrupt:
        print("\nStopped. Finished questions are saved; run the same command to resume.")
        break
    except Exception as e:
        traceback.print_exc()
        print(f"{q['id']} FAILED: {e}")
        rows.append({"id": q["id"], "type": q["type"], "completed": False, "sentences": "",
                     "citations": "", "citation_validity": "", "citation_support": "",
                     "coverage": "", "said_no_evidence": "", "steps": "", "seconds": "",
                     "tokens": "", "error": str(e)[:300]})
        save_all()
        if "Daily free limit" in str(e):
            print("Daily limit reached: stopping. Run the same command after the reset to resume.")
            break
        continue
    rows.append(row)
    pairs.extend(q_pairs)
    save_all()
    print(q["id"], {k: row[k] for k in ["completed", "citation_support", "steps", "seconds"]})

summary = save_all()
print("\nSUMMARY")
for k, v in summary.items():
    print(f"  {k:<18} {v}")
print(f"\nSaved results_{mode}.csv, pairs_{mode}.csv, summary_{mode}.json")
