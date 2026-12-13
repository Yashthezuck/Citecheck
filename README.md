# CiteCheck — a research agent that checks its own citations

A LangGraph agent that answers research questions from academic papers, cites every sentence, and verifies each citation against the paper's abstract before answering. Built with an eval suite to measure whether that verification step is worth its cost.

## How it works

```
plan → search → rank → write → verify ──(bad citation?)──→ write again (max 2 rewrites)
                                  └──(all good)──→ answer
```

| Step | What it does |
| --- | --- |
| plan | Turns the question into 3 short search queries |
| search | Searches Semantic Scholar, removes duplicates |
| rank | Keeps the 6 most relevant papers |
| write | Answers using only those abstracts; every sentence cites a paper id |
| verify | An LLM judge checks each sentence against its cited abstract; failures go back to write |

Every run saves a full trace (each step's output, time and tokens) to `traces/`.

## Run it

```
pip install -r requirements.txt
cp .env.example .env        # add your OpenRouter API key
python agent.py "What methods reduce hallucination in RAG?"
python run_evals.py noverify 6      # 6 questions; leave out the number for all 20
python run_evals.py verify 6
python agreement.py pairs_verify.csv   # after labelling 20 rows yourself
streamlit run app.py                   # web demo at http://localhost:8501
```

**Web demo:** `app.py` is a small Streamlit page: type a question, watch each step run live, then see the cited answer, whether every citation was verified, steps/time/tokens, and the source abstracts.

## Evaluation

**Eval set:** 20 questions (this run used 6 of them) (`eval_questions.json`): 8 easy, 5 multi-part, 4 vague, 3 with no real evidence (the agent should say so).

**Metrics**
- Citation validity — cited paper was actually retrieved (code check)
- Citation support — the abstract supports the sentence (LLM judge; set EVAL_MODEL to a stronger model than the agent's when you can)
- Coverage — share of sentences with a citation (code check)
- Completion — cited answer given, or "no evidence" correctly said
- Steps, latency, tokens per question

## Results

Run on 6 questions (5 easy, 1 with no real evidence), first with verification off, then on. Raw files: `summary_*.json`, `results_*.csv`, `pairs_*.csv`, `traces/`.

| Metric | Without verify | With verify |
| --- | --- | --- |
| Completion rate | 100% | 100% |
| Citation validity | 100% | 100% |
| Citation support | 93% (28 of 30) | 100% (30 of 30) |
| Rewrites triggered | - | 2 of 6 questions |
| Avg seconds per question | 17.5 | 48.0 |
| Avg tokens per question | 2,857 | 6,279 |

Both modes correctly answered "not enough evidence" on the no-evidence question.

**Judge agreement with my labels:** not measured yet (next step: label `pairs_verify.csv` and run `agreement.py`).

## What I found (error analysis)

| Failure type | Count | Example |
| --- | --- | --- |
| Overclaiming: the sentence says more than the abstract | 2 of 30 citations (without verify) | A sentence called detection methods inadequate, while the abstract says their reliability is unclear |

With verify on, both questions with an overclaim triggered one rewrite, and every citation then passed.

## Trade-off

Verification raised citation support from 93% to 100%, at 2.7x the time (17.5 s to 48.0 s) and 2.2x the tokens. For literature reviews, where one bad citation costs trust, I'd keep it on; for quick lookups, I'd make it optional.

**Caveats:** a small run (6 questions, mostly easy), and the same model family checked and graded the answers, so 100% is likely optimistic.

## What I'd do next

- Use full text, not just abstracts, for verification
- Hybrid search + a reranker to improve retrieval
- Larger eval set built from real user questions; run it on every prompt change
