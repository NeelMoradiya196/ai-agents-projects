"""
run_tests.py - runs every question in tests/questions.csv and records the results.

    python run_tests.py                  full test (uses the AI, ~27 calls)
    python run_tests.py --retrieval-only only checks the search step (free, no AI)

Auto-check rules (a first pass; you still read every answer yourself):
  answerable   -> PASS if the answer contains ALL expected keywords and is not a refusal
  unanswerable -> PASS if the agent refused ("I don't know")
Results go to tests/results.csv with an empty "manual_verdict" column for you to fill in.
"""

import argparse
import csv
import os
import time

from retriever import Retriever

HERE = os.path.dirname(os.path.abspath(__file__))
QUESTIONS = os.path.join(HERE, "tests", "questions.csv")
RESULTS = os.path.join(HERE, "tests", "results.csv")


def normalise(text: str) -> str:
    return text.lower().replace(",", "").replace("‐", "-").replace("‑", "-")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrieval-only", action="store_true", help="test search only, no AI calls")
    parser.add_argument("--delay", type=float, default=4.0, help="seconds between AI calls (free-tier limits)")
    args = parser.parse_args()

    with open(QUESTIONS, newline="", encoding="utf-8") as f:
        questions = list(csv.DictReader(f))

    retriever = Retriever()
    agent = None
    if not args.retrieval_only:
        from agent import Agent, TOP_K
        agent = Agent(retriever)
    else:
        TOP_K = int(os.getenv("TOP_K", "8"))

    rows, passed, retrieval_hits, retrieval_total = [], 0, 0, 0
    for i, q in enumerate(questions, start=1):
        expected_src = q["expected_source"].strip()
        hits = retriever.search(q["question"], top_k=TOP_K)
        retrieved = [c.source for c, _ in hits]
        hit = ""
        if expected_src:
            retrieval_total += 1
            hit = any(expected_src.lower() in s.lower() for s in retrieved)
            retrieval_hits += hit

        answer, refused, verdict = "", "", ""
        if agent:
            try:
                result = agent.ask(q["question"])
                answer, refused = result["answer"], result["refused"]
            except Exception as exc:
                answer, refused = f"ERROR: {exc}", False
            if q["type"] == "unanswerable":
                ok = bool(refused)
            else:
                keys = [k for k in q["expected_keywords"].split(";") if k.strip()]
                ok = (not refused) and all(normalise(k) in normalise(answer) for k in keys)
            verdict = "PASS" if ok else "FAIL"
            passed += ok

        rows.append({
            "id": q["id"], "type": q["type"], "question": q["question"],
            "expected_keywords": q["expected_keywords"], "expected_source": expected_src,
            "retrieved_sources": " | ".join(dict.fromkeys(retrieved)),
            "retrieval_hit": hit, "answer": answer, "refused": refused,
            "auto_verdict": verdict, "manual_verdict": "", "notes": q["notes"],
        })
        status = verdict or ("hit" if hit else ("miss" if expected_src else "-"))
        print(f"[{i:>2}/{len(questions)}] {status:<5} {q['question']}")
        if agent and i < len(questions):
            time.sleep(args.delay)

    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nRetrieval: expected document found in top {TOP_K} for {retrieval_hits}/{retrieval_total} questions")
    if agent:
        answerable = sum(1 for q in questions if q["type"] == "answerable")
        a_pass = sum(1 for r in rows if r["type"] == "answerable" and r["auto_verdict"] == "PASS")
        u_pass = sum(1 for r in rows if r["type"] == "unanswerable" and r["auto_verdict"] == "PASS")
        print(f"Answerable:   {a_pass}/{answerable} correct")
        print(f"Unanswerable: {u_pass}/{len(questions) - answerable} correctly refused")
        print(f"Overall:      {passed}/{len(questions)}  ->  results saved to tests/results.csv")


if __name__ == "__main__":
    main()
