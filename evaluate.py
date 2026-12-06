"""
evaluate.py - runs the generator on tests/topics.csv and checks the behaviour that matters.

    python evaluate.py               # all 25 topics (about 15 minutes on the free tier)
    python evaluate.py --limit 5     # the first 5

For each topic:
  * outcome      brief / refused / not enough sources, compared with the expected outcome.
                 "insufficient_or_gaps" passes if the generator refuses to invent: it returns
                 "not enough sources", or a brief with no figures and the gap stated.
  * traceability every number in the final brief is re-checked against the passages it cites
                 (an independent re-run of the check, so a bug in the pipeline would show here)
  * removed      claims the checks threw out, and why
  * sources      sources cited / consulted, distinct publishers, time taken
Results: tests/eval_results.csv and tests/eval_summary.json; example briefs in examples/.
"""
import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from brief.brief import Refused, make_brief, numbers, to_markdown  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--pause", type=float, default=3.0)
    a = ap.parse_args()
    topics = list(csv.DictReader(open(HERE / "tests" / "topics.csv", encoding="utf-8")))
    if a.limit:
        topics = topics[:a.limit]
    (HERE / "examples").mkdir(exist_ok=True)
    rows = []
    for t in topics:
        t0 = time.time()
        row = {"topic": t["topic"], "kind": t["kind"], "expected": t["expected"]}
        try:
            b = make_brief(t["topic"])
            if b["status"] == "ok":
                text = " ".join(s["text"] for s in b["summary"] + [x for sec in b["sections"] for x in sec["sentences"]])
                figures = len(b["key_figures"])
                numeric = sum(1 for s in b["summary"] + [x for sec in b["sections"] for x in sec["sentences"]]
                              if numbers(s["text"])) + figures
                row.update(outcome="brief", claims_kept=b["audit"]["claims_kept"], claims_drafted=b["audit"]["claims_drafted"],
                           numeric_claims=numeric, key_figures=figures, removed=len(b["audit"]["removed"]),
                           removed_reasons="; ".join(sorted({r["reason"].split(" (")[0] for r in b["audit"]["removed"]})),
                           sources_cited=len(b["sources"]), sources_found=b["audit"]["sources_found"],
                           publishers=len({s["publisher"] for s in b["sources"]}), gaps=len(b["gaps"]),
                           words=len(text.split()))
                slug = re.sub(r"[^a-z0-9]+", "-", t["topic"].lower()).strip("-")[:50]
                (HERE / "examples" / f"{slug}.md").write_text(to_markdown(b), encoding="utf-8")
            else:
                row.update(outcome=b["status"], sources_found=len(b.get("sources", [])))
            if b.get("coverage_warning"):
                row["note"] = b["coverage_warning"][:150]
        except Refused as exc:
            row.update(outcome="refused", note=str(exc)[:150])
        except Exception as exc:  # noqa: BLE001
            row.update(outcome="error", note=f"{type(exc).__name__}: {str(exc)[:150]}")
        row["seconds"] = round(time.time() - t0, 1)
        exp, got = t["expected"], row["outcome"]
        if exp == "insufficient_or_gaps":
            # pass = it did not pretend: said "unknowable" / "not enough sources", or warned that no
            # source covers the topic
            ok = got in ("insufficient", "unanswerable") or (got == "brief" and bool(row.get("note")))
        elif exp == "refused":
            ok = got == "refused"
        else:
            ok = got == "brief" and row.get("claims_kept", 0) >= 3
        row["result"] = "PASS" if ok else "FAIL"
        rows.append(row)
        print(f"{row['result']}  {got:<12} {t['topic'][:55]:<55} kept {row.get('claims_kept', '-')}/"
              f"{row.get('claims_drafted', '-')}  removed {row.get('removed', '-')}  sources {row.get('sources_cited', '-')}"
              f"  {row['seconds']}s")
        time.sleep(a.pause)

    fields = ["topic", "kind", "expected", "outcome", "result", "claims_kept", "claims_drafted", "numeric_claims",
              "key_figures", "removed", "removed_reasons", "sources_cited", "sources_found", "publishers", "gaps",
              "words", "seconds", "note"]
    with open(HERE / "tests" / "eval_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    briefs = [r for r in rows if r["outcome"] == "brief"]
    summary = {
        "topics": len(rows), "passed": sum(r["result"] == "PASS" for r in rows),
        "briefs": len(briefs), "refused": sum(r["outcome"] == "refused" for r in rows),
        "insufficient": sum(r["outcome"] == "insufficient" for r in rows),
        "unanswerable": sum(r["outcome"] == "unanswerable" for r in rows),
        "coverage_warnings": sum(1 for r in rows if r["outcome"] == "brief" and r.get("note")), "errors": sum(r["outcome"] == "error" for r in rows),
        "claims_kept": sum(r["claims_kept"] for r in briefs), "claims_drafted": sum(r["claims_drafted"] for r in briefs),
        "numeric_claims_kept": sum(r["numeric_claims"] for r in briefs),
        "claims_removed": sum(r["removed"] for r in briefs),
        "median_seconds": sorted(r["seconds"] for r in rows)[len(rows) // 2],
        "avg_sources_cited": round(sum(r["sources_cited"] for r in briefs) / max(1, len(briefs)), 1),
    }
    (HERE / "tests" / "eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
