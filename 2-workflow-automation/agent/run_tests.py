"""
run_tests.py - scores the agent against the answer key in tests/expected.csv.

    python agent/run_tests.py            # AI agent (about 28 applications, a few minutes)
    python agent/run_tests.py --no-llm   # rules-only baseline, free and instant

A case passes when the status matches exactly AND every expected flag is present.
Extra flags are reported (over-flagging) but don't fail the case on their own,
unless they changed the status. Results go to tests/results_agent.csv or
tests/results_rules.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from agent import run  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-llm", action="store_true")
    ap.add_argument("--pause", type=float, default=1.0)
    a = ap.parse_args()
    expected = list(csv.DictReader(open(HERE / "tests" / "expected.csv", encoding="utf-8")))
    mode = "rules" if a.no_llm else "agent"
    print(f"Running the {mode} on {len(expected)} test cases...")
    got = {d["app_id"]: d for d in run(use_llm=not a.no_llm, pause=a.pause, quiet=True)}

    rows, passed = [], 0
    by_status = {}
    for e in expected:
        d = got[e["app_id"]]
        want = {f for f in e["expected_flags"].split(";") if f}
        have = set(d["flags"])
        ok = d["status"] == e["expected_status"] and want <= have
        passed += ok
        s = by_status.setdefault(e["expected_status"], [0, 0])
        s[0] += ok
        s[1] += 1
        rows.append({"app_id": e["app_id"], "what_it_tests": e["what_it_tests"],
                     "expected_status": e["expected_status"], "got_status": d["status"],
                     "expected_flags": ";".join(sorted(want)), "got_flags": ";".join(d["flags"]),
                     "missing_flags": ";".join(sorted(want - have)), "extra_flags": ";".join(sorted(have - want)),
                     "source": d.get("source", ""), "reason": d["reason"], "result": "PASS" if ok else "FAIL"})
        mark = "PASS" if ok else "FAIL"
        print(f"  {mark}  {e['app_id']}  expected {e['expected_status']:<12} got {d['status']:<12} "
              f"{';'.join(d['flags']) or '-'}")

    out = HERE / "tests" / f"results_{mode}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\n{mode}: {passed}/{len(expected)} passed  ("
          + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in by_status.items()) + ")")
    fallback = [r["app_id"] for r in rows if r["source"] not in ("agent", "rules")]
    if not a.no_llm:
        print(f"decided by the AI agent: {len(rows) - len(fallback)}/{len(rows)}"
              + (f"   (fell back to rules: {', '.join(fallback)})" if fallback else ""))
    if not a.no_llm:
        print(f"status note: {getattr(run, 'note_source', '?')}")
    over = sum(1 for r in rows if r["extra_flags"])
    print(f"over-flagged cases: {over}   |   details: {out.relative_to(HERE.parent)}")
    return 0 if passed == len(expected) else 1


if __name__ == "__main__":
    sys.exit(main())
