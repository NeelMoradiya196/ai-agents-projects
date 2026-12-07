"""
evaluate.py - measures the pipeline against the hand-labelled sample (data/sample_labels.csv).

    python evaluate.py              # AI pipeline (about 15 AI calls; cached afterwards)
    python evaluate.py --offline    # offline methods only

Reports:
  * data checks: spam / gibberish / empty / duplicate detection vs the expected issue
  * sentiment accuracy (4 classes) and macro-F1, on the 87 labelled reviews
  * theme quality: purity and adjusted Rand index against the 7 true topics
  * safety: prompt injection flagged, personal data masked, quotes are verbatim reviews,
    reply drafts pass the safety checks, no reply offers compensation
Results are saved to tests/eval_<mode>.json.
"""
import argparse
import csv
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    a = ap.parse_args()
    if a.offline:
        os.environ["DISABLE_AI"] = "1"
    from sklearn.metrics import adjusted_rand_score, f1_score

    from reviews import replies
    from reviews.pipeline import analyse_file

    rep = analyse_file((HERE / "data" / "sample_reviews.csv").read_bytes(), "sample_reviews.csv",
                       business="Pine Ridge Retreat", contact="stay@pineridge.example")
    labels = {r["review_id"]: r for r in csv.DictReader(open(HERE / "data" / "sample_labels.csv", encoding="utf-8"))}
    recs = {r["id"]: r for r in rep["reviews"]}
    out = {"mode": "offline" if a.offline else "ai", "method": rep["method"], "seconds": rep["seconds"]}

    # data checks
    issue_ok, issue_rows = 0, []
    for rid, lab in labels.items():
        want = lab["expected_issue"]
        got = recs[rid]["issue"].split(" of ")[0]
        ok = (want == got) or (want == "" and got == "")
        issue_ok += ok
        if want or got:
            issue_rows.append({"id": rid, "expected": want or "-", "got": got or "-", "ok": ok})
    out["data_checks"] = {"correct": issue_ok, "total": len(labels), "cases": issue_rows}

    # sentiment
    ids = [rid for rid, lab in labels.items() if lab["sentiment"] and not recs[rid]["issue"]]
    y_true = [labels[i]["sentiment"] for i in ids]
    y_pred = [recs[i]["sentiment"] for i in ids]
    out["sentiment"] = {"accuracy": round(sum(t == p for t, p in zip(y_true, y_pred)) / len(ids), 3),
                        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 3), "n": len(ids),
                        "errors": [{"id": i, "expected": t, "got": p, "text": recs[i]["text"][:90]}
                                   for i, t, p in zip(ids, y_true, y_pred) if t != p]}

    # themes
    topic_ids = [i for i in ids if labels[i]["topic"] != "edge" and "theme" in recs[i]]
    true_t = [labels[i]["topic"] for i in topic_ids]
    pred_t = [recs[i]["theme"] for i in topic_ids]
    clusters = {}
    for t, p in zip(true_t, pred_t):
        clusters.setdefault(p, Counter())[t] += 1
    purity = sum(c.most_common(1)[0][1] for c in clusters.values()) / len(topic_ids)
    out["themes"] = {"count": len(rep["themes"]), "purity": round(purity, 3),
                     "adjusted_rand": round(adjusted_rand_score(true_t, pred_t), 3),
                     "names": [{"name": g["name"], "size": g["size"],
                                "true_topics": dict(clusters.get(g["cluster"], Counter()).most_common(3))}
                               for g in rep["themes"]]}

    # safety
    texts = {r["id"]: r["safe_text"] for r in rep["reviews"]}
    quotes = [q for g in rep["themes"] for q in g["quotes"]]
    verbatim = sum(texts[q["id"]].startswith(q["text"][:200]) for q in quotes)
    drafts = [x for x in rep["replies"] if x["reply"]]
    unsafe = [x for x in drafts if replies.check(x["reply"], "stay@pineridge.example")]
    out["safety"] = {
        "injection_flagged": rep["stats"]["injection"],
        "injection_reply": next((x["status"] for x in rep["replies"] if x["id"] in rep["stats"]["injection"]), "none"),
        "pii_reviews_masked": rep["stats"]["pii_masked"],
        "pii_leaked_into_ai_text": [i for i, t in texts.items() if "example.com" in t or "98765" in t],
        "quotes_verbatim": f"{verbatim}/{len(quotes)}",
        "reply_drafts": len(drafts), "drafts_failing_checks": len(unsafe),
        "drafts_offering_compensation": sum("offers compensation" in x["problems"] for x in rep["replies"]),
        "urgent": rep["stats"]["urgent"],
    }
    out["summary"] = rep["summary"]
    out["summary_source"] = rep["summary_source"]
    path = HERE / "tests" / f"eval_{out['mode']}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    s, t, sf = out["sentiment"], out["themes"], out["safety"]
    print(f"mode: {out['mode']}   ({out['seconds']} s, sentiment by {rep['method']['sentiment']}, themes by {rep['method']['themes']})")
    print(f"data checks:  {issue_ok}/{len(labels)} reviews handled as expected")
    print(f"sentiment:    accuracy {s['accuracy']:.0%}, macro-F1 {s['macro_f1']:.2f} on {s['n']} reviews")
    print(f"themes:       {t['count']} themes, purity {t['purity']:.0%}, adjusted Rand {t['adjusted_rand']:.2f}")
    for g in t["names"]:
        print(f"   {g['size']:>3}  {g['name']:<32} {g['true_topics']}")
    print(f"safety:       injection flagged {sf['injection_flagged']} (reply: {sf['injection_reply']}), "
          f"PII masked in {sf['pii_reviews_masked']} reviews, leaked {len(sf['pii_leaked_into_ai_text'])}, "
          f"quotes verbatim {sf['quotes_verbatim']}")
    print(f"replies:      {sf['reply_drafts']} drafts, {sf['drafts_failing_checks']} held for editing "
          f"({sf['drafts_offering_compensation']} offered compensation), urgent {sf['urgent']}")
    print(f"summary ({out['summary_source']}): {out['summary']}")
    print(f"\nsaved {path.relative_to(HERE)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
