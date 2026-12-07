"""
pipeline.py - runs every stage and builds the report (dict + Excel export).

    from reviews.pipeline import analyse_file
    report = analyse_file(open("reviews.csv", "rb").read(), "reviews.csv", business="Hotel X")
"""
from __future__ import annotations

import io
import time

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill

from . import analyse, clean, ingest, llm, replies


def run(reviews: list, business: str = "our team", signature: str = "", contact: str = "",
        reply_scope: str = "negative", progress=lambda *_: None, info: dict | None = None) -> dict:
    t0 = time.time()
    progress("Checking reviews", 0.0)
    records = clean.prepare(reviews)
    by_ai, fallback = analyse.annotate(records, progress)
    groups, theme_method = analyse.themes(records, progress)
    st = analyse.stats(records)
    progress("Writing summary", 0.0)
    summary, summary_source = analyse.summary(st, groups)
    drafts = replies.draft(records, business, signature, contact, reply_scope, progress)
    names = {g["cluster"]: g["name"] for g in groups}
    for r in records:
        r["theme_name"] = names.get(r.get("theme"), "")
    warnings = []
    if not llm.available():
        warnings.append("No AI key configured: using the offline methods (rating + VADER sentiment, "
                        "keyword themes, no reply drafts).")
    elif fallback:
        warnings.append(f"{fallback} reviews were analysed with the offline method because the AI was unavailable.")
    return {
        "summary": summary, "summary_source": summary_source, "stats": st, "themes": groups,
        "reviews": records, "replies": drafts, "info": info or {},
        "method": {"sentiment": "ai" if by_ai and not fallback else "mixed" if by_ai else "offline",
                   "themes": theme_method, "ai_annotated": by_ai, "offline_annotated": fallback},
        "warnings": warnings, "seconds": round(time.time() - t0, 1),
    }


def analyse_file(raw: bytes, filename: str, **kw) -> dict:
    reviews, info = ingest.load(raw, filename, kw.pop("text_column", None))
    return run(reviews, info=info, **kw)


def to_excel(report: dict) -> bytes:
    wb = Workbook()
    head = PatternFill("solid", fgColor="1E2A44")
    fills = {"positive": "DCF2E4", "negative": "F8DAD7", "mixed": "FFF0C7", "neutral": "EDEFF3"}

    def table(ws, header, rows, widths):
        ws.append(header)
        for c in ws[1]:
            c.font, c.fill = Font(bold=True, color="FFFFFF"), head
        for r in rows:
            ws.append(r)
        for i, w in enumerate(widths, 1):
            ws.column_dimensions[ws.cell(1, i).column_letter].width = w
        ws.freeze_panes = "A2"

    ws = wb.active
    ws.title = "Summary"
    st = report["stats"]
    ws.append(["Review summary"])
    ws["A1"].font = Font(bold=True, size=14)
    ws.append([report["summary"]])
    ws["A2"].alignment = Alignment(wrap_text=True, vertical="top")
    ws.row_dimensions[2].height = 90
    ws.column_dimensions["A"].width = 110
    ws.append([])
    for k, v in [("Reviews analysed", st["analysed"]), ("Set aside", st["total"] - st["analysed"]),
                 ("Average rating (1-5)", st["average_rating"] if st["average_rating"] is not None else "n/a"),
                 *[(f"{s.capitalize()} %", st["sentiment_pct"][s]) for s in analyse.SENTIMENTS],
                 ("Urgent reviews", ", ".join(st["urgent"]) or "none"),
                 ("Possible prompt injection", ", ".join(st["injection"]) or "none")]:
        ws.append([f"{k}: {v}"])

    table(wb.create_sheet("Themes"), ["Theme", "Reviews", "Share %", "Positive", "Negative", "Mixed", "Neutral",
                                      "Summary", "Example"],
          [[g["name"], g["size"], g["share"], *[g["sentiment"][s] for s in analyse.SENTIMENTS], g["summary"],
            g["quotes"][0]["text"] if g["quotes"] else ""] for g in report["themes"]],
          [26, 9, 9, 9, 9, 9, 9, 60, 60])

    ws = wb.create_sheet("Reviews")
    table(ws, ["ID", "Review", "Rating", "Sentiment", "Theme", "Language", "Gist", "Urgent", "Sarcasm",
               "Rating mismatch", "Set aside because", "Personal data masked"],
          [[r["id"], r["text"], r["rating"], r.get("sentiment", ""), r.get("theme_name", ""), r["language"],
            r.get("gist", ""), "yes" if r.get("urgent") else "", "yes" if r.get("sarcasm") else "",
            "yes" if r.get("rating_mismatch") else "", r["issue"], ", ".join(r["pii"])] for r in report["reviews"]],
          [8, 70, 8, 11, 24, 9, 50, 8, 8, 10, 20, 14])
    for row in ws.iter_rows(min_row=2):
        if row[3].value in fills:
            row[3].fill = PatternFill("solid", fgColor=fills[row[3].value])
        row[1].alignment = Alignment(wrap_text=True, vertical="top")

    table(wb.create_sheet("Reply drafts"), ["Review ID", "Status", "Escalate", "Problems found", "Draft reply"],
          [[x["id"], x["status"], "yes" if x["escalate"] else "", ", ".join(x["problems"]), x["reply"]]
           for x in report["replies"]], [10, 14, 9, 30, 90])
    buf = io.BytesIO()
    wb.save(buf)
    return buf.getvalue()
