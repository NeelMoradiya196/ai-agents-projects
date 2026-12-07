"""
ingest.py - turns whatever the user uploads into a clean list of reviews.

Accepts CSV (any delimiter, any common encoding), Excel, JSON / JSON Lines, or plain text
(one review per line, or blocks separated by blank lines). Finds the review-text, rating,
date and id columns by name first and by content second, so exports from Google, Amazon,
TripAdvisor, Zomato, app stores or a hand-made sheet all work without configuration.
"""
from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field

import pandas as pd

MAX_REVIEWS = 5000
MAX_CHARS = 5000            # longer reviews are truncated (kept whole in the export)

TEXT_NAMES = ["review", "review_text", "reviewtext", "text", "comment", "comments", "content", "body",
              "feedback", "review_body", "description", "message", "opinion", "review text"]
RATING_NAMES = ["rating", "stars", "star", "score", "overall", "rating_value", "review_rating", "rate"]
DATE_NAMES = ["date", "review_date", "time", "timestamp", "created_at", "published", "submission_time"]
ID_NAMES = ["id", "review_id", "reviewid", "uid"]
TITLE_NAMES = ["title", "summary", "headline", "review_title"]


@dataclass
class Review:
    id: str
    text: str
    rating: float | None = None          # normalised to 1-5
    date: str = ""
    title: str = ""
    meta: dict = field(default_factory=dict)


class IngestError(ValueError):
    pass


def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-16", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            if enc == "utf-16" and "\x00" in text:
                continue
            return text
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _read_table(raw: bytes, filename: str) -> pd.DataFrame | list[str]:
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(io.BytesIO(raw), dtype=str)
    text = _decode(raw)
    stripped = text.lstrip()
    if name.endswith((".json", ".jsonl", ".ndjson")) or stripped[:1] in "[{":
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = [json.loads(l) for l in text.splitlines() if l.strip()]
        if isinstance(data, dict):     # {"reviews": [...]} or similar
            lists = [v for v in data.values() if isinstance(v, list)]
            data = lists[0] if lists else [data]
        if data and isinstance(data[0], str):
            return [str(x) for x in data]
        return pd.json_normalize(data).astype(str).replace({"nan": "", "None": ""})
    if name.endswith((".csv", ".tsv")) or ("," in text[:2000] or "\t" in text[:2000] or ";" in text[:2000]):
        try:
            dialect = csv.Sniffer().sniff(text[:5000], delimiters=",;\t|")
            sep = dialect.delimiter
        except csv.Error:
            sep = ","
        try:
            df = pd.read_csv(io.StringIO(text), sep=sep, dtype=str, keep_default_na=False,
                             engine="python", on_bad_lines="skip")
            if df.shape[1] > 1 or name.endswith((".csv", ".tsv")):
                return df
        except Exception:  # noqa: BLE001 - fall through to plain text
            pass
    # plain text: blank-line separated blocks, else one review per line
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    if len(blocks) <= 1:
        blocks = [l.strip() for l in text.splitlines() if l.strip()]
    return blocks


def _pick(columns: list[str], names: list[str]) -> str | None:
    norm = {re.sub(r"[^a-z]", "", c.lower()): c for c in columns}
    for n in names:
        key = re.sub(r"[^a-z]", "", n)
        if key in norm:
            return norm[key]
    for n in names:                      # partial match, e.g. "Review Text (English)"
        for k, c in norm.items():
            if re.sub(r"[^a-z]", "", n) in k:
                return c
    return None


def _guess_text_column(df: pd.DataFrame) -> str:
    best, best_len = None, 0.0
    for c in df.columns:
        s = df[c].astype(str)
        words = s.str.split().str.len().fillna(0)
        alpha = s.str.count(r"[^\W\d_]").mean()
        if words.mean() > best_len and alpha > 10:
            best, best_len = c, words.mean()
    if best is None:
        raise IngestError("Couldn't find a column with review text. Name it 'review' or 'text'.")
    return best


def _rating(value: str, scale: float) -> float | None:
    m = re.search(r"\d+(?:\.\d+)?", str(value or ""))
    if not m:
        return None
    v = float(m.group())
    if scale > 5:
        v = 1 + (v / scale) * 4 if scale != 0 else v
    return round(min(5.0, max(1.0, v)), 2) if v > 0 else None


def load(raw: bytes, filename: str = "upload.csv", text_column: str | None = None) -> tuple[list[Review], dict]:
    """Returns (reviews, info). info explains what was detected, for the UI."""
    if not raw or not raw.strip():
        raise IngestError("The file is empty.")
    table = _read_table(raw, filename)
    info: dict = {"format": filename.rsplit(".", 1)[-1].lower() if "." in filename else "text"}
    if isinstance(table, list):
        rows = [{"text": t} for t in table]
        cols = {"text": "text", "rating": None, "date": None, "id": None, "title": None}
    else:
        df = table.fillna("")
        df.columns = [str(c).strip() for c in df.columns]
        if df.empty:
            raise IngestError("No rows found in the file.")
        text_col = text_column if text_column in df.columns else (_pick(list(df.columns), TEXT_NAMES)
                                                                  or _guess_text_column(df))
        cols = {"text": text_col, "rating": _pick(list(df.columns), RATING_NAMES),
                "date": _pick(list(df.columns), DATE_NAMES), "id": _pick(list(df.columns), ID_NAMES),
                "title": _pick(list(df.columns), TITLE_NAMES)}
        cols = {k: (v if v != text_col or k == "text" else None) for k, v in cols.items()}
        rows = df.to_dict("records")
    scale = 5.0
    if cols["rating"]:
        nums = [float(m.group()) for r in rows if (m := re.search(r"\d+(?:\.\d+)?", str(r[cols["rating"]])))]
        top = max(nums) if nums else 5
        scale = 5.0 if top <= 5 else 10.0 if top <= 10 else 100.0
    reviews, skipped = [], 0
    for i, r in enumerate(rows):
        text = str(r.get(cols["text"], "") or "").strip()
        if not text or text.lower() in ("nan", "none", "null"):
            skipped += 1
            continue
        reviews.append(Review(
            id=str(r.get(cols["id"]) or f"R{i + 1:04d}") if cols["id"] else f"R{i + 1:04d}",
            text=text[:MAX_CHARS],
            rating=_rating(r.get(cols["rating"]), scale) if cols["rating"] else None,
            date=str(r.get(cols["date"], "") or "")[:30] if cols["date"] else "",
            title=str(r.get(cols["title"], "") or "")[:200] if cols["title"] else "",
        ))
        if len(reviews) >= MAX_REVIEWS:
            info["truncated_at"] = MAX_REVIEWS
            break
    if not reviews:
        raise IngestError("No review text found in the file.")
    info.update(columns=cols, rating_scale=scale if cols["rating"] else None, rows=len(rows),
                empty_skipped=skipped, loaded=len(reviews))
    return reviews, info


def from_texts(texts: list[str]) -> tuple[list[Review], dict]:
    return load("\n\n".join(t.replace("\n\n", "\n") for t in texts).encode(), "pasted.txt")
