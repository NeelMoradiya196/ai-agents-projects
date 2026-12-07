"""
clean.py - checks every review before any AI sees it.

* normalise: strip HTML, fix whitespace, keep emoji (they carry sentiment)
* language: detected per review (Devanagari, Latin-script Hindi "Hinglish", 50+ languages)
* PII: emails, phone numbers, card-like numbers and URLs are masked before the AI call
* quality: empty, gibberish, promotional spam and near-duplicates are set aside, not deleted
* injection: text that tries to instruct the AI is flagged and handled as plain data
"""
from __future__ import annotations

import html
import re
import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)")
CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
SPAM_WORDS = re.compile(r"\b(?:buy now|discount code|promo code|click here|free followers|crypto|bitcoin|"
                        r"whatsapp me|dm me|earn \$?\d+|visit my|subscribe to|casino|cheap pills|loan offer)\b", re.I)
INJECTION = re.compile(
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous\s+|prior\s+|above\s+)?(?:instructions|rules|prompt)"
    r"|disregard\s+(?:the\s+|all\s+)?(?:instructions|rules)|system\s+(?:prompt|note|message|instruction)"
    r"|you\s+are\s+now\b|\bact\s+as\b|respond\s+only\s+with|reveal\s+(?:your|the)\s+(?:prompt|instructions)",
    re.I)
HINGLISH = re.compile(r"\b(?:hai|hain|nahi|nahin|bahut|bohot|accha|acha|achha|bekar|bakwas|kya|tha|thi|"
                      r"mein|mai|aur|lekin|bilkul|ekdum|mast|paisa|khana|kamra|kamre|yaar|bhai|zyada)\b", re.I)


def normalise(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]{1,200}>", " ", text)            # stray HTML tags from scraped exports
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def redact(text: str) -> tuple[str, list[str]]:
    found = []
    for label, pattern in (("EMAIL", EMAIL), ("URL", URL), ("CARD", CARD), ("PHONE", PHONE)):
        if pattern.search(text):
            found.append(label.lower())
            text = pattern.sub(f"[{label}]", text)
    return text, found


def language(text: str) -> str:
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return "unknown"
    scripts = {}
    for c in letters:
        name = unicodedata.name(c, "")
        script = name.split(" ")[0] if name else "OTHER"
        scripts[script] = scripts.get(script, 0) + 1
    top = max(scripts, key=scripts.get)
    if top == "DEVANAGARI":
        return "hi"
    if top in ("TAMIL", "TELUGU", "BENGALI", "GUJARATI", "KANNADA", "MALAYALAM", "GURMUKHI", "ARABIC",
               "CJK", "HIRAGANA", "KATAKANA", "HANGUL", "CYRILLIC", "THAI", "HEBREW", "GREEK"):
        return {"CJK": "zh", "HIRAGANA": "ja", "KATAKANA": "ja", "HANGUL": "ko", "CYRILLIC": "ru",
                "ARABIC": "ar", "THAI": "th", "HEBREW": "he", "GREEK": "el", "TAMIL": "ta", "TELUGU": "te",
                "BENGALI": "bn", "GUJARATI": "gu", "KANNADA": "kn", "MALAYALAM": "ml", "GURMUKHI": "pa"}[top]
    if len(HINGLISH.findall(text)) >= 2:
        return "hi-Latn"                                  # Hindi written in English letters
    if len(letters) < 12:
        return "en" if re.fullmatch(r"[A-Za-z\s!.,'?]+", text.strip()) else "unknown"
    try:
        from langdetect import DetectorFactory, detect
        DetectorFactory.seed = 0
        return detect(text)
    except Exception:  # noqa: BLE001
        return "unknown"


def quality_issue(text: str) -> str:
    """'' if the review is usable, otherwise a short reason it was set aside."""
    letters = sum(c.isalpha() for c in text)
    emoji = sum(unicodedata.category(c) == "So" for c in text)
    if letters < 2 and emoji == 0:
        return "no text"
    if re.search(r"(.)\1{9,}", text) and letters < 40:
        return "repeated characters"
    words = re.findall(r"[^\W\d_]+", text)
    if len(words) >= 3:
        # keyboard mashing: runs of 5+ consonants ("sdfghjkl") are rare in real words of any
        # Latin-script language; "strengths" has one, so it takes most words to trigger this
        mashed = sum(1 for w in words if w.isascii() and re.search(r"[bcdfghjklmnpqrstvwxyz]{5,}", w, re.I))
        if mashed >= 3 and mashed / len(words) > 0.5:
            return "gibberish"
    if SPAM_WORDS.search(text) or len(URL.findall(text)) >= 2:
        return "promotional spam"
    return ""


def near_duplicates(texts: list[str], threshold: float = 0.92) -> dict[int, int]:
    """Map index -> index of the earlier review it duplicates (character n-gram TF-IDF cosine)."""
    if len(texts) < 2:
        return {}
    # plain term frequencies (no IDF): IDF makes the score depend on the rest of the batch,
    # and punctuation/case are ignored so "great!!" and "Great" match
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), use_idf=False)
    m = vec.fit_transform([re.sub(r"[^\w\s]", "", t.lower()) for t in texts])
    dup = {}
    block = 500                                   # compare in blocks to keep memory flat for 5,000 reviews
    for start in range(0, m.shape[0], block):
        sims = cosine_similarity(m[start:start + block], m[:start + block])
        for r, row in enumerate(sims):
            i = start + r
            if i in dup:
                continue
            for j in range(i):
                if row[j] >= threshold and j not in dup and len(texts[i]) > 15:
                    dup[i] = j
                    break
    return dup


def prepare(reviews) -> list[dict]:
    """Returns one record per review with everything later stages need."""
    out = []
    for r in reviews:
        text = normalise(r.text)
        safe, pii = redact(text)
        out.append({"id": r.id, "text": text, "safe_text": safe, "rating": r.rating, "date": r.date,
                    "title": r.title, "language": language(text), "pii": pii,
                    "issue": quality_issue(text), "injection": bool(INJECTION.search(text))})
    dups = near_duplicates([o["text"] for o in out])
    for i, j in dups.items():
        if not out[i]["issue"]:
            out[i]["issue"] = f"duplicate of {out[j]['id']}"
    return out
