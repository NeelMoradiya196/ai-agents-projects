from __future__ import annotations

"""
STEP 3A-3 — LA OCR / SEMANTIC EVIDENCE

This is the corrected, optimized implementation of the original V1 script.

The output filename, sheet names, and output columns are intentionally kept
identical to the original V1 implementation so downstream Step 3A-4 onward
does not need to be changed.

Runtime fixes only:
- index screenshot files once instead of DATA_ROOT.rglob() per reference;
- initialize PaddleOCR once;
- OCR each resolved screenshot path at most once via cache;
- handle common PaddleOCR result shapes robustly;
- avoid the pandas fillna() error by supplying an explicit empty string.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from la_common import DATA_ROOT, OUT, excel_write, norm


A1_SEG = OUT / "step3a1_la_authoritative_segment_evidence_v1.csv"
A1_EVT = OUT / "step3a1_la_authoritative_event_detail_v1.csv"
OUTPUT = OUT / "step3a3_la_ocr_semantic_evidence_v1.xlsx"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


# ---------------------------------------------------------------------------
# Screenshot lookup
# ---------------------------------------------------------------------------


def build_screenshot_index(root: Path) -> dict[str, list[Path]]:
    """Index screenshot filenames once for fast lookup."""
    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    index: dict[str, list[Path]] = {}
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        index.setdefault(p.name.casefold(), []).append(p)

    for paths in index.values():
        paths.sort()

    return index


def locate_screenshot(
    filename: str,
    screenshot_index: dict[str, list[Path]],
) -> Path | None:
    """
    Preserve the original V1 selection semantics:
    if multiple files have the same basename, use the first sorted match.
    """
    name = Path(norm(filename)).name.casefold()
    matches = screenshot_index.get(name, [])
    return matches[0] if matches else None


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

_OCR_ENGINE = None
_OCR_INIT_ERROR = ""


def init_ocr():
    """Initialize PaddleOCR once for the whole run."""
    global _OCR_ENGINE, _OCR_INIT_ERROR

    if _OCR_ENGINE is not None:
        return _OCR_ENGINE
    if _OCR_INIT_ERROR:
        return None

    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        _OCR_INIT_ERROR = f"PaddleOCR import failed: {exc}"
        return None

    try:
        _OCR_ENGINE = PaddleOCR(use_angle_cls=True, lang="japan")
        return _OCR_ENGINE
    except Exception as exc:
        # Compatibility fallback for environments using the newer constructor.
        try:
            _OCR_ENGINE = PaddleOCR(lang="japan")
            return _OCR_ENGINE
        except Exception as exc2:
            _OCR_INIT_ERROR = (
                "PaddleOCR initialization failed: "
                f"{exc}; fallback failed: {exc2}"
            )
            return None


def _as_float_list(values: Any) -> list[float]:
    out: list[float] = []
    if values is None:
        return out

    try:
        for value in values:
            try:
                out.append(float(value))
            except Exception:
                continue
    except TypeError:
        pass

    return out


def extract_ocr_pairs(result: Any) -> list[tuple[str, float]]:
    """Handle common PaddleOCR result/object shapes."""
    pairs: list[tuple[str, float]] = []

    try:
        items = list(result)
    except Exception:
        items = [result]

    for item in items:
        texts = None
        scores = None

        if isinstance(item, dict):
            texts = item.get("rec_texts") or []
            scores = item.get("rec_scores") or []
        else:
            texts = getattr(item, "rec_texts", None) or []
            scores = getattr(item, "rec_scores", None) or []

        # Some PaddleOCR versions expose JSON-like nested output.
        if not texts:
            try:
                nested = getattr(item, "json", None)
                if callable(nested):
                    obj = nested()
                    if isinstance(obj, list):
                        for sub in obj:
                            if not isinstance(sub, dict):
                                continue
                            sub_texts = sub.get("rec_texts") or []
                            sub_scores = _as_float_list(sub.get("rec_scores") or [])
                            for i, text in enumerate(sub_texts):
                                text_s = str(text).strip()
                                if not text_s:
                                    continue
                                score = (
                                    sub_scores[i]
                                    if i < len(sub_scores)
                                    else float("nan")
                                )
                                pairs.append((text_s, score))
                        continue
            except Exception:
                pass

        scores_f = _as_float_list(scores)
        for i, text in enumerate(texts or []):
            text_s = str(text).strip()
            if not text_s:
                continue
            score = scores_f[i] if i < len(scores_f) else float("nan")
            pairs.append((text_s, score))

    # Preserve OCR line order/content as produced by the original V1 script.
    return pairs


def ocr_image(path: Path):
    engine = init_ocr()
    if engine is None:
        return [], _OCR_INIT_ERROR or "OCR engine unavailable"

    try:
        result = engine.predict(str(path))
        return extract_ocr_pairs(result), ""
    except Exception as exc:
        return [], str(exc)


# ---------------------------------------------------------------------------
# Semantic interpretation — intentionally same output semantics as V1
# ---------------------------------------------------------------------------

TERM_MAP = {
    "勤怠": "attendance",
    "休暇": "leave",
    "有給": "paid_leave",
    "社員id": "employee_id",
    "社員 ID": "employee_id",
    "氏名": "employee_name",
    "部署": "department",
    "ステータス": "status",
    "承認": "approve",
    "差戻し": "return_for_correction",
    "登録確定": "register",
    "保留": "hold",
    "処理コメント": "processing_comment",
    "フレックス": "flexible_schedule",
}


def build_semantic_rows(df: pd.DataFrame) -> list[dict[str, Any]]:
    semantic_rows: list[dict[str, Any]] = []

    if df.empty:
        return semantic_rows

    for (sid, idx), g in df.groupby(["session_id", "segment_index"]):
        text = " | ".join(
            str(x).strip()
            for x in g["ocr_text"].fillna("").tolist()
            if str(x).strip()
        )

        lt = text.lower()
        terms: list[str] = []
        for jp, en in TERM_MAP.items():
            if jp.lower() in lt and en not in terms:
                terms.append(en)

        semantic_rows.append(
            {
                "session_id": sid,
                "segment_index": int(idx),
                "direct_ocr_present": bool(text.strip()),
                "ocr_japanese": text[:20000],
                "business_terms": " | ".join(terms),
                "request_type": (
                    "attendance_leave"
                    if any(x in terms for x in ("attendance", "leave", "paid_leave"))
                    else ""
                ),
                "decision_options": (
                    "approve | return_for_correction | hold"
                    if any(x in terms for x in ("approve", "return_for_correction", "hold"))
                    else ""
                ),
                "field_names": " | ".join(
                    x
                    for x in (
                        "employee_id",
                        "employee_name",
                        "department",
                        "attendance",
                        "leave",
                        "paid_leave",
                        "status",
                        "processing_comment",
                    )
                    if x in terms
                ),
                "screenshot_count": int(len(g)),
            }
        )

    return semantic_rows


def main():
    if not A1_SEG.exists():
        raise FileNotFoundError(A1_SEG)
    if not A1_EVT.exists():
        raise FileNotFoundError(A1_EVT)

    print("=" * 80)
    print("STEP 3A-3 — LA OCR / SEMANTIC EVIDENCE")
    print("=" * 80)
    print(f"Dataset root: {DATA_ROOT}")
    print("Building screenshot filename index once...")

    screenshot_index = build_screenshot_index(DATA_ROOT)
    print(
        f"Indexed {sum(len(v) for v in screenshot_index.values())} image files."
    )

    evt = pd.read_csv(A1_EVT)
    rows: list[dict[str, Any]] = []

    # Cache OCR by resolved screenshot path. This prevents repeated OCR when the
    # same screenshot reference occurs more than once in event evidence.
    ocr_cache: dict[str, tuple[list[tuple[str, float]], str]] = {}

    # Preserve the original V1 iteration behavior but avoid rescanning the tree.
    ref_work = []
    for _, r in evt.iterrows():
        refs = norm(r.get("screenshot_refs"))
        if not refs:
            continue
        for ref in refs.split(" | "):
            filename = Path(ref).name.strip()
            if filename:
                ref_work.append(
                    {
                        "session_id": r["session_id"],
                        "segment_index": int(r["segment_index"]),
                        "filename": filename,
                    }
                )

    total = len(ref_work)
    for i, item in enumerate(ref_work, 1):
        filename = item["filename"]
        p = locate_screenshot(filename, screenshot_index)

        if p is None:
            rows.append(
                {
                    "session_id": item["session_id"],
                    "segment_index": item["segment_index"],
                    "filename": filename,
                    "resolved": False,
                    "ocr_text": "",
                    "mean_confidence": None,
                    "ocr_error": "",
                }
            )
            continue

        cache_key = str(p.resolve()).casefold()
        if cache_key not in ocr_cache:
            print(f"OCR [{i}/{total}]: {p.name}", flush=True)
            ocr_cache[cache_key] = ocr_image(p)

        pairs, err = ocr_cache[cache_key]
        txt = " | ".join(x[0] for x in pairs)
        confidence_values = [x[1] for x in pairs if x[1] == x[1]]
        conf = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else None
        )

        rows.append(
            {
                "session_id": item["session_id"],
                "segment_index": item["segment_index"],
                "filename": p.name,
                "resolved": True,
                "ocr_text": txt[:20000],
                "mean_confidence": conf,
                "ocr_error": err,
            }
        )

    df = pd.DataFrame(rows)

    if not df.empty:
        df = df.drop_duplicates(
            ["session_id", "segment_index", "filename"]
        )

    # Guarantee the exact original V1 OCR_Records column order.
    ocr_columns = [
        "session_id",
        "segment_index",
        "filename",
        "resolved",
        "ocr_text",
        "mean_confidence",
        "ocr_error",
    ]
    if df.empty:
        df = pd.DataFrame(columns=ocr_columns)
    else:
        df = df.reindex(columns=ocr_columns)

    semantic_rows = build_semantic_rows(df)
    sem_columns = [
        "session_id",
        "segment_index",
        "direct_ocr_present",
        "ocr_japanese",
        "business_terms",
        "request_type",
        "decision_options",
        "field_names",
        "screenshot_count",
    ]
    sem = pd.DataFrame(semantic_rows, columns=sem_columns)

    canonical_count = len(pd.read_csv(A1_SEG))
    coverage = pd.DataFrame(
        [
            [
                "LA canonical segments",
                canonical_count,
                "",
            ],
            [
                "Segments with direct OCR text",
                int(sem["direct_ocr_present"].sum()) if not sem.empty else 0,
                "",
            ],
            [
                "Screenshot records",
                len(df),
                "",
            ],
            [
                "Resolved screenshots",
                int(df["resolved"].sum()) if not df.empty else 0,
                "",
            ],
        ],
        columns=["metric", "value", "note"],
    )

    excel_write(
        OUTPUT,
        {
            "README": coverage,
            "OCR_Records": df,
            "LA_Semantic_Profiles": sem,
        },
    )

    print("=" * 80)
    print("3A-3 RESULT")
    print("=" * 80)
    print(f"Canonical LA segments: {canonical_count}")
    print(f"Screenshot records: {len(df)}")
    print(
        "Segments with direct OCR text: "
        f"{int(sem['direct_ocr_present'].sum()) if not sem.empty else 0}"
    )
    print(
        "Resolved screenshots: "
        f"{int(df['resolved'].sum()) if not df.empty else 0}"
    )
    print(f"Output: {OUTPUT}")

    if _OCR_ENGINE is None:
        print("WARNING:")
        print(_OCR_INIT_ERROR or "OCR engine unavailable")


if __name__ == "__main__":
    main()
