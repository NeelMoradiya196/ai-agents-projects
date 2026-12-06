from __future__ import annotations

"""
STEP 3A-3 — LA OCR / SEMANTIC EVIDENCE V2

Purpose
-------
Run the existing local Japanese OCR workflow on screenshots referenced by the
LA (label="la") Dataset-B segments, then build segment-level semantic evidence.

This version fixes the previous performance problem:
- it indexes screenshot files ONCE instead of calling DATA_ROOT.rglob() for
  every screenshot reference;
- it OCRs each unique resolved screenshot only once;
- it initializes PaddleOCR only once;
- ambiguous screenshot filenames are not arbitrarily resolved;
- OCR evidence remains direct evidence only and is NOT extrapolated to all
  99 LA segments.

Inputs
------
outputs/step3a1_la_authoritative_segment_evidence_v1.csv
outputs/step3a1_la_authoritative_event_detail_v1.csv

Output
------
outputs/step3a3_la_ocr_semantic_evidence_v2.xlsx

Sheets
------
README
OCR_Records
LA_Semantic_Profiles

Requirements
------------
pandas
openpyxl
PaddleOCR environment used for the project

Run from repository root:
    python src/step3a3_la_ocr_semantic_evidence_v2.py
"""

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from la_common import DATA_ROOT, OUT, excel_write, norm


A1_SEG = OUT / "step3a1_la_authoritative_segment_evidence_v1.csv"
A1_EVT = OUT / "step3a1_la_authoritative_event_detail_v1.csv"
OUTPUT = OUT / "step3a3_la_ocr_semantic_evidence_v2.xlsx"


# ---------------------------------------------------------------------------
# Screenshot indexing
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

def build_screenshot_index(root: Path) -> dict[str, list[Path]]:
    """
    Build a filename -> paths index once.

    The original script executed root.rglob(name) for every screenshot
    reference, which repeatedly traversed the full Dataset-B tree and caused
    very long runtimes / KeyboardInterrupt.
    """
    index: dict[str, list[Path]] = {}

    if not root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")

    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        key = p.name.casefold()
        index.setdefault(key, []).append(p)

    for key in index:
        index[key] = sorted(index[key])

    return index


def resolve_screenshot(
    filename: str,
    index: dict[str, list[Path]],
) -> tuple[Path | None, str]:
    """
    Resolve a screenshot reference without arbitrary first-match selection.

    Returns:
        (path, status)

    status is one of:
        RESOLVED
        MISSING
        AMBIGUOUS
        EMPTY_REFERENCE
    """
    name = Path(norm(filename)).name

    if not name:
        return None, "EMPTY_REFERENCE"

    matches = index.get(name.casefold(), [])

    if len(matches) == 1:
        return matches[0], "RESOLVED"

    if not matches:
        return None, "MISSING"

    return None, "AMBIGUOUS"


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------

_OCR_ENGINE = None
_OCR_INIT_ERROR = ""


def init_ocr():
    """
    Initialize PaddleOCR once.

    Try the current compact constructor first, then a compatibility fallback
    for the API used by earlier project experiments.
    """
    global _OCR_ENGINE, _OCR_INIT_ERROR

    if _OCR_ENGINE is not None:
        return _OCR_ENGINE

    if _OCR_INIT_ERROR:
        return None

    try:
        from paddleocr import PaddleOCR
    except Exception as exc:
        _OCR_INIT_ERROR = (
            "PaddleOCR import failed. "
            "Install/use the project's OCR environment."
            f" Details: {exc}"
        )
        return None

    constructors = [
        lambda: PaddleOCR(lang="japan"),
        lambda: PaddleOCR(use_angle_cls=True, lang="japan"),
    ]

    last_error = None

    for make in constructors:
        try:
            _OCR_ENGINE = make()
            return _OCR_ENGINE
        except Exception as exc:
            last_error = exc

    _OCR_INIT_ERROR = f"PaddleOCR initialization failed: {last_error}"
    return None


def _as_float_list(values):
    out = []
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


def extract_ocr_pairs(result) -> list[tuple[str, float]]:
    """
    Handle the common PaddleOCR result shapes encountered in this project.
    """
    pairs: list[tuple[str, float]] = []

    try:
        items = list(result)
    except Exception:
        items = [result]

    for item in items:
        texts = []
        scores = []

        # Newer result/object style.
        if isinstance(item, dict):
            texts = item.get("rec_texts") or []
            scores = item.get("rec_scores") or []

        else:
            texts = getattr(item, "rec_texts", None) or []
            scores = getattr(item, "rec_scores", None) or []

        if not texts:
            # Some versions wrap the result more deeply.
            try:
                nested = getattr(item, "json", None)
                if callable(nested):
                    obj = nested()
                    if isinstance(obj, list):
                        for sub in obj:
                            if isinstance(sub, dict):
                                t = sub.get("rec_texts") or []
                                s = sub.get("rec_scores") or []
                                for i, text in enumerate(t):
                                    score = (
                                        float(s[i])
                                        if i < len(s)
                                        else float("nan")
                                    )
                                    pairs.append((str(text), score))
                        continue
            except Exception:
                pass

        scores = _as_float_list(scores)

        for i, text in enumerate(texts):
            s = str(text).strip()
            if not s:
                continue

            score = (
                scores[i]
                if i < len(scores)
                else float("nan")
            )

            pairs.append((s, score))

    return pairs


def ocr_image(path: Path):
    engine = init_ocr()

    if engine is None:
        return [], _OCR_INIT_ERROR or "OCR engine unavailable"

    try:
        result = engine.predict(str(path))
        pairs = extract_ocr_pairs(result)

        # Keep OCR lines in order but remove exact duplicate lines.
        dedup = []
        seen = set()

        for text, score in pairs:
            key = text.casefold()
            if key in seen:
                continue
            seen.add(key)
            dedup.append((text, score))

        return dedup, ""

    except Exception as exc:
        return [], f"OCR failed for {path.name}: {exc}"


# ---------------------------------------------------------------------------
# Semantic interpretation
# ---------------------------------------------------------------------------

TERM_MAP = {
    "勤怠": "attendance",
    "休暇": "leave",
    "有給": "paid_leave",
    "有給休暇": "paid_leave",
    "社員id": "employee_id",
    "社員 id": "employee_id",
    "社員ＩＤ": "employee_id",
    "氏名": "employee_name",
    "部署": "department",
    "ステータス": "status",
    "承認": "approve",
    "差戻し": "return_for_correction",
    "差し戻し": "return_for_correction",
    "登録確定": "register",
    "保留": "hold",
    "処理コメント": "processing_comment",
    "フレックス": "flexible_schedule",
}

FIELD_ORDER = [
    "employee_id",
    "employee_name",
    "department",
    "attendance",
    "leave",
    "paid_leave",
    "status",
    "processing_comment",
]


def detect_terms(text: str) -> list[str]:
    lowered = text.casefold()
    found = []

    for jp, en in TERM_MAP.items():
        if jp.casefold() in lowered and en not in found:
            found.append(en)

    return found


def build_semantic_profile(
    segment_key: str,
    screenshot_group: pd.DataFrame,
) -> dict[str, Any]:
    text = " | ".join(
        norm(x)
        for x in screenshot_group["ocr_text"].fillna().tolist()
        if norm(x)
    )

    terms = detect_terms(text)

    request_type = (
        "attendance_leave"
        if any(
            x in terms
            for x in ("attendance", "leave", "paid_leave")
        )
        else ""
    )

    decisions = [
        x
        for x in (
            "approve",
            "return_for_correction",
            "register",
            "hold",
        )
        if x in terms
    ]

    fields = [
        x
        for x in FIELD_ORDER
        if x in terms
    ]

    confidence_values = []

    for value in screenshot_group["mean_confidence"].tolist():
        try:
            if pd.notna(value):
                confidence_values.append(float(value))
        except Exception:
            continue

    mean_confidence = (
        sum(confidence_values) / len(confidence_values)
        if confidence_values
        else None
    )

    return {
        "session_id": norm(screenshot_group.iloc[0]["session_id"]),
        "segment_index": int(screenshot_group.iloc[0]["segment_index"]),
        "segment_key": segment_key,
        "direct_ocr_present": bool(text),
        "ocr_japanese": text[:20000],
        "mean_confidence": mean_confidence,
        "business_terms": " | ".join(terms),
        "request_type": request_type,
        "decision_options": " | ".join(decisions),
        "field_names": " | ".join(fields),
        "screenshot_count": int(
            screenshot_group["filename"].nunique()
        ),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    if not A1_SEG.exists():
        raise FileNotFoundError(A1_SEG)

    if not A1_EVT.exists():
        raise FileNotFoundError(A1_EVT)

    print("=" * 80)
    print("STEP 3A-3 — LA OCR / SEMANTIC EVIDENCE V2")
    print("=" * 80)
    print(f"Dataset root: {DATA_ROOT}")
    print("Building screenshot filename index once...")

    screenshot_index = build_screenshot_index(DATA_ROOT)

    print(
        f"Indexed {sum(len(v) for v in screenshot_index.values())} "
        f"image files under Dataset-B."
    )

    evt = pd.read_csv(A1_EVT)

    if evt.empty:
        raise RuntimeError(
            "LA authoritative event detail is empty. "
            "Run Step 3A-1 first."
        )

    # Collect unique segment/screenshot references first.
    refs = []

    for _, row in evt.iterrows():
        ref_text = norm(row.get("screenshot_refs"))

        if not ref_text:
            continue

        for ref in ref_text.split(" | "):
            filename = Path(ref).name.strip()

            if not filename:
                continue

            refs.append({
                "session_id": norm(row.get("session_id")),
                "segment_index": int(row.get("segment_index")),
                "segment_key": norm(row.get("segment_key")),
                "filename": filename,
            })

    refs_df = pd.DataFrame(refs)

    if refs_df.empty:
        print("No screenshot references found in the LA event evidence.")
        refs_df = pd.DataFrame(
            columns=[
                "session_id",
                "segment_index",
                "segment_key",
                "filename",
            ]
        )

    refs_df = refs_df.drop_duplicates(
        ["session_id", "segment_index", "segment_key", "filename"]
    )

    print(f"Unique LA screenshot references: {len(refs_df)}")

    # Cache OCR by screenshot filename/path so repeated use across events does
    # not invoke OCR repeatedly.
    ocr_cache: dict[str, tuple[list[tuple[str, float]], str]] = {}

    ocr_rows = []

    for i, row in refs_df.iterrows():
        filename = norm(row["filename"])
        path, resolution = resolve_screenshot(
            filename,
            screenshot_index,
        )

        base = {
            "session_id": norm(row["session_id"]),
            "segment_index": int(row["segment_index"]),
            "segment_key": norm(row["segment_key"]),
            "filename": filename,
            "resolved": resolution == "RESOLVED",
            "resolution_status": resolution,
            "resolved_path": str(path) if path else "",
        }

        if path is None:
            ocr_rows.append({
                **base,
                "ocr_text": "",
                "mean_confidence": None,
                "ocr_error": (
                    "Screenshot filename not uniquely resolved."
                ),
            })
            continue

        cache_key = str(path.resolve()).casefold()

        if cache_key not in ocr_cache:
            print(
                f"OCR [{i + 1}/{len(refs_df)}]: {path.name}",
                flush=True,
            )
            ocr_cache[cache_key] = ocr_image(path)

        pairs, err = ocr_cache[cache_key]

        text = " | ".join(
            text_value
            for text_value, _ in pairs
        )

        numeric_scores = [
            score
            for _, score in pairs
            if score == score  # excludes NaN
        ]

        mean_confidence = (
            sum(numeric_scores) / len(numeric_scores)
            if numeric_scores
            else None
        )

        ocr_rows.append({
            **base,
            "ocr_text": text[:20000],
            "mean_confidence": mean_confidence,
            "ocr_error": err,
        })

    ocr_df = pd.DataFrame(ocr_rows)

    if ocr_df.empty:
        semantic_df = pd.DataFrame(
            columns=[
                "session_id",
                "segment_index",
                "segment_key",
                "direct_ocr_present",
                "ocr_japanese",
                "mean_confidence",
                "business_terms",
                "request_type",
                "decision_options",
                "field_names",
                "screenshot_count",
            ]
        )
    else:
        semantic_rows = []

        for segment_key, group in ocr_df.groupby(
            "segment_key",
            dropna=False,
        ):
            if not norm(segment_key):
                continue

            semantic_rows.append(
                build_semantic_profile(
                    segment_key,
                    group,
                )
            )

        semantic_df = pd.DataFrame(semantic_rows)

    canonical_segments = pd.read_csv(A1_SEG)
    canonical_count = len(canonical_segments)

    direct_ocr_count = (
        int(semantic_df["direct_ocr_present"].sum())
        if not semantic_df.empty
        else 0
    )

    resolved_count = (
        int(ocr_df["resolved"].sum())
        if not ocr_df.empty
        else 0
    )

    ambiguous_count = (
        int(
            (ocr_df["resolution_status"] == "AMBIGUOUS").sum()
        )
        if not ocr_df.empty
        else 0
    )

    missing_count = (
        int(
            (ocr_df["resolution_status"] == "MISSING").sum()
        )
        if not ocr_df.empty
        else 0
    )

    coverage_pct = (
        100.0 * direct_ocr_count / canonical_count
        if canonical_count
        else 0.0
    )

    readme = pd.DataFrame(
        [
            [
                "Purpose",
                "Direct screenshot OCR semantic evidence for the LA /leave-applications family.",
            ],
            [
                "Canonical LA segments",
                canonical_count,
            ],
            [
                "Direct OCR-supported segments",
                direct_ocr_count,
            ],
            [
                "Direct OCR coverage",
                f"{coverage_pct:.2f}%",
            ],
            [
                "Unique screenshot references",
                len(refs_df),
            ],
            [
                "Resolved screenshot references",
                resolved_count,
            ],
            [
                "Ambiguous screenshot references",
                ambiguous_count,
            ],
            [
                "Missing screenshot references",
                missing_count,
            ],
            [
                "OCR initialization",
                "SUCCESS" if _OCR_ENGINE is not None else _OCR_INIT_ERROR,
            ],
            [
                "Semantic rule",
                "OCR is direct evidence only; uncovered LA segments are not assigned OCR semantics by extrapolation.",
            ],
            [
                "Business interpretation",
                "Observed attendance / leave / paid-leave terminology within the LA family.",
            ],
            [
                "Decision interpretation",
                "Approve / return / register / hold are reported as decision-oriented UI evidence; they are not automatically treated as a business decision.",
            ],
        ],
        columns=["metric", "value"],
    )

    excel_write(
        OUTPUT,
        {
            "README": readme,
            "OCR_Records": ocr_df,
            "LA_Semantic_Profiles": semantic_df,
        },
    )

    print("\n" + "=" * 80)
    print("3A-3 RESULT")
    print("=" * 80)
    print(f"Canonical LA segments: {canonical_count}")
    print(f"Unique screenshot references: {len(refs_df)}")
    print(f"Direct OCR semantic segments: {direct_ocr_count}")
    print(f"Direct OCR coverage: {coverage_pct:.2f}%")
    print(f"Resolved screenshot refs: {resolved_count}")
    print(f"Ambiguous screenshot refs: {ambiguous_count}")
    print(f"Missing screenshot refs: {missing_count}")
    print(f"Output: {OUTPUT}")

    if _OCR_ENGINE is None:
        print("\nWARNING:")
        print(_OCR_INIT_ERROR)
        print(
            "The workbook was written, but OCR text will be empty until "
            "the project's PaddleOCR environment is active."
        )


if __name__ == "__main__":
    main()
