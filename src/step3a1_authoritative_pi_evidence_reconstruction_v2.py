
"""
STEP 3A-1 — AUTHORITATIVE PI EVIDENCE RECONSTRUCTION V2

Goal
----
Reconstruct all 209 canonical `pi` segments using BOTH:
    1) canonical Step-2 outputs, and
    2) raw Dataset-B event/screenshot/OCR evidence.

This is intentionally an auditable, raw-data-grounded pipeline.

Authoritative source hierarchy
------------------------------
1. segments.jsonl
   -> authoritative segment identity, boundaries, family label.
2. Raw Dataset-B events.jsonl
   -> authoritative event chronology and event-level technical evidence.
3. Step-2 evidence/profile CSVs
   -> prior derived evidence used as cross-checks and semantic supplements.
4. Translated OCR JSONL
   -> semantic evidence only where directly present.
5. Step-2 Layer-9/8/etc. outputs
   -> derived prior analysis used for comparison, never silently promoted
      above raw evidence.

No segment labels are changed by this script.
No raw data is modified.

Outputs
-------
outputs/step3a1_pi_authoritative_segment_evidence_v2.csv
    One row per canonical pi segment.

outputs/step3a1_pi_authoritative_event_detail_v2.csv
    One row per raw event attached to a pi segment, with provenance.

outputs/step3a1_pi_screenshot_evidence_v2.csv
    One row per screenshot-reference event attached to a pi segment.

outputs/step3a1_pi_ocr_semantic_evidence_v2.csv
    One row per OCR record/term attached to a pi segment.

outputs/step3a1_pi_source_reconciliation_v2.csv
    Raw-vs-Step2 coverage and count reconciliation.

outputs/step3a1_pi_validation_summary_v2.csv
    Validation checks and summary metrics.

Design principles
-----------------
- Never infer event attachment solely from Step-2 CSVs.
- Reattach raw events from session/chunk/events.jsonl using timestamps.
- Preserve exact source file and source line.
- Explicitly handle multi-chunk sessions.
- Detect segment overlap and boundary-timestamp conditions.
- Do not silently discard malformed raw events.
- Do not expose clipboard/typed contents; keep only metadata/hash.
- OCR is evidence, not a classifier.
- Step-2 tables are cross-checks and supplements, not replacements for raw data.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO / "outputs"
SEGMENTS_FILE = REPO / "segments.jsonl"
RAW_ROOTS = [REPO / "raw_data", REPO / "data"]

# Step-2 source files. Only the files that exist will be used.
STEP2_FILES = [
    OUTPUT_DIR / "step3a1_pi_segment_evidence.csv",
    OUTPUT_DIR / "step2_layer7_all540_family_quantification.csv",
    OUTPUT_DIR / "step2_layer8_family_work_decomposition.csv",
    OUTPUT_DIR / "step2_layer8_decision_point_evidence.csv",
    OUTPUT_DIR / "step2_layer9_feasibility_evidence_v2.csv",
    OUTPUT_DIR / "step2_layer9_segment_application_evidence_v2.csv",
    OUTPUT_DIR / "step2_layer6_semantic_segment_profiles.csv",
    OUTPUT_DIR / "step2_layer6_compact_semantic_summary.csv",
]

OCR_GLOBS = [
    "*ocr*translated*.jsonl",
    "*ocr*translation*.jsonl",
]


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_ts(value: Any) -> float | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    s = str(value).strip()
    if not s:
        return None

    # Numeric timestamps can be ms or seconds.
    if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
        x = float(s)
        return x / 1000.0 if abs(x) > 1e11 else x

    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def iso_from_epoch(value: float | None) -> str:
    if value is None:
        return ""
    return datetime.fromtimestamp(value, tz=timezone.utc).isoformat()


def sha1(value: Any) -> str:
    return hashlib.sha1(
        str(value).encode("utf-8", errors="replace")
    ).hexdigest()


def safe_json_loads(line: str) -> Any:
    return json.loads(line)


def uniq(values: Iterable[Any], limit: int = 100) -> list[str]:
    out = []
    seen = set()
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            out.append(s)
            if len(out) >= limit:
                break
    return out


def join_uniq(values: Iterable[Any], sep: str = " | ", limit: int = 100) -> str:
    return sep.join(uniq(values, limit=limit))


def flatten_strings(obj: Any, max_items: int = 5000) -> list[str]:
    out: list[str] = []

    def rec(x: Any) -> None:
        if len(out) >= max_items:
            return
        if isinstance(x, str):
            s = x.strip()
            if s:
                out.append(s)
        elif isinstance(x, dict):
            for v in x.values():
                rec(v)
                if len(out) >= max_items:
                    break
        elif isinstance(x, list):
            for v in x:
                rec(v)
                if len(out) >= max_items:
                    break

    rec(obj)
    return out


def flatten_kv(obj: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            yield p, v
            yield from flatten_kv(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            p = f"{prefix}[{i}]"
            yield p, v
            yield from flatten_kv(v, p)


def values_for_key_patterns(obj: Any, patterns: Iterable[str], limit: int = 100) -> list[str]:
    regs = [re.compile(p, re.I) for p in patterns]
    found = []
    for path, value in flatten_kv(obj):
        leaf = path.rsplit(".", 1)[-1]
        if any(r.search(leaf) for r in regs):
            if isinstance(value, (str, int, float, bool)):
                s = str(value).strip()
                if s:
                    found.append(s)
    return uniq(found, limit=limit)


def normalize_app(value: Any) -> str:
    s = str(value or "").lower()
    if "edge" in s or "chrome" in s or "firefox" in s or "browser" in s:
        return "Browser"
    if "word" in s:
        return "Word"
    if "excel" in s:
        return "Excel"
    if "notepad" in s:
        return "Notepad"
    if "openwith" in s:
        return "OpenWith"
    if not s:
        return ""
    return str(value)


def app_from_event(e: dict[str, Any]) -> str:
    ctx = e.get("context") or {}
    active = ctx.get("active_app") or {}
    return (
        active.get("app_name")
        or active.get("application_name")
        or active.get("process_name")
        or ""
    )


def window_from_event(e: dict[str, Any]) -> str:
    ctx = e.get("context") or {}
    active = ctx.get("active_app") or {}
    return (
        active.get("window_title")
        or active.get("title")
        or ""
    )


def event_type(e: dict[str, Any]) -> str:
    return str(
        e.get("event_type")
        or e.get("type")
        or e.get("name")
        or ""
    )


def event_id(e: dict[str, Any]) -> str:
    return str(e.get("event_id") or e.get("id") or "")


def event_timestamp(e: dict[str, Any]) -> float | None:
    for key in (
        "timestamp_iso",
        "timestamp",
        "ts",
        "time",
        "timestamp_utc",
    ):
        if key in e:
            x = parse_ts(e.get(key))
            if x is not None:
                return x
    for key in ("timestamp_ms", "ts_ms"):
        if key in e:
            x = parse_ts(e.get(key))
            if x is not None:
                return x
    return None


# ---------------------------------------------------------------------------
# Segment loading
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Segment:
    session_id: str
    segment_index: int
    start: str
    end: str
    start_s: float
    end_s: float
    label: str
    raw_line_number: int

    @property
    def key(self) -> tuple[str, int]:
        return self.session_id, self.segment_index


def load_segments() -> list[Segment]:
    if not SEGMENTS_FILE.exists():
        raise FileNotFoundError(f"Missing canonical file: {SEGMENTS_FILE}")

    raw = []
    with SEGMENTS_FILE.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sid = obj.get("session_id")
            label = obj.get("label")

            if not sid or label != "pi":
                continue

            start = obj.get("start") or obj.get("start_ts")
            end = obj.get("end") or obj.get("end_ts")
            if not start or not end:
                raise ValueError(
                    f"pi segment missing start/end at line {line_no}"
                )

            start_s = parse_ts(start)
            end_s = parse_ts(end)
            if start_s is None or end_s is None:
                raise ValueError(
                    f"Could not parse segment timestamps at line {line_no}: "
                    f"{start} / {end}"
                )

            raw.append({
                "session_id": sid,
                "start": start,
                "end": end,
                "start_s": start_s,
                "end_s": end_s,
                "label": label,
                "raw_line": line_no,
            })

    # Canonical segments.jsonl does not necessarily carry segment_index.
    # Reconstruct 1-based index chronologically within each session.
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for x in raw:
        grouped[x["session_id"]].append(x)

    segments: list[Segment] = []

    for sid, rows in grouped.items():
        rows.sort(key=lambda x: (x["start_s"], x["end_s"]))
        for idx, x in enumerate(rows, 1):
            segments.append(
                Segment(
                    session_id=sid,
                    segment_index=idx,
                    start=x["start"],
                    end=x["end"],
                    start_s=x["start_s"],
                    end_s=x["end_s"],
                    label=x["label"],
                    raw_line_number=x["raw_line"],
                )
            )

    segments.sort(key=lambda s: (s.session_id, s.segment_index))
    return segments


# ---------------------------------------------------------------------------
# Raw event discovery and loading
# ---------------------------------------------------------------------------

def find_dataset_b_event_files() -> list[Path]:
    found: set[Path] = set()

    for root in RAW_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("events.jsonl"):
            normalized = str(p).replace("\\", "/").lower()
            if (
                "/dataset_b/" in normalized
                or "/dataset-b/" in normalized
                or "dataset_b-" in normalized
                or "dataset-b-" in normalized
            ):
                found.add(p)

    if not found:
        # Fallback: retain all events.jsonl if path naming differs.
        for root in RAW_ROOTS:
            if root.exists():
                found.update(root.rglob("events.jsonl"))

    return sorted(found)


def session_id_from_path_and_event(
    e: dict[str, Any], path: Path
) -> str:
    sid = (
        e.get("session_id")
        or (e.get("correlation") or {}).get("session_id")
        or (e.get("metadata") or {}).get("session_id")
    )
    if sid:
        return str(sid)

    m = re.search(r"(ses_[A-Za-z0-9_-]+)", str(path))
    return m.group(1) if m else ""


@dataclass
class RawEvent:
    session_id: str
    timestamp_s: float
    event: dict[str, Any]
    source_file: str
    source_line: int
    chunk_hint: str
    parse_ok: bool = True


def chunk_hint_from_path(path: Path) -> str:
    s = str(path).replace("\\", "/")
    m = re.search(r"/chunk[_-]([^/]+)/", s, re.I)
    return m.group(1) if m else ""


def load_raw_events(
    paths: list[Path],
    needed_sessions: set[str],
) -> tuple[list[RawEvent], list[dict[str, Any]]]:

    events: list[RawEvent] = []
    parse_failures: list[dict[str, Any]] = []

    for path in paths:
        try:
            f = path.open("r", encoding="utf-8", errors="replace")
        except OSError as exc:
            parse_failures.append({
                "source_file": str(path),
                "source_line": "",
                "reason": f"open_error:{exc}",
            })
            continue

        with f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                try:
                    e = safe_json_loads(line)
                except json.JSONDecodeError as exc:
                    parse_failures.append({
                        "source_file": str(path),
                        "source_line": line_no,
                        "reason": f"json_decode_error:{exc}",
                    })
                    continue

                sid = session_id_from_path_and_event(e, path)
                if sid not in needed_sessions:
                    continue

                ts = event_timestamp(e)
                if ts is None:
                    parse_failures.append({
                        "source_file": str(path),
                        "source_line": line_no,
                        "reason": "missing_or_invalid_timestamp",
                        "session_id": sid,
                    })
                    continue

                events.append(
                    RawEvent(
                        session_id=sid,
                        timestamp_s=ts,
                        event=e,
                        source_file=str(path),
                        source_line=line_no,
                        chunk_hint=chunk_hint_from_path(path),
                    )
                )

    events.sort(key=lambda x: (x.session_id, x.timestamp_s, x.source_file, x.source_line))
    return events, parse_failures


# ---------------------------------------------------------------------------
# Segment assignment
# ---------------------------------------------------------------------------

def assign_events_to_segments(
    segments: list[Segment],
    raw_events: list[RawEvent],
) -> tuple[
    dict[tuple[str, int], list[RawEvent]],
    list[RawEvent],
    list[dict[str, Any]],
]:

    by_session: dict[str, list[Segment]] = defaultdict(list)
    for seg in segments:
        by_session[seg.session_id].append(seg)

    for sid in by_session:
        by_session[sid].sort(key=lambda s: (s.start_s, s.end_s, s.segment_index))

    attached: dict[tuple[str, int], list[RawEvent]] = {
        seg.key: [] for seg in segments
    }
    unassigned: list[RawEvent] = []
    boundary_candidates: list[dict[str, Any]] = []

    for revent in raw_events:
        candidates = []

        for seg in by_session.get(revent.session_id, []):
            if seg.start_s <= revent.timestamp_s <= seg.end_s:
                candidates.append(seg)

        if len(candidates) == 1:
            attached[candidates[0].key].append(revent)

        elif len(candidates) == 0:
            unassigned.append(revent)

            # Determine whether this is close to a segment boundary.
            nearest = None
            nearest_distance = None
            for seg in by_session.get(revent.session_id, []):
                for boundary in (seg.start_s, seg.end_s):
                    d = abs(revent.timestamp_s - boundary)
                    if nearest_distance is None or d < nearest_distance:
                        nearest_distance = d
                        nearest = (seg, boundary)

            if nearest_distance is not None and nearest_distance <= 1.0:
                seg, boundary = nearest
                boundary_candidates.append({
                    "session_id": revent.session_id,
                    "event_timestamp": iso_from_epoch(revent.timestamp_s),
                    "nearest_segment_index": seg.segment_index,
                    "nearest_boundary": iso_from_epoch(boundary),
                    "distance_s": nearest_distance,
                    "source_file": revent.source_file,
                    "source_line": revent.source_line,
                    "event_id": event_id(revent.event),
                    "event_type": event_type(revent.event),
                })

        else:
            # Overlap should not normally occur. Preserve ambiguity explicitly.
            unassigned.append(revent)
            boundary_candidates.append({
                "session_id": revent.session_id,
                "event_timestamp": iso_from_epoch(revent.timestamp_s),
                "nearest_segment_index": "",
                "nearest_boundary": "",
                "distance_s": "",
                "source_file": revent.source_file,
                "source_line": revent.source_line,
                "event_id": event_id(revent.event),
                "event_type": event_type(revent.event),
                "reason": f"multiple_segment_matches={len(candidates)}",
            })

    return attached, unassigned, boundary_candidates


# ---------------------------------------------------------------------------
# Raw event extraction
# ---------------------------------------------------------------------------

def event_route_values(e: dict[str, Any]) -> list[str]:
    return values_for_key_patterns(
        e,
        [r"^url$", r"href", r"route", r"path", r"address"],
        limit=50,
    )


def event_dom_values(e: dict[str, Any]) -> list[str]:
    return values_for_key_patterns(
        e,
        [
            r"automation_id",
            r"stable_key",
            r"dom_id",
            r"field_name",
            r"field_label",
            r"placeholder",
            r"element_id",
            r"target_id",
        ],
        limit=50,
    )


def event_document_values(e: dict[str, Any]) -> list[str]:
    return values_for_key_patterns(
        e,
        [r"file_name", r"filename", r"document", r"doc_name", r"attachment"],
        limit=50,
    )


def redact_sensitive_text(value: Any) -> dict[str, Any]:
    if value is None:
        return {
            "value_present": False,
            "value_length": 0,
            "value_sha1": "",
        }
    s = str(value)
    return {
        "value_present": bool(s),
        "value_length": len(s),
        "value_sha1": sha1(s),
    }


def event_clipboard_metadata(e: dict[str, Any]) -> dict[str, Any]:
    payload = e.get("payload") or {}

    text_value = None
    for key in ("text", "clipboard_text", "content", "value"):
        if key in payload:
            text_value = payload.get(key)
            break

    # Never export raw clipboard text.
    meta = redact_sensitive_text(text_value)

    return {
        "clipboard_text_present": meta["value_present"],
        "clipboard_text_length": meta["value_length"],
        "clipboard_text_sha1": meta["value_sha1"],
        "clipboard_declared_length": (
            payload.get("text_length")
            or payload.get("content_length")
            or ""
        ),
        "clipboard_formats": join_uniq(
            payload.get("formats_available")
            or payload.get("formats")
            or [],
            limit=30,
        ),
    }


def event_typed_text_metadata(e: dict[str, Any]) -> dict[str, Any]:
    payload = e.get("payload") or {}
    candidate = None

    for key in ("final_text", "text", "value", "input_text"):
        if key in payload:
            candidate = payload.get(key)
            break

    meta = redact_sensitive_text(candidate)

    return {
        "typed_text_present": meta["value_present"],
        "typed_text_length": meta["value_length"],
        "typed_text_sha1": meta["value_sha1"],
    }


def raw_event_row(seg: Segment, revent: RawEvent) -> dict[str, Any]:
    e = revent.event
    et = event_type(e)
    app = app_from_event(e)

    clip = event_clipboard_metadata(e) if et == "clipboard_change" else {
        "clipboard_text_present": False,
        "clipboard_text_length": 0,
        "clipboard_text_sha1": "",
        "clipboard_declared_length": "",
        "clipboard_formats": "",
    }

    typed = event_typed_text_metadata(e) if et == "text_input_complete" else {
        "typed_text_present": False,
        "typed_text_length": 0,
        "typed_text_sha1": "",
    }

    return {
        "session_id": seg.session_id,
        "segment_index": seg.segment_index,
        "segment_start": seg.start,
        "segment_end": seg.end,
        "event_timestamp": iso_from_epoch(revent.timestamp_s),
        "seconds_from_segment_start": revent.timestamp_s - seg.start_s,
        "event_type": et,
        "event_id": event_id(e),
        "active_app": app,
        "normalized_app": normalize_app(app),
        "window_title": window_from_event(e),
        "source_file": revent.source_file,
        "source_line": revent.source_line,
        "chunk_hint": revent.chunk_hint,
        "routes": join_uniq(event_route_values(e), limit=50),
        "dom_ui_values": join_uniq(event_dom_values(e), limit=50),
        "document_values": join_uniq(event_document_values(e), limit=50),
        "has_uia_v2": bool((e.get("extensions") or {}).get("uia_v2")),
        "has_browser_payload": bool(
            any(x.startswith("browser") for x in e.keys())
            or isinstance(e.get("browser"), dict)
            or "browser" in str(e.get("event_type", "")).lower()
        ),
        **clip,
        **typed,
        "payload_keys": join_uniq(
            (e.get("payload") or {}).keys(),
            limit=100,
        ),
        "extensions_keys": join_uniq(
            (e.get("extensions") or {}).keys(),
            limit=50,
        ),
    }


# ---------------------------------------------------------------------------
# Screenshots
# ---------------------------------------------------------------------------

def extract_screenshot_refs(
    seg: Segment,
    events: list[RawEvent],
) -> list[dict[str, Any]]:

    rows = []

    for revent in events:
        e = revent.event
        if event_type(e) != "screenshot_smart":
            continue

        payload = e.get("payload") or {}
        candidates = []

        for key_path, value in flatten_kv(payload):
            leaf = key_path.rsplit(".", 1)[-1].lower()
            if any(
                token in leaf
                for token in ("filename", "file_reference", "relative_path", "path")
            ):
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())

        ref = join_uniq(candidates, limit=10)

        rows.append({
            "session_id": seg.session_id,
            "segment_index": seg.segment_index,
            "segment_start": seg.start,
            "segment_end": seg.end,
            "event_timestamp": iso_from_epoch(revent.timestamp_s),
            "event_id": event_id(e),
            "source_file": revent.source_file,
            "source_line": revent.source_line,
            "chunk_hint": revent.chunk_hint,
            "screenshot_reference": ref,
            "reference_present": bool(ref),
        })

    return rows


# ---------------------------------------------------------------------------
# OCR loading
# ---------------------------------------------------------------------------

def find_ocr_file() -> Path | None:
    candidates = []

    for pattern in OCR_GLOBS:
        candidates.extend(OUTPUT_DIR.rglob(pattern))

    # Prefer the known 20% translated output when present.
    preferred = [
        p for p in candidates
        if "20pct" in p.name.lower() or "20%" in p.name.lower()
    ]

    if preferred:
        return sorted(preferred)[0]

    return sorted(set(candidates))[0] if candidates else None


def extract_ocr_terms(obj: dict[str, Any]) -> list[dict[str, Any]]:
    terms = []

    jp_rows = obj.get("japanese_ocr_lines") or []
    for row in jp_rows:
        if not isinstance(row, dict):
            continue
        jp = row.get("japanese") or ""
        en = row.get("english") or ""
        if jp or en:
            terms.append({
                "japanese": str(jp),
                "english": str(en),
                "term_source": "japanese_ocr_lines",
                "score": row.get("score", ""),
            })

    # Fallback to common alternate structures.
    if not terms:
        jp = obj.get("ocr_text") or ""
        translation = obj.get("english_translation") or ""
        if jp or translation:
            terms.append({
                "japanese": str(jp),
                "english": str(translation),
                "term_source": "record_level_text",
                "score": obj.get("ocr_mean_score", ""),
            })

    return terms


def load_ocr_for_pi(
    pi_keys: set[tuple[str, int]],
) -> dict[tuple[str, int], list[dict[str, Any]]]:

    path = find_ocr_file()
    if path is None:
        return {}

    out: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue

            sid = obj.get("session_id")
            idx = obj.get("segment_index")

            # Segment files used in this project can omit the index;
            # derive it later only when there is an explicit session/time range.
            if sid is None:
                continue

            if obj.get("label") not in (None, "pi"):
                continue

            if idx is not None:
                try:
                    key = (str(sid), int(idx))
                except Exception:
                    continue
                if key not in pi_keys:
                    continue
                enriched = dict(obj)
                enriched["_source_file"] = str(path)
                enriched["_source_line"] = line_no
                out[key].append(enriched)

    return out


# ---------------------------------------------------------------------------
# Step-2 integration
# ---------------------------------------------------------------------------

def load_step2_tables(pi_keys: set[tuple[str, int]]) -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}

    for path in STEP2_FILES:
        if not path.exists():
            continue
        try:
            df = pd.read_csv(path)
        except Exception:
            continue

        tables[path.name] = df

    return tables


def identify_key_columns(df: pd.DataFrame) -> tuple[str | None, str | None]:
    sid_candidates = ["session_id", "session", "sid"]
    idx_candidates = ["segment_index", "segment", "segment_id", "index"]

    sid_col = next((c for c in sid_candidates if c in df.columns), None)
    idx_col = next((c for c in idx_candidates if c in df.columns), None)
    return sid_col, idx_col


def step2_lookup_tables(
    tables: dict[str, pd.DataFrame],
) -> dict[str, dict[tuple[str, int], dict[str, Any]]]:

    result = {}

    for name, df in tables.items():
        sid_col, idx_col = identify_key_columns(df)
        if sid_col is None or idx_col is None:
            continue

        lookup = {}

        for _, row in df.iterrows():
            try:
                key = (str(row[sid_col]), int(row[idx_col]))
            except Exception:
                continue

            lookup[key] = {
                str(k): row[k]
                for k in df.columns
            }

        result[name] = lookup

    return result


def step2_value(
    lookup: dict[tuple[str, int], dict[str, Any]],
    key: tuple[str, int],
    preferred_columns: list[str],
) -> str:
    row = lookup.get(key)
    if not row:
        return ""

    for col in preferred_columns:
        if col in row and not pd.isna(row[col]) and str(row[col]).strip():
            return str(row[col])
    return ""


# ---------------------------------------------------------------------------
# Semantic/action summaries
# ---------------------------------------------------------------------------

DECISION_RE = re.compile(
    r"approve|approval|reject|rejection|hold|confirm|register|"
    r"登録確定|登録|承認|却下|保留|確定|決裁",
    re.I,
)

TRANSFER_EVENTS = {
    "clipboard_change",
    "shortcut",
}

MECHANICAL_EVENTS = {
    "browser_navigation",
    "browser_click",
    "browser_form_input",
    "clipboard_change",
    "shortcut",
    "keystroke",
    "mouse_click",
    "mouse_scroll",
    "text_input_complete",
}

def derive_action_flags(events: list[RawEvent]) -> dict[str, Any]:
    counts = Counter(event_type(r.event) for r in events)

    routes = []
    apps = []
    docs = []
    doms = []
    decision_hits = []

    for r in events:
        e = r.event
        apps.append(normalize_app(app_from_event(e)))
        routes.extend(event_route_values(e))
        docs.extend(event_document_values(e))
        doms.extend(event_dom_values(e))

        if DECISION_RE.search(
            " ".join(flatten_strings(e, max_items=150))
        ):
            decision_hits.append(event_type(e))

    apps = [x for x in apps if x]
    app_sequence = []
    for a in apps:
        if not app_sequence or app_sequence[-1] != a:
            app_sequence.append(a)

    mechanical_count = sum(
        count for et, count in counts.items()
        if et in MECHANICAL_EVENTS
    )

    return {
        "raw_event_count": len(events),
        "event_type_counts": join_uniq(
            [f"{k}={v}" for k, v in counts.most_common()],
            limit=100,
        ),
        "application_sequence_raw_events": " → ".join(uniq(app_sequence, limit=50)),
        "unique_normalized_apps": " | ".join(sorted(set(apps))),
        "unique_app_count_raw_events": len(set(apps)),
        "route_evidence_raw": join_uniq(routes, limit=60),
        "dom_ui_evidence_raw": join_uniq(doms, limit=60),
        "document_evidence_raw": join_uniq(docs, limit=60),
        "clipboard_events": counts.get("clipboard_change", 0),
        "browser_navigation_events": counts.get("browser_navigation", 0),
        "browser_click_events": counts.get("browser_click", 0),
        "browser_form_input_events": counts.get("browser_form_input", 0),
        "keyboard_events": counts.get("keystroke", 0),
        "shortcut_events": counts.get("shortcut", 0),
        "mouse_click_events": counts.get("mouse_click", 0),
        "screenshot_events": counts.get("screenshot_smart", 0),
        "text_input_complete_events": counts.get("text_input_complete", 0),
        "decision_point_raw_event_count": len(decision_hits),
        "decision_event_types": join_uniq(decision_hits, limit=30),
        "mechanical_event_count": mechanical_count,
        "cross_application": len(set(apps)) > 1,
    }


# ---------------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------------

def build_reconciliation(
    segments: list[Segment],
    attached: dict[tuple[str, int], list[RawEvent]],
    step2_lookups: dict[str, dict[tuple[str, int], dict[str, Any]]],
    ocr_lookup: dict[tuple[str, int], list[dict[str, Any]]],
) -> list[dict[str, Any]]:

    rows = []

    for seg in segments:
        key = seg.key
        events = attached.get(key, [])

        raw_types = Counter(event_type(x.event) for x in events)
        step2_counts = []

        for table_name, lookup in step2_lookups.items():
            row = lookup.get(key)
            if row is not None:
                step2_counts.append(table_name)

        ocr_count = len(ocr_lookup.get(key, []))

        rows.append({
            "session_id": seg.session_id,
            "segment_index": seg.segment_index,
            "raw_event_count": len(events),
            "raw_event_types": join_uniq(
                [f"{k}={v}" for k, v in raw_types.most_common()],
                limit=100,
            ),
            "raw_screenshot_event_count": raw_types.get("screenshot_smart", 0),
            "raw_clipboard_event_count": raw_types.get("clipboard_change", 0),
            "raw_form_input_event_count": raw_types.get("browser_form_input", 0),
            "step2_tables_with_matching_row": len(step2_counts),
            "step2_sources": " | ".join(step2_counts),
            "ocr_record_count": ocr_count,
            "ocr_direct_present": bool(ocr_count),
        })

    return rows


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_segments(segments: list[Segment]) -> list[dict[str, Any]]:
    checks = []

    # Count and unique keys.
    keys = [s.key for s in segments]
    checks.append({
        "check": "pi_segment_count",
        "expected": 209,
        "observed": len(segments),
        "status": "PASS" if len(segments) == 209 else "FAIL",
    })

    checks.append({
        "check": "pi_segment_unique_keys",
        "expected": len(segments),
        "observed": len(set(keys)),
        "status": "PASS" if len(keys) == len(set(keys)) else "FAIL",
    })

    # Monotonicity within sessions.
    violations = 0
    by_session: dict[str, list[Segment]] = defaultdict(list)
    for s in segments:
        by_session[s.session_id].append(s)

    for sid, rows in by_session.items():
        rows.sort(key=lambda x: x.segment_index)
        for a, b in zip(rows, rows[1:]):
            if b.start_s < a.start_s:
                violations += 1

    checks.append({
        "check": "segment_start_monotonic_within_session",
        "expected": 0,
        "observed": violations,
        "status": "PASS" if violations == 0 else "FAIL",
    })

    # Overlap check.
    overlap_pairs = 0
    for sid, rows in by_session.items():
        rows.sort(key=lambda x: x.start_s)
        for a, b in zip(rows, rows[1:]):
            if b.start_s < a.end_s:
                overlap_pairs += 1

    checks.append({
        "check": "segment_overlap_pairs",
        "expected": 0,
        "observed": overlap_pairs,
        "status": "PASS" if overlap_pairs == 0 else "REVIEW",
    })

    return checks


def validate_raw_reconciliation(
    segments: list[Segment],
    raw_events: list[RawEvent],
    attached: dict[tuple[str, int], list[RawEvent]],
    unassigned: list[RawEvent],
    parse_failures: list[dict[str, Any]],
) -> list[dict[str, Any]]:

    source_count = len(raw_events) + len(parse_failures)
    attached_count = sum(len(v) for v in attached.values())
    unassigned_count = len(unassigned)

    # Important: raw_events already excludes parse failures.
    checks = [{
        "check": "raw_event_parse_reconciliation",
        "expected": source_count,
        "observed": attached_count + unassigned_count,
        "status": (
            "PASS"
            if source_count == attached_count + unassigned_count
            else "FAIL"
        ),
    }]

    checks.append({
        "check": "raw_event_attached_plus_unassigned",
        "expected": len(raw_events),
        "observed": attached_count + unassigned_count,
        "status": (
            "PASS"
            if len(raw_events) == attached_count + unassigned_count
            else "FAIL"
        ),
    })

    checks.append({
        "check": "raw_events_attached_to_pi",
        "expected": "",
        "observed": attached_count,
        "status": "INFO",
    })

    checks.append({
        "check": "unassigned_raw_events",
        "expected": 0,
        "observed": unassigned_count,
        "status": (
            "PASS"
            if unassigned_count == 0
            else "REVIEW"
        ),
    })

    checks.append({
        "check": "parse_failures",
        "expected": 0,
        "observed": len(parse_failures),
        "status": (
            "PASS"
            if len(parse_failures) == 0
            else "REVIEW"
        ),
    })

    return checks


# ---------------------------------------------------------------------------
# Main output
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 80)
    print("STEP 3A-1 — AUTHORITATIVE PI EVIDENCE RECONSTRUCTION V2")
    print("=" * 80)
    print(f"Repository: {REPO}")
    print(f"Canonical segments: {SEGMENTS_FILE}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Canonical segments.
    segments = load_segments()
    print(f"Canonical pi segments: {len(segments)}")

    # 2. Raw event files.
    event_files = find_dataset_b_event_files()
    print(f"Raw Dataset-B events.jsonl files discovered: {len(event_files)}")

    if not event_files:
        raise RuntimeError(
            "No Dataset-B events.jsonl files found. "
            "Run this script inside the full repository."
        )

    # 3. Load raw events.
    needed_sessions = {s.session_id for s in segments}
    raw_events, parse_failures = load_raw_events(
        event_files,
        needed_sessions,
    )

    print(f"Raw events loaded for pi sessions: {len(raw_events)}")
    print(f"Raw parse failures: {len(parse_failures)}")

    # 4. Attach raw events to pi segments.
    attached, unassigned, boundary_candidates = assign_events_to_segments(
        segments,
        raw_events,
    )

    attached_count = sum(len(v) for v in attached.values())
    print(f"Raw events attached to pi segments: {attached_count}")
    print(f"Unassigned raw events: {len(unassigned)}")
    print(f"Boundary candidates among unassigned/ambiguous: {len(boundary_candidates)}")

    # 5. Load Step-2 derived evidence and OCR.
    step2_tables = load_step2_tables({s.key for s in segments})
    step2_lookups = step2_lookup_tables(step2_tables)
    print(f"Step-2 tables loaded: {len(step2_tables)}")

    ocr_lookup = load_ocr_for_pi({s.key for s in segments})
    print(f"OCR-covered pi segments: {sum(bool(v) for v in ocr_lookup.values())}")

    # 6. One-row-per-segment authoritative evidence.
    segment_rows = []

    for seg in segments:
        key = seg.key
        evs = attached.get(key, [])
        flags = derive_action_flags(evs)

        # Screenshot evidence.
        screenshot_rows = extract_screenshot_refs(seg, evs)

        # Step-2 supplements.
        supplements = {}
        for table_name, lookup in step2_lookups.items():
            row = lookup.get(key)
            if not row:
                continue

            # Keep selected prior fields rather than dumping the whole row.
            for col in (
                "business_purpose",
                "business_process",
                "process",
                "candidate",
                "candidate_type",
                "human_judgment_risk",
                "implementation_feasibility",
                "governance_risk",
                "repetitive_work",
                "mechanical_work",
                "decision_point_evidence_pct",
                "clipboard_segment_pct",
                "browser_interaction_pct",
                "structured_data",
                "cross_app_transfer",
                "priority",
            ):
                if col in row and not pd.isna(row[col]):
                    supplements.setdefault(col, str(row[col]))

        ocr_records = ocr_lookup.get(key, [])
        ocr_jp = []
        ocr_en = []
        ocr_scores = []

        for record in ocr_records:
            for term in extract_ocr_terms(record):
                if term["japanese"]:
                    ocr_jp.append(term["japanese"])
                if term["english"]:
                    ocr_en.append(term["english"])
                if term["score"] not in ("", None):
                    try:
                        ocr_scores.append(float(term["score"]))
                    except Exception:
                        pass

        segment_rows.append({
            "session_id": seg.session_id,
            "segment_index": seg.segment_index,
            "label": "pi",
            "segment_start": seg.start,
            "segment_end": seg.end,
            "duration_seconds": seg.end_s - seg.start_s,
            "canonical_segments_jsonl_line": seg.raw_line_number,
            **flags,
            "screenshot_reference_event_count": len(screenshot_rows),
            "screenshot_reference_files": join_uniq(
                [x["screenshot_reference"] for x in screenshot_rows],
                limit=50,
            ),
            "ocr_record_count": len(ocr_records),
            "ocr_japanese_evidence": join_uniq(ocr_jp, limit=80),
            "ocr_english_evidence": join_uniq(ocr_en, limit=80),
            "ocr_mean_term_score": (
                sum(ocr_scores) / len(ocr_scores)
                if ocr_scores else ""
            ),
            "step2_supplement_sources": join_uniq(
                step2_lookups.keys(),
                limit=30,
            ),
            "step2_business_purpose": supplements.get("business_purpose", ""),
            "step2_business_process": supplements.get(
                "business_process",
                supplements.get("business_process", ""),
            ),
            "step2_candidate": supplements.get("candidate", ""),
            "step2_candidate_type": supplements.get("candidate_type", ""),
            "step2_human_judgment_risk": supplements.get("human_judgment_risk", ""),
            "step2_implementation_feasibility": supplements.get(
                "implementation_feasibility", ""
            ),
            "step2_governance_risk": supplements.get("governance_risk", ""),
            "step2_repetitive_work": supplements.get("repetitive_work", ""),
            "step2_priority": supplements.get("priority", ""),
            "evidence_provenance": (
                "canonical segment boundaries + raw events"
                + (" + direct OCR" if ocr_records else "")
                + (" + Step-2 derived supplements" if supplements else "")
            ),
        })

    # 7. One-row-per-event raw detail.
    event_rows = []
    screenshot_rows_all = []

    for seg in segments:
        key = seg.key
        evs = attached.get(key, [])

        for r in evs:
            event_rows.append(raw_event_row(seg, r))

        screenshot_rows_all.extend(
            extract_screenshot_refs(seg, evs)
        )

    # 8. One-row-per-OCR-record / term.
    ocr_rows = []

    for key, records in ocr_lookup.items():
        sid, idx = key
        for record in records:
            terms = extract_ocr_terms(record)

            if not terms:
                terms = [{
                    "japanese": "",
                    "english": "",
                    "term_source": "record_without_extractable_terms",
                    "score": record.get("ocr_mean_score", ""),
                }]

            for term in terms:
                ocr_rows.append({
                    "session_id": sid,
                    "segment_index": idx,
                    "label": "pi",
                    "ocr_source_file": record.get("_source_file", ""),
                    "ocr_source_line": record.get("_source_line", ""),
                    "screenshot_file": record.get("screenshot_file", ""),
                    "screenshot_timestamp": record.get("screenshot_timestamp", ""),
                    "ocr_mean_score": record.get("ocr_mean_score", ""),
                    "japanese_text": term["japanese"],
                    "english_text": term["english"],
                    "term_source": term["term_source"],
                    "term_score": term["score"],
                })

    # 9. Reconciliation.
    recon_rows = build_reconciliation(
        segments,
        attached,
        step2_lookups,
        ocr_lookup,
    )

    # 10. Validation summary.
    validation_rows = validate_segments(segments)
    validation_rows.extend(
        validate_raw_reconciliation(
            segments,
            raw_events,
            attached,
            unassigned,
            parse_failures,
        )
    )

    # Additional high-level metrics.
    total_pi_duration = sum(
        s.end_s - s.start_s for s in segments
    )

    decision_segments = sum(
        bool(derive_action_flags(attached.get(s.key, []))["decision_point_raw_event_count"])
        for s in segments
    )

    screenshot_segments = sum(
        bool(extract_screenshot_refs(s, attached.get(s.key, [])))
        for s in segments
    )

    cross_app_segments = sum(
        bool(derive_action_flags(attached.get(s.key, []))["cross_application"])
        for s in segments
    )

    summary_metrics = [
        ("run_timestamp_utc", now_iso()),
        ("canonical_pi_segments", len(segments)),
        ("raw_event_files", len(event_files)),
        ("raw_events_loaded", len(raw_events)),
        ("raw_events_attached_to_pi", attached_count),
        ("raw_events_unassigned_or_ambiguous", len(unassigned)),
        ("raw_parse_failures", len(parse_failures)),
        ("boundary_timestamp_candidates", len(boundary_candidates)),
        ("ocr_covered_pi_segments", sum(bool(v) for v in ocr_lookup.values())),
        ("segments_with_screenshot_events", screenshot_segments),
        ("segments_with_raw_decision_evidence", decision_segments),
        ("segments_with_cross_app_behavior", cross_app_segments),
        ("total_observed_pi_segment_time_seconds", total_pi_duration),
        ("step2_tables_loaded", len(step2_tables)),
    ]

    for metric, value in summary_metrics:
        validation_rows.append({
            "check": metric,
            "expected": "",
            "observed": value,
            "status": "INFO",
        })

    # Parse failures provenance file, not part of main outputs but useful.
    if parse_failures:
        pd.DataFrame(parse_failures).to_csv(
            OUTPUT_DIR / "step3a1_pi_raw_parse_failures_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    if boundary_candidates:
        pd.DataFrame(boundary_candidates).to_csv(
            OUTPUT_DIR / "step3a1_pi_boundary_timestamp_candidates_v2.csv",
            index=False,
            encoding="utf-8-sig",
        )

    # 11. Write outputs.
    pd.DataFrame(segment_rows).to_csv(
        OUTPUT_DIR / "step3a1_pi_authoritative_segment_evidence_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(event_rows).to_csv(
        OUTPUT_DIR / "step3a1_pi_authoritative_event_detail_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(screenshot_rows_all).to_csv(
        OUTPUT_DIR / "step3a1_pi_screenshot_evidence_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(ocr_rows).to_csv(
        OUTPUT_DIR / "step3a1_pi_ocr_semantic_evidence_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(recon_rows).to_csv(
        OUTPUT_DIR / "step3a1_pi_source_reconciliation_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pd.DataFrame(validation_rows).to_csv(
        OUTPUT_DIR / "step3a1_pi_validation_summary_v2.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 80)
    print("3A-1 VALIDATION SUMMARY")
    print("=" * 80)
    print(f"pi segments: {len(segments)}")
    print(f"raw events loaded: {len(raw_events)}")
    print(f"raw events attached to pi: {attached_count}")
    print(f"unassigned/ambiguous: {len(unassigned)}")
    print(f"parse failures: {len(parse_failures)}")
    print(f"OCR-covered pi segments: {sum(bool(v) for v in ocr_lookup.values())}")
    print(f"segments with screenshot events: {screenshot_segments}")
    print(f"segments with raw decision evidence: {decision_segments}")
    print(f"segments with cross-app behavior: {cross_app_segments}")

    failed = [
        r for r in validation_rows
        if r.get("status") == "FAIL"
    ]
    if failed:
        print("\nVALIDATION FAILURES")
        for r in failed:
            print(
                f"- {r['check']}: expected={r['expected']} "
                f"observed={r['observed']}"
            )
        raise RuntimeError(
            "3A-1 validation failed. Inspect "
            "step3a1_pi_validation_summary_v2.csv"
        )

    print("\nOUTPUTS")
    print(OUTPUT_DIR / "step3a1_pi_authoritative_segment_evidence_v2.csv")
    print(OUTPUT_DIR / "step3a1_pi_authoritative_event_detail_v2.csv")
    print(OUTPUT_DIR / "step3a1_pi_screenshot_evidence_v2.csv")
    print(OUTPUT_DIR / "step3a1_pi_ocr_semantic_evidence_v2.csv")
    print(OUTPUT_DIR / "step3a1_pi_source_reconciliation_v2.csv")
    print(OUTPUT_DIR / "step3a1_pi_validation_summary_v2.csv")
    if parse_failures:
        print(OUTPUT_DIR / "step3a1_pi_raw_parse_failures_v2.csv")
    if boundary_candidates:
        print(OUTPUT_DIR / "step3a1_pi_boundary_timestamp_candidates_v2.csv")

    print("\nsegments.jsonl was NOT modified.")
    print("STEP 3A-1 COMPLETE.")


if __name__ == "__main__":
    main()
