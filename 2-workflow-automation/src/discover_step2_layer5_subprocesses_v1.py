
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "outputs"
FINAL_SEGMENTS = PROJECT_ROOT / "segments_v2.jsonl"

SEGMENT_EVIDENCE = (
    OUT / "step2_layer3_authoritative_segment_evidence.csv"
)

OCR_CANDIDATES = [
    OUT / "dataset_b_ocr_raw_20pct.jsonl",
    OUT / "dataset_b_ocr_raw_20pct_v2.jsonl",
]

# Layer-2 / Layer-4 inventories are used only as supporting evidence.
URL_INVENTORY = OUT / "step2_layer2_url_inventory.csv"
WINDOW_INVENTORY = OUT / "step2_layer2_window_inventory.csv"
DOM_INVENTORY = OUT / "step2_layer2_dom_identifier_inventory.csv"

DISCOVERY_OUT = (
    OUT / "step2_layer5_subprocess_discovery.csv"
)

EVIDENCE_OUT = (
    OUT / "step2_layer5_subprocess_evidence.csv"
)

FAMILY_OUT = (
    OUT / "step2_layer5_family_semantic_summary.csv"
)


PREFIXES = ["pi", "la", "ob", "si", "rt"]


# Generic OCR/UI words that are useful for page context but are weak as
# subprocess identifiers. The list is deliberately conservative.
GENERIC_UI_TERMS = {
    "社員ID",
    "氏名",
    "ステータス",
    "一覧",
    "詳細",
    "検索",
    "登録",
    "確認",
    "処理",
    "申請",
    "承認",
    "未処理",
    "未確認",
    "完了",
    "処理待ち",
    "ダッシュボード",
    "財務",
    "人事",
    "2026年度",
    "経理部門",
    "Chat",
    "New tab",
    "Search",
    "M365",
    "Restore",
    "Windows",
}

# Business terms already observed in the 20% OCR. These are NOT blindly
# assumed to be separate processes: they seed evidence grouping.
SEMANTIC_TERMS = {
    "pi": [
        "経費精算",
        "給与変更",
        "交通費精算",
        "扶養控除",
        "給与",
        "精算",
        "支給",
        "控除",
    ],
    "la": [
        "勤怠",
        "休暇",
        "有給",
        "フレックス",
        "残業",
        "休日",
        "申請",
        "承認",
    ],
    "ob": [
        "入社",
        "入社照合",
        "入社日",
        "採用区分",
        "所属部署",
        "マイナンバー",
        "雇用保険",
        "健康保険",
        "通勤手当",
        "家族手当",
        "照合",
    ],
    "si": [
        "社会保険",
        "産前産後休暇",
        "育児休業",
        "介護休業",
        "免除",
        "社会保険料",
    ],
    "rt": [
        "住民税",
        "納税",
        "税",
        "特別徴収",
        "給与",
    ],
}

ACTION_TERMS = [
    "登録確定",
    "保留",
    "承認",
    "差戻し",
    "照合完了",
    "処理完了",
    "未確認",
    "処理待ち",
    "未処理",
]


def first_existing(paths):
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError(
        "None of these files exists:\n"
        + "\n".join(map(str, paths))
    )


def normalize_text(text):
    text = str(text or "")
    text = text.replace("\u200b", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def safe_json_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def load_segments():
    if not FINAL_SEGMENTS.exists():
        raise FileNotFoundError(
            f"Missing final segmentation: {FINAL_SEGMENTS}"
        )

    rows = []

    with FINAL_SEGMENTS.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line_number, line in enumerate(
            f,
            start=1,
        ):
            line = line.strip()
            if not line:
                continue

            obj = json.loads(line)

            rows.append(
                {
                    "session_id":
                        str(
                            obj[
                                "session_id"
                            ]
                        ),
                    "start":
                        pd.to_datetime(
                            obj[
                                "start"
                            ],
                            utc=True,
                        ),
                    "end":
                        pd.to_datetime(
                            obj[
                                "end"
                            ],
                            utc=True,
                        ),
                    "label":
                        str(
                            obj[
                                "label"
                            ]
                        ),
                }
            )

    df = pd.DataFrame(rows)

    df["segment_index"] = (
        df.groupby(
            "session_id"
        ).cumcount()
        + 1
    )

    df["segment_key"] = (
        df["session_id"].astype(str)
        + "::"
        + df["segment_index"].astype(str)
    )

    return df


def load_ocr():
    path = first_existing(
        OCR_CANDIDATES
    )

    rows = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:
        for line_number, line in enumerate(
            f,
            start=1,
        ):
            line = line.strip()

            if not line:
                continue

            record = json.loads(
                line
            )

            if not (
                record.get(
                    "session_id"
                )
                and
                record.get(
                    "segment_index"
                )
                is not None
            ):
                continue

            segment_key = (
                str(
                    record[
                        "session_id"
                    ]
                )
                + "::"
                + str(
                    int(
                        record[
                            "segment_index"
                        ]
                    )
                )
            )

            rows.append(
                {
                    "segment_key":
                        segment_key,
                    "session_id":
                        str(
                            record[
                                "session_id"
                            ]
                        ),
                    "segment_index":
                        int(
                            record[
                                "segment_index"
                            ]
                        ),
                    "ocr_label":
                        str(
                            record.get(
                                "label",
                                "",
                            )
                        ),
                    "ocr_text":
                        normalize_text(
                            record.get(
                                "ocr_text",
                                "",
                            )
                        ),
                    "ocr_line_count":
                        int(
                            record.get(
                                "ocr_line_count",
                                0,
                            )
                            or 0
                        ),
                    "ocr_mean_score":
                        (
                            float(
                                record[
                                    "ocr_mean_score"
                                ]
                            )
                            if record.get(
                                "ocr_mean_score"
                            )
                            not in (
                                None,
                                "",
                            )
                            else None
                        ),
                }
            )

    return path, pd.DataFrame(
        rows
    )


def load_supporting_evidence():
    segment_evidence = pd.read_csv(
        SEGMENT_EVIDENCE,
        keep_default_na=False,
    )

    segment_evidence["segment_key"] = (
        segment_evidence["session_id"].astype(str)
        + "::"
        + segment_evidence["segment_index"].astype(str)
    )

    optional = {}

    for name, path in [
        ("url", URL_INVENTORY),
        ("window", WINDOW_INVENTORY),
        ("dom", DOM_INVENTORY),
    ]:
        if path.exists():
            optional[name] = pd.read_csv(
                path,
                keep_default_na=False,
            )

    return segment_evidence, optional


def term_occurrences(text, terms):
    result = {}

    for term in terms:
        count = text.count(term)

        if count:
            result[term] = count

    return result


def extract_urls_for_segment(row):
    value = str(
        row.get(
            "urls",
            "",
        )
    )

    if not value:
        return []

    return [
        x.strip()
        for x in value.split("|")
        if x.strip()
    ]


def extract_documents_for_segment(row):
    windows = str(
        row.get(
            "windows",
            "",
        )
    )

    apps = str(
        row.get(
            "apps",
            "",
        )
    )

    docs = []

    for candidate in (
        windows.split("|")
        + apps.split("|")
    ):
        candidate = candidate.strip()

        if not candidate:
            continue

        low = candidate.lower()

        if any(
            x in low
            for x in (
                ".doc",
                ".docx",
                ".xlsx",
                ".xls",
                ".txt",
                "notepad",
                "word",
                "excel",
                "checklist",
                "申請メモ",
                "確認メモ",
            )
        ):
            docs.append(candidate)

    return sorted(
        set(docs)
    )


def get_route(url):
    match = re.search(
        r"/#(/[A-Za-z0-9_\-]+)",
        url,
        flags=re.I,
    )

    if match:
        return match.group(1).lower()

    return ""


def build_segment_semantics(
    segments,
    evidence,
    ocr,
):
    df = segments.merge(
        evidence,
        on=[
            "segment_key",
            "session_id",
            "segment_index",
            "label",
        ],
        how="left",
        validate="one_to_one",
    )

    if not ocr.empty:
        ocr_agg = (
            ocr.groupby(
                "segment_key"
            )
            .agg(
                ocr_screenshots=(
                    "segment_key",
                    "size",
                ),
                ocr_text=(
                    "ocr_text",
                    lambda x:
                        "\n".join(
                            x.astype(str)
                        ),
                ),
                ocr_mean_score=(
                    "ocr_mean_score",
                    "mean",
                ),
            )
            .reset_index()
        )

        df = df.merge(
            ocr_agg,
            on="segment_key",
            how="left",
            validate="one_to_one",
        )
    else:
        df[
            "ocr_screenshots"
        ] = 0
        df["ocr_text"] = ""
        df["ocr_mean_score"] = None

    df[
        "ocr_text"
    ] = df[
        "ocr_text"
    ].fillna("").astype(str)

    return df


def generate_candidate_groups(
    family_df,
    family,
):
    """
    Build evidence groups from recurring semantic terms.

    A candidate group is only emitted when:
      - it occurs in >= 3 OCR-covered segments, and
      - it occurs in >= 2 distinct sessions when possible.

    This prevents one-off screenshot text from becoming a fake process.
    """

    rows = []

    terms = SEMANTIC_TERMS.get(
        family,
        [],
    )

    candidate_counter = Counter()
    candidate_segments = defaultdict(set)
    candidate_sessions = defaultdict(set)

    text_by_key = {}

    for _, row in family_df.iterrows():
        text = normalize_text(
            row.get(
                "ocr_text",
                "",
            )
        )

        if not text:
            continue

        text_by_key[
            row[
                "segment_key"
            ]
        ] = text

        present = [
            term
            for term in terms
            if term in text
        ]

        # Candidate theme = all meaningful family-specific terms appearing
        # together. Keep pairings and individual strong terms.
        for term in present:
            key = term
            candidate_counter[
                key
            ] += 1
            candidate_segments[
                key
            ].add(
                row[
                    "segment_key"
                ]
            )
            candidate_sessions[
                key
            ].add(
                row[
                    "session_id"
                ]
            )

        for i in range(
            len(present)
        ):
            for j in range(
                i + 1,
                len(present),
            ):
                pair = " + ".join(
                    sorted(
                        [
                            present[i],
                            present[j],
                        ]
                    )
                )

                candidate_counter[
                    pair
                ] += 1
                candidate_segments[
                    pair
                ].add(
                    row[
                        "segment_key"
                    ]
                )
                candidate_sessions[
                    pair
                ].add(
                    row[
                        "session_id"
                    ]
                )

    # Create candidates from recurring terms and pairs.
    for candidate, count in candidate_counter.items():

        segs = candidate_segments[
            candidate
        ]

        sessions = candidate_sessions[
            candidate
        ]

        if count < 3:
            continue

        if len(segs) < 3:
            continue

        # Keep only stronger candidates: either broad recurring term,
        # or a multi-term combination with >= 4 segments.
        if "+" in candidate and count < 4:
            continue

        rows.append(
            {
                "family":
                    family,
                "candidate_theme":
                    candidate,
                "ocr_segments":
                    len(segs),
                "ocr_sessions":
                    len(sessions),
                "candidate_frequency_within_ocr":
                    count,
                "candidate_segment_keys":
                    " | ".join(
                        sorted(
                            segs
                        )
                    ),
            }
        )

    return rows


def classify_candidate(
    family,
    candidate,
    family_df,
):
    """
    Evidence-based classification.

    Distinct process:
      different business-purpose terminology dominates the screenshots,
      and/or a distinct route/document/workflow appears consistently.

    Variant:
      same business-purpose terminology, but app/document handling differs.

    For ambiguous cases we explicitly mark REVIEW rather than guessing.
    """

    subset = family_df.copy()

    texts = subset[
        "ocr_text"
    ].fillna("").astype(str)

    candidate_terms = [
        x.strip()
        for x in candidate.split("+")
        if x.strip()
    ]

    mask = pd.Series(
        False,
        index=subset.index,
    )

    for term in candidate_terms:
        mask = mask | texts.str.contains(
            re.escape(term),
            regex=True,
            na=False,
        )

    matched = subset[
        mask
    ]

    if matched.empty:
        return (
            "REVIEW",
            "No matching segment evidence after reconstruction.",
        )

    # Routes in matched OCR-covered segments.
    routes = Counter()

    for value in matched.get(
        "urls",
        pd.Series(dtype=str),
    ):
        for url in str(value).split("|"):
            route = get_route(url)
            if route:
                routes[route] += 1

    word_share = (
        (
            matched[
                "apps"
            ].astype(str)
            .str.lower()
            .str.contains(
                "word",
                na=False,
            )
        ).mean()
        if len(matched)
        else 0
    )

    notepad_share = (
        (
            matched[
                "apps"
            ].astype(str)
            .str.lower()
            .str.contains(
                "notepad",
                na=False,
            )
        ).mean()
        if len(matched)
        else 0
    )

    # A semantic term that is strongly process-specific is a process candidate.
    strong_family_terms = set(
        SEMANTIC_TERMS.get(
            family,
            []
        )
    )

    candidate_has_strong_semantics = any(
        term in strong_family_terms
        for term in candidate_terms
    )

    route_count = len(
        routes
    )

    if (
        candidate_has_strong_semantics
        and len(matched) >= 5
    ):
        return (
            "PROCESS_CANDIDATE",
            (
                "Recurring business-purpose terminology appears in "
                "multiple segments; treat as a candidate distinct process, "
                "subject to manual confirmation against representative screenshots."
            ),
        )

    if (
        (
            word_share > 0.25
            or notepad_share > 0.25
        )
        and len(matched) >= 4
    ):
        return (
            "VARIANT",
            (
                "Evidence is dominated by the same family workflow with "
                "desktop-document handling differences; treat as handling variant."
            ),
        )

    if route_count > 1:
        return (
            "REVIEW",
            (
                "Multiple routes occur inside this evidence group; "
                "semantic evidence is insufficient to collapse or split confidently."
            ),
        )

    return (
        "REVIEW",
        (
            "Recurring evidence exists, but it is insufficient to declare "
            "a distinct business process without manual screenshot review."
        ),
    )


def build_outputs(
    sem_df,
    ocr,
):
    discovery_rows = []
    evidence_rows = []

    for family in PREFIXES:

        family_df = sem_df[
            sem_df[
                "label"
            ] == family
        ].copy()

        if family_df.empty:
            continue

        candidate_rows = generate_candidate_groups(
            family_df,
            family,
        )

        for candidate_row in candidate_rows:
            candidate = candidate_row[
                "candidate_theme"
            ]

            classification, reason = classify_candidate(
                family,
                candidate,
                family_df,
            )

            # Match evidence segments.
            candidate_terms = [
                x.strip()
                for x in candidate.split("+")
                if x.strip()
            ]

            mask = pd.Series(
                True,
                index=family_df.index,
            )

            for term in candidate_terms:
                mask = (
                    mask
                    & family_df[
                        "ocr_text"
                    ].str.contains(
                        re.escape(term),
                        regex=True,
                        na=False,
                    )
                )

            matched = family_df[
                mask
            ]

            if matched.empty:
                continue

            route_counter = Counter()

            for value in matched[
                "urls"
            ]:
                for url in str(value).split("|"):
                    route = get_route(url)
                    if route:
                        route_counter[
                            route
                        ] += 1

            document_counter = Counter()

            for _, row in matched.iterrows():
                for document in extract_documents_for_segment(
                    row
                ):
                    document_counter[
                        document
                    ] += 1

            app_patterns = Counter()

            for _, row in matched.iterrows():
                apps = str(
                    row.get(
                        "apps",
                        "",
                    )
                ).lower()

                if "word" in apps:
                    app_patterns[
                        "word_assisted"
                    ] += 1
                elif "notepad" in apps:
                    app_patterns[
                        "notepad_assisted"
                    ] += 1
                elif "excel" in apps:
                    app_patterns[
                        "excel_assisted"
                    ] += 1
                else:
                    app_patterns[
                        "browser_only"
                    ] += 1

            actions = Counter()

            text_combined = "\n".join(
                matched[
                    "ocr_text"
                ].astype(str)
            )

            for action in ACTION_TERMS:
                count = text_combined.count(
                    action
                )
                if count:
                    actions[
                        action
                    ] = count

            discovery_rows.append(
                {
                    "family":
                        family,
                    "candidate_process_or_theme":
                        candidate,
                    "classification":
                        classification,
                    "reason":
                        reason,
                    "segment_count_in_540":
                        len(matched),
                    "segment_share_pct":
                        len(matched)
                        / len(family_df)
                        * 100,
                    "ocr_screenshots_covering":
                        matched[
                            "ocr_screenshots"
                        ].fillna(0).sum(),
                    "ocr_segment_coverage":
                        int(
                            (
                                matched[
                                    "ocr_screenshots"
                                ].fillna(0)
                                > 0
                            ).sum()
                        ),
                    "sessions":
                        matched[
                            "session_id"
                        ].nunique(),
                    "operators":
                        (
                            len(
                                {
                                    op.strip()
                                    for value
                                    in matched[
                                        "operators"
                                    ].astype(str)
                                    for op in value.split("|")
                                    if op.strip()
                                }
                            )
                            if "operators"
                            in matched.columns
                            else None
                        ),
                    "median_duration_seconds":
                        matched[
                            "duration_seconds"
                        ].median(),
                    "median_events":
                        matched[
                            "event_count"
                        ].median()
                        if "event_count"
                        in matched.columns
                        else None,
                    "top_routes":
                        json.dumps(
                            dict(
                                route_counter.most_common(
                                    10
                                )
                            ),
                            ensure_ascii=False,
                        ),
                    "top_documents":
                        json.dumps(
                            dict(
                                document_counter.most_common(
                                    10
                                )
                            ),
                            ensure_ascii=False,
                        ),
                    "application_pattern":
                        json.dumps(
                            dict(
                                app_patterns
                            ),
                            ensure_ascii=False,
                        ),
                    "action_evidence":
                        json.dumps(
                            dict(
                                actions
                            ),
                            ensure_ascii=False,
                        ),
                    "ocr_mean_confidence":
                        matched[
                            "ocr_mean_score"
                        ].mean(),
                }
            )

            evidence_rows.append(
                {
                    "family":
                        family,
                    "candidate_theme":
                        candidate,
                    "classification":
                        classification,
                    "segment_keys":
                        " | ".join(
                            matched[
                                "segment_key"
                            ].astype(str)
                        ),
                    "ocr_text_examples":
                        " || ".join(
                            matched[
                                "ocr_text"
                            ]
                            .astype(str)
                            .head(5)
                            .tolist()
                        ),
                }
            )

    return (
        pd.DataFrame(
            discovery_rows
        ),
        pd.DataFrame(
            evidence_rows
        ),
    )


def build_family_summary(
    sem_df,
    ocr,
):
    rows = []

    for family in PREFIXES:
        family_df = sem_df[
            sem_df[
                "label"
            ] == family
        ]

        if family_df.empty:
            continue

        text = "\n".join(
            family_df[
                "ocr_text"
            ]
            .fillna("")
            .astype(str)
        )

        term_counts = {
            term:
                text.count(term)
            for term
            in SEMANTIC_TERMS.get(
                family,
                [],
            )
            if text.count(term) > 0
        }

        action_counts = {
            action:
                text.count(action)
            for action
            in ACTION_TERMS
            if text.count(action) > 0
        }

        rows.append(
            {
                "family":
                    family,
                "segments":
                    len(family_df),
                "ocr_screenshots":
                    int(
                        family_df[
                            "ocr_screenshots"
                        ]
                        .fillna(0)
                        .sum()
                    ),
                "ocr_segment_coverage":
                    int(
                        (
                            family_df[
                                "ocr_screenshots"
                            ]
                            .fillna(0)
                            > 0
                        ).sum()
                    ),
                "semantic_term_counts":
                    json.dumps(
                        term_counts,
                        ensure_ascii=False,
                    ),
                "action_counts":
                    json.dumps(
                        action_counts,
                        ensure_ascii=False,
                    ),
                "dominant_routes":
                    (
                        Counter(
                            route
                            for urls
                            in family_df[
                                "urls"
                            ].astype(str)
                            for url
                            in urls.split("|")
                            if (
                                route := get_route(
                                    url
                                )
                            )
                        )
                        .most_common(10)
                    ),
            }
        )

    return pd.DataFrame(
        rows
    )


def main():
    print("=" * 80)
    print(
        "STEP 2 — LAYER 5 SUB-PROCESS DISCOVERY"
    )
    print("=" * 80)

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    segments = load_segments()

    if len(segments) != 540:
        raise RuntimeError(
            f"Expected 540 segments; found {len(segments)}"
        )

    ocr_path, ocr = load_ocr()

    evidence, _supporting = (
        load_supporting_evidence()
    )

    print(
        f"segments_v2.jsonl: {len(segments):,}"
    )
    print(
        f"Layer-3 segment evidence: {len(evidence):,}"
    )
    print(
        f"OCR source: {ocr_path}"
    )
    print(
        f"OCR screenshots: {len(ocr):,}"
    )

    sem_df = build_segment_semantics(
        segments,
        evidence,
        ocr,
    )

    # All 540 final segment labels must remain represented.
    if len(sem_df) != 540:
        raise RuntimeError(
            "Segment semantic join did not preserve all 540 segments."
        )

    discovery, supporting = build_outputs(
        sem_df,
        ocr,
    )

    family_summary = build_family_summary(
        sem_df,
        ocr,
    )

    discovery.to_csv(
        DISCOVERY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    supporting.to_csv(
        EVIDENCE_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    family_summary.to_csv(
        FAMILY_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 80)
    print(
        "LAYER 5 SUMMARY"
    )
    print("=" * 80)

    if discovery.empty:
        print(
            "No recurring semantic candidates met the minimum evidence threshold."
        )
    else:
        print(
            discovery[
                [
                    "family",
                    "candidate_process_or_theme",
                    "classification",
                    "segment_count_in_540",
                    "segment_share_pct",
                    "ocr_segment_coverage",
                    "sessions",
                    "median_duration_seconds",
                    "top_routes",
                    "top_documents",
                    "application_pattern",
                    "reason",
                ]
            ]
            .sort_values(
                [
                    "family",
                    "classification",
                    "segment_count_in_540",
                ],
                ascending=[
                    True,
                    True,
                    False,
                ],
            )
            .to_string(index=False)
        )

    print()
    print(
        "=" * 80
    )
    print(
        "FAMILY SEMANTIC SUMMARY"
    )
    print(
        "=" * 80
    )

    print(
        family_summary.to_string(
            index=False
        )
    )

    print()
    print(
        "IMPORTANT: classification is evidence for review, not an automatic final"
    )
    print(
        "business-process split. REVIEW rows require screenshot-level confirmation."
    )

    print()
    print(
        "Outputs:"
    )
    print(
        DISCOVERY_OUT
    )
    print(
        EVIDENCE_OUT
    )
    print(
        FAMILY_OUT
    )

    print()
    print(
        "Layer 5 complete."
    )


if __name__ == "__main__":
    main()
