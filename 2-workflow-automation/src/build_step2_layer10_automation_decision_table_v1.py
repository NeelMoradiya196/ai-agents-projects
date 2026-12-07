
from __future__ import annotations

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"

L7_FAMILY = OUT / "step2_layer7_all540_family_quantification.csv"
L7_CASE = OUT / "step2_layer7_observed_case_type_quantification.csv"
L5_TAX = OUT / "step2_layer5_conservative_process_taxonomy_v1.csv"
L8_FAMILY = OUT / "step2_layer8_family_work_decomposition.csv"
L9_MATRIX = OUT / "step2_layer9_feasibility_risk_matrix_v2.csv"

DECISION_OUT = OUT / "step2_layer10_automation_candidate_decision_table_v1.csv"
RATIONALE_OUT = OUT / "step2_layer10_priority_rationale_v1.csv"


def read_csv(path, required=True):
    if not path.exists():
        if required:
            raise FileNotFoundError(path)
        return pd.DataFrame()
    return pd.read_csv(
        path,
        keep_default_na=False,
    )


def num(value, default=0.0):
    try:
        return float(value)
    except Exception:
        return default


def family_row(df, family):
    if df.empty:
        return None
    rows = df[
        df["process_family"].astype(str)
        == str(family)
    ]
    return (
        rows.iloc[0]
        if not rows.empty
        else None
    )


def l8_row(df, family):
    if df.empty or "family" not in df.columns:
        return None
    rows = df[
        df["family"].astype(str)
        == str(family)
    ]
    return (
        rows.iloc[0]
        if not rows.empty
        else None
    )


def l9_row(df, family, candidate):
    if df.empty:
        return None

    rows = df[
        (df["family"].astype(str) == str(family))
        & (df["candidate"].astype(str) == str(candidate))
    ]

    return (
        rows.iloc[0]
        if not rows.empty
        else None
    )


def observed_variants(row):
    if row is None:
        return "unknown"

    values = []
    for col in [
        "exact_active_word_pct",
        "exact_active_excel_pct",
        "exact_active_notepad_pct",
    ]:
        if col in row.index and num(row[col]) > 0:
            values.append(
                col.replace(
                    "exact_active_",
                    ""
                ).replace(
                    "_pct",
                    ""
                )
            )

    if (
        "exact_active_browser_pct"
        in row.index
        and num(
            row[
                "exact_active_browser_pct"
            ]
        ) > 0
    ):
        values.append("browser")

    return (
        " | ".join(values)
        if values
        else "browser_only"
    )


def structured_data_judgement(family, case_type):
    """
    Evidence-based classification:
      structured = fields/DOM/form evidence exists.
      unknown = business rule/data model not fully visible.
    """
    if family == "other":
        return (
            "PARTIALLY_STRUCTURED",
            "Structured browser/DOM interaction is observed, "
            "but business meaning is not sufficiently established."
        )

    if case_type:
        return (
            "STRUCTURED_UI_INPUTS",
            "Repeated form fields/DOM identifiers and browser form activity "
            "show structured UI inputs; underlying source-system schema/API is unknown."
        )

    return (
        "STRUCTURED_UI_INPUTS",
        "Repeated family-specific DOM/form structures are observed; "
        "underlying system schema/API remains unknown."
    )


def priority_reason(
    workload_share,
    time_share,
    mechanical,
    judgment,
    clipboard,
    implementation_risk,
    governance_risk,
    candidate_type,
):
    # Reasoning is explicit, not a weighted score.
    strengths = []
    blockers = []

    if time_share >= 20:
        strengths.append("large time share")
    elif time_share >= 10:
        strengths.append("material time share")

    if workload_share >= 20:
        strengths.append("high execution volume")
    elif workload_share >= 10:
        strengths.append("meaningful execution volume")

    if mechanical >= 90:
        strengths.append("near-universal mechanical activity")
    elif mechanical >= 75:
        strengths.append("substantial mechanical activity")

    if clipboard >= 75:
        strengths.append("frequent copy/paste transfer")

    if judgment >= 30:
        blockers.append("material human decision-point evidence")
    elif judgment >= 15:
        blockers.append("some human decision-point evidence")

    if implementation_risk == "HIGH":
        blockers.append("high implementation uncertainty")

    if governance_risk == "HIGH":
        blockers.append("high data-governance sensitivity")

    # Explicit qualitative priority logic.
    if (
        time_share >= 25
        and mechanical >= 90
        and clipboard >= 75
        and implementation_risk in {
            "LOW",
            "MEDIUM",
        }
    ):
        priority = "P1 — STRONG CANDIDATE"
        scope = (
            "Automate repetitive intake/transfer/form-entry/document steps; "
            "retain human review/approval and exception handling."
        )

    elif (
        time_share >= 15
        and mechanical >= 90
        and implementation_risk
        in {
            "LOW",
            "MEDIUM",
        }
    ):
        priority = "P2 — GOOD CANDIDATE"
        scope = (
            "Automate stable mechanical steps first; "
            "keep human decision/exception steps."
        )

    elif (
        mechanical >= 80
        and time_share >= 8
        and implementation_risk
        in {
            "LOW",
            "MEDIUM",
        }
    ):
        priority = "P2 — GOOD CANDIDATE"
        scope = (
            "Target repetitive substeps and cross-application transfer; "
            "do not automate discretionary decisions."
        )

    elif (
        mechanical >= 80
        and implementation_risk == "HIGH"
    ):
        priority = "P3 — PILOT / VALIDATE"
        scope = (
            "Run a sandbox/pilot focused on data access, selectors, "
            "authentication, and exception handling before production automation."
        )

    else:
        priority = "P3 — LIMITED / PILOT"
        scope = (
            "Use assistive automation for low-risk repetitive steps; "
            "retain the core workflow under human control."
        )

    reason = (
        "Positive evidence: "
        + (
            ", ".join(strengths)
            if strengths
            else "limited workload/mechanical evidence"
        )
        + "."
    )

    if blockers:
        reason += (
            " Constraints: "
            + ", ".join(blockers)
            + "."
        )

    if candidate_type == "OBSERVED_CASE_TYPE":
        reason += (
            " Case-type evidence is OCR-observed and not a full-workload "
            "prevalence estimate."
        )

    return priority, scope, reason


def main():
    print("=" * 80)
    print(
        "STEP 2 — LAYER 10 AUTOMATION CANDIDATE DECISION TABLE"
    )
    print("=" * 80)

    l7_family = read_csv(
        L7_FAMILY,
        required=True,
    )
    l7_case = read_csv(
        L7_CASE,
        required=False,
    )
    l5_tax = read_csv(
        L5_TAX,
        required=True,
    )
    l8 = read_csv(
        L8_FAMILY,
        required=True,
    )
    l9 = read_csv(
        L9_MATRIX,
        required=True,
    )

    # Build candidate set:
    #   - one authoritative family-level row for each family
    #   - observed OCR case types as supporting candidate rows
    targets = []

    for family in sorted(
        set(
            l7_family[
                "process_family"
            ].astype(str)
        ),
        key=lambda x: (
            x != "pi",
            x != "la",
            x != "ob",
            x != "si",
            x != "rt",
            x,
        ),
    ):
        targets.append(
            {
                "family": family,
                "candidate":
                    f"{family}_family_level_workflow",
                "candidate_type":
                    "FAMILY_LEVEL",
            }
        )

    if not l5_tax.empty:
        observed = l5_tax[
            l5_tax[
                "classification"
            ]
            == "OBSERVED_CASE_TYPE"
        ]

        for _, row in observed.iterrows():
            targets.append(
                {
                    "family":
                        str(
                            row[
                                "family"
                            ]
                        ),
                    "candidate":
                        str(
                            row[
                                "candidate_process"
                            ]
                        ),
                    "candidate_type":
                        "OBSERVED_CASE_TYPE",
                }
            )

    rows = []
    rationale = []

    for target in targets:
        family = target["family"]
        candidate = target["candidate"]
        candidate_type = target[
            "candidate_type"
        ]

        f7 = family_row(
            l7_family,
            family,
        )

        f8 = l8_row(
            l8,
            family,
        )

        f9 = l9_row(
            l9,
            family,
            candidate,
        )

        # Workload numbers are family-level authoritative numbers.
        frequency = (
            int(
                num(
                    f7[
                        "execution_count_segments"
                    ]
                )
            )
            if f7 is not None
            else 0
        )

        segment_pct = (
            num(
                f7[
                    "percent_of_all_540_segments"
                ]
            )
            if f7 is not None
            else 0
        )

        time_share = (
            num(
                f7[
                    "relative_time_share_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        median_duration = (
            num(
                f7[
                    "median_duration_seconds"
                ]
            )
            if f7 is not None
            else 0
        )

        operators = (
            int(
                num(
                    f7[
                        "operators"
                    ]
                )
            )
            if f7 is not None
            else 0
        )

        sessions = (
            int(
                num(
                    f7[
                        "sessions"
                    ]
                )
            )
            if f7 is not None
            else 0
        )

        # Variants and repetitive work.
        variants = (
            observed_variants(
                f9
            )
            if f9 is not None
            else "unknown"
        )

        mechanical = (
            num(
                f8[
                    "mechanical_evidence_pct"
                ]
            )
            if f8 is not None
            else 0
        )

        judgment = (
            num(
                f8[
                    "decision_point_evidence_pct"
                ]
            )
            if f8 is not None
            else 0
        )

        clipboard = (
            num(
                f7[
                    "clipboard_segment_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        browser = (
            num(
                f7[
                    "browser_interaction_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        word = (
            num(
                f7[
                    "word_segment_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        excel = (
            num(
                f7[
                    "excel_segment_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        notepad = (
            num(
                f7[
                    "notepad_segment_pct"
                ]
            )
            if f7 is not None
            else 0
        )

        if f9 is not None:
            implementation_risk = (
                "HIGH"
                if str(
                    f9.get(
                        "ui_selector_risk",
                        ""
                    )
                ).startswith(
                    "HIGH"
                )
                or str(
                    f9.get(
                        "cross_application_risk",
                        ""
                    )
                ) == "HIGH"
                else (
                    "MEDIUM"
                    if (
                        str(
                            f9.get(
                                "ui_selector_risk",
                                ""
                            )
                        ) == "MEDIUM"
                        or
                        str(
                            f9.get(
                                "cross_application_risk",
                                ""
                            )
                        ) == "MEDIUM"
                    )
                    else "LOW"
                )
            )

            governance_risk = str(
                f9.get(
                    "data_governance_risk",
                    "UNKNOWN",
                )
            )
        else:
            implementation_risk = "UNKNOWN"
            governance_risk = "UNKNOWN"

        structured_data, structured_reason = (
            structured_data_judgement(
                family,
                (
                    candidate
                    if candidate_type
                    == "OBSERVED_CASE_TYPE"
                    else None
                ),
            )
        )

        human_judgment = (
            "High decision-point presence; "
            "retain human approval/review/exception step."
            if judgment >= 30
            else (
                "Moderate decision-point presence; "
                "human review should remain in scope."
                if judgment >= 15
                else
                "No strong direct evidence that a decision step dominates the workflow."
            )
        )

        repetitive_work = (
            "read/copy/transform/enter/navigation/document preparation"
            if mechanical >= 90
            else (
                "repetitive browser/form entry + data transfer"
                if mechanical >= 75
                else
                "repetitive activity observed, but scope is less certain"
            )
        )

        integration_assumptions = (
            "Requires browser/UI integration; API availability and "
            "production authentication are UNKNOWN."
        )

        business_purpose = (
            (
                candidate.replace(
                    "_",
                    " ",
                )
                if candidate_type
                == "OBSERVED_CASE_TYPE"
                else
                f"{family} workflow family"
            )
        )

        # Candidate-specific workload caveat.
        if candidate_type == "OBSERVED_CASE_TYPE":
            frequency_text = (
                f"{frequency} family segments; "
                f"{candidate.replace('_',' ')} observed in OCR-covered segments"
            )
        else:
            frequency_text = str(
                frequency
            )

        priority, scope, reason = priority_reason(
            workload_share=segment_pct,
            time_share=time_share,
            mechanical=mechanical,
            judgment=judgment,
            clipboard=clipboard,
            implementation_risk=implementation_risk,
            governance_risk=governance_risk,
            candidate_type=candidate_type,
        )

        rows.append(
            {
                "process":
                    candidate,
                "family":
                    family,
                "candidate_type":
                    candidate_type,
                "business_purpose":
                    business_purpose,
                "frequency":
                    frequency_text,
                "relative_time_share_pct":
                    round(
                        time_share,
                        2,
                    ),
                "operators":
                    operators,
                "sessions":
                    sessions,
                "variants":
                    variants,
                "repetitive_work":
                    repetitive_work,
                "mechanical_work_evidence_pct":
                    round(
                        mechanical,
                        2,
                    ),
                "human_judgment":
                    human_judgment,
                "structured_data":
                    structured_data,
                "structured_data_reason":
                    structured_reason,
                "cross_app_transfer":
                    (
                        f"Clipboard in {clipboard:.1f}% of family segments; "
                        f"browser interaction in {browser:.1f}%."
                    ),
                "implementation_complexity":
                    (
                        "HIGH"
                        if implementation_risk == "HIGH"
                        else (
                            "MEDIUM"
                            if implementation_risk == "MEDIUM"
                            else "LOW"
                        )
                    ),
                "integration_assumptions":
                    integration_assumptions,
                "governance_risk":
                    governance_risk,
                "prototype_feasibility":
                    (
                        f9[
                            "overall_feasibility"
                        ]
                        if f9 is not None
                        else "UNKNOWN"
                    ),
                "recommended_scope":
                    scope,
                "priority":
                    priority,
                "priority_reason":
                    reason,
                "word_involvement_pct":
                    round(
                        word,
                        2,
                    ),
                "excel_involvement_pct":
                    round(
                        excel,
                        2,
                    ),
                "notepad_involvement_pct":
                    round(
                        notepad,
                        2,
                    ),
            }
        )

        rationale.append(
            {
                "process":
                    candidate,
                "family":
                    family,
                "priority":
                    priority,
                "decision_logic":
                    reason,
                "evidence_rule":
                    (
                        "High workload + substantial mechanical work + "
                        "structured UI + feasible implementation + acceptable risk."
                    ),
                "important_caveat":
                    (
                        "Priority is qualitative and evidence-based; "
                        "no composite score is used."
                    ),
            }
        )

    decision_df = pd.DataFrame(rows)
    rationale_df = pd.DataFrame(
        rationale
    )

    # Sort P1 before P2 before P3, preserving family analytical order.
    priority_order = {
        "P1 — STRONG CANDIDATE": 1,
        "P2 — GOOD CANDIDATE": 2,
        "P3 — PILOT / VALIDATE": 3,
        "P3 — LIMITED / PILOT": 4,
    }

    decision_df["_priority_order"] = (
        decision_df["priority"]
        .map(
            priority_order
        )
        .fillna(99)
    )

    decision_df = (
        decision_df.sort_values(
            [
                "_priority_order",
                "relative_time_share_pct",
            ],
            ascending=[
                True,
                False,
            ],
        )
        .drop(
            columns=[
                "_priority_order",
            ]
        )
    )

    decision_df.to_csv(
        DECISION_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    rationale_df.to_csv(
        RATIONALE_OUT,
        index=False,
        encoding="utf-8-sig",
    )

    print()
    print("=" * 80)
    print(
        "AUTOMATION CANDIDATE DECISION TABLE"
    )
    print("=" * 80)

    print(
        decision_df[
            [
                "process",
                "family",
                "candidate_type",
                "business_purpose",
                "frequency",
                "relative_time_share_pct",
                "operators",
                "variants",
                "repetitive_work",
                "mechanical_work_evidence_pct",
                "human_judgment",
                "structured_data",
                "cross_app_transfer",
                "implementation_complexity",
                "governance_risk",
                "prototype_feasibility",
                "recommended_scope",
                "priority",
            ]
        ].to_string(
            index=False
        )
    )

    print()
    print("=" * 80)
    print(
        "PRIORITY LOGIC"
    )
    print("=" * 80)

    print(
        "No composite score was used."
    )
    print(
        "Priority considers workload, mechanical intensity, structured UI,"
    )
    print(
        "cross-application transfer, human judgment, implementation risk,"
    )
    print(
        "governance risk, and prototype feasibility together."
    )

    print()
    print(
        "Outputs:"
    )
    print(
        DECISION_OUT
    )
    print(
        RATIONALE_OUT
    )

    print()
    print(
        "Layer 10 complete."
    )


if __name__ == "__main__":
    main()
