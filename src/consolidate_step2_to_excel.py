
from __future__ import annotations

import csv
from pathlib import Path

from artifact_tool import SpreadsheetFile, Workbook


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT = PROJECT_ROOT / "outputs"

INPUTS = {
    "Chunk_Audit": OUT / "step2_full_dataset_b_chunk_audit.csv",
    "Event_Inventory": OUT / "step2_full_dataset_b_event_inventory.csv",
    "Segment_Evidence": OUT / "step2_full_dataset_b_segment_evidence.csv",
    "Process_Inventory": OUT / "step2_final_process_inventory.csv",
    "Workflow_Evidence": OUT / "step2_process_workflow_evidence.csv",
    "Subprocess_Discovery": OUT / "step2_process_subprocess_discovery.csv",
    "Automation_Scorecard": OUT / "step2_automation_scorecard.csv",
    "Decision_Matrix": OUT / "step2_automation_decision_matrix.csv",
}

# Existing evidence outputs that are useful but not required.
OPTIONAL = {
    "Field_Prefix_Summary": OUT / "dataset_b_field_prefix_summary.csv",
    "Field_Prefix_Crosstab": OUT / "dataset_b_field_prefix_crosstab.csv",
    "OCR_Summary_20pct": OUT / "dataset_b_ocr_summary_20pct.csv",
    "OCR_Summary_75": OUT / "dataset_b_ocr_summary_v2.csv",
    "Label_Reconciliation": OUT / "dataset_b_label_reconciliation.csv",
    "Other_Segments_Audit": OUT / "dataset_b_other_segments_audit.csv",
}


def read_csv(path: Path):
    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        return list(
            csv.reader(f)
        )


def safe_sheet_name(name: str):
    invalid = '[]:*?/\\'
    for ch in invalid:
        name = name.replace(ch, "_")
    return name[:31]


def write_sheet(wb, name, rows):
    sheet = wb.worksheets.add(
        safe_sheet_name(name)
    )

    if not rows:
        sheet.get_range("A1").values = [
            ["No data"]
        ]
        return

    sheet.get_range(
        "A1"
    ).write(rows)

    header = sheet.get_range(
        f"A1:{column_letter(len(rows[0]))}1"
    )

    header.format = {
        "fill": "#1F4E78",
        "font": {
            "bold": True,
            "color": "#FFFFFF",
        },
        "horizontal_alignment": "center",
        "vertical_alignment": "center",
        "wrap_text": True,
    }

    sheet.freeze_panes.freeze_rows(
        1
    )

    sheet.get_range(
        f"A1:{column_letter(len(rows[0]))}{len(rows)}"
    ).format.wrap_text = True

    # Sensible widths without giant auto-fit columns.
    for col_idx, header_value in enumerate(
        rows[0]
    ):
        width = max(
            12,
            min(
                32,
                len(str(header_value)) + 2,
            ),
        )
        col = column_letter(
            col_idx + 1
        )
        sheet.get_range(
            f"{col}:{col}"
        ).format.column_width = width


def column_letter(n: int) -> str:
    result = ""
    while n:
        n, rem = divmod(
            n - 1,
            26,
        )
        result = chr(
            65 + rem
        ) + result
    return result


def main():
    print("=" * 70)
    print(
        "STEP-2 EVIDENCE → SINGLE EXCEL WORKBOOK"
    )
    print("=" * 70)

    wb = Workbook.create()

    # Put the decision matrix first.
    ordered = [
        ("Decision_Matrix", INPUTS["Decision_Matrix"]),
        ("Automation_Scorecard", INPUTS["Automation_Scorecard"]),
        ("Process_Inventory", INPUTS["Process_Inventory"]),
        ("Workflow_Evidence", INPUTS["Workflow_Evidence"]),
        ("Subprocess_Discovery", INPUTS["Subprocess_Discovery"]),
        ("Segment_Evidence", INPUTS["Segment_Evidence"]),
        ("Chunk_Audit", INPUTS["Chunk_Audit"]),
        ("Event_Inventory", INPUTS["Event_Inventory"]),
    ]

    for name, path in ordered:
        if not path.exists():
            print(
                f"SKIP missing required analysis output: {path}"
            )
            continue

        print(
            f"Adding {name}: {path.name}"
        )

        rows = read_csv(path)
        write_sheet(
            wb,
            name,
            rows,
        )

    for name, path in OPTIONAL.items():
        if not path.exists():
            continue

        print(
            f"Adding optional evidence: {name}"
        )

        rows = read_csv(path)
        write_sheet(
            wb,
            name,
            rows,
        )

    # A compact README sheet inside the workbook.
    readme = wb.worksheets.add(
        "README"
    )

    readme.get_range(
        "A1:B8"
    ).values = [
        [
            "Step 2 Evidence Workbook",
            "",
        ],
        [
            "Purpose",
            "Single consolidated workbook for final Dataset-B Step-2 analysis.",
        ],
        [
            "Data basis",
            "All Dataset-B chunks/events + chunk manifests + 540 authoritative segments + OCR evidence.",
        ],
        [
            "Primary decision sheet",
            "Decision_Matrix",
        ],
        [
            "Candidate comparison",
            "Automation_Scorecard",
        ],
        [
            "Process/workload table",
            "Process_Inventory",
        ],
        [
            "Workflow/OCR evidence",
            "Workflow_Evidence",
        ],
        [
            "Reproducibility",
            "Underlying CSVs may remain in outputs, but this workbook is the single human-facing Step-2 evidence package.",
        ],
    ]

    readme.get_range(
        "A1:B1"
    ).format = {
        "fill": "#1F4E78",
        "font": {
            "bold": True,
            "color": "#FFFFFF",
            "size": 14,
        },
    }

    readme.get_range(
        "A1:B8"
    ).format.wrap_text = True

    readme.get_range(
        "A:A"
    ).format.column_width = 24

    readme.get_range(
        "B:B"
    ).format.column_width = 70

    output = OUT / "STEP2_FINAL_EVIDENCE.xlsx"

    SpreadsheetFile.export_xlsx(
        wb
    ).save(output)

    print()
    print("=" * 70)
    print(
        "EXCEL EXPORT COMPLETE"
    )
    print("=" * 70)
    print(output)


if __name__ == "__main__":
    main()
