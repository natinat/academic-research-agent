"""Evaluate the current criterion-based Assessment Judge on workbook cases."""

import argparse
import json
from pathlib import Path

from openpyxl import load_workbook

from agent.assessment_judge import EvidenceAssessment, evaluate_assessment
from agent.baseline_report import spreadsheet_text
from evaluation.criterion_assessment import evaluate_case, prepare_inputs
from evaluation.current_schema import ensure_columns, output_path

TAB = "Assessment evaluation"
HEADERS = ("research_question", "scenario_description", "analysis", "coverage", "publications")
OUTPUT_HEADERS = tuple(f"assessment_{field}" for field in EvidenceAssessment.model_fields) + (
    "assessment_format_version", "assessment_model", "assessment_status", "assessment_error_type", "assessment_usage",
)


def _json_cell(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must contain JSON")
    try:
        return json.loads(value)
    except json.JSONDecodeError as error:
        raise ValueError(f"{field} must contain valid JSON") from error


def _write_outcome(ws, columns, row, outcome):
    synthesis = outcome["assessment"] or {}
    values = {f"assessment_{field}": synthesis.get(field) for field in EvidenceAssessment.model_fields}
    values.update(assessment_evidence_sufficient=outcome["evidence_sufficient"])
    values.update({field: outcome[field] for field in (
        "assessment_format_version", "assessment_model", "assessment_status", "assessment_error_type",
    )})
    values["assessment_usage"] = outcome["usage"]
    for field, value in values.items():
        cell = ws.cell(row, columns[field])
        cell.value = spreadsheet_text(json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, help="New workbook; defaults to <input>_assessed_v3.xlsx")
    parser.add_argument("--tab", default=TAB)
    parser.add_argument("--rows", nargs="+", type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--live", action="store_true", help="Make one paid call per case with relevant evidence.")
    args = parser.parse_args(argv)
    destination = output_path(args.input, args.output, "_assessed_v3") if args.live else None
    if destination is not None and destination.exists():
        parser.error("Choose a new --output to preserve existing results")

    wb = load_workbook(args.input)
    try:
        if args.tab not in wb.sheetnames:
            parser.error(f"Tab {args.tab!r} not found. Available: {wb.sheetnames}")
        ws = wb[args.tab]
        columns = {str(cell.value).strip(): cell.column for cell in ws[1] if cell.value is not None}
        missing = set(HEADERS) - columns.keys()
        if missing:
            parser.error(f"Missing criterion workbook headers: {sorted(missing)}")
        rows = list(dict.fromkeys(args.rows or [
            row for row in range(2, ws.max_row + 1)
            if any(ws.cell(row, columns[field]).value is not None for field in HEADERS)
        ]))
        if not rows or any(row < 2 or row > ws.max_row for row in rows):
            parser.error("Select existing scenario rows starting at row 2")

        prepared = []
        for row in rows:
            values = {field: ws.cell(row, columns[field]).value for field in HEADERS}
            print(f"Row {row}: {values['scenario_description']}")
            if args.list:
                continue
            try:
                inputs = prepare_inputs(values["research_question"], **{
                    field: _json_cell(values[field], field) for field in ("analysis", "coverage", "publications")
                })
            except (ValueError, KeyError, TypeError) as error:
                print(f"ERROR row {row}: {error}")
                return 1
            prepared.append((row, inputs))
        if not args.live:
            return 0

        columns = ensure_columns(ws, OUTPUT_HEADERS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        failed = False
        for row, inputs in prepared:
            outcome = evaluate_case(inputs, evaluate_assessment)
            failed |= outcome["assessment_status"] == "failed"
            _write_outcome(ws, columns, row, outcome)
            wb.save(destination)
            print(f"Row {row}: {outcome['assessment_status']} (saved {destination})")
        return int(failed)
    finally:
        wb.close()


if __name__ == "__main__":
    raise SystemExit(main())
