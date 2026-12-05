"""Evaluate assessment_judge against an exported Excel evaluation sample.

Usage:
  python -m evaluation.evaluate_assessment --input evaluation/data/assessement_evaluation_sample.xlsx --list
  python -m evaluation.evaluate_assessment --input evaluation/data/assessement_evaluation_sample.xlsx --rows 4
  python -m evaluation.evaluate_assessment --input evaluation/data/assessement_evaluation_sample.xlsx --output "assessment_results.xlsx"

Requirements: pip install openpyxl openai python-dotenv pydantic
Run from the repository root; active components are imported from agent/.
Set OPENAI_API_KEY in your environment or .env file.

One LLM call per selected scenario. Historical action columns are retained.
Current semantic outputs are added in assessment_* columns; input/result workbooks are never overwritten.
Use --validate to check inputs without API calls.
"""
import argparse
import json
import re
from pathlib import Path

from openpyxl import load_workbook
from agent.assessment_judge import evaluate_assessment
from evaluation.current_schema import assessment_inputs, ensure_columns, output_path

TAB = "Assessment evaluation"
HEADERS = {
    "research_question": "research_question",
    "subquestions": "all_existing_subquestions",
    "description": "scenario_description",
    "mappings": "publication_mappings",
    "evidence": "screened_publication_evidence",
    "history": "search_history",
}
OUTPUT_HEADERS = [
    'assessment_synthesised_findings_gaps', 'assessment_evidence_strengths',
    'assessment_evidence_limitations', 'assessment_contradictions',
    'assessment_future_research_directions', 'assessment_justification',
    'assessment_evidence_sufficient', 'assessment_coverage_counts',
    'assessment_execution_status', 'assessment_input_notes',
]


def structured(value, label, row):
    """Parse JSON only; never invent missing evidence from prose."""
    if value is None or not str(value).strip():
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(str(value).strip())
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Row {row}, {label}: expected valid JSON. "
            "Please export structured data as JSON in this cell."
        ) from exc


def parse_subquestions(value, row):
    if not value:
        raise ValueError(f"Row {row}: missing subquestions")
    try:
        data = json.loads(str(value))
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        data = [{"id": k, "question": v} for k, v in data.items()]
    if isinstance(data, list):
        result = []
        for index, entry in enumerate(data, 1):
            if isinstance(entry, str):
                match = re.match(r"^(SQ\d+)\s*[:.\-]\s*(.+)$", entry.strip(), re.I)
                if not match:
                    raise ValueError(f"Row {row}: subquestion {index} needs an SQ ID")
                result.append((match.group(1).upper(), match.group(2)))
            else:
                result.append((str(entry["id"]), str(entry["question"])))
        return result
    # Supports "SQ1: question" or "SQ1. question" per line.
    parts = re.split(r"\n(?=\s*SQ\d+\s*[:.\-])", str(value).strip(), flags=re.I)
    parsed = []
    for part in parts:
        match = re.match(r"^\s*(SQ\d+)\s*[:.\-]\s*(.*?)\s*$", part, re.I | re.S)
        if not match:
            raise ValueError(f"Row {row}: cannot parse subquestions. Use JSON or 'SQ1: ...' per line.")
        parsed.append((match.group(1).upper(), match.group(2).strip()))
    return parsed


def parse_mappings(value, row):
    if not value or not str(value).strip():
        return {}
    try:
        data = json.loads(str(value))
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        return {str(k): [str(x) for x in v] for k, v in data.items()}
    # Supports "SQ1: S001, S002" on separate lines.
    result = {}
    for line in str(value).splitlines():
        if not line.strip():
            continue
        match = re.match(r"^\s*(SQ\d+)\s*[:=]\s*(.*)$", line, re.I)
        if not match:
            raise ValueError(f"Row {row}: cannot parse mappings: {line[:100]!r}")
        result[match.group(1).upper()] = re.findall(r"\bS\d+\b", match.group(2), re.I)
    return result


def parse_publications(value, row):
    """Parse the spreadsheet's plain-text S001 | URL | Title evidence blocks."""
    if not value or str(value).strip().lower() == "none":
        return []
    if isinstance(value, list) or str(value).lstrip().startswith('['):
        data = structured(value, 'screened_publication_evidence', row)
        if not isinstance(data, list):
            raise ValueError(f'Row {row}: expected a JSON publication list')
        return data
    text = str(value)
    blocks = re.split(r"(?m)^\s*[─━-]{5,}\s*$", text)
    publications = []
    for block in blocks:
        block = block.strip()
        if not block:
            continue
        match = re.match(r"^(S\d+)\s*\|\s*([^|\n]+)\s*\|\s*(.+?)(?:\n|$)", block, re.I)
        if not match:
            raise ValueError(f"Row {row}: unexpected evidence block: {block[:110]!r}")
        pid, url, title = match.groups()
        def section(label, next_labels):
            boundary = "|".join(re.escape(x) for x in next_labels)
            found = re.search(
                rf"(?ms)^{re.escape(label)}:\s*(.*?)(?=^(?:{boundary}):|\Z)",
                block,
            )
            return found.group(1).strip() if found else ""
        abstract = section("Abstract", ["Key findings", "Limitations"])
        findings = section("Key findings", ["Limitations"])
        limitations = section("Limitations", [])
        # Use abstract-derived evidence when an explicit findings field is absent.
        publications.append({
            "publication_id": pid.upper(),
            "title": title.strip(),
            "source_url": url.strip(),
            "key_findings": [findings] if findings else ([abstract] if abstract else []),
            "limitations": [limitations] if limitations else [],
            "relevance_score": 4,
            "gaps_by_subquestion": {},
            "evaluation_input_source": "legacy_screened_prose" if findings else "legacy_abstract_fallback",
        })
    return publications



def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input', required=True, help='Assessment scenario workbook')
    parser.add_argument('--output', help='New output workbook; defaults to <input>_current_assessed.xlsx')
    parser.add_argument('--tab', default=TAB)
    parser.add_argument('--rows', nargs='+', type=int)
    parser.add_argument('--execution-status', default='evaluation_scenario', help='Context supplied to the judge; no controller is run')
    parser.add_argument('--list', action='store_true', help='List scenarios without API calls')
    parser.add_argument('--validate', action='store_true', help='Validate selected inputs without API calls or writing outputs')
    args = parser.parse_args(argv)
    source = Path(args.input)
    destination = output_path(source, args.output, '_current_assessed')
    if not (args.list or args.validate) and destination.exists():
        parser.error('Output already exists; choose a new --output to preserve results')
    wb = load_workbook(source)
    if args.tab not in wb.sheetnames:
        parser.error(f'Tab {args.tab!r} not found. Available: {wb.sheetnames}')
    ws = wb[args.tab]
    columns = {str(c.value).strip().lower(): c.column for c in ws[1] if c.value is not None}
    required = [HEADERS[k] for k in ('research_question', 'subquestions', 'description', 'mappings', 'evidence')]
    absent = [h for h in required if h.lower() not in columns]
    if absent:
        parser.error(f'Missing expected input headers: {absent}')
    def value(row, key):
        return ws.cell(row, columns[HEADERS[key].lower()]).value
    rows = list(dict.fromkeys(args.rows or [r for r in range(2, ws.max_row + 1) if value(r, 'description') is not None]))
    if any(r < 2 or r > ws.max_row for r in rows):
        parser.error(f'Rows must be between 2 and {ws.max_row}')
    outcols = ensure_columns(ws, OUTPUT_HEADERS) if not (args.list or args.validate) else {}
    failures = 0
    for row in rows:
        description = value(row, 'description')
        if args.list:
            print(f'Row {row}: {description}')
            continue
        try:
            inputs = assessment_inputs(
                str(value(row, 'research_question') or '').strip(),
                parse_subquestions(value(row, 'subquestions'), row),
                parse_publications(value(row, 'evidence'), row),
                parse_mappings(value(row, 'mappings'), row),
            )
            print(f'Row {row}: {description}; coverage={inputs["coverage_counts"]}', flush=True)
            if args.validate:
                continue
            # Historical mappings are supplied scenario associations, not semantic
            # support ground truth. Old limitations are not relabelled as SQ gaps.
            notes = ['Supplied scenario mappings used as coverage context; historical action labels are not evaluated.']
            if any(p.get('evaluation_input_source') for p in inputs['publications']):
                notes.append('Legacy pre-screened prose uses relevance 4; study limitations are preserved but not converted to subquestion gaps.')
            if any(p.get('evaluation_input_source') == 'legacy_abstract_fallback' for p in inputs['publications']):
                notes.append('Missing explicit key findings: abstract text supplied as legacy evidence fallback.')
            result = evaluate_assessment(**inputs, execution_status=args.execution_status)
            values = {'assessment_' + key: value for key, value in result.model_dump().items()}
            values.update(assessment_coverage_counts=inputs['coverage_counts'],
                          assessment_execution_status=args.execution_status, assessment_input_notes=' '.join(notes))
            for header, result_value in values.items():
                ws.cell(row, outcols[header], json.dumps(result_value, ensure_ascii=False) if isinstance(result_value, (list, dict)) else result_value)
            destination.parent.mkdir(parents=True, exist_ok=True)
            wb.save(destination)
            print(f'  Evidence sufficient: {result.evidence_sufficient}; saved {destination}')
        except Exception as exc:
            failures += 1
            print(f'  ERROR row {row}: {exc}')
    wb.close()
    return int(bool(failures))


if __name__ == '__main__':
    raise SystemExit(main())
