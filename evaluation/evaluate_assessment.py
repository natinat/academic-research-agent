"""Workbook evaluation of the current post-loop Assessment Judge.

Default input: explicit screened findings and gaps in JSON publication records.
--list/--validate are offline. --legacy-input explicitly enables the old prose
workbook adapter. The previous evaluator is in archive/evaluate_assessment.py.
No planning, screening, retrieval or controller action evaluation is performed.
"""
import argparse
import json
import re
from pathlib import Path

from openpyxl import load_workbook
from agent.assessment_judge import ASSESSMENT_FORMAT_VERSION, EvidenceAssessment, evaluate_assessment
from agent.baseline_report import synthesis_response_format
from evaluation.current_schema import assessment_inputs, ensure_columns, output_path

TAB = 'Assessment evaluation'
HEADERS = {
    'research_question': 'research_question', 'subquestions': 'all_existing_subquestions',
    'description': 'scenario_description', 'mappings': 'publication_mappings',
    'evidence': 'screened_publication_evidence',
}
# The current judge's schema is the source of truth for output field names.
OUTPUT_HEADERS = ['assessment_' + name for name in EvidenceAssessment.model_fields] + [
    'assessment_coverage_counts', 'assessment_execution_status', 'assessment_input_notes',
    'assessment_format_version', 'assessment_status',
    'assessment_error_type',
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


def canonical_id(value, legacy=False):
    text = str(value)
    if re.fullmatch(r'subq[1-9]\d*', text):
        return text
    if legacy and re.fullmatch(r'(?:sq|subq)[1-9]\d*', text, re.I):
        return 'subq' + re.search(r'\d+$', text).group()
    raise ValueError('Subquestion IDs must use subq1 format. Use --legacy-input for historical SQ IDs.')


def parse_subquestions(value, row, legacy=False):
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
                match = re.match(r"^((?:subq|sq)[1-9]\d*)\s*[:.\-]\s*(.+)$", entry.strip(), re.I)
                if not match:
                    raise ValueError(f"Row {row}: subquestion {index} needs a subq ID")
                result.append((canonical_id(match.group(1), legacy), match.group(2)))
            else:
                result.append((canonical_id(entry["id"], legacy), str(entry["question"])))
        return result
    # Supports "subq1: question" or "subq1. question" per line.
    parts = re.split(r"\n(?=\s*(?:subq|sq)[1-9]\d*\s*[:.\-])", str(value).strip(), flags=re.I)
    parsed = []
    for part in parts:
        match = re.match(r"^\s*((?:subq|sq)[1-9]\d*)\s*[:.\-]\s*(.*?)\s*$", part, re.I | re.S)
        if not match:
            raise ValueError(f"Row {row}: cannot parse subquestions. Use JSON or 'subq1: ...' per line.")
        parsed.append((canonical_id(match.group(1), legacy), match.group(2).strip()))
    return parsed


def parse_mappings(value, row, legacy=False):
    if not value or not str(value).strip():
        return {}
    try:
        data = json.loads(str(value))
    except (ValueError, TypeError):
        data = None
    if isinstance(data, dict):
        result = {}
        for key, values in data.items():
            sid = canonical_id(key, legacy)
            if sid in result:
                raise ValueError('Duplicate mapping after legacy ID conversion')
            if not isinstance(values, list):
                raise ValueError('Publication mapping values must be lists')
            result[sid] = [str(x) for x in values]
        return result
    # Supports "subq1: S001, S002" on separate lines.
    result = {}
    for line in str(value).splitlines():
        if not line.strip():
            continue
        match = re.match(r"^\s*((?:subq|sq)[1-9]\d*)\s*[:=]\s*(.*)$", line, re.I)
        if not match:
            raise ValueError(f"Row {row}: cannot parse mappings: {line[:100]!r}")
        sid = canonical_id(match.group(1), legacy)
        if sid in result:
            raise ValueError('Duplicate publication mapping')
        result[sid] = re.findall(r"\bS\d+\b", match.group(2), re.I)
    return result


def parse_publications(value, row, legacy=False):
    """Parse the spreadsheet's plain-text S001 | URL | Title evidence blocks."""
    if not value or str(value).strip().lower() == "none":
        return []
    if isinstance(value, list) or str(value).lstrip().startswith('['):
        data = structured(value, 'screened_publication_evidence', row)
        if not isinstance(data, list):
            raise ValueError(f'Row {row}: expected a JSON publication list')
        return data
    if not legacy:
        raise ValueError(f'Row {row}: publications must be a JSON list with key_findings and gaps_by_subquestion. Use --legacy-input only for the historical prose workbook.')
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
            "abstract": abstract,
            "source_url": url.strip(),
            "key_findings": [findings] if findings else ([abstract] if abstract else []),
            "limitations": [limitations] if limitations else [],
            "relevance_score": 4,
            "gaps_by_subquestion": {},
            "evaluation_input_source": "legacy_screened_prose" if findings else "legacy_abstract_fallback",
        })
    return publications


def prepare_scenario(research_question, subquestions, publications, mappings, row):
    inputs = assessment_inputs(research_question, subquestions, publications, mappings)
    known_ids = {sq.id for sq in inputs['plan'].subquestions}
    for publication in publications:
        pid = publication['publication_id']
        if not isinstance(pid, str) or not pid.strip() or not isinstance(publication.get('title'), str) or not publication['title'].strip():
            raise ValueError(f'Row {row}: publication IDs and titles must be nonempty strings')
        if publication.get('relevance_score') not in (3, 4):
            raise ValueError(f'Row {row}: {pid} must have a current screened-relevant score (3 or 4)')
        findings = publication.get('key_findings')
        if not isinstance(findings, list) or any(not isinstance(x, str) or not x.strip() for x in findings):
            raise ValueError(f'Row {row}: {pid} needs an explicit key_findings string list')
        gaps = publication.get('gaps_by_subquestion')
        if not isinstance(gaps, dict) or set(gaps) - known_ids:
            raise ValueError(f'Row {row}: {pid} needs gaps_by_subquestion keyed by known IDs')
        if any(not isinstance(items, list) or any(not isinstance(x, str) or not x.strip() for x in items)
               for items in gaps.values()):
            raise ValueError(f'Row {row}: {pid} gap values must be string lists')
    return inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='New workbook; defaults to <input>_current_assessed.xlsx')
    parser.add_argument('--tab', default=TAB)
    parser.add_argument('--rows', nargs='+', type=int)
    parser.add_argument('--execution-status', default='evaluation_scenario', help='Fallback hypothetical context; a row execution_status takes precedence')
    parser.add_argument('--legacy-input', action='store_true', help='Explicitly allow the historical prose evidence adapter')
    parser.add_argument('--list', action='store_true', help='List rows without judge calls or writing outputs')
    parser.add_argument('--validate', action='store_true', help='Validate all selected inputs without judge calls or writing outputs')
    args = parser.parse_args(argv)
    destination = output_path(args.input, args.output, '_current_assessed')
    if not (args.list or args.validate) and destination.exists():
        parser.error('Output already exists; choose a new --output to preserve results')
    wb = load_workbook(args.input)
    try:
        if args.tab not in wb.sheetnames:
            parser.error(f'Tab {args.tab!r} not found. Available: {wb.sheetnames}')
        ws = wb[args.tab]
        columns = {str(c.value).strip().lower(): c.column for c in ws[1] if c.value is not None}
        aliases = dict(HEADERS)
        # Preferred current-schema input names; historical aliases stay supported.
        if 'subquestions' in columns:
            aliases['subquestions'] = 'subquestions'
        if 'publications' in columns:
            aliases['evidence'] = 'publications'
        absent = [header for header in aliases.values() if header.lower() not in columns]
        if absent:
            parser.error(f'Missing expected input headers: {absent}')
        def value(row, key):
            return ws.cell(row, columns[aliases[key].lower()]).value
        rows = list(dict.fromkeys(args.rows or [r for r in range(2, ws.max_row + 1)
                                               if value(r, 'description') is not None]))
        if not rows or any(r < 2 or r > ws.max_row for r in rows):
            parser.error('Select existing scenario rows (starting at row 2)')
        if args.list:
            for row in rows:
                print(f"Row {row}: {value(row, 'description')}")
            return 0

        prepared = []
        # Preflight every selected scenario before making any paid call.
        for row in rows:
            try:
                inputs = prepare_scenario(
                    str(value(row, 'research_question') or '').strip(),
                    parse_subquestions(value(row, 'subquestions'), row, args.legacy_input),
                    parse_publications(value(row, 'evidence'), row, args.legacy_input),
                    parse_mappings(value(row, 'mappings'), row, args.legacy_input), row,
                )
                status = ws.cell(row, columns['execution_status']).value if 'execution_status' in columns else args.execution_status
                if not isinstance(status, str) or not status.strip():
                    raise ValueError('execution_status must be nonempty text')
                prepared.append((row, inputs, status))
                print(f"Row {row}: {value(row, 'description')}; coverage={inputs['coverage_counts']}")
            except (ValueError, TypeError, KeyError) as error:
                print(f'ERROR row {row}: {error}')
                return 1
        if args.validate:
            return 0

        outcols = ensure_columns(ws, OUTPUT_HEADERS)
        failures = 0
        for row, inputs, status in prepared:
            try:
                notes = ['Supplied scenario associations provide coverage context; controller action labels are not evaluated.']
                legacy = [p for p in inputs['publications'] if p.get('evaluation_input_source')]
                if legacy:
                    notes.append('Explicit legacy adapter: pre-screened prose assigned relevance 4; study limitations are not relabelled as subquestion gaps.')
                if any(p.get('evaluation_input_source') == 'legacy_abstract_fallback' for p in legacy):
                    notes.append('Legacy abstract fallback used where explicit findings were absent.')
                result = (evaluate_assessment(**inputs, execution_status=status)
                          if inputs['publications'] else None)
                # Validate before writing cells, so incomplete results cannot mark a row successful.
                if result is None:
                    if inputs['publications']:
                        raise ValueError('Assessment returned no result for nonempty evidence')
                    values = {'assessment_' + key: None for key in EvidenceAssessment.model_fields}
                    values['assessment_evidence_sufficient'] = False
                else:
                    result = synthesis_response_format(inputs['publications']).model_validate(result.model_dump())
                    values = {'assessment_' + key: item for key, item in result.model_dump().items()}
                values.update(assessment_coverage_counts=inputs['coverage_counts'],
                              assessment_execution_status=status, assessment_input_notes=' '.join(notes),
                              assessment_format_version=ASSESSMENT_FORMAT_VERSION,
                              assessment_status='no_evidence' if result is None else 'completed',
                              assessment_error_type=None)
                for header, item in values.items():
                    ws.cell(row, outcols[header]).value = json.dumps(item, ensure_ascii=False) if isinstance(item, (list, dict)) else item
                destination.parent.mkdir(parents=True, exist_ok=True)
                wb.save(destination)
                print(f"Row {row}: status={values['assessment_status']}; saved {destination}")
            except Exception as error:
                failures += 1
                # Do not leave previous predictions looking current after a failure.
                for field in EvidenceAssessment.model_fields:
                    ws.cell(row, outcols['assessment_' + field]).value = None
                for header, item in {
                    'assessment_format_version': ASSESSMENT_FORMAT_VERSION,
                    'assessment_status': 'failed', 'assessment_error_type': type(error).__name__,
                    'assessment_coverage_counts': json.dumps(inputs['coverage_counts']),
                    'assessment_execution_status': status,
                    'assessment_input_notes': ' '.join(notes),
                }.items():
                    ws.cell(row, outcols[header]).value = item
                destination.parent.mkdir(parents=True, exist_ok=True)
                wb.save(destination)
                print(f'ERROR row {row}: {type(error).__name__}; failed row saved to {destination}')
        return int(bool(failures))
    finally:
        wb.close()


if __name__ == '__main__':
    raise SystemExit(main())
