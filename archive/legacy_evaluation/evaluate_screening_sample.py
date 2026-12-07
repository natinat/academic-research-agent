"""Replay the historical subquestion Screening Judge on supplied workbooks.

Both 'Screening annotations' and 'screening evaluation' layouts are supported.
Run --validate before a paid evaluation. Historical annotations remain intact.
"""
import argparse
import hashlib
import json
from pathlib import Path

from openpyxl import load_workbook
from archive.legacy_screening_judge import BatchScreeningResult, ScreeningItem, evaluate_screening_batch
from archive.legacy_evaluation.screening_schema import validate_inputs, validate_result
from evaluation.current_schema import ensure_columns, output_path, subquestion_ids

SCHEMA_VERSION = 'gaps_v1'
OUTPUT_COLUMNS = [
    'current_relevance_1_4', 'current_relevant_3plus', 'current_relevance_justification',
    'current_key_findings', 'current_gaps_by_subquestion', 'current_screening_schema',
    'current_input_sha256',
]


def headers(ws):
    return {str(c.value).strip(): c.column for c in ws[1] if c.value is not None}


def binary_metrics(pairs):
    tp = sum(p == 1 and h == 1 for p, h in pairs)
    fp = sum(p == 1 and h == 0 for p, h in pairs)
    fn = sum(p == 0 and h == 1 for p, h in pairs)
    tn = sum(p == 0 and h == 0 for p, h in pairs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'n': len(pairs), 'TP': tp, 'FP': fp, 'FN': fn, 'TN': tn,
            'precision': precision, 'recall': recall, 'f1': f1}


def parse_score(v):
    if v is None or str(v).strip() == '':
        return None
    numeric = float(v)
    if not numeric.is_integer():
        raise ValueError(f'Human relevance score must be an integer, got {v!r}')
    score = int(numeric)
    if score not in (1, 2, 3, 4):
        raise ValueError(f'Human relevance score must be 1–4, got {v!r}')
    return score



def read_workbook_inputs(wb, tab=None, subquestions_path=None):
    name = tab or next((name for name in ('Screening annotations', 'screening evaluation', 'Sheet1') if name in wb.sheetnames), None)
    if name is None or name not in wb.sheetnames:
        raise ValueError('No screening worksheet found; use --tab')
    ws = wb[name]
    cols = headers(ws)
    needed = {'research_question', 'publication_id', 'title', 'abstract'}
    if needed - cols.keys():
        raise ValueError(f'Missing screening inputs: {sorted(needed - cols.keys())}')
    if subquestions_path:
        subquestions = json.loads(Path(subquestions_path).read_text())
    else:
        sq_text = {}
        for candidate in ('Subquestions', 'Mapping pairs', 'Sufficiency publications backup', 'Sufficiency evaluation sample'):
            if candidate not in wb.sheetnames:
                continue
            sheet = wb[candidate]
            mapping = headers(sheet)
            text_column = next((c for c in ('subquestion_text', 'subquestion') if c in mapping), None)
            if 'subquestion_id' not in mapping or not text_column:
                continue
            for row in range(2, sheet.max_row + 1):
                sid, question = sheet.cell(row, mapping['subquestion_id']).value, sheet.cell(row, mapping[text_column]).value
                if not sid or not question:
                    continue
                sid, question = str(sid).strip(), str(question).strip()
                if sid in sq_text and sq_text[sid] != question:
                    raise ValueError(f'Conflicting subquestion text for {sid}')
                sq_text[sid] = question
            if sq_text:
                break
        subquestions = [{'id': sid, 'question': text} for sid, text in sorted(sq_text.items())]
    if not isinstance(subquestions, list) or not subquestions:
        raise ValueError('Supply subquestions as a JSON list using --subquestions')
    ids = [sq['id'] for sq in subquestions]
    if len(set(ids)) != len(ids) or any(not sq.get('question') for sq in subquestions):
        raise ValueError('Subquestions must have unique IDs and text')
    association_column = next((c for c in ('retrieved_for_subquestion_ids', 'retrieved_for_SQ') if c in cols), None)
    if association_column is None:
        raise ValueError('Add a retrieved_for_subquestion_ids input column; historical judge/human mappings cannot substitute for retrieval associations')
    records, seen, questions = [], set(), set()
    for row in range(2, ws.max_row + 1):
        pid = ws.cell(row, cols['publication_id']).value
        if not pid:
            continue
        pid = str(pid)
        if pid in seen:
            raise ValueError(f'Duplicate publication ID: {pid}')
        seen.add(pid)
        rq = str(ws.cell(row, cols['research_question']).value or '').strip()
        questions.add(rq)
        associations = subquestion_ids(ws.cell(row, cols[association_column]).value)
        if set(associations) - set(ids):
            raise ValueError(f'Unknown retrieval subquestion IDs for {pid}: {associations}')
        records.append((row, {
            'publication_id': pid, 'title': str(ws.cell(row, cols['title']).value or ''),
            'abstract': str(ws.cell(row, cols['abstract']).value or ''),
            'retrieved_for_subquestion_ids': associations,
        }))
    if len(questions) != 1 or not next(iter(questions), ''):
        raise ValueError(f'Expected one nonempty research question, found {questions}')
    return ws, next(iter(questions)), subquestions, records


def input_fingerprint(rq, subquestions, publication):
    payload = {'research_question': rq, 'subquestions': subquestions, 'publication': publication}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_metrics(wb, ws, cols, records):
    pairs, errors = [], []
    for row, _ in records:
        if ws.cell(row, cols['current_screening_schema']).value != SCHEMA_VERSION:
            continue
        predicted = parse_score(ws.cell(row, cols['current_relevance_1_4']).value)
        human = parse_score(ws.cell(row, cols['human_relevance_1_4']).value) if 'human_relevance_1_4' in cols else None
        if predicted is not None and human is not None:
            pairs.append((int(predicted >= 3), int(human >= 3)))
            errors.append(abs(predicted - human))
    title = 'Current screening metrics'
    metrics = wb[title] if title in wb.sheetnames else wb.create_sheet(title)
    metrics.delete_rows(1, metrics.max_row)
    metrics.append(['Metric', 'Value'])
    for name, metric in binary_metrics(pairs).items():
        metrics.append(['Relevance ' + name, metric])
    metrics.append(['Relevance MAE (1–4)', sum(errors) / len(errors) if errors else 'Pending human annotations'])
    metrics.append(['Mapping metrics', 'Not produced: current judge extracts gaps, not semantic mappings'])
    metrics.append(['Extraction quality', 'Findings/gaps require independent human review'])
    completed = sum(ws.cell(row, cols['current_screening_schema']).value == SCHEMA_VERSION for row, _ in records)
    metrics.append(['Screened publications', completed])
    metrics.append(['Source publications', len(records)])
    metrics.append(['Evaluation status', 'Complete' if completed == len(records) else 'Partial: metrics cover saved predictions only'])
    return len(pairs)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', type=Path, help='New workbook; defaults to <input>_current_screened.xlsx')
    parser.add_argument('--tab')
    parser.add_argument('--subquestions', help='JSON file of id/question objects if not present in workbook')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true', help='Resume only validated current results matching the input')
    parser.add_argument('--validate', action='store_true', help='Preflight inputs without API calls or writing outputs')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error('--batch-size and --limit must be positive')
    destination = output_path(args.input, args.output, '_current_screened')
    if destination.exists() and not args.resume and not args.validate:
        parser.error('Output already exists; choose a new --output or explicitly --resume')
    wb = load_workbook(destination if destination.exists() and args.resume else args.input)
    try:
        ws, rq, subquestions, records = read_workbook_inputs(wb, args.tab, args.subquestions)
        validate_inputs(rq, subquestions, [p for _, p in records])
        initial_cols = headers(ws)
        # Reject invalid annotations before any judge calls, not after a paid run.
        if 'human_relevance_1_4' in initial_cols:
            for row, _ in records:
                parse_score(ws.cell(row, initial_cols['human_relevance_1_4']).value)
        if args.resume and destination.exists():
            source_wb = load_workbook(args.input)
            try:
                _, source_rq, source_sqs, source_records = read_workbook_inputs(source_wb, args.tab, args.subquestions)
                if (rq, subquestions, records) != (source_rq, source_sqs, source_records):
                    raise ValueError('Resume inputs differ from source workbook; choose a new output')
            finally:
                source_wb.close()
        if args.validate:
            print(f'Valid: {len(records)} publications, {len(subquestions)} subquestions, worksheet {ws.title}')
            return 0
        cols = ensure_columns(ws, OUTPUT_COLUMNS)
        pending = []
        for row, publication in records:
            version = ws.cell(row, cols['current_screening_schema']).value
            if args.resume and version is not None:
                if version != SCHEMA_VERSION:
                    raise ValueError(f'Unsupported resume schema at row {row}; choose a new output')
                if ws.cell(row, cols['current_input_sha256']).value != input_fingerprint(rq, subquestions, publication):
                    raise ValueError(f'Resume inputs changed or fingerprint missing at row {row}; choose a new output')
                saved = ScreeningItem(
                    publication_id=publication['publication_id'],
                    relevance_score=parse_score(ws.cell(row, cols['current_relevance_1_4']).value),
                    relevance_justification=ws.cell(row, cols['current_relevance_justification']).value,
                    key_findings=json.loads(ws.cell(row, cols['current_key_findings']).value),
                    gaps_by_subquestion=json.loads(ws.cell(row, cols['current_gaps_by_subquestion']).value),
                )
                validate_result(BatchScreeningResult(results=[saved]), [publication])
                continue
            pending.append((row, publication))
        if args.limit:
            pending = pending[:args.limit]
        print(f'To screen: {len(pending)}; judge calls: {(len(pending) + args.batch_size - 1) // args.batch_size}')
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start:start + args.batch_size]
            publications = [p for _, p in batch]
            result = validate_result(evaluate_screening_batch(rq, subquestions, publications), publications)
            by_id = {p['publication_id']: (row, p) for row, p in batch}
            # Validate the complete response before changing any output cells.
            for item in result.results:
                row, publication = by_id[item.publication_id]
                values = {
                    'current_relevance_1_4': item.relevance_score,
                    'current_relevant_3plus': int(item.relevance_score >= 3),
                    'current_relevance_justification': item.relevance_justification,
                    'current_key_findings': json.dumps(item.key_findings, ensure_ascii=False),
                    'current_gaps_by_subquestion': json.dumps(item.gaps_by_subquestion, ensure_ascii=False),
                    'current_screening_schema': SCHEMA_VERSION,
                    'current_input_sha256': input_fingerprint(rq, subquestions, publication),
                }
                for name, item_value in values.items():
                    ws.cell(row, cols[name], item_value)
                # This sample uses a display column for qualitative gap review.
                # Populate blank cells only; retain any existing reviewer notes.
                if 'jung_identified_gaps' in cols and ws.cell(row, cols['jung_identified_gaps']).value in (None, ''):
                    ws.cell(row, cols['jung_identified_gaps'], values['current_gaps_by_subquestion'])
            write_metrics(wb, ws, cols, records)
            destination.parent.mkdir(parents=True, exist_ok=True)
            wb.save(destination)
        comparisons = write_metrics(wb, ws, cols, records)
        destination.parent.mkdir(parents=True, exist_ok=True)
        wb.save(destination)
        print(f'Saved: {destination}; human-labelled relevance comparisons: {comparisons}')
        return 0
    finally:
        wb.close()


if __name__ == '__main__':
    raise SystemExit(main())
