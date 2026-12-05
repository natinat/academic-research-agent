"""Evaluate the current relevance/evidence/gap judge on supplied workbooks.

Both 'Screening annotations' and 'screening evaluation' layouts are supported.
Run --validate before a paid evaluation. Historical annotations remain intact.
"""
import argparse
import json
from pathlib import Path

from openpyxl import load_workbook
from agent.screening_judge import evaluate_screening_batch
from evaluation.current_schema import ensure_columns, output_path, subquestion_ids

SCHEMA_VERSION = 'gaps_v1'
OUTPUT_COLUMNS = [
    'current_relevance_1_4', 'current_relevant_3plus', 'current_relevance_justification',
    'current_key_findings', 'current_gaps_by_subquestion', 'current_screening_schema',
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
    name = tab or next((name for name in ('Screening annotations', 'screening evaluation') if name in wb.sheetnames), None)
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
        for candidate in ('Mapping pairs', 'Sufficiency publications backup', 'Sufficiency evaluation sample'):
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True)
    parser.add_argument('--output', help='Defaults to <input>_current_screened.xlsx')
    parser.add_argument('--tab')
    parser.add_argument('--subquestions', help='JSON file with id/question objects if not present in workbook')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--resume', action='store_true', help='Resume current-schema output, never historical predictions')
    parser.add_argument('--validate', action='store_true', help='Validate inputs without API calls or writing outputs')
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.limit is not None and args.limit < 1:
        parser.error('--batch-size and --limit must be positive')
    source = Path(args.input)
    destination = output_path(source, args.output, '_current_screened')
    if destination.exists() and not args.resume and not args.validate:
        parser.error('Output already exists; choose a new --output or explicitly --resume')
    wb = load_workbook(destination if destination.exists() and args.resume else source)
    ws, rq, subquestions, records = read_workbook_inputs(wb, args.tab, args.subquestions)
    if args.validate:
        print(f'Valid: {len(records)} publications, {len(subquestions)} subquestions, worksheet {ws.title}')
        wb.close()
        return 0
    cols = ensure_columns(ws, OUTPUT_COLUMNS)
    pending = []
    for row, publication in records:
        current = ws.cell(row, cols['current_screening_schema']).value == SCHEMA_VERSION
        if args.resume and current:
            score = parse_score(ws.cell(row, cols['current_relevance_1_4']).value)
            gaps = json.loads(ws.cell(row, cols['current_gaps_by_subquestion']).value)
            if score is None or not isinstance(gaps, dict) or set(gaps) != set(publication['retrieved_for_subquestion_ids']):
                raise ValueError(f'Invalid current-schema resume record at row {row}')
            continue
        pending.append((row, publication))
    if args.limit:
        pending = pending[:args.limit]
    print(f'To screen: {len(pending)}; judge calls: {(len(pending) + args.batch_size - 1) // args.batch_size}')
    for start in range(0, len(pending), args.batch_size):
        batch = pending[start:start + args.batch_size]
        result = evaluate_screening_batch(rq, subquestions, [p for _, p in batch])
        by_id = {p['publication_id']: row for row, p in batch}
        for item in result.results:
            row = by_id[item.publication_id]
            values = {
                'current_relevance_1_4': item.relevance_score,
                'current_relevant_3plus': int(item.relevance_score >= 3),
                'current_relevance_justification': item.relevance_justification,
                'current_key_findings': json.dumps(item.key_findings, ensure_ascii=False),
                'current_gaps_by_subquestion': json.dumps(item.gaps_by_subquestion, ensure_ascii=False),
                'current_screening_schema': SCHEMA_VERSION,
            }
            for name, item_value in values.items():
                ws.cell(row, cols[name], item_value)
        destination.parent.mkdir(parents=True, exist_ok=True)
        wb.save(destination)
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
    # Only regenerate this evaluator's own metrics sheet in the output copy.
    metrics.delete_rows(1, metrics.max_row)
    metrics.append(['Metric', 'Value'])
    for name, metric in binary_metrics(pairs).items():
        metrics.append(['Relevance ' + name, metric])
    metrics.append(['Relevance MAE (1–4)', sum(errors) / len(errors) if errors else 'Pending human annotations'])
    metrics.append(['Mapping metrics', 'Not produced: current judge extracts gaps, not semantic mappings'])
    metrics.append(['Extraction quality', 'Findings/gaps require independent human review'])
    destination.parent.mkdir(parents=True, exist_ok=True)
    wb.save(destination)
    wb.close()
    print(f'Saved: {destination}; human-labelled relevance comparisons: {len(pairs)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
