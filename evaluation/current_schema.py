"""Shared adapters for current judge evaluations; historical inputs stay intact."""
import json
import re
from pathlib import Path

def output_path(source, output, suffix):
    source = Path(source)
    destination = Path(output) if output else source.with_name(source.stem + suffix + source.suffix)
    if source.resolve() == destination.resolve():
        raise ValueError('Output must differ from input')
    return destination


def ensure_columns(ws, names):
    columns = {str(c.value).strip(): c.column for c in ws[1] if c.value is not None}
    for name in names:
        if name not in columns:
            columns[name] = ws.max_column + 1
            ws.cell(1, columns[name], name)
    return columns


def subquestion_ids(value):
    if value is None or not str(value).strip():
        return []
    if isinstance(value, list):
        return list(dict.fromkeys(str(x) for x in value))
    text = str(value).strip()
    if text.startswith('['):
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise ValueError('Retrieval associations must be an ID list')
        return subquestion_ids(parsed)
    return list(dict.fromkeys(x for x in re.split(r'[,;\s]+', text) if x))


def assessment_inputs(research_question, subquestions, publications, mappings):
    """Adapt supplied scenario associations, without inventing semantic support."""
    from archive.legacy_planner import ResearchPlan, Subquestion

    plan = ResearchPlan(
        research_question=research_question,
        subquestions=[Subquestion(id=sid, question=question) for sid, question in subquestions],
        search_queries=[], reasoning='Supplied evaluation scenario; no search planning performed.',
    )
    ids = [sq.id for sq in plan.subquestions]
    if not research_question or not ids or len(ids) != len(set(ids)):
        raise ValueError('Research question and unique subquestions are required')
    if set(mappings) - set(ids):
        raise ValueError('Unknown subquestion IDs in supplied associations')
    known = {p['publication_id'] for p in publications}
    if len(known) != len(publications):
        raise ValueError('Duplicate publication IDs')
    if any((p.get('relevance_score') or 0) < 3 for p in publications):
        raise ValueError('Assessment inputs must be screened-relevant publications')
    missing = set(pid for values in mappings.values() for pid in values) - known
    if missing:
        raise ValueError('Mapped publication IDs missing from exported evidence: ' + ', '.join(sorted(missing))
                         + '. The workbook evidence may have been truncated by Excel; use complete JSON evidence.')
    for publication in publications:
        for field in ('title', 'abstract'):
            value = publication.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Assessment verification requires a nonempty {field} for every publication.')
    normalised = {sid: list(dict.fromkeys(mappings.get(sid, []))) for sid in ids}
    return {
        'plan': plan, 'publications': publications, 'publication_mappings': normalised,
        'coverage_counts': {sid: len(values) for sid, values in normalised.items()},
    }
