"""Offline checks for historical subquestion screening inputs and results."""
from archive.legacy_screening_judge import BatchScreeningResult


def validate_inputs(research_question, subquestions, publications):
    if not isinstance(research_question, str) or not research_question.strip():
        raise ValueError('A nonempty research question is required')
    ids = [sq['id'] for sq in subquestions]
    if len(ids) != len(set(ids)) or any(not isinstance(sid, str) or not sid.strip() for sid in ids):
        raise ValueError('Subquestion IDs must be unique nonempty strings')
    if any(not isinstance(sq.get('question'), str) or not sq['question'].strip() for sq in subquestions):
        raise ValueError('Subquestions need nonempty question text')
    pids = [p['publication_id'] for p in publications]
    if len(pids) != len(set(pids)):
        raise ValueError('Duplicate publication IDs')
    for publication in publications:
        for field in ('publication_id', 'title', 'abstract'):
            value = publication.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Publication {publication.get("publication_id")}: nonempty {field} required')
        associations = publication.get('retrieved_for_subquestion_ids')
        if not isinstance(associations, list) or any(not isinstance(sid, str) for sid in associations):
            raise ValueError('Explicit retrieved_for_subquestion_ids lists are required')
        if len(associations) != len(set(associations)) or set(associations) - set(ids):
            raise ValueError('Retrieval associations must be unique known subquestion IDs')


def validate_result(result, publications):
    result = BatchScreeningResult.model_validate(result.model_dump())
    ids = [item.publication_id for item in result.results]
    expected = {p['publication_id']: p for p in publications}
    if len(ids) != len(set(ids)) or set(ids) != set(expected):
        raise ValueError('Screening results contain missing, duplicate or unexpected publication IDs')
    for item in result.results:
        if len(item.key_findings) > 3 or any(not finding.strip() for finding in item.key_findings):
            raise ValueError('Invalid key findings')
        if set(item.gaps_by_subquestion) != set(expected[item.publication_id]['retrieved_for_subquestion_ids']):
            raise ValueError('Gap subquestion IDs do not match retrieval associations')
        if any(len(gaps) > 2 or any(not gap.strip() for gap in gaps) for gaps in item.gaps_by_subquestion.values()):
            raise ValueError('Invalid gap lists')
    return result
