"""Offline review exports preserve attribution and leave human judgments blank."""
import csv
from copy import deepcopy

import pytest

from agent.baseline_report import HUMAN_REVIEW_FIELDS, save_adaptive_human_review, save_human_review


def state():
    claim = {'text': 'A saved finding.', 'citation_ids': ['https://openalex.org/W1', 'W2']}
    return {'assessment_results': {'assessment_format_version': 2, 'assessment_status': 'completed',
        'claims': [claim], 'evidence_gaps': [], 'limitations': [], 'contradictions': [],
        'recommendations': [], 'assessment': dict(claim, text='An overall assessment.'),
        'evidence_sufficient': False}, 'publications': [
            {'publication_id': 'https://openalex.org/W1', 'abstract': 'First source abstract.', 'relevance_score': 4},
            {'publication_id': 'W2', 'abstract': 'Second source abstract.', 'relevance_score': 3},
            {'publication_id': 'W3', 'abstract': 'Irrelevant abstract.', 'relevance_score': 1}]}


def test_adaptive_and_baseline_share_columns_and_keep_exact_citations(tmp_path):
    value = state()
    before = deepcopy(value)
    path = tmp_path / 'human_review.csv'
    assert save_adaptive_human_review(value, path) == 2
    assert value == before
    with path.open(newline='') as file:
        reader = csv.DictReader(file)
        assert reader.fieldnames == HUMAN_REVIEW_FIELDS
        rows = list(reader)
    assert [r['kind'] for r in rows] == ['claims', 'assessment']
    assert rows[0]['citation_ids'] == 'https://openalex.org/W1; W2'
    assert rows[0]['evidence'] == 'W1: First source abstract.\n\nW2: Second source abstract.'
    assert 'Irrelevant' not in rows[0]['evidence']
    assert all(row[key] == '' for row in rows for key in
               ('score', 'correct_attribution', 'supporting_quote', 'reviewer', 'review_date', 'notes'))
    baseline = tmp_path / 'baseline.csv'
    save_human_review(value['assessment_results'], value['publications'][:2], baseline)
    assert baseline.read_bytes() == path.read_bytes()


@pytest.mark.parametrize('status', ['pending', 'failed', 'skipped_budget', 'no_evidence'])
def test_unavailable_assessment_produces_headers_only(tmp_path, status):
    value = state()
    value['assessment_results']['assessment_status'] = status
    path = tmp_path / 'review.csv'
    assert save_adaptive_human_review(value, path) == 0
    with path.open(newline='') as file:
        assert list(csv.reader(file)) == [HUMAN_REVIEW_FIELDS]


def test_review_never_overwrites_existing_annotations(tmp_path):
    path = tmp_path / 'review.csv'
    path.write_text('Existing reviewer annotation')
    with pytest.raises(FileExistsError):
        save_adaptive_human_review(state(), path)
    assert path.read_text() == 'Existing reviewer annotation'


def test_unknown_citation_remains_visible_and_text_is_spreadsheet_safe(tmp_path):
    value = state()
    value['assessment_results']['claims'] = [{'text': '=untrusted text', 'citation_ids': ['W999']}]
    path = tmp_path / 'review.csv'
    save_adaptive_human_review(value, path)
    with path.open(newline='') as file:
        row = next(csv.DictReader(file))
    assert row['text'] == "'=untrusted text"
    assert row['citation_ids'] == 'W999'
    assert row['evidence'] == 'W999: [not selected]'
