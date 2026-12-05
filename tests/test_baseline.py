"""Baseline workflow tests using real selection/reporting and mocked transports."""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import baseline, openalex_retrieval


def work(number, abstract=True):
    return {
        'id': f'https://openalex.org/W{number}', 'title': f'Paper {number}',
        'abstract_inverted_index': {'Sleep': [0], 'evidence': [1]} if abstract else None,
        'authorships': [{'author': {'display_name': 'A. Author'}}],
        'publication_year': 2024, 'doi': f'https://doi.org/10.1234/{number}',
    }


@pytest.fixture
def services(monkeypatch):
    reply = Mock(status_code=200)
    reply.json.return_value = {'results': [work(1), work(1), work(2, False), work(3)]}
    get = Mock(return_value=reply)
    monkeypatch.setattr(openalex_retrieval.requests, 'get', get)

    def parse(**kwargs):
        claim = {'text': 'The sample supports a qualified answer.', 'citation_ids': ['W1']}
        parsed = kwargs['text_format'].model_validate({
            'claims': [claim], 'evidence_gaps': [], 'limitations': [],
            'contradictions': [], 'recommendations': [],
            'evidence_sufficient': True, 'assessment': claim,
        })
        return SimpleNamespace(output_parsed=parsed, usage=SimpleNamespace(
            input_tokens=100, output_tokens=50, total_tokens=150))

    client = Mock()
    client.__enter__ = Mock(return_value=client)
    client.__exit__ = Mock(return_value=False)
    client.responses.parse.side_effect = parse
    factory = Mock(return_value=client)
    monkeypatch.setattr(baseline, 'OpenAI', factory)
    return get, factory, client


def test_baseline_full_workflow_and_outputs(tmp_path, services):
    get, factory, client = services
    destination = tmp_path / 'baseline'
    config = baseline.BaselineConfig(min_citations=5, year_from=2020, year_to=2025,
                                     max_selected=1, max_results_per_query=4)
    state = baseline.run_baseline('Sleep question?', destination,
                                  queries=['routine sleep', 'screen time sleep'], config=config)
    assert state['execution']['status'] == 'completed'
    assert state['execution']['api_calls'] == 3
    assert state['execution']['retrieval_calls'] == 2
    assert state['execution']['tokens_used'] == 150
    assert get.call_count == 2
    assert [p['publication_id'] for p in state['selected_publications']] == ['W1']
    assert {'duplicate', 'missing_abstract', 'selection_limit'} <= {
        p['reason'] for p in state['excluded']}
    assert state['verification']['mechanical_checks_passed']
    for call in get.call_args_list:
        params = call.kwargs['params']
        assert params['per_page'] == 4
        assert 'cited_by_count:>4' in params['filter']
        assert 'from_publication_date:2020-01-01' in params['filter']
        assert 'to_publication_date:2025-12-31' in params['filter']
    context = json.loads(client.responses.parse.call_args.kwargs['input'][1]['content'])
    assert context['research_question'] == 'Sleep question?'
    assert [p['publication_id'] for p in context['publications']] == ['W1']
    assert factory.call_count == 1
    for filename in ('state.json', 'evidence.json', 'evidence.csv', 'verification.json',
                     'report.md', 'human_review.csv', 'synthesis_request.json'):
        assert (destination / filename).is_file()
    saved = json.loads((destination / 'state.json').read_text())
    assert saved['execution']['status'] == 'completed'
    assert 'Paper 1' in (destination / 'report.md').read_text()
    assert 'qualified answer' in (destination / 'human_review.csv').read_text()


def test_no_eligible_evidence_skips_synthesis(tmp_path, services):
    get, factory, _ = services
    get.return_value.json.return_value = {'results': [work(2, False)]}
    state = baseline.run_baseline('Sleep?', tmp_path / 'empty')
    assert state['execution']['status'] == 'no_evidence'
    assert state['selected_publications'] == []
    factory.assert_not_called()
    assert state['excluded'][0]['reason'] == 'missing_abstract'


@pytest.mark.parametrize('stage', ['retrieval', 'synthesis'])
def test_failure_saves_partial_state(tmp_path, services, stage):
    get, _, client = services
    if stage == 'retrieval':
        get.side_effect = RuntimeError('Simulated failure')
    else:
        client.responses.parse.side_effect = RuntimeError('Simulated failure')
    destination = tmp_path / stage
    state = baseline.run_baseline('Sleep?', destination)
    assert state['execution']['status'] == 'failed'
    assert state['failure'] == {'stage': stage, 'type': 'RuntimeError'}
    saved = json.loads((destination / 'state.json').read_text())
    assert saved['failure'] == state['failure']
    assert bool(saved['selected_publications']) == (stage == 'synthesis')


def test_request_budget_reserves_synthesis(tmp_path, services):
    get, _, client = services
    config = baseline.BaselineConfig(max_api_calls=2)
    state = baseline.run_baseline('Sleep?', tmp_path / 'limited',
                                  queries=['first query', 'second query'], config=config)
    assert get.call_count == client.responses.parse.call_count == 1
    assert state['execution']['api_calls'] == 2
    assert state['synthesis'] is not None


def test_existing_output_directory_is_preserved(tmp_path, services):
    get, factory, _ = services
    marker = tmp_path / 'keep.txt'
    marker.write_text('Existing run')
    with pytest.raises(FileExistsError):
        baseline.run_baseline('Sleep?', tmp_path)
    assert marker.read_text() == 'Existing run'
    get.assert_not_called()
    factory.assert_not_called()


def test_malformed_response_is_saved_as_failure_not_no_evidence(tmp_path, services):
    get, factory, _ = services
    get.return_value.json.return_value = {'error': 'Unexpected payload'}
    destination = tmp_path / 'malformed'
    state = baseline.run_baseline('Sleep?', destination)
    assert state['execution']['status'] == 'failed'
    assert state['failure'] == {'stage': 'retrieval', 'type': 'OpenAlexResponseError'}
    assert state['search_history'][0]['status'] == 'failed'
    assert state['execution']['api_calls'] == 1
    factory.assert_not_called()
    assert json.loads((destination / 'state.json').read_text())['failure'] == state['failure']
