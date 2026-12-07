"""Real pipeline and SDK parsing; only HTTP responses are replaced locally."""
import json
import csv
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

try:
    import httpx2 as httpx
except ImportError:
    import httpx
import pytest
import requests
from openai import OpenAI
from pydantic import ValidationError

from agent import input_parser
from archive import legacy_assessment_judge as assessment_judge, legacy_planner
from archive import legacy_controller as controller, legacy_main as main, legacy_screening_judge as screening_judge
from agent.Experiments import planner_query_formats
from agent.openalex_retrieval import OpenAlexResponseError
from archive.legacy_shared_state import ResearchState
from tests.api_schema_checks import assert_closed_schema

RQ = 'How do research agents support literature exploration?'
SQS = [{'id': 'subq1', 'question': RQ}]
INITIAL_QUERY = '"research agents" "literature exploration"'


@pytest.fixture
def service(monkeypatch, tmp_path):
    calls = []
    settings = {'scenario': 'coverage', 'bad': None, 'requeries': 0}

    def respond(request):
        data = json.loads(request.content)
        if request.url.path.endswith('/chat/completions'):
            schema = data['response_format']['json_schema']
            calls.append(schema['name'])
            assert_closed_schema(schema['schema'])
            payload = {'research_question': RQ, 'min_citations': 5, 'year_from': 2015, 'year_to': 2026}
            return httpx.Response(200, json={
                'id': 'chatcmpl-offline', 'object': 'chat.completion', 'created': 0,
                'model': data['model'],
                'choices': [{'index': 0, 'finish_reason': 'stop', 'message': {
                    'role': 'assistant', 'content': json.dumps(payload), 'refusal': None,
                }}], 'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20},
            })
        assert request.url.path.endswith('/responses')
        schema = data['text']['format']
        calls.append(schema['name'])
        assert_closed_schema(schema['schema'])
        context = json.loads(data['input'][1]['content'])
        if schema['name'] == 'QueryPlan':
            assert data['input'][0]['content'] == planner_query_formats.PLANNER_SYSTEM_PROMPT
            assert context == {'research_question': RQ, 'search_strategy': 'Q2',
                               'identified_issues': [], 'previous_queries': []}
            payload = {'query': INITIAL_QUERY, 'justification': 'Preserve the two search phrases.'}
        elif schema['name'] == 'ResearchPlan':
            assert context['mode'] == 'requery'
            settings['requeries'] += 1
            queries = {f'target_{i}': {'query': f'requery {sq} {settings["requeries"]}', 'subquestion_id': sq}
                       for i, sq in enumerate(context['targets'], 1)}
            if settings['bad'] == 'unknown_id':
                queries['target_1']['subquestion_id'] = 'subq999'
            if settings['bad'] == 'duplicate_query':
                queries['target_1']['query'] = INITIAL_QUERY
            payload = {'research_question': RQ, 'subquestions': SQS, 'search_queries': queries, 'reasoning': 'Synthetic plan'}
        elif schema['name'] == 'BatchScreeningResponse':
            payload = {'results': [{
                'publication_id': p['publication_id'], 'relevance_score': 4,
                'relevance_justification': 'Synthetic relevance', 'key_findings': ['Synthetic finding'],
                'gaps_by_subquestion': [{'subquestion_id': sq['id'], 'gaps': []} for sq in p['subquestions']],
            } for p in context['publications']]}
            if settings['bad'] == 'missing_field':
                del payload['results'][0]['gaps_by_subquestion']
            if settings['bad'] == 'duplicate_gap':
                payload['results'][0]['gaps_by_subquestion'] *= 2
            payload['results'] = {f'publication_{i}': item for i, item in enumerate(payload['results'], 1)}
        elif schema['name'] == 'BaselineSynthesis':
            assert all('gaps_by_subquestion' in p for p in context['publications'])
            assert all(p.get('abstract') for p in context['publications'])
            ids = [p['publication_id'] for p in context['publications']]
            claim = {'text': 'Synthetic synthesis of retrieved evidence.', 'citation_ids': ids[:1]}
            payload = {'claims': [claim], 'evidence_gaps': [], 'limitations': [],
                       'contradictions': [], 'recommendations': [], 'assessment': claim,
                       'evidence_sufficient': False}
            if settings['bad'] == 'assessment_field':
                del payload['evidence_sufficient']
        else:
            raise AssertionError(f'Unexpected schema: {schema["name"]}')
        text = '{invalid json' if settings['bad'] == 'invalid_json' else json.dumps(payload)
        return httpx.Response(200, json={
            'id': f'resp-offline-{len(calls)}', 'object': 'response', 'created_at': 0,
            'status': 'completed', 'model': data['model'], 'error': None, 'incomplete_details': None,
            'output': [{'id': 'msg-offline', 'type': 'message', 'status': 'completed', 'role': 'assistant',
                        'content': [{'type': 'output_text', 'text': text, 'annotations': []}]}],
            'usage': {'input_tokens': 10, 'output_tokens': 10, 'total_tokens': 20},
        })

    def openalex(session, request, **kwargs):
        assert urlsplit(request.url).netloc == 'api.openalex.org'
        params = parse_qs(urlsplit(request.url).query)
        assert 'cited_by_count:>4' in params['filter'][0]
        assert 'from_publication_date:2015-01-01' in params['filter'][0]
        assert 'to_publication_date:2026-12-31' in params['filter'][0]
        query = params['search'][0]
        calls.append('OpenAlex:' + query)
        if settings['bad'] == 'openalex_failure' and query.startswith('requery '):
            response = requests.Response()
            response.status_code = 400
            response._content = b'{"error": "synthetic invalid request"}'
            response.request = request
            return response
        scenario = settings['scenario']
        ids = []
        if scenario != 'no_results':
            if query == INITIAL_QUERY:
                ids = ['subq1_a'] if scenario in ('requery', 'undercovered') else ['subq1_a', 'subq1_b']
            else:
                sq = query.split()[1]
                ids = [sq + '_a'] if scenario == 'undercovered' else [sq + '_a', sq + '_b']
        # Keep synthetic data in the actual OpenAlex ID format so response
        # validation is exercised without bypassing it in end-to-end tests.
        work_ids = {f'subq{i}_{suffix}': f'https://openalex.org/W{i}{number}'
                    for i in range(1, 4) for number, suffix in enumerate(('a', 'b'), 1)}
        works = [{'id': work_ids[pid], 'title': f'Synthetic {pid}', 'abstract_inverted_index': {'Synthetic': [0], 'finding': [1]},
                  'authorships': [{'author': {'display_name': 'Synthetic Author'}}],
                  'publication_year': 2020, 'doi': f'https://doi.org/offline-{pid}',
                  'type': 'article', 'cited_by_count': 10} for pid in ids]
        response = requests.Response()
        response.status_code = 200
        payload = ({'unexpected': 'missing results'} if settings['bad'] == 'openalex_schema'
                   and query.startswith('requery ') else {'results': works})
        response._content = json.dumps(payload).encode()
        response.request = request
        return response

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        with OpenAI(api_key='offline-test-key', http_client=http, max_retries=0) as sdk:
            monkeypatch.setattr(input_parser, 'OpenAI', lambda **kwargs: sdk)
            for module in (planner_query_formats, legacy_planner, screening_judge, assessment_judge):
                monkeypatch.setattr(module, 'client', sdk)
            monkeypatch.setattr(requests.Session, 'send', openalex)
            monkeypatch.setattr(controller, '__file__', str(tmp_path / 'agent' / 'controller.py'))
            settings.update(calls=calls, reports=tmp_path / 'reports')
            yield settings


def invoke(service, *options):
    return main.main(['--question', RQ, '--reports-dir', str(service['reports']), *options])


@pytest.mark.parametrize('scenario,options,status,history', [
    ('coverage', [], 'coverage_met', 1),
    ('requery', ['--max-iterations', '2'], 'coverage_met', 2),
    ('undercovered', ['--max-iterations', '1'], 'operational_limit_reached', 1),
    ('coverage', ['--max-api-calls', '1'], 'operational_limit_reached', 0),
    ('coverage', ['--max-api-calls', '2'], 'operational_limit_reached', 1),
    ('coverage', ['--max-api-calls', '3'], 'coverage_met', 1),
    ('coverage', ['--max-tokens', '1'], 'operational_limit_reached', 0),
    ('no_results', ['--max-iterations', '2'], 'operational_limit_reached', 2),
])
def test_pipeline_round_trip(service, scenario, options, status, history):
    service['scenario'] = scenario
    assert invoke(service, *options) == 0
    paths = list(service['reports'].glob('research_state_*.json'))
    assert len(paths) == 1
    state = ResearchState.model_validate_json(paths[0].read_text())
    review = Path(state.human_review_path)
    assert review.is_file()
    with review.open(newline='') as file:
        review_rows = list(csv.DictReader(file))
    if state.assessment_results.get('assessment_status') == 'completed':
        assert review_rows
        assert all(row['citation_ids'] and 'Synthetic finding' in row['evidence'] for row in review_rows)
        assert all(row['score'] == '' and row['correct_attribution'] == '' for row in review_rows)
    else:
        assert review_rows == []
    assert state.execution.status == status
    assert len(state.search_history) == history
    assert state.plan['subquestions'] == SQS
    assert state.plan['search_queries'] == [{'query': INITIAL_QUERY, 'subquestion_ids': ['subq1']}]
    assert state.plan['research_question'] == RQ
    assert state.draft_report
    reports = list(service['reports'].glob('literature_report_*.txt'))
    assert len(reports) == 1 and reports[0].read_text() == state.draft_report
    assert state.execution.api_calls == len(service['calls']) - 1  # Input parser is not controller-tracked.
    if scenario == 'requery':
        assert len(state.publications) == 2
        assert all(q.subquestion_ids == ['subq1'] for q in state.search_history if q.iteration == 2)
    if state.assessment_results.get('assessment_status') == 'completed':
        assert state.assessment_results['evidence_sufficient'] is False
        assert all(p.gaps_by_subquestion for p in state.publications)
    if options in (['--max-api-calls', '1'], ['--max-api-calls', '2'], ['--max-api-calls', '3'], ['--max-tokens', '1']):
        assert 'BaselineSynthesis' not in service['calls']
    if options == ['--max-api-calls', '2']:
        assert len(state.publications) == 2
        assert all(p.relevance_score is None for p in state.publications)


@pytest.mark.parametrize('bad,scenario,error,stage', [
    ('unknown_id', 'requery', ValidationError, 'controller'),
    ('duplicate_query', 'requery', ValueError, 'controller'),
    ('missing_field', 'coverage', ValidationError, 'controller'),
    ('duplicate_gap', 'coverage', ValueError, 'controller'),
    ('assessment_field', 'coverage', ValidationError, 'controller'),
    ('invalid_json', 'coverage', ValidationError, 'controller'),
    ('openalex_failure', 'requery', requests.HTTPError, 'controller'),
    ('openalex_schema', 'requery', OpenAlexResponseError, 'controller'),
])
def test_bad_api_responses_fail_with_partial_snapshot(service, bad, scenario, error, stage):
    service.update(bad=bad, scenario=scenario)
    with pytest.raises(error):
        invoke(service, *(['--max-iterations', '2'] if scenario == 'requery' else []))
    assert not list(service['reports'].glob('research_state_*.json'))
    paths = list(service['reports'].glob('failed_research_state_*.json'))
    assert len(paths) == 1
    saved = json.loads(paths[0].read_text())
    assert saved['state']['execution']['status'] == 'failed'
    assert saved['failure']['stage'] == stage
    assert saved['failure']['type'] == error.__name__
    if bad != 'invalid_json':
        assert saved['state']['publications']
        assert saved['state']['search_history']
    if bad in ('unknown_id', 'duplicate_query', 'assessment_field'):
        assert saved['state']['publications'][0]['key_findings']
    assert paths[0].with_suffix('.txt').exists()


def test_network_guard_blocks_accidental_connections():
    import socket
    with pytest.raises(AssertionError, match='Network access blocked'):
        socket.create_connection(('example.invalid', 443))
