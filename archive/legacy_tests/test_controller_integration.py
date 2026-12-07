"""Offline integration tests for the new Controller. No network calls.

Run from project root: python -m pytest -q archive/legacy_tests/test_controller_integration.py
"""
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock
import sys
import types

# Permit offline imports when the OpenAI SDK is unavailable in the test runner.
try:
    from openai import OpenAI
except ImportError:
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = lambda *args, **kwargs: object()
    sys.modules["openai"] = fake_openai

import pytest

from archive import legacy_controller as module
from agent.planner import ResearchPlan, SearchQuery, Subquestion
from archive.legacy_shared_state import ResearchState

RQ = 'How can agents support academic literature exploration?'
SQS = [Subquestion(id=f'subq{i}', question=f'Aspect {i}?') for i in range(1, 4)]
INITIAL = ResearchPlan(research_question=RQ, subquestions=SQS,
                       search_queries=[SearchQuery(query=f'initial {i}', subquestion_ids=[f'subq{i}']) for i in range(1, 4)],
                       reasoning='Three complementary aspects')


def paper(pid):
    return {'publication_id': pid, 'title': f'Paper {pid}', 'abstract': f'Abstract {pid}',
            'authors': 'Author A', 'doi': f'https://doi.org/{pid}'}


def screening(*, publications, **kwargs):
    results = []
    for p in publications:
        results.append(SimpleNamespace(publication_id=p['publication_id'], relevance_score=4,
                                       relevance_justification='Relevant', key_findings=['Finding'],
                                       gaps_by_subquestion={
                                           sqid: [f'Gap for {sqid}']
                                           for sqid in p.get('retrieved_for_subquestion_ids', [])
                                       }))
    return SimpleNamespace(results=results)


@pytest.fixture
def harness(monkeypatch, tmp_path):
    calls = {'planner': [], 'retrieval': [], 'assessment': []}

    def plan(request, tracker=None):
        calls['planner'].append(request)
        if request.mode == 'initial':
            return INITIAL
        return ResearchPlan(research_question=RQ, subquestions=SQS,
                            search_queries=[SearchQuery(query=f'requery {sq}', subquestion_ids=[sq]) for sq in request.targets],
                            reasoning='Targeted refinement')

    def retrieval(*, query, **kwargs):
        tracker = kwargs.get('tracker')
        if tracker is not None:
            tracker.check_budget()
            tracker.record_openalex_call()
        calls['retrieval'].append(query)
        return deepcopy(harness.results.get(query, []))

    def assessment(**kwargs):
        calls['assessment'].append(kwargs)
        return SimpleNamespace(model_dump=lambda: {'claims': [], 'evidence_gaps': [], 'limitations': [],
            'contradictions': [], 'recommendations': [], 'assessment': {'text': 'Evidence considered', 'citation_ids': ['W1']}, 'evidence_sufficient': False})

    def initial_plan(controller, question):
        return plan(module.LegacyPlannerRequest(original_rq=question, mode='initial'), tracker=controller.tracker)

    monkeypatch.setattr(module.ResearchController, '_initial_plan', initial_plan)
    monkeypatch.setattr(module, 'plan_legacy_research', plan)
    monkeypatch.setattr(module, 'search_openalex', retrieval)
    monkeypatch.setattr(module, 'evaluate_screening_batch', screening)
    monkeypatch.setattr(module, 'evaluate_assessment', assessment)
    monkeypatch.setattr(module, 'write_report', lambda state, output_path=None: 'Mock report')
    harness.results = {}
    harness.calls = calls
    return harness


def run(max_iterations=2, max_api_calls=50, max_tokens=100000):
    state = ResearchState(research_question=RQ).model_dump()
    return module.ResearchController(max_iterations=max_iterations, max_api_calls=max_api_calls,
                                     max_tokens=max_tokens).run(RQ, state)


def test_coverage_met_stops_without_requery(harness):
    for i in range(1, 4):
        harness.results[f'initial {i}'] = [paper(f'subq{i}_a'), paper(f'subq{i}_b')]
    result = run()
    assert result['execution']['status'] == 'coverage_met'
    assert result['assessment_results']['coverage_counts'] == {'subq1': 2, 'subq2': 2, 'subq3': 2}
    assert [p.mode for p in harness.calls['planner']] == ['initial']
    assert len(harness.calls['assessment']) == 1
    assert result['execution']['iteration'] == 1
    assert result['assessment_results']['evidence_sufficient'] is False


def test_saved_legacy_plan_prevents_initial_replanning(harness, monkeypatch):
    state = ResearchState(research_question=RQ, plan=INITIAL.model_dump()).model_dump()
    controller = module.ResearchController(max_iterations=1, max_api_calls=50)
    controller.queue_plan_queries(state)
    for i in range(1, 4):
        harness.results[f'initial {i}'] = [paper(f'subq{i}_a'), paper(f'subq{i}_b')]
    initial_plan = Mock(side_effect=AssertionError('Saved plan should be reused'))
    monkeypatch.setattr(controller, '_initial_plan', initial_plan)

    result = controller.run(RQ, state)

    initial_plan.assert_not_called()
    assert result['plan'] == INITIAL.model_dump()
    assert [entry['subquestion_id'] for entry in result['search_history']] == ['subq1', 'subq2', 'subq3']
    assert result['execution']['status'] == 'coverage_met'


def test_two_subquestion_plan_runs_with_existing_coverage_rules(harness, monkeypatch):
    narrow = INITIAL.model_copy(update={
        'subquestions': INITIAL.subquestions[:2], 'search_queries': INITIAL.search_queries[:2],
    })
    monkeypatch.setattr(module.ResearchController, '_initial_plan', lambda *_: narrow)
    for i in (1, 2):
        harness.results[f'initial {i}'] = [paper(f'subq{i}_a'), paper(f'subq{i}_b')]
    result = run()
    assert result['execution']['status'] == 'coverage_met'
    assert result['assessment_results']['coverage_counts'] == {'subq1': 2, 'subq2': 2}
    assert set(result['retrieval_diagnostics']) == {'subq1', 'subq2'}
    assert len(harness.calls['retrieval']) == 2
    assert len(harness.calls['assessment']) == 1


def test_malformed_openalex_response_stops_before_judges(harness, monkeypatch):
    from agent import openalex_retrieval
    reply = Mock(status_code=200)
    reply.json.return_value = {'error': 'Not a results array'}
    monkeypatch.setattr(openalex_retrieval.requests, 'get', Mock(return_value=reply))
    monkeypatch.setattr(module, 'search_openalex', openalex_retrieval.retrieve_publications)
    screener = Mock(side_effect=AssertionError('Should not screen malformed data'))
    monkeypatch.setattr(module, 'evaluate_screening_batch', screener)
    state = ResearchState(research_question=RQ).model_dump()
    with pytest.raises(openalex_retrieval.OpenAlexResponseError):
        module.ResearchController().run(RQ, state)
    assert state['execution']['status'] == 'failed'
    assert state['execution']['api_calls'] == 1
    assert state['publications'] == []
    assert harness.calls['assessment'] == []
    screener.assert_not_called()


def test_requery_only_undercovered_and_keep_subquestions(harness):
    harness.results.update({'initial 1': [paper('subq1_a'), paper('subq1_b')],
                            'initial 2': [paper('subq2_a')],
                            'initial 3': [paper('subq3_a'), paper('subq3_b')],
                            'requery subq2': [paper('subq2_b')]})
    result = run()
    assert result['execution']['status'] == 'coverage_met'
    assert harness.calls['planner'][1].mode == 'requery'
    assert harness.calls['planner'][1].targets == ['subq2']
    assert [item.model_dump() for item in harness.calls['planner'][1].target_diagnostics] == [{
        'subquestion_id': 'subq2', 'retrieved_count': 1, 'screened_count': 1,
        'relevant_count': 1, 'relevance_rate': 1.0,
    }]
    assert result['plan']['subquestions'] == [sq.model_dump() for sq in SQS]
    assert harness.calls['retrieval'][-1] == 'requery subq2'
    assert len(result['search_history']) == 4
    assert len(harness.calls['assessment']) == 1
    saved = ResearchState.model_validate(result).model_dump()
    assert saved['retrieval_diagnostics']['subq2']['retrieved_count'] == 2


def test_diagnostics_unique_shared_unscreened_and_empty():
    state = ResearchState(research_question=RQ).model_dump()
    state['plan'] = INITIAL.model_dump()
    state['publications'] = [
        {'publication_id': 'W1', 'relevance_score': 4, 'retrieved_for_subquestion_ids': ['subq1', 'subq2']},
        {'publication_id': 'W1', 'relevance_score': 4, 'retrieved_for_subquestion_ids': ['subq1', 'subq2']},
        {'publication_id': 'W2', 'relevance_score': 2, 'retrieved_for_subquestion_ids': ['subq1']},
        {'publication_id': 'W3', 'relevance_score': None, 'retrieved_for_subquestion_ids': ['subq2']},
    ]
    controller = module.ResearchController()
    stats = controller.retrieval_diagnostics(state)
    assert stats['subq1'] == dict(subquestion_id='subq1', retrieved_count=2,
        screened_count=2, relevant_count=1, relevance_rate=0.5)
    assert stats['subq2'] == dict(subquestion_id='subq2', retrieved_count=2,
        screened_count=1, relevant_count=1, relevance_rate=None)
    assert stats['subq3'] == dict(subquestion_id='subq3', retrieved_count=0,
        screened_count=0, relevant_count=0, relevance_rate=None)
    assert controller.coverage_counts(state) == {'subq1': 1, 'subq2': 1, 'subq3': 0}


def test_controller_records_empty_assessment(harness, monkeypatch):
    monkeypatch.setattr(module, 'evaluate_assessment', lambda **kwargs: None)
    result = run(max_iterations=1)
    assert result['assessment_results']['assessment_format_version'] == 2
    assert result['assessment_results']['assessment_status'] == 'no_evidence'
    assert result['assessment_results']['evidence_sufficient'] is False


def test_controller_records_assessment_budget_skip(harness, monkeypatch):
    def exceeded(**kwargs):
        raise module.BudgetExceededError('Budget exhausted')
    monkeypatch.setattr(module, 'evaluate_assessment', exceeded)
    result = run(max_iterations=1)
    assert result['assessment_results']['assessment_status'] == 'skipped_budget'
    assert 'claims' not in result['assessment_results']


def test_controller_records_assessment_failure(harness, monkeypatch):
    def failed(**kwargs):
        raise RuntimeError('Original failure')
    monkeypatch.setattr(module, 'evaluate_assessment', failed)
    state = ResearchState(research_question=RQ).model_dump()
    with pytest.raises(RuntimeError, match='Original failure'):
        module.ResearchController(max_iterations=1).run(RQ, state)
    assert state['assessment_results']['assessment_status'] == 'failed'
    assert state['assessment_results']['failure_type'] == 'RuntimeError'
    assert state['execution']['status'] == 'failed'


def test_iteration_cap_is_not_misreported_as_sufficiency(harness):
    harness.results.update({'initial 1': [paper('subq1_a')],
                            'initial 2': [], 'initial 3': []})
    result = run(max_iterations=1)
    assert result['execution']['status'] == 'operational_limit_reached'
    assert result['execution']['unresolved_subquestion_ids'] == ['subq1', 'subq2', 'subq3']
    assert len(harness.calls['planner']) == 1
    assert len(harness.calls['assessment']) == 1


def test_deduplication_across_queries_and_iterations(harness):
    harness.results.update({'initial 1': [paper('subq1_a'), paper('subq1_b')],
                            'initial 2': [paper('subq1_a')],
                            'initial 3': [paper('subq3_a'), paper('subq3_b')],
                            'requery subq2': [paper('subq1_a'), paper('subq2_b')]})
    result = run()
    ids = [p['publication_id'] for p in result['publications']]
    assert len(ids) == len(set(ids)) == 5
    assert result['assessment_results']['coverage_counts'] == {'subq1': 2, 'subq2': 2, 'subq3': 2}
    assert len(result['search_history']) == 4
    assert len(harness.calls['assessment']) == 1
    shared = next(p for p in result['publications'] if p['publication_id'] == 'subq1_a')
    assert set(shared['retrieved_for_subquestion_ids']) == {'subq1', 'subq2'}


def test_api_budget_stops_and_preserves_coverage(harness):
    result = run(max_api_calls=1)
    assert result['execution']['status'] == 'operational_limit_reached'
    assert result['assessment_results']['coverage_counts'] == {'subq1': 0, 'subq2': 0, 'subq3': 0}
    assert len(harness.calls['retrieval']) == 1
    assert len(harness.calls['assessment']) == 1  # mocked assessment does not check tracker


def test_postloop_assessment_sees_extracted_evidence(harness):
    for i in range(1, 4):
        harness.results[f'initial {i}'] = [paper(f'subq{i}_a'), paper(f'subq{i}_b')]
    result = run()
    assessed = harness.calls['assessment'][0]
    assert all(p['key_findings'] == ['Finding'] for p in assessed['publications'])
    assert all(
        p['gaps_by_subquestion'] == {
            sqid: [f'Gap for {sqid}']
            for sqid in p['retrieved_for_subquestion_ids']
        }
        for p in assessed['publications']
    )
    assert assessed['coverage_counts'] == {'subq1': 2, 'subq2': 2, 'subq3': 2}
    assert result['draft_report'] == 'Mock report'


def test_screening_only_once_when_duplicate_retrieved_again(harness, monkeypatch):
    harness.results.update({
        'initial 1': [paper('subq1_a'), paper('subq1_b')],
        'initial 2': [paper('subq1_a'), paper('subq2_a')],
        'initial 3': [paper('subq3_a'), paper('subq3_b')],
        'requery subq2': [paper('subq2_a'), paper('subq2_b')],
    })
    screened = []
    def record_screening(*, publications, **kwargs):
        screened.extend(p['publication_id'] for p in publications)
        return screening(publications=publications)
    monkeypatch.setattr(module, 'evaluate_screening_batch', record_screening)
    run()
    assert len(screened) == len(set(screened)) == 5
