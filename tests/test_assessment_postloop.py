"""Offline tests: run with python -m pytest -q tests/test_assessment_postloop.py"""
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from agent.assessment_judge import EvidenceAssessment, evaluate_assessment
from agent.planner import ResearchPlan, Subquestion, SearchQuery

RQ = "How can research agents support academic literature exploration?"
PLAN = ResearchPlan(
    research_question=RQ,
    subquestions=[Subquestion(id="subq1", question="How does retrieval work?")],
    search_queries=[SearchQuery(query="academic retrieval agents", subquestion_ids=["subq1"])],
    reasoning="Test plan",
)
PAPERS = [{"publication_id": "W1", "title": "Paper 1", "relevance_score": 4,
           "abstract": "Finding from the supplied abstract.", "key_findings": ["Finding"], "gaps_by_subquestion": {"subq1": []}}]


def assessment_result(sufficient):
    claim = {"text": "W1 supports retrieval.", "citation_ids": ["W1"]}
    return EvidenceAssessment(claims=[claim], evidence_gaps=[], limitations=[],
        contradictions=[], recommendations=[], assessment=claim, evidence_sufficient=sufficient)


def test_postloop_assessment_checks_abstracts_and_synthesises_once(monkeypatch):
    from agent import assessment_judge as module
    expected = assessment_result(False)
    parse = Mock(return_value=SimpleNamespace(output_parsed=expected))
    monkeypatch.setattr(module.client.responses, "parse", parse)
    actual = evaluate_assessment(PLAN, PAPERS, {"subq1": ["W1"]}, {"subq1": 1}, "operational_limit_reached")
    assert actual == expected
    assert parse.call_count == 1
    import json
    context = json.loads(parse.call_args.kwargs['input'][1]['content'])
    assert context['publications'][0]['abstract'] == PAPERS[0]['abstract']
    assert context['publications'][0]['key_findings'] == ['Finding']
    assert 'First compare each provisional finding' in parse.call_args.kwargs['input'][0]['content']
    assert "search_queries" not in actual.model_dump()
    assert actual.evidence_sufficient is False
    assert "search_queries" not in actual.model_dump()


def test_rejects_inconsistent_coverage(monkeypatch):
    from agent import assessment_judge as module
    parse = Mock()
    monkeypatch.setattr(module.client.responses, "parse", parse)
    with pytest.raises(ValueError, match="Coverage count inconsistent"):
        evaluate_assessment(PLAN, PAPERS, {"subq1": ["W1"]}, {"subq1": 2}, "coverage_met")
    parse.assert_not_called()


def test_rejects_unseen_mapped_paper():
    with pytest.raises(ValueError, match="Unknown mapped publication"):
        evaluate_assessment(PLAN, PAPERS, {"subq1": ["W2"]}, {"subq1": 1}, "operational_limit_reached")


def test_rejects_low_relevance_paper():
    papers = [{**PAPERS[0], "relevance_score": 2}]
    with pytest.raises(ValueError, match="screened-relevant"):
        evaluate_assessment(PLAN, papers, {"subq1": ["W1"]}, {"subq1": 1}, "operational_limit_reached")


def test_sufficiency_can_be_true_without_changing_execution_status(monkeypatch):
    from agent import assessment_judge as module
    expected = assessment_result(True)
    parse = Mock(return_value=SimpleNamespace(output_parsed=expected))
    monkeypatch.setattr(module.client.responses, "parse", parse)
    result = evaluate_assessment(PLAN, PAPERS, {"subq1": ["W1"]}, {"subq1": 1}, "operational_limit_reached")
    assert result.evidence_sufficient is True
    assert parse.call_count == 1


def test_no_publications_skips_api(monkeypatch):
    from agent import assessment_judge as module
    parse = Mock(side_effect=AssertionError('No evidence must not call API'))
    monkeypatch.setattr(module.client.responses, 'parse', parse)
    assert evaluate_assessment(PLAN, [], {'subq1': []}, {'subq1': 0}, 'no_new_queries') is None
    parse.assert_not_called()


@pytest.mark.parametrize('abstract', [None, '', '   '])
def test_missing_abstract_fails_before_api(monkeypatch, abstract):
    from agent import assessment_judge as module
    parse = Mock()
    monkeypatch.setattr(module.client.responses, 'parse', parse)
    with pytest.raises(ValueError, match='nonempty abstract'):
        evaluate_assessment(PLAN, [{**PAPERS[0], 'abstract': abstract}],
                            {'subq1': ['W1']}, {'subq1': 1}, 'coverage_met')
    parse.assert_not_called()


def test_dynamic_schema_restricts_citations_and_is_closed():
    from agent.baseline_report import synthesis_response_format
    from openai.lib._pydantic import to_strict_json_schema
    from tests.api_schema_checks import assert_closed_schema
    model = synthesis_response_format(PAPERS)
    assert_closed_schema(to_strict_json_schema(model))
    payload = assessment_result(False).model_dump()
    assert model.model_validate(payload).claims[0].citation_ids == ['W1']
    payload['claims'][0]['citation_ids'] = ['W999']
    with pytest.raises(ValueError):
        model.model_validate(payload)
