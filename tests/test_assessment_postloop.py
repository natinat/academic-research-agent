"""Offline tests for criterion-based post-loop assessment."""

import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent import assessment_judge as judge
from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.report_write import write_report


QUESTION = "How can research agents support academic literature exploration?"


@pytest.fixture
def assessment_input():
    analysis = {
        "topics": [{"topic_id": "T1", "label": "Retrieval", "definition": "Finding academic papers."}],
        "constraints": [{"constraint_id": "C1", "type": "context", "description": "Academic literature."}],
        "required_evidence": "Reported retrieval outcomes.",
    }
    publications = [{
        "publication_id": "W1",
        "title": "Paper 1",
        "abstract": "The benchmark found improved retrieval accuracy.",
        "screening_basis": "title_and_abstract",
        "is_relevant": True,
        "relevance_score": 4,
        "key_findings": ["Improved retrieval accuracy."],
        "publication_gaps": ["No replication reported."],
        "treatment_types": ["Benchmark comparison"],
        "authors": ["Author outside the request contract"],
    }]
    coverage = {"criteria": [
        {"criterion_id": "T1", "coverage_rate": 1.0, "threshold_met": True},
        {"criterion_id": "C1", "coverage_rate": 1.0, "threshold_met": True},
        {"criterion_id": "E1", "coverage_rate": 0.0, "threshold_met": False},
    ]}
    return analysis, publications, coverage


@pytest.fixture
def response_payload():
    finding = {"text": "The benchmark found improved retrieval accuracy.", "citation_ids": ["W1"]}
    return {
        "topic_assessments": [dict(finding, criterion_id="T1")],
        "constraint_assessments": [dict(finding, criterion_id="C1")],
        "required_evidence_assessment": dict(finding, criterion_id="E1"),
        "treatment_type_assessment": {"text": "Only one approach was assessed.", "citation_ids": ["W1"]},
        "executive_summary": finding.copy(),
        "evidence_sufficient": False,
        "synthesised_findings": [finding.copy()],
        "evidence_strengths": [],
        "evidence_limitations": [],
        "evidence_gaps": [],
        "consistency_assessment": {"text": "There is no comparable evidence.", "citation_ids": []},
        "future_recommendations": [],
    }


@pytest.fixture
def parse(monkeypatch, response_payload):
    response = SimpleNamespace(
        output_parsed=judge.EvidenceAssessment.model_validate(response_payload),
        usage=SimpleNamespace(total_tokens=42),
    )
    parse = Mock(return_value=response)
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse


@pytest.mark.parametrize("sufficient", [False, True])
def test_assessment_sends_fixed_inputs_once_without_recalculating_coverage(assessment_input, parse, sufficient):
    analysis, publications, coverage = assessment_input
    before = deepcopy(assessment_input)
    parse.return_value.output_parsed.evidence_sufficient = sufficient
    counts = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(counts, UsageLimits())

    result = judge.evaluate_assessment(QUESTION, *assessment_input, tracker=tracker)

    assert result.evidence_sufficient is sufficient
    assert assessment_input == before
    parse.assert_called_once()
    request = parse.call_args.kwargs
    assert request["model"] == "gpt-6-luna"
    assert request["text_format"] is judge.EvidenceAssessment
    assert request["temperature"] == 0
    assert request["reasoning"] == {"effort": "none"} and request["service_tier"] == "default"
    assert "Check screening findings and gaps against titles and abstracts" in request["input"][0]["content"]
    assert json.loads(request["input"][1]["content"]) == {
        "research_question": QUESTION,
        "topics": analysis["topics"],
        "constraints": analysis["constraints"],
        "required_evidence": {"criterion_id": "E1", "description": analysis["required_evidence"]},
        "coverage": coverage,
        "publications": [{
            key: value for key, value in publications[0].items() if key not in {"authors", "is_relevant"}
        }],
    }
    assert counts == {"api_calls": 1, "tokens_used": 42}


def test_no_publications_skips_api(assessment_input, parse):
    analysis, _, coverage = assessment_input
    assert judge.evaluate_assessment(QUESTION, analysis, [], coverage) is None
    parse.assert_not_called()


@pytest.mark.parametrize("issue, error", [
    ("missing_evidence", "Required evidence must be supplied"),
    ("duplicate_criterion", "duplicate criterion IDs"),
    ("missing_coverage", "Final coverage must contain every fixed criterion exactly once"),
    ("duplicate_coverage", "Final coverage must contain every fixed criterion exactly once"),
    ("duplicate_publication", "Duplicate publication IDs"),
    ("not_relevant", "Only Controller-selected relevant publications"),
])
def test_invalid_inputs_fail_before_api(assessment_input, parse, issue, error):
    analysis, publications, coverage = assessment_input
    if issue == "missing_evidence":
        analysis["required_evidence"] = " "
    elif issue == "duplicate_criterion":
        analysis["constraints"][0]["constraint_id"] = "T1"
    elif issue == "missing_coverage":
        coverage["criteria"].pop()
    elif issue == "duplicate_coverage":
        coverage["criteria"][-1] = coverage["criteria"][0].copy()
    elif issue == "duplicate_publication":
        publications.append(publications[0].copy())
    else:
        publications[0]["is_relevant"] = False

    with pytest.raises(ValueError, match=error):
        judge.evaluate_assessment(QUESTION, *assessment_input)
    parse.assert_not_called()


def test_title_only_context_can_be_sent_without_abstract(assessment_input, parse):
    _, publications, _ = assessment_input
    publications[0].update(abstract=None, screening_basis="title_only", key_findings=[], publication_gaps=[])
    parse.return_value.output_parsed.synthesised_findings = []

    judge.evaluate_assessment(QUESTION, *assessment_input)

    publication, = json.loads(parse.call_args.kwargs["input"][1]["content"])["publications"]
    assert publication["screening_basis"] == "title_only"
    assert publication["abstract"] is None
    assert "Use title-only records as context" in parse.call_args.kwargs["input"][0]["content"]


@pytest.mark.parametrize("issue, error", [
    ("missing_topic", "each fixed criterion exactly once"),
    ("unknown_constraint", "each fixed criterion exactly once"),
    ("wrong_evidence", "Required evidence assessment must use E1"),
    ("unknown_citation", "unknown publication ID"),
    ("duplicate_citation", "Duplicate citation IDs"),
    ("uncited_finding", "Synthesised findings require publication citations"),
    ("missing_response", "returned no parsed result"),
])
def test_rejects_invalid_model_responses(assessment_input, parse, response_payload, issue, error):
    if issue == "missing_topic":
        response_payload["topic_assessments"].clear()
    elif issue == "unknown_constraint":
        response_payload["constraint_assessments"][0]["criterion_id"] = "C9"
    elif issue == "wrong_evidence":
        response_payload["required_evidence_assessment"]["criterion_id"] = "E2"
    elif issue == "unknown_citation":
        response_payload["executive_summary"]["citation_ids"] = ["W9"]
    elif issue == "duplicate_citation":
        response_payload["synthesised_findings"][0]["citation_ids"] = ["W1", "W1"]
    elif issue == "uncited_finding":
        response_payload["synthesised_findings"][0]["citation_ids"] = []
    parse.return_value.output_parsed = (
        None if issue == "missing_response" else judge.EvidenceAssessment.model_validate(response_payload)
    )
    counts = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(counts, UsageLimits())

    with pytest.raises(ValueError, match=error):
        judge.evaluate_assessment(QUESTION, *assessment_input, tracker=tracker)
    assert counts == {"api_calls": 1, "tokens_used": 42}


@pytest.mark.parametrize("field", [
    "synthesised_findings", "evidence_strengths", "evidence_limitations", "evidence_gaps",
    "future_recommendations",
])
def test_assessment_schema_rejects_a_third_item_in_each_report_list(response_payload, field):
    response_payload[field] = [{"text": f"Item {i}", "citation_ids": ["W1"]} for i in range(3)]
    with pytest.raises(ValidationError, match="at most 2 items") as error:
        judge.EvidenceAssessment.model_validate(response_payload)
    assert error.value.errors()[0]["loc"] == (field,)


def test_budget_check_prevents_api_call(assessment_input, parse):
    tracker = APIUsageTracker({"api_calls": 1, "tokens_used": 0}, UsageLimits(max_api_calls=1))
    with pytest.raises(BudgetExceededError):
        judge.evaluate_assessment(QUESTION, *assessment_input, tracker=tracker)
    parse.assert_not_called()


def test_completed_assessment_can_be_rendered_as_markdown(assessment_input, parse):
    result = judge.evaluate_assessment(QUESTION, *assessment_input)
    report = write_report({
        "research_question": QUESTION,
        "assessment_results": {"status": "completed", "synthesis": result.model_dump(mode="json")},
    })

    assert "**Evidence sufficiency:** Insufficient." in report
    assert "- The benchmark found improved retrieval accuracy. [W1]" in report
    assert "**Consistency:** There is no comparable evidence." in report
