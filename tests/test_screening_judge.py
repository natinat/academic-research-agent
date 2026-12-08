"""Offline tests for publication screening against fixed research criteria."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from agent import planner, screening_judge as judge
from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.publication_validator import validate_publication
from agent.shared_state import ResearchQuestionAnalysis
from tests.api_schema_checks import assert_closed_schema


QUESTION = "How does remote working affect employee productivity and wellbeing?"
TOPICS = [
    {"topic_id": "T1", "label": "Employee productivity", "definition": "Work output under remote working."},
    {"topic_id": "T2", "label": "Employee wellbeing", "definition": "Employee wellbeing under remote working."},
]
PAPERS = [
    {"publication_id": "W1", "title": "Remote output", "abstract": "Remote employees completed more tasks."},
    {"publication_id": "W2", "title": "Work elsewhere", "abstract": "Contractors reported task output and wellbeing."},
    {"publication_id": "W3", "title": "Network monitoring", "abstract": "Remote devices reported their network status."},
]
FIXED_CONSTRAINTS = [
    {"constraint_id": "C1", "type": "age", "description": "Children aged 1 to 3 years."},
    {"constraint_id": "C2", "type": "geography", "description": "Studies in the Netherlands."},
]


def mock_response(monkeypatch, payload, tokens=11, *, component=judge):
    def respond(**kwargs):
        response_format = kwargs["text_format"]
        assert_closed_schema(to_strict_json_schema(response_format))
        parsed = response_format.model_validate_json(json.dumps(payload)) if payload is not None else None
        return SimpleNamespace(output_parsed=parsed, usage=SimpleNamespace(total_tokens=tokens))

    parse = Mock(side_effect=respond)
    monkeypatch.setattr(component, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse


def mock_batch(monkeypatch, *items):
    return mock_response(monkeypatch, {
        "results": {f"publication_{number}": assessment for number, assessment in enumerate(items, 1)},
    })


def request_context(parse):
    return json.loads(parse.call_args.kwargs["input"][1]["content"])


SLEEP_QUESTION = "What influences sleep in children aged 1 to 3 years in the Netherlands?"


def criterion_item(pid="W1", **changes):
    return {
        "publication_id": pid,
        "topic_matches": [{"criterion_id": "T1", "status": "Yes", "justification": "Directly studies sleep."}],
        "constraint_matches": [
            {"criterion_id": "C1", "status": "Unknown", "justification": "Ages are not specified."},
            {"criterion_id": "C2", "status": "No", "justification": "The participants were outside the Netherlands."},
        ],
        "evidence_match": {"criterion_id": "E1", "status": "Yes", "justification": "Reports a sleep outcome."},
        "key_findings": [], "publication_gaps": [], "research_methodology": None, **changes,
    }


def criterion_analysis():
    return ResearchQuestionAnalysis(
        topics=TOPICS[:1], constraints=FIXED_CONSTRAINTS,
        required_evidence="Studies reporting factors associated with toddler sleep.",
    )


def validated_work(work):
    return {**work, "validation": validate_publication(work).model_dump()}


def test_criterion_screening_preserves_independent_matches_and_fixed_inputs(monkeypatch):
    analysis = criterion_analysis()
    fixed_criteria = analysis.model_dump()
    parse = mock_batch(monkeypatch, criterion_item())
    work = validated_work({"publication_id": "W1", "title": "Sleep in Germany"})
    result = judge.evaluate_criterion_screening_batch(
        SLEEP_QUESTION, analysis, [work],
    )
    screened, = result.results
    assert screened.topic_matches[0].status == "Yes"
    assert screened.evidence_match.status == "Yes"
    assert [item.status for item in screened.constraint_matches] == ["Unknown", "No"]
    assert screened.screening_basis == "title_only"
    context = request_context(parse)
    assert context["research_question"] == SLEEP_QUESTION
    assert context["research_constraints"] == FIXED_CONSTRAINTS
    assert context["required_evidence"] == {"criterion_id": "E1", "description": analysis.required_evidence}
    assert [work["publication_id"] for work in context["publications"]] == ["W1"]
    assert analysis.model_dump() == fixed_criteria
    settings = parse.call_args.kwargs
    assert settings["model"] == "gpt-6-luna" and "temperature" not in settings
    assert settings["reasoning"] == {"effort": "medium"} and settings["service_tier"] == "default"
    parse.assert_called_once()


@pytest.mark.parametrize("basis,metadata,findings", [
    ("title_only", {"title": "Toddler sleep in Germany"}, []),
    ("abstract_only", {"abstract": "Night waking was associated with later bedtime."}, ["Reported an association."]),
])
def test_screening_uses_validator_basis_and_only_sends_assigned_content(monkeypatch, basis, metadata, findings):
    work = validated_work({"publication_id": "W1", **metadata})
    for missing in ("title", "abstract"):
        work.setdefault(missing, "Content outside the assigned basis.")
    parse = mock_batch(monkeypatch, criterion_item(key_findings=findings))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.screening_basis == basis and result.key_findings == findings
    supplied, = request_context(parse)["publications"]
    assert supplied == {
        "publication_id": "W1", "title": metadata.get("title"), "abstract": metadata.get("abstract"),
        "screening_basis": basis,
    }


@pytest.mark.parametrize("works,error", [
    ([PAPERS[0]], "requires publication validation"),
    ([validated_work({"publication_id": "W1"})], "marked eligible"),
    ([validated_work(PAPERS[0]) | {"screening_basis": "title_and_abstract"}], "requires unscreened"),
    ([validated_work(PAPERS[0]) | {"validation": {
        "missing_fields": [], "eligible": True, "screening_basis": "full_text",
    }}], "screening_basis"),
    ([validated_work(PAPERS[0])] * 2, "Duplicate publication IDs"),
    ([validated_work(PAPERS[0]) | {"publication_id": ""}], "nonblank publication ID"),
])
def test_criterion_screening_rejects_contract_violations_before_calling_api(monkeypatch, works, error):
    parse = mock_response(monkeypatch, None)
    with pytest.raises(ValueError, match=error):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), works)
    assert judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), []).results == []
    parse.assert_not_called()


@pytest.mark.parametrize("finding,status", [
    ("The intervention increased sleep duration.", "Yes"),
    ("The intervention decreased sleep duration.", "Yes"),
    ("The intervention had no detectable effect on sleep duration.", "Yes"),
    ("The aim was to investigate sleep duration. Results are unreported.", "Unknown"),
])
def test_evidence_status_is_independent_of_finding_direction_and_partial_overlap(monkeypatch, finding, status):
    work = validated_work({
        "publication_id": "W1", "title": "Sleep intervention in the Netherlands",
        "abstract": "Participants were aged 1 to 5. " + finding,
    })
    parse = mock_batch(monkeypatch, criterion_item(
        constraint_matches=[
            {"criterion_id": "C1", "status": "Yes", "justification": "Ages 1 to 5 include the target ages 1 to 3."},
            {"criterion_id": "C2", "status": "Yes", "justification": "The study was in the Netherlands."},
        ],
        evidence_match={"criterion_id": "E1", "status": status, "justification": finding},
    ))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.topic_matches[0].status == "Yes"
    assert [match.status for match in result.constraint_matches] == ["Yes", "Yes"]
    assert result.evidence_match.status == status
    prompt = " ".join(parse.call_args.kwargs["input"][0]["content"].split())
    assert "Assess each criterion independently" in prompt
    assert "Positive, negative and null findings all qualify" in prompt
    assert "does not establish an evidence match unless the required findings are reported" in prompt
    assert "explicitly confirms full or partial alignment with the constraint" in prompt
    assert "Partial alignment does not require separately reported findings" in prompt


@pytest.mark.parametrize("metadata,findings,gaps,error", [
    ({"title": "Sleep"}, ["Finding"], [], "Title-only screening"),
    ({"title": "Sleep"}, [], ["Gap"], "Title-only screening"),
    ({"abstract": "Survey of sleep."}, ["One", "Two", "Three", "Four"], [], "Too many findings"),
    ({"abstract": "Survey of sleep."}, [], ["One", "Two", "Three"], "Too many findings or publication gaps"),
])
def test_criterion_screening_rejects_findings_or_gaps_beyond_assigned_basis_limits(
    monkeypatch, metadata, findings, gaps, error,
):
    work = validated_work({"publication_id": "W1", **metadata})
    mock_batch(monkeypatch, criterion_item(key_findings=findings, publication_gaps=gaps))
    with pytest.raises(ValidationError, match=error):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work])


def test_criterion_screening_accepts_findings_and_gaps_at_the_limits(monkeypatch):
    work = validated_work({"publication_id": "W1", "abstract": "Survey of sleep."})
    findings, gaps = ["One", "Two", "Three"], ["One", "Two"]
    mock_batch(monkeypatch, criterion_item(key_findings=findings, publication_gaps=gaps))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.key_findings == findings and result.publication_gaps == gaps


@pytest.mark.parametrize("derived", [
    {"relevance_category": "Highly relevant"}, {"relevance_score": 5}, {"is_relevant": True},
])
def test_criterion_screening_rejects_controller_derived_fields(monkeypatch, derived):
    mock_batch(monkeypatch, criterion_item(**derived))
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])


@pytest.mark.parametrize("changes,criterion", [
    ({"topic_matches": []}, "Topic"),
    ({"topic_matches": [{"criterion_id": "T2", "status": "Yes", "justification": "Wrong topic."}]}, "Topic"),
    ({"constraint_matches": []}, "Constraint"),
    ({"constraint_matches": [
        {"criterion_id": "C1", "status": "Yes", "justification": "Reported."},
        {"criterion_id": "C1", "status": "No", "justification": "Reported."},
    ]}, "Constraint"),
    ({"evidence_match": {"criterion_id": "E2", "status": "Yes", "justification": "Reported."}}, "Evidence"),
])
def test_criterion_screening_rejects_missing_duplicate_or_unexpected_ids(monkeypatch, changes, criterion):
    mock_batch(monkeypatch, criterion_item(**changes))
    with pytest.raises(ValueError, match=f"{criterion} assessments must match"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])


@pytest.mark.parametrize("evidence,field", [
    (None, "evidence_match"),
    ({"criterion_id": "E1", "status": "Maybe", "justification": "Unclear."}, "status"),
    ({"criterion_id": "E1", "status": "Unknown", "justification": " "}, "justification"),
])
def test_criterion_screening_rejects_invalid_evidence_assessment_fields(monkeypatch, evidence, field):
    mock_batch(monkeypatch, criterion_item(evidence_match=evidence))
    with pytest.raises(ValidationError, match=field):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])


def test_one_request_for_mixed_basis_batch_in_input_order(monkeypatch):
    works = [
        validated_work({"publication_id": "W3", "abstract": "A sleep survey."}),
        validated_work({"publication_id": "W1", "title": "Sleep habits"}),
        validated_work(PAPERS[1]),
    ]
    parse = mock_batch(monkeypatch, *(criterion_item(work["publication_id"]) for work in works))
    result = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), works)
    parse.assert_called_once()
    assert [item.publication_id for item in result.results] == ["W3", "W1", "W2"]
    assert [item.screening_basis for item in result.results] == ["abstract_only", "title_only", "title_and_abstract"]
    assert [item["publication_id"] for item in request_context(parse)["publications"]] == ["W3", "W1", "W2"]


@pytest.mark.parametrize("returned_ids", [("W1",), ("W1", "W1"), ("W1", "W3")])
def test_runtime_rejects_missing_duplicate_or_unexpected_publication_ids(monkeypatch, returned_ids):
    parsed = judge.CriterionScreeningResponse(results=[criterion_item(pid) for pid in returned_ids])
    parse = Mock(return_value=SimpleNamespace(output_parsed=parsed, usage=None))
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    with pytest.raises(ValueError, match="missing, duplicate or unexpected publication IDs"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(p) for p in PAPERS[:2]])
    parse.assert_called_once()


def test_missing_parsed_response_is_rejected_after_recording_usage(monkeypatch):
    parse = mock_response(monkeypatch, None)
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, UsageLimits())
    with pytest.raises(ValueError, match="no parsed result"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])], tracker)
    assert usage == {"api_calls": 1, "tokens_used": 11}
    parse.assert_called_once()


@pytest.mark.parametrize("limits", [UsageLimits(max_api_calls=2), UsageLimits(max_tokens=28)])
def test_planner_and_criterion_screening_share_run_budget(monkeypatch, limits):
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, limits)
    plan = mock_response(monkeypatch, criterion_analysis().model_dump(mode="json"), tokens=17, component=planner)
    analysis = planner.analyse_research_question(SLEEP_QUESTION, tracker)
    parse = mock_batch(monkeypatch, criterion_item(constraint_matches=[]))
    works = [validated_work(PAPERS[0])]
    with pytest.raises(ValueError, match="Constraint assessments must match"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, analysis, works, tracker)
    assert usage == {"api_calls": 2, "tokens_used": 28}
    with pytest.raises(BudgetExceededError):
        planner.analyse_research_question(SLEEP_QUESTION, tracker)
    with pytest.raises(BudgetExceededError):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, analysis, works, tracker)
    plan.assert_called_once()
    parse.assert_called_once()
