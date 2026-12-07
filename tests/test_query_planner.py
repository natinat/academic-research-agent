"""Offline unit tests for the production query planner."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent import planner
from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.shared_state import CoverageDiagnostic, CoverageSnapshot

QUESTION = "  How does remote working affect employee productivity and wellbeing?\n"
TOPIC = {"topic_id": "T1", "label": "Wellbeing", "definition": "Employee wellbeing."}
CONSTRAINT = {"constraint_id": "C1", "type": "population", "description": "Employees."}
EVIDENCE = "Evidence connecting remote working to employee wellbeing."


def q2_request(**overrides):
    topic_coverage = CoverageDiagnostic(
        criterion_id="T1", criterion_type="topic", description=TOPIC["definition"],
        confirmed_match_count=0, explicit_mismatch_count=2, unknown_count=1,
        total_assessed_publications=3, coverage_rate=0, threshold=0.3, threshold_met=False,
    )
    return planner.PlannerRequest.model_validate({
        "research_question": QUESTION, "search_strategy": "Q2",
        "research_topics": [TOPIC], "research_constraints": [CONSTRAINT], "required_evidence": EVIDENCE,
        "coverage_diagnostics": CoverageSnapshot(criteria=[topic_coverage]),
    } | overrides)


def fake_client(monkeypatch, response=None, *, error=None):
    parse = Mock(return_value=response, side_effect=error)
    monkeypatch.setattr(planner, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse


@pytest.mark.parametrize("constraints", [
    [],
    [CONSTRAINT, {"constraint_id": "C2", "type": "context", "description": "Remote working."}],
])
def test_research_question_analysis_uses_one_planner_call(monkeypatch, constraints):
    payload = {"topics": [TOPIC], "constraints": constraints, "required_evidence": EVIDENCE}
    parse = fake_client(monkeypatch, SimpleNamespace(
        output_parsed=planner.ResearchQuestionAnalysisResponse.model_validate(payload),
        usage=SimpleNamespace(total_tokens=17),
    ))
    monkeypatch.setenv("PLANNER_MODEL", "q2-model-only")
    usage = {"api_calls": 0, "tokens_used": 0}
    result = planner.analyse_research_question(QUESTION, APIUsageTracker(usage, UsageLimits()))
    assert result.model_dump(mode="json") == payload
    parse.assert_called_once()
    request = parse.call_args.kwargs
    assert request["model"] == "gpt-6-luna" and request["temperature"] == 0
    assert request["reasoning"] == {"effort": "none"} and request["service_tier"] == "default"
    assert request["text_format"] is planner.ResearchQuestionAnalysisResponse
    assert request["input"][0] == {"role": "system", "content": planner.RESEARCH_QUESTION_ANALYSIS_INSTRUCTIONS}
    assert json.loads(request["input"][1]["content"]) == {"research_question": QUESTION}
    assert usage == {"api_calls": 1, "tokens_used": 17}


@pytest.mark.parametrize("overrides,message", [
    ({"topics": []}, "at least one"),
    ({"topics": [TOPIC, TOPIC]}, "Duplicate research topic IDs"),
    ({"topics": [TOPIC | {"definition": " "}]}, "Text must not be blank"),
    ({"constraints": [CONSTRAINT, CONSTRAINT]}, "Duplicate research constraint IDs"),
    ({"required_evidence": ""}, "Text must not be blank"),
])
def test_research_question_analysis_rejects_invalid_criteria(monkeypatch, overrides, message):
    payload = {"topics": [TOPIC], "constraints": [], "required_evidence": EVIDENCE} | overrides
    parse = fake_client(monkeypatch)
    parse.side_effect = lambda **request: SimpleNamespace(output_parsed=request["text_format"].model_validate(payload))
    with pytest.raises(ValidationError, match=message):
        planner.analyse_research_question(QUESTION)
    parse.assert_called_once()


def test_research_question_analysis_rejects_blank_question_and_checks_budget(monkeypatch):
    parse = fake_client(monkeypatch)
    with pytest.raises(ValueError, match="Research question must not be blank"):
        planner.analyse_research_question(" ")
    usage = {"api_calls": 0, "tokens_used": 0}
    with pytest.raises(BudgetExceededError):
        planner.analyse_research_question(QUESTION, APIUsageTracker(usage, UsageLimits(max_api_calls=0)))
    parse.assert_not_called()


def test_research_question_analysis_counts_missing_parsed_output_before_rejecting(monkeypatch):
    parse = fake_client(monkeypatch, SimpleNamespace(output_parsed=None, usage=SimpleNamespace(total_tokens=6)))
    usage = {"api_calls": 0, "tokens_used": 0}
    with pytest.raises(ValueError, match="no parsed result"):
        planner.analyse_research_question(QUESTION, APIUsageTracker(usage, UsageLimits()))
    parse.assert_called_once()
    assert usage == {"api_calls": 1, "tokens_used": 6}


def test_q0_preserves_question_and_needs_no_client_or_budget(monkeypatch):
    monkeypatch.setattr(planner, "client", None)
    init = Mock(side_effect=AssertionError("Q0 attempted to construct an API client"))
    monkeypatch.setattr(planner, "OpenAI", init)
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, UsageLimits(max_api_calls=0))
    result = planner.plan_research(
        planner.PlannerRequest(research_question=QUESTION, search_strategy="Q0", previous_queries=[QUESTION]),
        tracker=tracker,
    )
    assert result.query == QUESTION
    assert set(result.model_dump()) == {"query", "justification"}
    init.assert_not_called()
    assert usage == {"api_calls": 0, "tokens_used": 0}


def test_q2_sends_structured_context_and_returns_query_plan(monkeypatch):
    monkeypatch.delenv("PLANNER_MODEL", raising=False)
    request = q2_request(previous_queries=["old query"])
    response = SimpleNamespace(
        output_parsed=planner.QueryPlan(
            query='"remote working" "employee productivity" wellbeing',
            justification="Retains the outcome terms and targets wellbeing coverage.",
        ),
        usage=SimpleNamespace(total_tokens=60),
    )
    parse = fake_client(monkeypatch, response)
    usage = {"api_calls": 0, "tokens_used": 0}
    assert planner.plan_research(request, APIUsageTracker(usage, UsageLimits())) == response.output_parsed
    parse.assert_called_once()
    arguments = parse.call_args.kwargs
    assert arguments["model"] == "gpt-6-luna" and arguments["temperature"] == 0
    assert arguments["reasoning"] == {"effort": "none"} and arguments["service_tier"] == "default"
    assert arguments["text_format"] is planner.QueryPlan
    assert arguments["input"][0] == {"role": "system", "content": planner.PLANNER_SYSTEM_PROMPT}
    payload = json.loads(arguments["input"][1]["content"])
    assert set(payload) == {
        "research_question", "search_strategy", "research_topics", "research_constraints",
        "required_evidence", "coverage_diagnostics", "previous_queries",
    }
    assert payload == request.model_dump(mode="json")
    assert payload["research_question"] == QUESTION
    assert payload["search_strategy"] == "Q2" and payload["previous_queries"] == ["old query"]
    assert payload["coverage_diagnostics"]["criteria"][0]["threshold_met"] is False
    assert set(payload["coverage_diagnostics"]) == {"criteria"}
    assert all(f"Q{number}" not in planner.PLANNER_SYSTEM_PROMPT for number in (0, 1, 3, 4))
    assert usage == {"api_calls": 1, "tokens_used": 60}


@pytest.mark.parametrize("overrides", [
    {"search_strategy": "Q1"}, {"search_strategy": "Q3"}, {"search_strategy": "Q4"},
    {"search_strategy": "S1"}, {"research_question": " "}, {"mode": "initial"},
    {"identified_issues": []}, {"coverage_diagnostics": "Low yield"},
])
def test_request_rejects_unsupported_strategy_blank_question_and_legacy_fields(overrides):
    with pytest.raises(ValidationError):
        q2_request(**overrides)


@pytest.mark.parametrize("overrides", [
    {"research_topics": []}, {"required_evidence": None}, {"coverage_diagnostics": None},
])
def test_q2_requires_fixed_requery_context(overrides):
    with pytest.raises(ValidationError, match="Q2 requires"):
        q2_request(**overrides)


@pytest.mark.parametrize("payload", [
    {"query": "'search'"},
    {"query": " ", "justification": "Explanation"},
    {"query": "search", "justification": ""},
    {"query": "search", "justification": "Explanation", "subquestions": []},
])
def test_plan_validates_structured_output(monkeypatch, payload):
    parse = fake_client(monkeypatch, SimpleNamespace(output_parsed=payload))
    with pytest.raises(ValidationError):
        planner.plan_research(q2_request())
    parse.assert_called_once()


def test_previous_query_is_rejected_without_retry(monkeypatch):
    parse = fake_client(monkeypatch, SimpleNamespace(output_parsed={
        "query": "  REMOTE   WORKING ", "justification": "Synthetic rationale",
    }))
    with pytest.raises(planner.DuplicateQueryError, match="previously executed") as caught:
        planner.plan_research(q2_request(previous_queries=["remote working"]))
    assert caught.value.plan.query == "  REMOTE   WORKING "
    parse.assert_called_once()


@pytest.mark.parametrize("query,error", [
    ('"remote working" AND wellbeing', "Boolean operators"),
    ('"remote working" OR wellbeing', "Boolean operators"),
    ('"remote working" NOT wellbeing', "Boolean operators"),
    ('"remote working', "balanced straight double quotes"),
    ('“remote working”', "balanced straight double quotes"),
    ('«remote working»', "balanced straight double quotes"),
    ('‘remote working’', "balanced straight double quotes"),
])
def test_rejects_output_with_incompatible_syntax(monkeypatch, query, error):
    parse = fake_client(monkeypatch, SimpleNamespace(output_parsed={"query": query, "justification": "Test."}))
    with pytest.raises(ValueError, match=error):
        planner.plan_research(q2_request())
    parse.assert_called_once()


def test_accepts_boolean_word_inside_a_quoted_phrase(monkeypatch):
    result = planner.QueryPlan(query='"trial AND error"', justification="Preserve the exact phrase.")
    fake_client(monkeypatch, SimpleNamespace(output_parsed=result))
    assert planner.plan_research(q2_request()) == result


def test_missing_structured_output_is_counted_and_rejected(monkeypatch):
    parse = fake_client(monkeypatch, SimpleNamespace(output_parsed=None, usage=SimpleNamespace(total_tokens=6)))
    usage = {"api_calls": 0, "tokens_used": 0}
    with pytest.raises(ValueError, match="no structured"):
        planner.plan_research(
            q2_request(),
            tracker=APIUsageTracker(usage, UsageLimits()),
        )
    assert usage == {"api_calls": 1, "tokens_used": 6}
    parse.assert_called_once()


def test_budget_blocks_the_call_and_client_errors_propagate(monkeypatch):
    error = RuntimeError("Simulated API error")
    parse = fake_client(monkeypatch, error=error)
    request = q2_request()
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, UsageLimits(max_api_calls=0))
    with pytest.raises(BudgetExceededError):
        planner.plan_research(request, tracker)
    parse.assert_not_called()
    with pytest.raises(RuntimeError, match="Simulated API error") as caught:
        planner.plan_research(request)
    assert caught.value is error
    parse.assert_called_once()


def test_new_client_disables_sdk_retries(monkeypatch):
    monkeypatch.setattr(planner, "client", None)
    monkeypatch.setattr(planner, "load_dotenv", Mock())
    parsed = planner.QueryPlan(query="remote working", justification="Original terms.")
    service = SimpleNamespace(responses=SimpleNamespace(
        parse=Mock(return_value=SimpleNamespace(output_parsed=parsed)),
    ))
    openai = Mock(return_value=service)
    monkeypatch.setattr(planner, "OpenAI", openai)
    result = planner.plan_research(q2_request())
    assert result == parsed
    openai.assert_called_once_with(max_retries=0)
    service.responses.parse.assert_called_once()


def test_planner_model_can_be_overridden(monkeypatch):
    monkeypatch.setenv("PLANNER_MODEL", "environment-model")
    response = SimpleNamespace(
        output_parsed=planner.QueryPlan(query="remote work productivity", justification="Original terms."),
    )
    parse = fake_client(monkeypatch, response)
    request = q2_request()
    planner.plan_research(request)
    assert parse.call_args.kwargs["model"] == "environment-model"
    planner.plan_research(request, model="gpt-4o-mini")
    assert parse.call_args.kwargs["model"] == "gpt-4o-mini"
    assert "reasoning" not in parse.call_args.kwargs
