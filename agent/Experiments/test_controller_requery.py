"""Offline Controller and Planner contract tests with synthetic outcomes."""

import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from agent.Experiments.controller_requery import (
    PLANNERS,
    SyntheticOutcome,
    decide,
    initial_search,
    run_simulation,
    select_strategy,
)
from agent.Experiments.evaluate_planner_requery import DIRECTORY, FIXTURES, run_fixture_case
from agent.Experiments.planner_requery import (
    PLANNER_SYSTEM_PROMPT,
    PlannerRequeryRequest,
    RequeryPlan,
    RequeryQuery,
    SearchHistoryEntry,
    plan_requery,
)


def load_fixtures():
    for suite, filename in FIXTURES.items():
        data = json.loads((DIRECTORY / "fixtures" / filename).read_text(encoding="utf-8"))
        for case in data["cases"]:
            yield pytest.param(
                case, data["expected_actions"][case["id"]], id=f"{suite}-{case['id']}"
            )


def fake_plan(request, **changes):
    values = {
        "iteration": request.iteration,
        "search_strategy": request.search_strategy,
        "queries": [RequeryQuery(
            query=f"Simulated query for iteration {request.iteration}",
            justification="Synthetic Planner justification",
        )],
        "reasoning": "Synthetic Planner reasoning",
    }
    values.update(changes)
    return RequeryPlan(**values)


@pytest.mark.parametrize("case,expected", list(load_fixtures()))
@pytest.mark.parametrize("planner_name", PLANNERS)
def test_fixture_strategy_history_and_instructions(case, expected, planner_name, monkeypatch):
    calls = []
    selected = PLANNERS[planner_name]
    other = PLANNERS["requery" if planner_name == "spider" else "spider"]
    instructions = {
        strategy: f"{planner_name} instructions for {strategy}"
        for strategy in selected.STRATEGY_INSTRUCTIONS
    }
    monkeypatch.setattr(selected, "STRATEGY_INSTRUCTIONS", instructions)

    def planner(request):
        calls.append(request)
        return fake_plan(request)

    monkeypatch.setattr(selected, "plan_requery", planner)
    monkeypatch.setattr(other, "plan_requery", lambda _: pytest.fail("Wrong Planner invoked"))
    result = run_fixture_case(deepcopy(case), planner_name=planner_name)
    decisions = result["log"][1:]
    assert [entry["action"] for entry in decisions] == expected
    assert [request.search_strategy for request in calls] == [
        action for action in expected if action != "stop"
    ]
    baseline = result["history"][0]
    assert baseline == {
        "iteration": 1,
        "trigger_scenario": None,
        "search_strategy": "S0",
        "queries": [case["research_question"]],
    }
    if case["prior_history"]:
        assert result["history"][:len(case["prior_history"])] == case["prior_history"]
    for request, entry in zip(calls, (item for item in decisions if item["action"] != "stop")):
        assert isinstance(request, selected.PlannerRequeryRequest)
        assert request.requery_instructions == instructions[request.search_strategy]
        with pytest.raises(ValidationError, match="authoritative"):
            other.PlannerRequeryRequest.model_validate(request.model_dump())
        assert request.research_question == case["research_question"]
        assert request.iteration == entry["source_iteration"] + 1
        assert request.trigger_scenario == entry["outcome"]["scenario"]
        assert request.evidence_gap == entry["outcome"]["evidence_gap"]
        assert request.max_queries == 1
        assert request.model_dump()["search_history"] == result["history"][:request.iteration - 1]
        assert entry["plan"]["queries"][0]["justification"] == "Synthetic Planner justification"
        assert entry["validation"]["status"] == "passed"
    if expected[-1] == "stop":
        assert "request" not in decisions[-1]
        assert result["end_reason"] == case["outcomes"][-1]["trigger"]
    else:
        assert result["end_reason"] == "fixture_consumed"


@pytest.mark.parametrize("planner_name", PLANNERS)
def test_s0_alone_preserves_exact_question_and_bypasses_planner(planner_name, monkeypatch):
    def fail(_):
        pytest.fail("S0 invoked a Planner")

    for implementation in PLANNERS.values():
        monkeypatch.setattr(implementation, "plan_requery", fail)
    question = "  How does remote work affect employees?\n"
    result = run_simulation(question, [], planner_name=planner_name)
    assert [entry["queries"] for entry in result["history"]] == [[question]]


@pytest.fixture
def low_yield():
    return SyntheticOutcome(
        trigger="low_yield", scenario="Few simulated publications.",
        publication_count=2, relevant_count=1, duplicate_count=0,
    )


@pytest.mark.parametrize("trigger", ["unknown", ["low_yield", "high_duplication"], None])
def test_select_strategy_rejects_invalid_trigger(trigger):
    with pytest.raises(ValueError, match="Unknown synthetic trigger"):
        select_strategy(trigger)


@pytest.mark.parametrize("changes", [
    {"trigger": ["low_yield", "high_duplication"]},
    {"trigger": "evidence_gap"},
    {"trigger": "evidence_gap", "evidence_gap": "A gap", "relevant_count": 0},
    {"relevant_count": 3},
    {"duplicate_count": -1},
    {"publication_count": "2"},
    {"scenario": " "},
    {"expected_action": "S3"},
])
def test_invalid_outcomes_are_rejected(low_yield, changes):
    with pytest.raises(ValidationError):
        SyntheticOutcome.model_validate(low_yield.model_dump() | changes)


def test_counts_do_not_select_strategy(low_yield):
    outcome = SyntheticOutcome.model_validate(low_yield.model_dump() | {
        "publication_count": 100, "relevant_count": 100, "duplicate_count": 100
    })
    assert decide("Question?", [initial_search("Question?")], outcome).action == "S1"


def test_expected_output_does_not_reach_planner():
    fixture = json.loads((DIRECTORY / "fixtures" / FIXTURES["scenarios"]).read_text())
    case = deepcopy(fixture["cases"][0])
    case["expected_actions"] = ["S3"]
    fixture["expected_actions"][case["id"]] = ["stop"]

    def planner(request):
        assert request.search_strategy == "S1"
        assert set(request.model_dump()) == {
            "iteration", "research_question", "trigger_scenario", "evidence_gap",
            "search_strategy", "requery_instructions", "search_history", "max_queries",
        }
        assert "expected" not in request.model_dump_json()
        return fake_plan(request)

    assert run_fixture_case(case, planner)["log"][-1]["action"] == "S1"


def test_invalid_history_and_missing_boolean_search(low_yield):
    with pytest.raises(ValidationError):
        initial_search("  ")
    with pytest.raises(ValueError, match="unchanged original question"):
        decide("Question?", [initial_search("Another question?")], low_yield)
    with pytest.raises(ValidationError):
        SearchHistoryEntry(iteration=2, trigger_scenario=None, search_strategy="S0", queries=["Q"])
    outcome = SyntheticOutcome.model_validate(
        low_yield.model_dump() | {"trigger": "insufficient_boolean_improvement"}
    )
    with pytest.raises(ValueError, match="preceding Boolean"):
        decide("Question?", [initial_search("Question?")], outcome)


@pytest.mark.parametrize("changes,error", [
    ({"max_queries": 2}, "1"),
    ({"requery_instructions": "Different instructions"}, "authoritative"),
    ({"iteration": 3}, "every prior iteration"),
    ({"search_history": []}, "every prior iteration"),
])
def test_invalid_requests(low_yield, changes, error):
    _, request = decide("Question?", [initial_search("Question?")], low_yield)
    with pytest.raises(ValidationError, match=error):
        PlannerRequeryRequest.model_validate(request.model_dump() | changes)


@pytest.mark.parametrize("changes,error", [
    ({"iteration": 3}, "iteration or assigned strategy"),
    ({"search_strategy": "S2"}, "iteration or assigned strategy"),
    ({"reasoning": " "}, "Missing overall reasoning"),
    ({"queries": [RequeryQuery(query="  QUESTION? ", justification="Repeat")]}, "Duplicate"),
    ({"queries": [RequeryQuery(query="New query", justification=" ")]}, "nonblank"),
    ({"queries": [RequeryQuery(query=" ", justification="Blank query")]}, "nonblank"),
    ({"queries": [
        RequeryQuery(query="First query", justification="First"),
        RequeryQuery(query="Second query", justification="Second"),
    ]}, "query budget"),
])
@pytest.mark.parametrize("planner_name", PLANNERS)
def test_controller_rejects_invalid_planner_outputs(low_yield, changes, error, planner_name):
    with pytest.raises(ValueError, match=error):
        run_simulation(
            "Question?", [low_yield], lambda request: fake_plan(request, **changes),
            planner_name=planner_name,
        )


def test_empty_plan_stops_and_does_not_add_history(low_yield):
    result = run_simulation(
        "Question?", [low_yield, low_yield], lambda request: fake_plan(request, queries=[])
    )
    assert result["end_reason"] == "no_valid_query"
    assert len(result["history"]) == 1
    assert len(result["log"]) == 2
    assert result["log"][-1]["plan"]["reasoning"]


def test_stop_prevents_even_reading_further_outcomes(low_yield):
    def outcomes():
        yield SyntheticOutcome.model_validate(low_yield.model_dump() | {"trigger": "budget_exhausted"})
        pytest.fail("Read a fixture outcome after stopping")

    result = run_simulation("Question?", outcomes(), lambda _: pytest.fail("Planner was called"))
    assert result["end_reason"] == "budget_exhausted"


def test_query_wording_can_repeat_across_search_mechanisms_only(low_yield):
    outcome = SyntheticOutcome.model_validate(low_yield.model_dump() | {"trigger": "high_duplication"})
    result = run_simulation(
        "Question?", [outcome],
        lambda request: fake_plan(
            request, queries=[RequeryQuery(query="Question?", justification="Semantic search")]
        ),
    )
    history = [SearchHistoryEntry.model_validate(entry) for entry in result["history"]]
    with pytest.raises(ValueError, match="Duplicate"):
        run_simulation(
            "Question?", [outcome],
            lambda request: fake_plan(
                request, queries=[RequeryQuery(query=" question? ", justification="Repeat")]
            ),
            prior_history=history,
        )


@pytest.mark.parametrize("valid", [True, False])
def test_planner_sends_structured_request_and_records_response(low_yield, valid):
    _, request = decide("Question?", [initial_search("Question?")], low_yield)
    expected_plan = fake_plan(request)
    raw = SimpleNamespace(
        status="completed", output_text=expected_plan.model_dump_json() if valid else "{}"
    )

    def create(**kwargs):
        assert kwargs["input"] == [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": request.model_dump_json()},
        ]
        output_format = kwargs["text"]["format"]
        assert output_format["strict"]
        assert output_format["schema"] == RequeryPlan.model_json_schema()
        return raw

    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    records = []
    if valid:
        assert plan_requery(request, client=client, record_response=records.append) == expected_plan
    else:
        with pytest.raises(ValidationError):
            plan_requery(request, client=client, record_response=records.append)
    assert records == [raw]


def test_evaluator_saves_success_and_failure_under_unique_names(tmp_path, monkeypatch, capsys):
    from agent.Experiments import evaluate_planner_requery as evaluator

    (tmp_path / "fixtures").mkdir()
    fixture_name = FIXTURES["scenarios"]
    (tmp_path / "fixtures" / fixture_name).write_bytes(
        (DIRECTORY / "fixtures" / fixture_name).read_bytes()
    )
    monkeypatch.setattr(evaluator, "DIRECTORY", tmp_path)
    monkeypatch.setattr(evaluator, "load_dotenv", lambda _: None)
    monkeypatch.setattr(
        "sys.argv", ["evaluate_planner_requery", "--suite", "scenarios", "--case", "low_yield"]
    )
    outcomes = iter(("valid", "malformed", "no_response"))
    ticks = iter((1, 2.25, 4, 5.25, 10, 11.25))
    monkeypatch.setattr(evaluator, "perf_counter", lambda: next(ticks))

    def create(**kwargs):
        request = PlannerRequeryRequest.model_validate_json(kwargs["input"][1]["content"])
        outcome = next(outcomes)
        if outcome == "no_response":
            raise TimeoutError("Simulated response timeout")
        response = fake_plan(request).model_dump_json() if outcome == "valid" else "{}"
        raw = {
            "status": "completed", "output_text": response,
            "usage": {"input_tokens": 25, "output_tokens": 10},
        }
        return SimpleNamespace(**raw, model_dump=lambda **_: raw)

    class Client:
        def __enter__(self):
            return SimpleNamespace(responses=SimpleNamespace(create=create))

        def __exit__(self, *exc):
            return None

    monkeypatch.setattr(evaluator, "OpenAI", lambda **_: Client())
    assert evaluator.main() == 0
    assert evaluator.main() == 1
    printed = capsys.readouterr().out
    assert printed.count("Run time 1.250 seconds") == 2
    assert printed.count("25 input, 10 output and 35 total") == 2
    assert evaluator.main() == 1
    assert "Token counts were unavailable for 1 Planner call(s)." in capsys.readouterr().out
    paths = list((tmp_path / "results").glob("*.jsonl"))
    assert len(paths) == 3
    records = []
    for path in paths:
        header, case, summary = [json.loads(line) for line in path.read_text().splitlines()]
        assert path.name.startswith("planner_requery_")
        assert header["system_prompt"] == PLANNER_SYSTEM_PROMPT
        assert header["planner"] == "requery"
        assert header["experiment_version"] == "V2"
        assert case["input"]["id"] == "low_yield"
        assert case["log"][-1]["request"]["search_strategy"] == "S1"
        assert "expected_actions" not in path.read_text()
        missing_usage = case.get("error", {}).get("type") == "TimeoutError"
        assert summary == {
            "type": "summary", "elapsed_seconds": 1.25,
            "input_tokens": 0 if missing_usage else 25,
            "output_tokens": 0 if missing_usage else 10,
            "total_tokens": 0 if missing_usage else 35,
            "planner_calls_without_usage": int(missing_usage),
        }
        if missing_usage:
            assert "planner_response" not in case["log"][-1]
            continue
        assert case["log"][-1]["planner_response"]["status"] == "completed"
        records.append(case)
    success, failure = sorted(records, key=lambda record: "error" in record)
    assert success["history"][-1]["search_strategy"] == "S1"
    assert failure["error"]["type"] == "ValidationError"
    assert failure["log"][-1]["planner_response"]["output_text"] == "{}"
    assert failure["log"][-1]["validation"]["status"] == "failed"
