"""Offline tests for evaluation of the production Planner."""

import json
from unittest.mock import Mock

import pytest

from agent import planner
from agent.controller import MATCH_TARGET_PER_CRITERION
from evaluation import evaluate_criterion_planner as evaluation


def test_default_cases_cover_analysis_q0_and_each_individual_gap(monkeypatch, capsys):
    analyse, formulate = Mock(), Mock()
    monkeypatch.setattr(planner, "analyse_research_question", analyse)
    monkeypatch.setattr(planner, "plan_research", formulate)
    assert evaluation.main(["--validate"]) == 0
    printed = capsys.readouterr().out
    assert "question_analysis:" in printed and "initial_q0:" in printed
    assert "low_topic_coverage: unmet coverage targets ['T2']" in printed
    assert "low_constraint_coverage: unmet coverage targets ['C1']" in printed
    assert "low_evidence_coverage: unmet coverage targets ['E1']" in printed
    analyse.assert_not_called()
    formulate.assert_not_called()


def test_one_confirmed_match_satisfies_each_planner_target(tmp_path):
    cases = evaluation.load_cases(evaluation.DEFAULT_INPUT)
    for name in ("low_topic_coverage", "low_constraint_coverage", "low_evidence_coverage"):
        targets = cases[name].coverage_diagnostics.targets
        assert [t.confirmed_match_count for t in targets if not t.threshold_met] == [0]
        assert all(t.match_target == MATCH_TARGET_PER_CRITERION == 1 and t.threshold is None for t in targets)
        assert any(t.confirmed_match_count == 1 and t.threshold_met for t in targets)
    data = json.loads(evaluation.DEFAULT_INPUT.read_text())
    data["requeries"]["low_topic_coverage"]["T2"] = 1
    path = tmp_path / "met.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Q2 requires an unmet coverage target"):
        evaluation.load_cases(path)


@pytest.mark.parametrize("query,accepted", [
    ('"bedtime routines" "night waking" "sleep duration" children "1 to 3 years"', True),
    ('"bedtime routines" AND "night waking"', False),
    ('"bedtime routines" "sleep duration" night waking children 1 to 3 years', False),
])
def test_saved_q2_responses_use_production_validation_and_leave_review_blank(tmp_path, monkeypatch, query, accepted):
    mock = Mock()
    monkeypatch.setattr(planner, "plan_research", mock)
    path, output = tmp_path / "responses.json", tmp_path / "evaluation.json"
    path.write_text(json.dumps({"low_topic_coverage": {"query": query, "justification": "Target night waking."}}))
    result = evaluation.main(["--case", "low_topic_coverage", "--responses", str(path), "--output", str(output)])
    saved = json.loads(output.read_text())
    row, = saved["outcomes"]
    assert result == int(not accepted)
    assert row["status"] == ("accepted" if accepted else "validation_rejection")
    assert row["request"]["coverage_diagnostics"]["criteria"][1]["criterion_id"] == "T2"
    assert set(row["human_review"]) == set(evaluation.Q2_REVIEW)
    assert all(value is None for value in row["human_review"].values())
    assert saved["usage"] == {"api_calls": 0, "tokens_used": 0}
    mock.assert_not_called()


def test_evaluator_checks_saved_analysis_and_verbatim_q0():
    cases = evaluation.load_cases(evaluation.DEFAULT_INPUT)
    analysis = json.loads(evaluation.DEFAULT_INPUT.read_text())["fixed_analysis"]
    selected = {name: cases[name] for name in ("question_analysis", "initial_q0")}
    outcomes = evaluation.evaluate(selected, {
        "question_analysis": analysis, "initial_q0": {"query": cases["question_analysis"], "justification": "Verbatim."},
    })["outcomes"]
    assert [row["status"] for row in outcomes] == ["accepted", "accepted"]
    outcomes = evaluation.evaluate(selected, {
        "question_analysis": analysis | {"required_evidence": None},
        "initial_q0": {"query": "Altered question", "justification": "Shortened."},
    })["outcomes"]
    assert [row["status"] for row in outcomes] == ["validation_rejection", "validation_rejection"]


def test_live_mode_runs_one_analysis_and_one_q2_with_q0_deterministic(tmp_path, monkeypatch):
    fixed = json.loads(evaluation.DEFAULT_INPUT.read_text())["fixed_analysis"]
    cases = evaluation.load_cases(evaluation.DEFAULT_INPUT)
    selected = {name: cases[name] for name in ("question_analysis", "initial_q0", "low_evidence_coverage")}

    def analyse(question, tracker):
        assert question == selected["question_analysis"]
        tracker.record_openai_response(None)
        return evaluation.ResearchQuestionAnalysis.model_validate(fixed)

    original_plan = planner.plan_research

    def plan(request, tracker, *, model):
        if request.search_strategy == "Q0":
            return original_plan(request, tracker)
        assert model == "review-model"
        assert [item.criterion_id for item in request.coverage_diagnostics.targets if not item.threshold_met] == ["E1"]
        tracker.record_openai_response(None)
        return planner.QueryPlan(query='"bedtime routines" "night waking" children', justification="Evidence focus.")

    monkeypatch.setattr(planner, "analyse_research_question", analyse)
    monkeypatch.setattr(planner, "plan_research", plan)
    monkeypatch.setattr(evaluation, "load_cases", lambda _: selected)
    output = tmp_path / "live.json"
    assert evaluation.main(["--live", "--model", "review-model", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert [row["api_calls"] for row in result["outcomes"]] == [1, 0, 1]
    assert result["usage"]["api_calls"] == 2
