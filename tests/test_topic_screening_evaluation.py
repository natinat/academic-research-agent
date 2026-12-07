"""Offline evaluation checks for the topic-based Screening Judge."""

import csv
import json
from unittest.mock import Mock

import pytest

from agent.screening_judge import BatchScreeningResult, CriterionScreeningItem, CriterionScreeningResult, ScreeningItem
from agent.shared_state import ResearchQuestionAnalysis, ResearchState
from evaluation import evaluate_topic_screening as evaluation
from evaluation import screening_benchmark


QUESTION = "How do children aged 1 to 3 sleep?"
TOPICS = [{"topic_id": "T1", "label": "Sleep", "definition": "Sleep outcomes and habits."}]
CONSTRAINTS = [{"constraint_id": "C1", "type": "age", "description": "Children aged 1 to 3."}]


@pytest.fixture
def sample(tmp_path):
    state = ResearchState(
        research_question=QUESTION, research_topics=TOPICS, research_constraints=CONSTRAINTS,
        publications=[{"publication_id": "W1", "title": "Toddler sleep", "abstract": "A survey of toddlers."}],
    )
    path = tmp_path / "input.json"
    path.write_text(state.model_dump_json(), encoding="utf-8")
    return path


def test_blind_template_includes_fixed_constraints_and_never_overwrites(sample, tmp_path, monkeypatch):
    screen = Mock()
    monkeypatch.setattr(evaluation, "evaluate_screening_batch", screen)
    output = tmp_path / "annotations.csv"
    command = ["template", "--state", str(sample), "--output", str(output)]
    assert evaluation.main(command) == 0
    with output.open(encoding="utf-8-sig", newline="") as file:
        row, = csv.DictReader(file)
    assert json.loads(row["fixed_topics"]) == TOPICS
    assert json.loads(row["fixed_constraints"]) == CONSTRAINTS
    assert row["publication_id"] == "W1"
    assert row["human_constraint_assessments"] == row["human_research_methodology"] == ""
    assert row["human_constraint_mismatch"] == ""
    assert set(row) == set(evaluation.INPUT_COLUMNS + evaluation.HUMAN_COLUMNS)
    with pytest.raises(FileExistsError):
        evaluation.main(command)
    screen.assert_not_called()


def test_publication_screening_reuses_fixed_constraints_without_question_analysis(sample, tmp_path, monkeypatch):
    assessment = ScreeningItem(
        publication_id="W1", relevance_score=3, relevance_justification="Sleep survey of toddlers.",
        key_findings=[], publication_gaps=[], topic_ids=["T1"], mismatch_issues=[],
        screening_basis="title_and_abstract", research_methodology="Survey.",
        constraint_assessments=[{"constraint_id": "C1", "alignment": "unknown", "justification": "No ages provided."}],
    )
    screen = Mock(return_value=BatchScreeningResult(results=[assessment]))
    analyze = Mock()
    monkeypatch.setattr(evaluation, "evaluate_screening_batch", screen)
    monkeypatch.setattr(evaluation, "analyse_research_question", analyze)
    output = tmp_path / "judge.json"
    assert evaluation.main(["screen", "--state", str(sample), "--output", str(output)]) == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["model"] == "gpt-4o-mini"
    screened, = payload["publications"]
    assert screened["research_methodology"] == "Survey."
    assert screened["constraint_assessments"][0]["alignment"] == "unknown"
    assert payload["constraints"] == CONSTRAINTS
    assert [row.model_dump() for row in screen.call_args.kwargs["research_constraints"]] == CONSTRAINTS
    screen.assert_called_once()
    analyze.assert_not_called()


def test_criterion_evaluation_reuses_saved_validation_and_prepares_older_works(sample, tmp_path, monkeypatch):
    state = json.loads(sample.read_text(encoding="utf-8"))
    state["required_evidence"] = "Reported sleep outcomes in toddlers."
    state["publications"][0]["validation"] = {
        "screening_basis": "title_and_abstract", "missing_fields": [], "eligible": True,
    }
    state["publications"].extend([
        {"publication_id": "W2"},
        {"publication_id": "W3", "abstract": "Reported average sleep duration."},
    ])
    sample.write_text(json.dumps(state), encoding="utf-8")
    validate = Mock(wraps=evaluation.validate_publication)
    monkeypatch.setattr(evaluation, "validate_publication", validate)

    def screen_eligible(question, analysis, works, tracker):
        assert question == QUESTION and analysis.required_evidence == state["required_evidence"]
        assert [work["publication_id"] for work in works] == ["W1", "W3"]
        assert [work["validation"]["screening_basis"] for work in works] == ["title_and_abstract", "abstract_only"]
        assert works[0]["validation"]["missing_fields"] == []
        return CriterionScreeningResult(results=[
            CriterionScreeningItem(
                publication_id=work["publication_id"], screening_basis=work["validation"]["screening_basis"],
                topic_matches=[{"criterion_id": "T1", "status": "Yes", "justification": "Studies sleep."}],
                constraint_matches=[{"criterion_id": "C1", "status": "Unknown", "justification": "Ages unreported."}],
                evidence_match={"criterion_id": "E1", "status": "Yes", "justification": "Reports a sleep outcome."},
                key_findings=[], publication_gaps=[], research_methodology=None,
            )
            for work in works
        ])

    screen = Mock(side_effect=screen_eligible)
    monkeypatch.setattr(evaluation, "evaluate_criterion_screening_batch", screen)
    output = tmp_path / "criterion_results.json"
    assert evaluation.main(["screen", "--state", str(sample), "--output", str(output)]) == 0
    results = json.loads(output.read_text(encoding="utf-8"))["publications"]
    assert [item["publication_id"] for item in results] == ["W1", "W2", "W3"]
    assert results[1]["screening_basis"] == "not_assessable" and results[1]["evidence_match"] is None
    assert [call.args[0].publication_id for call in validate.call_args_list] == ["W2", "W3"]
    screen.assert_called_once()


def test_older_sample_requires_fixed_analysis_before_evaluation(sample, tmp_path):
    state = json.loads(sample.read_text(encoding="utf-8"))
    state.pop("research_constraints")
    sample.write_text(json.dumps(state), encoding="utf-8")
    output = tmp_path / "annotations.csv"
    command = ["template", "--state", str(sample), "--output", str(output)]
    with pytest.raises(ValueError, match="predates constraint analysis"):
        evaluation.main(command)
    analysis = tmp_path / "inputs.json"
    analysis.write_text(json.dumps({"research_question": QUESTION, "topics": TOPICS, "constraints": CONSTRAINTS}))
    assert evaluation.main([*command, "--analysis", str(analysis)]) == 0


def test_analyze_question_mode_uses_planner_without_screening(tmp_path, monkeypatch):
    evidence = "Observations of sleep in children aged 1 to 3."
    analyse = Mock(return_value=ResearchQuestionAnalysis(
        topics=TOPICS, constraints=CONSTRAINTS, required_evidence=evidence,
    ))
    screen = Mock()
    monkeypatch.setattr(evaluation, "analyse_research_question", analyse)
    monkeypatch.setattr(evaluation, "evaluate_criterion_screening_batch", screen)
    path = tmp_path / "analysis.json"
    assert evaluation.main(["analyze-question", "--question", QUESTION, "--output", str(path)]) == 0
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "research_question": QUESTION, "topics": TOPICS, "constraints": CONSTRAINTS, "required_evidence": evidence,
    }
    analyse.assert_called_once_with(QUESTION)
    screen.assert_not_called()


def labelled_results():
    question, analysis, _, reference = screening_benchmark.load_benchmark(screening_benchmark.DEFAULT_INPUT)

    def match(identifier, status):
        return {"criterion_id": identifier, "status": status, "justification": "Reference result for testing."}

    publications = []
    for pid, row in reference.items():
        expected = row["expected_matches"]
        publications.append({
            "publication_id": pid, "screening_basis": row["screening_basis"],
            "topic_matches": [match("T1", expected["T1"])] if expected else [],
            "constraint_matches": [match(c, expected[c]) for c in ("C1", "C2")] if expected else [],
            "evidence_match": match("E1", expected["E1"]) if expected else None,
            "key_findings": [], "publication_gaps": [], "research_methodology": None,
        })
    return {"research_question": question, **analysis.model_dump(mode="json"), "publications": publications, "errors": []}


@pytest.mark.parametrize("wrong_evidence", [False, True])
def test_saved_benchmark_evaluates_independent_criterion_agreement(tmp_path, monkeypatch, wrong_evidence):
    live = Mock()
    monkeypatch.setattr(evaluation, "evaluate_criterion_screening_batch", live)
    assert evaluation.main(["benchmark", "--validate"]) == 0
    results = labelled_results()
    if wrong_evidence:
        results["publications"][1]["evidence_match"]["status"] = "No"
    path, output = tmp_path / "screened.json", tmp_path / "benchmark.json"
    path.write_text(json.dumps(results), encoding="utf-8")
    assert evaluation.main(["benchmark", "--results", str(path), "--output", str(output)]) == int(wrong_evidence)
    report = json.loads(output.read_text(encoding="utf-8"))["benchmark"]
    assert report["by_criterion_type"] == {
        "topic": {"correct": 5, "evaluated": 5, "agreement": 1.0},
        "constraint": {"correct": 10, "evaluated": 10, "agreement": 1.0},
        "evidence": {"correct": 5 - wrong_evidence, "evaluated": 5, "agreement": (5 - wrong_evidence) / 5},
    }
    assert report["outcomes"][1]["status"] == ("mismatch" if wrong_evidence else "matched")
    assert report["outcomes"][-1]["checks"] == []
    live.assert_not_called()


def test_screening_benchmark_reports_missing_and_wrong_basis_without_scoring_them():
    question, analysis, _, reference = screening_benchmark.load_benchmark(screening_benchmark.DEFAULT_INPUT)
    results = labelled_results()
    results["publications"].pop(0)
    results["publications"][0]["screening_basis"] = "title_only"
    comparison = screening_benchmark.compare_results(question, analysis, reference, results)
    assert [row["status"] for row in comparison["outcomes"][:2]] == ["missing", "invalid"]
    assert comparison["by_criterion_type"]["topic"]["evaluated"] == 3


def test_live_benchmark_screens_only_validator_eligible_publications(tmp_path, monkeypatch):
    results = labelled_results()
    by_id = {row["publication_id"]: row for row in results["publications"]}

    def screen(question, analysis, works, tracker):
        assert question == results["research_question"]
        assert analysis.required_evidence == results["required_evidence"]
        assert all(work["validation"]["eligible"] for work in works)
        tracker.record_openai_response(None)
        return CriterionScreeningResult(results=[by_id[work["publication_id"]] for work in works])

    judge = Mock(side_effect=screen)
    monkeypatch.setattr(evaluation, "evaluate_criterion_screening_batch", judge)
    output = tmp_path / "live_screening.json"
    assert evaluation.main(["benchmark", "--live", "--output", str(output)]) == 0
    result = json.loads(output.read_text())
    assert result["model"] == "gpt-6-luna"
    assert result["api_calls"] == judge.call_count == 2
    assert all(row["status"] == "matched" for row in result["benchmark"]["outcomes"])
