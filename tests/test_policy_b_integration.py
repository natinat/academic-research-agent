"""Offline Controller integration check of Policy B on the criterion screening scenarios."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import controller
from agent.assessment_judge import EvidenceAssessment
from agent.screening_judge import CriterionScreeningItem, CriterionScreeningResult
from agent.shared_state import EVIDENCE_CRITERION_ID, ResearchQuestionAnalysis
from evaluation.criterion_assessment import inputs_from_state

SCENARIOS = json.loads(
    (Path(__file__).parents[1] / "evaluation" / "criterion_screening_scenarios.json").read_text(encoding="utf-8")
)
QUESTION = SCENARIOS["research_question"]
EXPECTED = {"W101": (2, True), "W102": (1, True), "W103": (2, True), "W104": (0, False), "W105": (1, True),
            "W106": (None, None)}
SELECTED = ["W101", "W102", "W103", "W105"]


def match(criterion_id, status):
    return {"criterion_id": criterion_id, "status": status, "justification": "Mocked screening judgement."}


def screening_item(publication, basis):
    expected = publication["expected_matches"]
    # Title-only records cannot report findings or gaps; other assessable records get one mocked extract each.
    extracts = [] if basis == "title_only" else [f"Mocked extract for {publication['publication_id']}."]
    return CriterionScreeningItem(
        publication_id=publication["publication_id"], screening_basis=basis,
        topic_matches=[match(topic["topic_id"], expected[topic["topic_id"]]) for topic in SCENARIOS["topics"]],
        constraint_matches=[match(item["constraint_id"], expected[item["constraint_id"]])
                            for item in SCENARIOS["constraints"]],
        evidence_match=match(EVIDENCE_CRITERION_ID, expected[EVIDENCE_CRITERION_ID]),
        key_findings=extracts, publication_gaps=extracts, research_methodology=None,
    )


@pytest.fixture
def run(monkeypatch):
    fixture = {publication["publication_id"]: publication for publication in SCENARIOS["publications"]}
    screened = []

    def analyse(question, tracker):
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=5)))
        return ResearchQuestionAnalysis(topics=SCENARIOS["topics"], constraints=SCENARIOS["constraints"],
                                        required_evidence=SCENARIOS["required_evidence"])

    def retrieve(query, tracker, **options):
        tracker.record_openalex_call()
        return [{key: publication[key] for key in ("publication_id", "title", "abstract")}
                for publication in SCENARIOS["publications"]]

    def screen(question, analysis, publications, tracker):
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=11)))
        screened.extend(work["publication_id"] for work in publications)
        return CriterionScreeningResult(results=[
            screening_item(fixture[work["publication_id"]], work["validation"]["screening_basis"])
            for work in publications
        ])

    def assess(question, analysis, publications, coverage, tracker):
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=13)))
        statement = {"text": "Mocked assessment.", "citation_ids": [publications[0]["publication_id"]]}
        return EvidenceAssessment(
            topic_assessments=[dict(statement, criterion_id=topic["topic_id"]) for topic in analysis["topics"]],
            constraint_assessments=[dict(statement, criterion_id=item["constraint_id"])
                                    for item in analysis["constraints"]],
            required_evidence_assessment=dict(statement, criterion_id=EVIDENCE_CRITERION_ID),
            treatment_type_assessment=statement, executive_summary=statement, evidence_sufficient=False,
            synthesised_findings=[], evidence_strengths=[], evidence_limitations=[], evidence_gaps=[],
            consistency_assessment=statement, future_recommendations=[],
        )

    judge = Mock(side_effect=assess)
    monkeypatch.setattr(controller, "analyse_research_question", analyse)
    monkeypatch.setattr(controller, "plan_research", Mock(side_effect=AssertionError("No requery expected")))
    monkeypatch.setattr(controller, "retrieve_publications", retrieve)
    monkeypatch.setattr(controller, "evaluate_criterion_screening_batch", screen)
    monkeypatch.setattr(controller, "evaluate_assessment", judge)
    # Report writing, verification and bibliographic lookup are outside this check.
    monkeypatch.setattr(controller, "write_report", Mock(return_value=None))
    state = controller.ResearchController().run(QUESTION)
    return SimpleNamespace(state=state, judge=judge, screened=screened)


def test_policy_b_scores_and_selection_follow_the_rubric(run):
    state = run.state
    assert state.execution.status == "completed"
    assert state.execution.termination_reason == "collection_target_met"
    assert len(state.publications) == 6
    publications = {publication.publication_id: publication for publication in state.publications}
    assert set(publications) == set(EXPECTED)
    for pid, (score, included) in EXPECTED.items():
        assert (publications[pid].relevance_score, publications[pid].is_relevant) == (score, included), pid
    assert publications["W104"].relevance_category == "Not relevant"
    assert publications["W106"].screening_basis == "not_assessable"
    assert publications["W106"].relevance_category is publications["W106"].evidence_match is None

    assessable = [p for p in state.publications if p.screening_basis not in (None, "not_assessable")]
    assert len(assessable) == 5 and sorted(run.screened) == sorted(p.publication_id for p in assessable)
    assert [p.publication_id for p in state.relevant_publications()] == SELECTED

    metrics = state.retrieval_metrics()
    assert metrics.relevance_score_counts == {0: 1, 1: 2, 2: 2}
    assert metrics.mean_relevance_score == pytest.approx(6 / 5)
    assert (metrics.screened, metrics.not_assessable, metrics.relevant) == (5, 1, 4)


def test_coverage_counts_every_assessable_publication(run):
    coverage = run.state.iteration_history[-1].coverage_after
    assert {item.total_assessed_publications for item in coverage.criteria} == {5}
    counts = {item.criterion_id: (item.confirmed_match_count, item.explicit_mismatch_count, item.unknown_count)
              for item in coverage.criteria}
    assert counts == {"T1": (5, 0, 0), "C1": (4, 0, 1), "C2": (3, 1, 1), "E1": (3, 1, 1)}


def test_assessment_judge_receives_selected_publications_and_fixed_criteria(run):
    state = run.state
    run.judge.assert_called_once()
    question, analysis, publications, coverage = run.judge.call_args.args
    assert question == QUESTION
    assert analysis == {"topics": SCENARIOS["topics"], "constraints": SCENARIOS["constraints"],
                        "required_evidence": SCENARIOS["required_evidence"]}
    assert isinstance(analysis["required_evidence"], str)
    assert coverage == state.iteration_history[-1].coverage_after.model_dump(mode="json")
    assert [item["criterion_id"] for item in coverage["criteria"] if item["criterion_type"] == "evidence"] == ["E1"]

    assert [publication["publication_id"] for publication in publications] == SELECTED
    assert all(publication["is_relevant"] is True for publication in publications)
    w105 = next(publication for publication in publications if publication["publication_id"] == "W105")
    assert w105["screening_basis"] == "title_only"
    assert w105["evidence_match"]["status"] == "Unknown"
    assert w105["relevance_score"] == 1 and w105["relevance_category"] == "Partially relevant"
    assert w105["key_findings"] == w105["publication_gaps"] == []
    assert state.assessment_results.status == "completed"


def test_assessment_replay_preserves_the_controller_selection(run):
    inputs = inputs_from_state(run.state)
    assert inputs["research_question"] == QUESTION
    assert inputs["analysis"]["required_evidence"] == SCENARIOS["required_evidence"]
    assert [publication["publication_id"] for publication in inputs["publications"]] == SELECTED
    w105 = next(publication for publication in inputs["publications"] if publication["publication_id"] == "W105")
    assert w105["evidence_match"]["status"] == "Unknown" and w105["key_findings"] == []
    assert inputs["coverage"] == run.state.iteration_history[-1].coverage_after.model_dump(mode="json")
