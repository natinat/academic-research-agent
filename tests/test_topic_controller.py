"""Offline checks for criterion coverage and fixed search strategy."""

from datetime import datetime, timedelta, timezone
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent import controller, main, openalex_retrieval, planner, shared_state
from agent.api_usage import UsageLimits
from agent.assessment_judge import EvidenceAssessment
from agent.controller_policy import cumulative_metrics, iteration_metrics, newly_relevant_ids
from agent.publication_validator import validate_publication
from agent.screening_judge import CriterionScreeningItem, CriterionScreeningResult
from agent.shared_state import CollectionSettings, ResearchQuestionAnalysis, ResearchState, RetrievalSettings
from evaluation.criterion_assessment import inputs_from_state

QUESTION = "  How does remote working affect productivity and wellbeing?  "
TOPICS = [
    {"topic_id": "T1", "label": "Productivity", "definition": "Work output."},
    {"topic_id": "T2", "label": "Wellbeing", "definition": "Employee wellbeing."},
]
CONSTRAINTS = [
    {"constraint_id": "C1", "type": "population", "description": "Employees."},
    {"constraint_id": "C2", "type": "context", "description": "Remote working."},
]
REQUIRED = "Evidence connecting remote working to productivity or wellbeing."


def paper(number, **metadata):
    return {"publication_id": f"W{number}", "title": f"Paper {number}", "abstract": "Abstract", **metadata}


def match(pid, status):
    return {"criterion_id": pid, "status": status, "justification": "Based on the available text."}


@pytest.fixture
def services(monkeypatch):
    visits, searches, answers, queries, plans = [], [], {}, [], []
    harness = SimpleNamespace(visits=visits, searches=searches, answers=answers, queries=queries, plans=plans,
                              constraints=CONSTRAINTS, search_settings=[])

    def analyse(question, tracker):
        assert question == QUESTION
        visits.append("planner_analysis")
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=5)))
        return ResearchQuestionAnalysis(topics=TOPICS, constraints=harness.constraints, required_evidence=REQUIRED)

    def formulate(request, tracker, **options):
        assert request.research_question == QUESTION
        visits.append(request.search_strategy)
        plans.append(request)
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=7)))
        query = queries.pop(0) if queries else f'"remote working" version {len(plans)}'
        if isinstance(query, Exception):
            raise query
        return planner.QueryPlan(query=query, justification="Test plan.")

    def retrieve(query, tracker, **options):
        harness.search_settings.append(options)
        assert options["language"] == "en"
        assert options["excluded_work_types"] == ("editorial", "letter", "erratum", "other", "paratext", "retraction")
        visits.append(("retrieval", query))
        tracker.record_openalex_call()
        result = searches.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    def screen(question, analysis, publications, tracker):
        assert question == QUESTION
        assert analysis.model_dump(mode="json") == {
            "topics": TOPICS, "constraints": harness.constraints, "required_evidence": REQUIRED,
        }
        visits.append(tuple(p["publication_id"] for p in publications))
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=11)))
        results = []
        for work in publications:
            pid = work["publication_id"]
            assert work["validation"]["eligible"]
            basis = work["validation"]["screening_basis"]
            answer = answers.get(pid, {})
            if callable(answer):
                answer = answer(basis)
            results.append(CriterionScreeningItem(**{
                "publication_id": pid, "screening_basis": basis,
                "topic_matches": [match(topic["topic_id"], "Yes") for topic in TOPICS],
                "constraint_matches": [match(constraint["constraint_id"], "Yes")
                                       for constraint in harness.constraints],
                "evidence_match": match("E1", "Yes"), "key_findings": [], "publication_gaps": [],
                "research_methodology": None, **answer,
            }))
        return CriterionScreeningResult(results=results)

    def assess(question, analysis, publications, coverage, tracker):
        assert question == QUESTION
        assert analysis == {"topics": TOPICS, "constraints": harness.constraints, "required_evidence": REQUIRED}
        assert all(publication["is_relevant"] is True for publication in publications)
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=13)))
        statement = {"text": "The evidence remains limited.", "citation_ids": [publications[0]["publication_id"]]}
        return EvidenceAssessment(
            topic_assessments=[dict(statement, criterion_id=topic["topic_id"]) for topic in analysis["topics"]],
            constraint_assessments=[
                dict(statement, criterion_id=constraint["constraint_id"]) for constraint in analysis["constraints"]
            ],
            required_evidence_assessment=dict(statement, criterion_id="E1"),
            treatment_type_assessment=statement, executive_summary=statement, evidence_sufficient=False,
            synthesised_findings=[], evidence_strengths=[], evidence_limitations=[], evidence_gaps=[],
            consistency_assessment=statement, future_recommendations=[],
        )

    monkeypatch.setattr(controller, "analyse_research_question", analyse)
    monkeypatch.setattr(controller, "plan_research", formulate)
    monkeypatch.setattr(controller, "retrieve_publications", retrieve)
    monkeypatch.setattr(controller, "evaluate_criterion_screening_batch", screen)
    harness.assess = Mock(side_effect=assess)
    monkeypatch.setattr(controller, "evaluate_assessment", harness.assess)
    return harness


def by_id(snapshot):
    return {entry.criterion_id: entry for entry in snapshot.criteria}


def test_planner_analysis_precedes_verbatim_q0_and_no_requery_is_needed(services):
    services.searches.append([paper(1, abstract=None, cited_by_count=0), paper(2)])
    state = controller.ResearchController().run(QUESTION)
    row, = state.iteration_history
    assert row.search_strategy == "Q0"
    assert row.search.query == QUESTION and row.query_attempts[0].api_calls == 0
    assert services.visits == ["planner_analysis", ("retrieval", QUESTION), ("W1", "W2")]
    assert state.execution.termination_reason == "collection_target_met"
    assert state.execution.api_calls == 4 and state.execution.tokens_used == 29
    analysis_usage = state.execution.planner_analysis_usage
    assert (analysis_usage.api_calls, analysis_usage.tokens_used) == (1, 5)
    assert (row.usage.api_calls, row.usage.tokens_used) == (2, 11)
    assert state.required_evidence == REQUIRED
    assert state.publications[0].screening_basis == "title_only"
    assert state.publications[0].topic_ids == ["T1", "T2"]
    assert "cited_by_count" not in state.publications[0].validation.missing_fields
    assert state.assessment_results.status == "completed"
    assert state.assessment_results.synthesis.evidence_sufficient is False
    assert state.assessment_results.model == state.execution.screening_model == "gpt-6-luna"
    assert (state.assessment_results.usage.api_calls, state.assessment_results.usage.tokens_used) == (1, 13)
    assert "| API calls (retrieval loop) | 3 |" in state.draft_report
    assert "| Tokens (retrieval loop) | 16 |" in state.draft_report
    assert "The evidence remains limited. [W1]" in state.draft_report
    assert ResearchState.model_validate_json(state.model_dump_json()) == state


def test_planner_analysis_failure_is_counted_before_any_retrieval(services, monkeypatch):
    analyse = Mock(side_effect=RuntimeError("Simulated Planner failure."))
    monkeypatch.setattr(controller, "analyse_research_question", analyse)
    state = controller.ResearchController().run(QUESTION)
    analyse.assert_called_once()
    assert state.execution.termination_reason == "execution_failure"
    assert state.execution.failure_stage == "research_question_analysis"
    assert state.execution.api_calls == state.execution.planner_analysis_usage.api_calls == 1
    assert not state.iteration_history and not services.visits
    assert state.assessment_results.status == "skipped_retrieval"
    services.assess.assert_not_called()


def test_individual_constraint_coverage_guides_requery(services):
    services.searches.extend([[paper(1), paper(2), paper(3, title=None, abstract=None)], [paper(4), paper(5)]])
    services.answers.update({
        "W1": {"topic_matches": [match("T1", "Yes"), match("T2", "Unknown")],
               "constraint_matches": [match("C1", "Yes"), match("C2", "No")],
               "evidence_match": match("E1", "Yes")},
        "W2": {"topic_matches": [match("T1", "No"), match("T2", "Yes")],
               "constraint_matches": [match("C1", "Unknown"), match("C2", "Unknown")],
               "evidence_match": match("E1", "Unknown")},
    })
    state = controller.ResearchController(max_iterations=2, min_topic_coverage=0.5,
                                          min_constraint_coverage=0.5, min_evidence_coverage=0.5).run(QUESTION)
    row, _ = state.iteration_history
    entries = by_id(row.coverage_after)
    assert all(item.total_assessed_publications == 2 for item in entries.values())
    assert all(item.coverage_rate == 0.5 and item.threshold_met for key, item in entries.items() if key != "C2")
    assert (entries["T1"].explicit_mismatch_count, entries["T1"].unknown_count) == (1, 0)
    assert (entries["T2"].explicit_mismatch_count, entries["T2"].unknown_count) == (0, 1)
    assert entries["C2"].coverage_rate == 0 and not entries["C2"].threshold_met
    assert (entries["C2"].explicit_mismatch_count, entries["C2"].unknown_count) == (1, 1)
    assert state.publications[2].screening_basis == "not_assessable"
    request, = services.plans
    assert request.coverage_diagnostics == row.coverage_after
    assert "required research constraints with unmet coverage targets (C2)" in state.iteration_history[1].selection_reason
    counts = state.retrieval_metrics().relevance_category_counts
    # W1 has a constraint mismatch and W2 unknown evidence; W4 and W5 match every criterion.
    assert counts == {"Fully relevant": 2, "Partially relevant": 2, "Not relevant": 0}
    assert all(item.match_target == 1 and item.threshold_met for item in state.iteration_history[-1].coverage_after.criteria)
    assert state.execution.termination_reason == "collection_target_met"


def test_requery_can_reuse_q2_and_receives_fixed_inputs_and_coverage(services):
    services.searches.extend([[], [paper(1)], [paper(2), paper(3)]])
    services.answers["W1"] = {
        "topic_matches": [match("T1", "Yes"), match("T2", "No")],
        "evidence_match": match("E1", "No"),
    }
    state = controller.ResearchController(max_iterations=3, min_evidence_coverage=0.5).run(QUESTION)
    first, second, third = state.iteration_history
    assert [row.search_strategy for row in state.iteration_history] == ["Q0", "Q2", "Q2"]
    assert all(item.coverage_rate == 0 and item.total_assessed_publications == 0 for item in first.coverage_after.criteria)
    assert third.coverage_before == second.coverage_after
    assert by_id(third.coverage_after)["T2"].coverage_rate == pytest.approx(2 / 3)
    assert by_id(third.coverage_after)["E1"].threshold_met
    assert state.execution.termination_reason == "collection_target_met"
    assert services.visits.count("planner_analysis") == 1 and len(services.plans) == 2
    assert services.plans[1].previous_queries == [QUESTION, second.search.query]
    request = services.plans[1]
    context = request.model_dump(mode="json")
    assert context["research_topics"] == TOPICS and context["research_constraints"] == CONSTRAINTS
    assert context["required_evidence"] == REQUIRED
    assert request.coverage_diagnostics == third.coverage_before
    assert "underrepresented research topics (T2)" in third.selection_reason
    assert "relationship or outcome" in third.selection_reason

    assert services.plans[0].coverage_diagnostics == first.coverage_after
    assert "underrepresented research topics (T1, T2)" in second.selection_reason
    assert "required research constraints" in second.selection_reason
    assert "relationship or outcome" in second.selection_reason


def test_stops_when_individual_targets_pass_without_joint_coverage(services):
    services.searches.append([paper(i) for i in range(1, 6)])
    services.answers.update({
        "W1": {"topic_matches": [match("T1", "Yes"), match("T2", "No")]},
        "W2": {"topic_matches": [match("T1", "Yes"), match("T2", "No")]},
        "W3": {"evidence_match": match("E1", "No")},
        "W4": {"constraint_matches": [match("C1", "No"), match("C2", "Yes")]},
        "W5": {"constraint_matches": [match("C1", "Yes"), match("C2", "No")],
               "evidence_match": match("E1", "No")},
    })
    state = controller.ResearchController(max_iterations=3, openalex_page_size=5).run(QUESTION)
    first, = state.iteration_history
    snapshot = first.coverage_after
    entries = by_id(snapshot)
    assert entries["T2"].coverage_rate == 0.6 and entries["T2"].match_target == 1
    assert entries["E1"].coverage_rate == 0.6 and entries["E1"].match_target == 1
    assert entries["C1"].coverage_rate == entries["C2"].coverage_rate == 0.8
    assert all(item.threshold_met for item in snapshot.targets)
    assert set(snapshot.model_dump()) == {"criteria"}
    assert not services.plans
    assert state.execution.termination_reason == "collection_target_met"


def test_no_explicit_constraints_make_constraint_coverage_inapplicable(services):
    services.constraints = []
    services.searches.append([paper(1), paper(2)])
    state = controller.ResearchController().run(QUESTION)
    assert state.research_constraints == ()
    row, = state.iteration_history
    assert [item.criterion_type for item in row.coverage_after.criteria] == ["topic", "topic", "evidence"]
    assert state.execution.termination_reason == "collection_target_met"
    assert state.publications[0].relevance_category == "Fully relevant"
    assert state.publications[0].relevance_score == 2


@pytest.mark.parametrize("raise_duplicate", [False, True])
def test_duplicate_ends_retrieval_without_fallback(services, raise_duplicate):
    services.searches.append([])
    query = "how does remote working affect productivity and wellbeing?"
    services.queries.append(planner.DuplicateQueryError(planner.QueryPlan(query=query, justification="Duplicate."))
                            if raise_duplicate else query)
    state = controller.ResearchController(max_iterations=5).run(QUESTION)
    first, second = state.iteration_history
    assert first.search.query == QUESTION and second.search is None
    assert second.query_attempts[0].outcome == "duplicate"
    assert len(services.plans) == 1 and services.plans[0].search_strategy == "Q2"
    assert state.execution.termination_reason == "no_viable_query"


def test_validation_enrichment_rescreens_only_changed_content(services):
    services.searches.extend([
        [paper(1, abstract=None, doi="10.1/first"), paper(2, title=None, abstract=None), paper(3, title=None)],
        [paper(11, doi="https://doi.org/10.1/first", work_type="article", cited_by_count=0),
         paper(2), paper(3, title=None, authors="Late name"), paper(4, publication_id=None)],
    ])
    services.answers["W1"] = lambda basis: {
        "evidence_match": match("E1", "Unknown" if basis == "title_only" else "Yes"),
    }
    services.answers["W3"] = {"evidence_match": match("E1", "Unknown")}
    state = controller.ResearchController(openalex_page_size=5).run(QUESTION)
    first, second = state.iteration_history
    assert ("W1", "W3") in services.visits and ("W1", "W2") in services.visits
    assert first.validation_changes["W2"].exclusion_reason == "missing_title_and_abstract"
    assert first.screening["W1"].screening_basis == "title_only"
    assert second.screening["W1"].screening_basis == "title_and_abstract"
    assert second.search.publication_ids == ["W1", "W2", "W3"]
    assert second.search.unidentified[0].validation.exclusion_reason == "missing_publication_id"
    assert state.publications[0].alternate_work_ids == ["W11"]
    assert state.publications[0].work_type == "article"
    assert state.publications[2].authors == ["Late name"]
    assert by_id(second.coverage_after)["E1"].total_assessed_publications == 3
    assert by_id(second.coverage_after)["E1"].confirmed_match_count == 2
    assert state.execution.termination_reason == "collection_target_met"
    metrics = iteration_metrics(state, second)
    assert metrics["new_unique_publications"] == 0 and metrics["duplicate_records"] == 3
    assert metrics["excluded_publications"] == 1 and cumulative_metrics(state)["screened_publications"] == 3


def test_failed_rescreen_excludes_invalidated_assessment_from_current_metrics(services):
    services.searches.extend([[paper(1, abstract=None)], [paper(1)]])

    def screen_title_only(basis):
        if basis == "title_and_abstract":
            raise RuntimeError("Simulated screening failure.")
        return {"evidence_match": match("E1", "No")}

    services.answers["W1"] = screen_title_only
    state = controller.ResearchController().run(QUESTION)
    first, second = state.iteration_history
    assert state.execution.termination_reason == "execution_failure"
    assert first.screening["W1"].relevance_category == "Not relevant"
    assert by_id(first.coverage_after)["E1"].total_assessed_publications == 1
    assert by_id(second.coverage_after)["E1"].total_assessed_publications == 0
    publication, = state.publications
    assert publication.relevance_category is publication.evidence_match is publication.screened_iteration is None
    assert publication.relevance_score is publication.is_relevant is None
    assert publication.topic_matches == publication.constraint_matches == publication.topic_ids == []
    assert second.pending_screening_ids == ["W1"]
    metrics = cumulative_metrics(state)
    assert metrics["assessed_publications"] == 0 and metrics["unscreened_publications"] == 1
    assert all(count == 0 for count in metrics["relevance_category_counts"].values())
    assert metrics["mean_relevance_score"] is None
    assert iteration_metrics(state, second)["mean_relevance_score"] is None


def test_failed_later_screening_batch_preserves_completed_assessments(services):
    services.searches.append([paper(i) for i in range(1, 6)])

    def fail(_):
        raise RuntimeError("Simulated screening failure.")

    services.answers["W5"] = fail
    state = controller.ResearchController(openalex_page_size=5).run(QUESTION)
    row, = state.iteration_history
    assert state.execution.termination_reason == "execution_failure"
    assert not row.completed and row.pending_screening_ids == ["W5"]
    assert by_id(row.coverage_after)["E1"].total_assessed_publications == 4
    metrics = iteration_metrics(state, row)
    assert metrics["assessed_publications"] == 4 and metrics["not_assessable_publications"] == 0
    assert metrics["relevance_category_counts"]["Fully relevant"] == 4
    assert metrics["relevance_score_counts"][2] == 4
    assert metrics["relevance_rate"] == 1.0
    assert ResearchState.model_validate_json(state.model_dump_json()) == state


def test_relevance_threshold_changes_selection_and_metrics_without_changing_coverage(services):
    works = [paper(1), paper(2), paper(3)]
    services.searches.extend([works, works])
    services.answers["W1"] = {"evidence_match": match("E1", "No")}
    services.answers["W2"] = {"constraint_matches": [match("C1", "No"), match("C2", "Yes")]}

    default = controller.ResearchController().run(QUESTION)
    stricter = controller.ResearchController(min_relevance_score=2).run(QUESTION)
    assert default.execution.termination_reason == stricter.execution.termination_reason == "collection_target_met"
    assert default.iteration_history[0].coverage_after == stricter.iteration_history[0].coverage_after
    assert [publication.relevance_score for publication in stricter.publications] == [0, 1, 2]
    assert [publication.is_relevant for publication in default.publications] == [False, True, True]
    assert [publication.is_relevant for publication in stricter.publications] == [False, False, True]
    assert [publication.publication_id for publication in default.relevant_publications()] == ["W2", "W3"]
    assert [publication.publication_id for publication in stricter.relevant_publications()] == ["W3"]
    for metrics in (iteration_metrics(stricter, stricter.iteration_history[0]), cumulative_metrics(stricter)):
        assert metrics["relevance_score_counts"] == {0: 1, 1: 1, 2: 1}
        assert metrics["relevant_publications"] == 1 and metrics["not_relevant_publications"] == 2
        assert metrics["relevance_rate"] == pytest.approx(1 / 3)


def test_relevance_metrics_use_current_scores_and_count_newly_relevant_works_once(services):
    services.searches.extend([
        [paper(1, abstract=None), paper(2, abstract=None)],
        [paper(i) for i in range(1, 6)],
    ])
    services.answers.update({
        "W1": lambda basis: {
            "constraint_matches": [match("C1", "No"), match("C2", "Yes")],
            "evidence_match": match("E1", "No"),
        } if basis == "title_only" else {},
        "W2": lambda basis: {
            "constraint_matches": [match("C1", "Unknown"), match("C2", "Yes")],
        } if basis == "title_only" else {},
        "W3": {"evidence_match": match("E1", "No")},
        "W4": {"topic_matches": [match("T1", "Unknown"), match("T2", "No")]},
        "W5": {"constraint_matches": [match("C1", "No"), match("C2", "Yes")]},
    })

    state = controller.ResearchController(openalex_page_size=5).run(QUESTION)
    first, second = state.iteration_history
    assert state.execution.termination_reason == "collection_target_met"
    assert first.screening["W1"].relevance_category == "Not relevant"
    assert first.screening["W1"].relevance_score == 0
    assert first.screening["W1"].is_relevant is False
    assert first.screening["W2"].relevance_category == "Partially relevant"
    assert first.screening["W2"].relevance_score == 1
    assert newly_relevant_ids(state, first) == {"W2"}
    assert newly_relevant_ids(state, second) == {"W1", "W5"}

    initial = iteration_metrics(state, first)
    assert initial["mean_relevance_score"] == 0.5
    assert initial["relevance_rate"] == 0.5
    assert initial["new_relevant_publications"] == 1
    follow_up = iteration_metrics(state, second)
    cumulative = cumulative_metrics(state)
    for metrics in (follow_up, cumulative):
        assert metrics["mean_relevance_score"] == pytest.approx(1.0)
        assert metrics["relevant_publications"] == 3
        assert metrics["highly_relevant_publications"] == 2
        assert metrics["relevance_rate"] == pytest.approx(0.6)
        assert metrics["relevance_category_counts"] == {
            "Fully relevant": 2, "Partially relevant": 1, "Not relevant": 2,
        }
    assert follow_up["new_relevant_publications"] == 2
    assert cumulative["new_relevant_publications"] == 3


@pytest.mark.parametrize("limit,expected_iterations,expected_publications", [(1, 0, 0), (2, 1, 1)])
def test_budget_interruptions_preserve_partial_results(services, limit, expected_iterations, expected_publications):
    services.searches.append([paper(1)])
    state = controller.ResearchController(max_api_calls=limit).run(QUESTION)
    assert state.execution.termination_reason == "budget_exhausted" and state.execution.api_calls == limit
    assert len(state.iteration_history) == expected_iterations
    assert len(state.publications) == expected_publications
    if expected_publications:
        assert state.publications[0].screening_basis is None


def test_limits_prevent_requery_after_incomplete_coverage(services):
    services.searches.append([])
    state = controller.ResearchController(max_iterations=1).run(QUESTION)
    assert state.execution.termination_reason == "iteration_limit_reached"
    assert not services.plans
    assert state.assessment_results.status == "no_evidence"
    assert "No screened-relevant evidence available." in state.draft_report
    services.assess.assert_not_called()


def test_assessment_receives_only_relevant_publications_and_all_screened_coverage(services):
    services.searches.append([paper(1), paper(2)])
    services.answers["W2"] = {"topic_matches": [match("T1", "No"), match("T2", "No")]}
    state = controller.ResearchController(max_iterations=1).run(QUESTION)
    services.assess.assert_called_once()
    _, _, publications, coverage = services.assess.call_args.args
    assert [publication["publication_id"] for publication in publications] == ["W1"]
    assert coverage == state.iteration_history[-1].coverage_after.model_dump(mode="json")
    assert all(criterion["total_assessed_publications"] == 2 for criterion in coverage["criteria"])


def test_assessment_budget_skip_preserves_screening_and_report(services):
    services.searches.append([paper(1)])
    state = controller.ResearchController(max_api_calls=3).run(QUESTION)
    assert state.execution.status == "completed" and state.execution.api_calls == 3
    assert state.relevant_publications()[0].publication_id == "W1"
    assert state.assessment_results.status == "skipped_budget"
    assert "No API budget remained for assessment." in state.draft_report
    services.assess.assert_not_called()


def assert_tracked_draft(state):
    assert state.run_id is not None
    assert state.run_started_at.utcoffset() == timedelta(0)
    metadata = state.draft_report_metadata
    assert metadata.report_id is not None
    assert metadata.report_stage == "draft"
    assert metadata.report_generated_at.utcoffset() == timedelta(0)
    assert metadata.report_generated_at >= state.run_started_at
    assert metadata.report_sha256 == sha256(state.draft_report.encode("utf-8")).hexdigest()


def test_assessment_failure_preserves_retrieval_termination_and_draft_report(services):
    services.searches.append([paper(1), paper(2)])
    services.assess.side_effect = ValueError("private response")
    state = controller.ResearchController().run(QUESTION)
    assert state.execution.status == "failed"
    assert state.execution.termination_reason == "collection_target_met"
    assert state.execution.failure_stage == "assessment"
    assert state.execution.error_type == "ValueError"
    assert state.assessment_results.status == "failed" and state.assessment_results.usage.api_calls == 1
    assert state.relevant_publications()[0].publication_id == "W1"
    assert "Qualitative assessment unavailable (failed)." in state.draft_report
    assert_tracked_draft(state)
    assert "private response" not in state.model_dump_json()


def test_failed_retrieval_preserves_screened_evidence_and_outcome(services):
    services.searches.extend([[paper(1)], RuntimeError("private message")])
    services.answers["W1"] = {"evidence_match": match("E1", "No")}
    state = controller.ResearchController().run(QUESTION)
    assert state.execution.termination_reason == "execution_failure" and state.execution.failure_stage == "retrieval"
    assert state.search_history[-1].search.outcome == "failed"
    assert state.publications[0].topic_ids == ["T1", "T2"]
    assert not state.iteration_history[-1].completed and "private message" not in state.model_dump_json()


def test_invalid_criterion_ids_fail_validation_without_saving_partial_assessment(services):
    services.searches.append([paper(1)])
    services.answers["W1"] = {"constraint_matches": [match("C1", "Yes"), match("C1", "No")]}
    state = controller.ResearchController().run(QUESTION)
    assert state.execution.termination_reason == "execution_failure" and state.execution.failure_stage == "screening"
    assert state.publications[0].screening_basis is None


def test_validator_treats_blank_lists_and_zero_correctly():
    result = validate_publication(paper(1, title=None, authors=[" "], publication_year=None, cited_by_count=0))
    assert result.eligible and result.screening_basis == "abstract_only"
    assert result.missing_fields == ["title", "authors", "publication_year", "doi", "work_type"]


@pytest.mark.parametrize("value", [0, -0.2, 1.01])
def test_invalid_threshold_prevents_external_calls(services, value):
    with pytest.raises(ValueError):
        controller.ResearchController(min_topic_coverage=value)
    assert not services.visits


@pytest.mark.parametrize("overrides", [
    {"max_iterations": 0}, {"max_api_calls": 0}, {"max_tokens": 0}, {"max_iterations": True},
    {"openalex_page_size": 101}, {"openalex_page_size": 1.5},
    {"min_constraint_coverage": 0}, {"min_evidence_coverage": 1.01}, {"min_relevance_score": 6},
    {"min_relevance_score": 3}, {"min_relevance_score": -1},
])
def test_invalid_configuration_prevents_workflow_execution(services, overrides):
    with pytest.raises(ValueError):
        controller.ResearchController(**overrides)
    assert not services.visits


def test_cli_rejects_a_minimum_relevance_score_outside_the_scale(services, tmp_path):
    with pytest.raises(SystemExit):
        main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path),
                   "--min-relevance-score", "3"])
    assert not services.visits


def test_cli_and_direct_controller_resolve_the_same_defaults(services, tmp_path):
    services.searches.extend([] for _ in range(6))
    direct = controller.ResearchController().run(QUESTION)
    assert_tracked_draft(direct)
    assert main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path)]) == 0
    cli = ResearchState.model_validate_json(next(tmp_path.glob("research_state_*.json")).read_text())

    assert cli.usage_limits == direct.usage_limits == UsageLimits(max_iterations=3, max_api_calls=20, max_tokens=100_000)
    assert len(cli.iteration_history) == len(direct.iteration_history) == 3
    assert cli.execution.termination_reason == direct.execution.termination_reason == "iteration_limit_reached"
    assert cli.collection_settings == direct.collection_settings == CollectionSettings(min_matches_per_criterion=1)
    assert cli.retrieval_settings == direct.retrieval_settings
    assert cli.retrieval_settings.openalex_page_size == RetrievalSettings().openalex_page_size == 10
    assert [search["max_results"] for search in services.search_settings] == [10] * 6


def test_direct_overrides_replace_fresh_state_defaults(services):
    initial = ResearchState(research_question=QUESTION)
    initial.start_tracking()
    identity = initial.run_id, initial.run_started_at
    services.searches.append([paper(1)])
    agent = controller.ResearchController(max_iterations=1, max_api_calls=7, max_tokens=50,
                                          openalex_page_size=6, min_relevance_score=2)
    result = agent.run(QUESTION, initial, min_citations=2, work_types=("article",))
    restored = ResearchState.model_validate_json(result.model_dump_json())
    assert (restored.run_id, restored.run_started_at) == identity
    assert_tracked_draft(restored)
    assert restored.usage_limits == UsageLimits(max_iterations=1, max_api_calls=7, max_tokens=50)
    assert restored.collection_settings.min_relevance_score == 2
    assert restored.retrieval_settings.openalex_page_size == services.search_settings[0]["max_results"] == 6
    assert restored.retrieval_settings.min_citations == services.search_settings[0]["min_citations"] == 2
    assert restored.retrieval_settings.work_types == services.search_settings[0]["work_types"] == ("article",)


def test_cli_preserves_prevalidated_comparison_configuration(services, tmp_path):
    services.searches.append([paper(1)])
    configuration = controller.resolve_run_configuration(
        UsageLimits(max_iterations=1, max_api_calls=8, max_tokens=300),
        CollectionSettings(min_evidence_coverage=0.75),
        openalex_page_size=6, min_citations=2, year_from=2015,
    )
    assert main.main([
        "--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path),
    ], configuration=configuration) == 0
    state = ResearchState.model_validate_json(next(tmp_path.glob("research_state_*.json")).read_text())
    assert state.usage_limits == configuration.usage_limits
    assert state.retrieval_settings == configuration.retrieval_settings
    assert state.collection_settings == CollectionSettings(min_evidence_coverage=0.75, min_matches_per_criterion=1)
    assert services.search_settings[0]["max_results"] == 6
    assert services.search_settings[0]["year_from"] == 2015


def test_cli_saves_assessment_and_draft_report_in_state(services, tmp_path):
    services.searches.append([paper(1), paper(2)])
    code = main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path),
                      "--work-type", "article", "--min-topic-coverage", "0.5", "--min-relevance-score", "2",
                      "--openalex-page-size", "7", "--max-iterations", "3", "--max-api-calls", "10",
                      "--max-tokens", "200", "--min-constraint-coverage", "0.4", "--min-evidence-coverage", "0.7",
                      "--min-citations", "2", "--year-from", "2015"])
    assert code == 0
    file, = tmp_path.glob("research_state_*.json")
    state = ResearchState.model_validate_json(file.read_text())
    assert state.research_question == QUESTION and state.retrieval_settings.work_types == ("article",)
    assert state.retrieval_settings.language == "en"
    assert state.retrieval_settings.openalex_page_size == 7
    assert services.search_settings[0]["max_results"] == 7
    assert state.retrieval_settings.min_citations == services.search_settings[0]["min_citations"] == 2
    assert state.retrieval_settings.year_from == services.search_settings[0]["year_from"] == 2015
    assert state.collection_settings.min_topic_coverage == 0.5
    assert state.collection_settings.min_constraint_coverage == 0.4
    assert state.collection_settings.min_evidence_coverage == 0.7
    assert state.collection_settings.min_relevance_score == 2
    assert state.usage_limits == UsageLimits(max_iterations=3, max_api_calls=10, max_tokens=200)
    assert services.assess.call_args.kwargs["tracker"].limits == state.usage_limits
    assert state.assessment_results.status == "completed"
    assert "## 1. Executive summary" in state.draft_report
    assert_tracked_draft(state)

    replay = inputs_from_state(state)
    assert replay["research_question"] == state.research_question
    assert replay["analysis"] == services.assess.call_args.args[1]
    assert replay["publications"] == services.assess.call_args.args[2]
    assert replay["coverage"] == services.assess.call_args.args[3]


def test_cli_repeat_runs_sort_by_utc_start_and_have_distinct_ids(services, monkeypatch, tmp_path):
    first = datetime(2026, 1, 2, 3, 4, 5, 9, tzinfo=timezone.utc)
    second = first + timedelta(microseconds=1)
    clock = Mock()
    clock.now.side_effect = [first, first, first, second, second, second]
    monkeypatch.setattr(shared_state, "datetime", clock)
    markdown = "# Résumé  \r\n\nΔ  \n"
    monkeypatch.setattr(controller, "write_report", Mock(return_value=markdown))
    for _ in range(2):
        services.searches.append([paper(1), paper(2)])
        assert main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path)]) == 0

    paths = sorted(tmp_path.glob("research_state_*.json"))
    earlier, later = [ResearchState.model_validate_json(path.read_bytes()) for path in paths]
    assert [earlier.run_started_at, later.run_started_at] == [first, second]
    assert paths[0].name == f"research_state_20260102T030405000009Z_{earlier.run_id}.json"
    assert paths[1].name == f"research_state_20260102T030405000010Z_{later.run_id}.json"
    assert earlier.run_id != later.run_id
    assert earlier.draft_report_metadata.report_id != later.draft_report_metadata.report_id
    for state in (earlier, later):
        assert state.draft_report == markdown
        assert_tracked_draft(state)
        assert "**Failed (review needed)** Report consistency" in state.final_report


def test_budget_interrupts_a_retrieval_retry_and_records_the_attempt(services, monkeypatch):
    get = Mock(return_value=SimpleNamespace(status_code=429))
    monkeypatch.setattr(controller, "retrieve_publications", openalex_retrieval.retrieve_publications)
    monkeypatch.setattr(openalex_retrieval.requests, "get", get)
    monkeypatch.setattr(openalex_retrieval.time, "sleep", lambda delay: None)
    state = controller.ResearchController(max_api_calls=2).run(QUESTION)
    get.assert_called_once()
    assert state.search_history[0].search.request_attempts == 1
    assert state.search_history[0].search.outcome == "budget_interrupted"
    assert state.execution.termination_reason == "budget_exhausted"


def test_planning_failure_is_recorded_separately_and_preserves_partial_state(services):
    services.searches.append([paper(1)])
    services.answers["W1"] = {"evidence_match": match("E1", "No")}
    services.queries.append(ValueError("private response"))
    state = controller.ResearchController().run(QUESTION)
    assert state.execution.termination_reason == "execution_failure" and state.execution.failure_stage == "planning"
    assert state.iteration_history[1].query_attempts[0].outcome == "failed"
    assert state.iteration_history[1].query_attempts[0].api_calls == 1
    assert len(state.search_history) == 1 and len(state.publications) == 1


def test_cli_parser_shares_budget_with_controller(services, monkeypatch, tmp_path):
    def parse(question, tracker):
        tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(total_tokens=5)))
        return main.ResearchInput(research_question=QUESTION)

    monkeypatch.setattr(main, "parse_research_input", parse)
    code = main.main(["--question", QUESTION, "--reports-dir", str(tmp_path), "--max-tokens", "5"])
    assert code == 0 and not services.visits
    state = ResearchState.model_validate_json(next(tmp_path.glob("research_state_*.json")).read_text())
    assert state.execution.termination_reason == "budget_exhausted"
    assert state.execution.api_calls == 1 and state.execution.tokens_used == 5
    assert state.usage_limits.max_tokens == 5


def test_parser_failure_saves_the_resolved_run_configuration(services, monkeypatch, tmp_path):
    local = Mock()
    monkeypatch.setattr(controller, "verify_draft", local)
    lookup = Mock(side_effect=AssertionError("No draft to verify"))
    monkeypatch.setattr(controller, "check_bibliography", lookup)
    parse = Mock(side_effect=RuntimeError("Parser unavailable"))
    monkeypatch.setattr(main, "parse_research_input", parse)
    assert main.main([
        "--question", QUESTION, "--reports-dir", str(tmp_path),
        "--max-api-calls", "8", "--openalex-page-size", "9", "--min-evidence-coverage", "0.75",
    ]) == 1
    state = ResearchState.model_validate_json(next(tmp_path.glob("research_state_*.json")).read_text())
    assert state.usage_limits == parse.call_args.kwargs["tracker"].limits
    assert state.usage_limits.max_api_calls == 8
    assert state.retrieval_settings.openalex_page_size == 9
    assert state.collection_settings.min_evidence_coverage == 0.75
    assert state.execution.failure_stage == "input_parser" and not services.visits
    assert state.run_id is not None
    assert state.run_started_at.utcoffset() == timedelta(0)
    assert state.draft_report is None
    assert state.draft_report_metadata is None
    assert state.verification_results is None
    assert state.final_report is None and state.final_report_metadata is None
    assert not list(tmp_path.glob("*.md"))
    assert not list(tmp_path.glob("*.html"))
    local.assert_not_called()
    lookup.assert_not_called()


def test_one_confirmed_match_per_criterion_stops_after_first_search(services):
    services.searches.append([paper(1)])
    state = controller.ResearchController().run(QUESTION)
    first, = state.iteration_history
    assert all(c.confirmed_match_count == c.match_target == 1 for c in first.coverage_after.targets)
    assert state.execution.termination_reason == "collection_target_met"
    assert not services.plans
    assert "| 1 match |" in state.final_report
    assert state.verification_results["report_consistency"]["status"] == "passed"


def test_count_target_is_not_reduced_by_lower_match_rate(services):
    services.searches.extend([[paper(1), paper(2)], [paper(3), paper(4), paper(5)]])
    services.answers["W1"] = {"evidence_match": match("E1", "No")}
    services.answers["W2"] = {"evidence_match": match("E1", "Unknown")}
    for pid in ("W3", "W4", "W5"):
        services.answers[pid] = {
            "topic_matches": [match("T1", "No"), match("T2", "No")],
            "constraint_matches": [match("C1", "No"), match("C2", "No")],
            "evidence_match": match("E1", "Yes" if pid == "W3" else "Unknown"),
        }
    state = controller.ResearchController(max_iterations=2).run(QUESTION)
    first, second = state.iteration_history
    before, after = by_id(first.coverage_after), by_id(second.coverage_after)
    assert before["T1"].coverage_rate == 1.0
    assert after["T1"].coverage_rate == 0.4
    assert before["T1"].confirmed_match_count == after["T1"].confirmed_match_count == 2
    assert before["T1"].threshold_met and after["T1"].threshold_met
    assert not before["E1"].threshold_met and after["E1"].threshold_met
    assert state.execution.termination_reason == "collection_target_met"


def test_crossref_timeout_preserves_saved_draft_and_local_checks(services, monkeypatch, tmp_path):
    import requests

    from agent import bibliographic_lookup

    local = Mock(wraps=controller.verify_draft)
    monkeypatch.setattr(controller, "verify_draft", local)
    lookup = Mock(side_effect=requests.Timeout)
    monkeypatch.setattr(bibliographic_lookup.requests, "get", lookup)
    services.searches.append([paper(1, doi="10.1234/timeout"), paper(2)])
    assert main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path)]) == 0
    state = ResearchState.model_validate_json(next(tmp_path.glob("research_state_*.json")).read_bytes())
    audit = state.verification_results
    local.assert_called_once()
    assert_tracked_draft(state)
    assert audit["run_id"] == str(state.run_id)
    assert audit["report_id"] == str(state.draft_report_metadata.report_id)
    assert audit["draft_integrity"]["status"] == "passed"
    assert audit["citation_integrity"]["status"] == "not_checked"
    assert audit["report_consistency"]["status"] == "passed"
    assert audit["bibliography"]["run_id"] == audit["run_id"]
    assert audit["bibliography"]["report_id"] == audit["report_id"]
    assert audit["bibliography"]["api_calls"] == lookup.call_count == 1
    reference, = audit["bibliography"]["references"]
    assert reference["status"] == "could_not_verify"
    assert reference["reason"] == "timeout"


def test_final_report_preserves_draft_and_summarises_audit(services, tmp_path, capsys):
    services.searches.append([paper(1), paper(2)])
    assert main.main(["--structured-input", "--question", QUESTION, "--reports-dir", str(tmp_path)]) == 0
    state_path, = tmp_path.glob("research_state_*.json")
    report_path, = tmp_path.glob("report_*.md")
    html_path, = tmp_path.glob("report_*.html")
    assert html_path == report_path.with_suffix(".html")
    output = capsys.readouterr().out
    assert f"Final report: {report_path.resolve()}" in output
    assert f"Final report HTML: {html_path.resolve()}" in output
    html = html_path.read_text(encoding="utf-8")
    assert "<h2>Verification summary</h2>" in html
    assert "<h2>References</h2>" in html and "<h2>Bibliography</h2>" in html
    assert "<table>" in html
    assert 'class="review-marker"' in html
    state = ResearchState.model_validate_json(state_path.read_bytes())
    assert state.execution.status == "completed"
    assert_tracked_draft(state)
    assert report_path.read_bytes() == state.final_report.encode("utf-8")
    assert f"]({state_path.name})" in state.final_report
    assert f'href="{state_path.name}"' in html
    assert state_path.name not in state.draft_report
    assert sha256(report_path.read_bytes()).hexdigest() == state.final_report_metadata.report_sha256
    assert state.final_report_metadata.report_stage == "final"
    assert state.final_report_metadata.report_generated_at.utcoffset() == timedelta(0)
    assert state.final_report_metadata.report_id != state.draft_report_metadata.report_id
    assert state.verification_results["report_id"] == str(state.draft_report_metadata.report_id)
    assert "Unverified draft" in state.draft_report
    assert "## Verification summary" not in state.draft_report
    assert "## Verification summary" in state.final_report
    assert "**Passed** Draft integrity, Report consistency" in state.final_report
    assert "**Skipped** Key-finding citations" in state.final_report
    assert "Unverified draft" not in state.final_report
    summary, lists = state.final_report.split("## References")
    references, bibliography = lists.split("## Bibliography")
    assert "Paper 1" in references and "Paper 2" not in references
    assert "Paper 2" in bibliography and "Paper 1" not in bibliography
    for label in ("References", "Bibliography"):
        assert f"**{label}** 0/1 matched all four fields, 0 with conflicts, 1 unresolved." in summary
    assert "Crossref unresolved (doi missing)" in bibliography
    assert "Crossref unresolved" not in state.draft_report
    assert "Crossref unresolved (doi missing)" in state.final_report


def test_final_report_flags_conflicts_without_rewriting_draft(services, monkeypatch):
    services.searches.append([paper(1), paper(2)])
    monkeypatch.setattr(controller, "check_bibliography", Mock(return_value={
        "references": [{
            "publication_id": "W1", "doi": None, "status": "conflict_found",
            "fields": {"authors": {"status": "conflict"}},
        }],
    }))
    state = controller.ResearchController().run(QUESTION)
    assert "**References** 0/1 matched" in state.final_report
    assert "Crossref conflict (authors)" in state.final_report
    assert "The evidence remains limited. [W1]" in state.final_report
    assert "Crossref conflict" not in state.draft_report


def test_verified_work_has_no_bibliography_warning(services, monkeypatch):
    services.searches.append([paper(1), paper(2)])
    monkeypatch.setattr(controller, "check_bibliography", Mock(return_value={
        "references": [{"publication_id": "W1", "doi": "10.1234/example", "status": "verified"}],
    }))
    state = controller.ResearchController().run(QUESTION)
    summary, references = state.final_report.split("## References")
    assert "**References** 1/1 matched" in summary
    assert "Paper 1" in references and "10.1234/example" in references
    assert "Paper 2" not in references
    assert "Crossref" not in references
