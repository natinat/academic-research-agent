"""Offline tests for the original-question shared-state contract."""

import json

import pytest
from pydantic import ValidationError

from agent.api_usage import APIUsageTracker, BudgetExceededError
from agent.controller_policy import classify_relevance, cumulative_metrics
from agent.relevance import criterion_alignment
from archive.legacy_shared_state import ResearchState as LegacyResearchState
from agent.shared_state import (
    CATEGORICAL_POLICY_VERSION, CRITERION_POLICY_VERSION, LEGACY_SCORED_POLICY_VERSION, CoverageDiagnostic,
    CriterionMatches, LegacyCoverageSnapshot, Publication, ResearchState, classify_legacy_criterion_matches,
    derive_relevance,
)


QUESTION = "How do city trees affect summer temperatures?"


def assessment(criterion_id, status):
    return {"criterion_id": criterion_id, "status": status, "justification": "Based on the abstract."}


def diagnostic(criterion_id, kind, *, assessed=True):
    return {
        "criterion_id": criterion_id, "criterion_type": kind, "description": criterion_id,
        "confirmed_match_count": int(assessed), "explicit_mismatch_count": 0, "unknown_count": 0,
        "total_assessed_publications": int(assessed), "coverage_rate": float(assessed),
        "threshold": 0.3 if kind == "topic" else 0.6, "threshold_met": assessed,
    }


@pytest.fixture
def criterion_run():
    screening = {
        "screening_basis": "title_and_abstract", "relevance_category": "Fully relevant", "topic_ids": ["T1"],
        "relevance_score": 2, "is_relevant": True,
        "topic_matches": [assessment("T1", "Yes")], "constraint_matches": [assessment("C1", "Yes")],
        "evidence_match": assessment("E1", "Yes"),
    }
    criteria = [("T1", "topic"), ("C1", "constraint"), ("E1", "evidence")]
    return {
        "research_question": QUESTION, "policy_version": CRITERION_POLICY_VERSION,
        "research_topics": [{"topic_id": "T1", "label": "Trees", "definition": "Urban trees."}],
        "research_constraints": [{"constraint_id": "C1", "type": "period", "description": "Summer."}],
        "required_evidence": "Effect of urban trees on temperature.",
        "execution": {
            "iteration": 1, "search_strategy": "Q0", "status": "completed", "termination_reason": "collection_target_met",
        },
        "iteration_history": [{
            "iteration": 1, "search_strategy": "Q0", "selection_reason": "Original question.",
            "coverage_before": {"criteria": [diagnostic(*item, assessed=False) for item in criteria]},
            "coverage_after": {"criteria": [diagnostic(*item) for item in criteria]},
            "completed": True,
            "search": {
                "query": QUESTION, "justification": "Verbatim.", "outcome": "completed",
                "request_attempts": 1, "elapsed_seconds": 0.1, "publication_ids": ["W1"],
            },
            "screening": {"W1": screening},
        }],
        "publications": [{
            "publication_id": "W1", "title": "Cities and tree cover", "abstract": "We measured summer temperatures.",
            "screened_iteration": 1, **screening,
        }],
    }


def as_legacy_scored_run(run, *, category="Directly relevant", score=5):
    """Convert the fixture into a saved criterion-coverage-v4 run on the five-level scale."""
    run["policy_version"] = LEGACY_SCORED_POLICY_VERSION
    run["collection_settings"] = {"min_relevance_score": 3}
    for record in (run["publications"][0], run["iteration_history"][0]["screening"]["W1"]):
        record.update(relevance_category=category, relevance_score=score)
    return run


@pytest.mark.parametrize("statuses,expected", [
    (["Yes"], "All"), (["Yes", "Yes"], "All"),
    (["Yes", "No"], "Partial"), (["Yes", "Unknown"], "Partial"), (["Yes", "No", "Unknown"], "Partial"),
    (["Unknown"], "Unknown"), (["No", "Unknown"], "Unknown"),
    (["No"], "None"), (["No", "No"], "None"),
    ([], None),
])
def test_criterion_alignment_definitions(statuses, expected):
    assert criterion_alignment(statuses) == expected


@pytest.mark.parametrize("topics,constraints,evidence,expected,score,relevant", [
    (["Yes"], ["Yes", "Yes"], "Yes", "Fully relevant", 2, True),
    (["Yes"], [], "Yes", "Fully relevant", 2, True),
    (["Yes"], ["Yes", "No"], "Yes", "Partially relevant", 1, True),
    (["Yes"], ["Yes", "Unknown"], "Yes", "Partially relevant", 1, True),
    (["Yes"], ["No", "No"], "Yes", "Partially relevant", 1, True),
    (["Yes"], ["Unknown"], "Yes", "Partially relevant", 1, True),
    (["Yes"], ["Yes"], "Unknown", "Partially relevant", 1, True),
    (["Yes"], ["No"], "Unknown", "Partially relevant", 1, True),
    (["Yes"], ["Unknown"], "Unknown", "Partially relevant", 1, True),
    (["Yes"], [], "Unknown", "Partially relevant", 1, True),
    (["Yes"], ["Yes"], "No", "Not relevant", 0, False),
    (["Yes"], ["No"], "No", "Not relevant", 0, False),
    (["No"], ["Yes"], "Yes", "Not relevant", 0, False),
    (["Unknown"], ["Yes"], "Yes", "Not relevant", 0, False),
    (["Yes", "No"], ["Yes"], "Yes", "Fully relevant", 2, True),
])
def test_relevance_classification_preserves_match_statuses(topics, constraints, evidence, expected, score, relevant):
    result = CriterionMatches(
        topic_matches=[assessment(f"T{i}", status) for i, status in enumerate(topics, 1)],
        constraint_matches=[assessment(f"C{i}", status) for i, status in enumerate(constraints, 1)],
        evidence_match=assessment("E1", evidence),
    )
    before = result.model_dump()
    assert classify_relevance(result) == expected
    assert derive_relevance(expected, 1) == (score, relevant)
    assert result.model_dump() == before


def test_missing_evidence_assessment_cannot_be_classified():
    result = CriterionMatches(topic_matches=[assessment("T1", "Yes")], constraint_matches=[assessment("C1", "Yes")])
    with pytest.raises(ValueError, match="requires an evidence assessment"):
        classify_relevance(result)


@pytest.mark.parametrize("constraint,evidence,expected", [
    ("Yes", "Unknown", "Directly relevant"),
    ("No", "Yes", "Partially relevant"),
    ("Unknown", "No", "Contextually relevant"),
    ("No", "No", "Marginally relevant"),
])
def test_legacy_classification_is_kept_for_saved_runs(constraint, evidence, expected):
    result = CriterionMatches(
        topic_matches=[assessment("T1", "Yes")], constraint_matches=[assessment("C1", constraint)],
        evidence_match=assessment("E1", evidence),
    )
    assert classify_legacy_criterion_matches(result) == expected


def test_saved_draft_without_tracking_fields_loads_without_inventing_metadata(criterion_run):
    criterion_run["draft_report"] = "# Earlier draft\n"
    state = ResearchState.model_validate_json(json.dumps(criterion_run))
    assert state.draft_report == criterion_run["draft_report"]
    assert state.run_id is None
    assert state.run_started_at is None
    assert state.draft_report_metadata is None


def test_criterion_state_round_trips_with_categorical_metrics(criterion_run):
    state = ResearchState.model_validate(criterion_run)
    restored = ResearchState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert [item.criterion_id for item in restored.iteration_history[0].coverage_after.targets] == ["T1", "C1", "E1"]
    assert (restored.retrieval_metrics().assessed, restored.retrieval_metrics().relevant) == (1, 1)
    assert restored.relevant_publications() == restored.publications
    assert restored.retrieval_metrics().relevance_score_counts == {0: 0, 1: 0, 2: 1}
    assert restored.retrieval_metrics().mean_relevance_score == 2
    assert restored.retrieval_metrics().relevance_category_counts == {
        "Fully relevant": 1, "Partially relevant": 0, "Not relevant": 0,
    }
    assert restored.collection_settings.min_relevance_score == 1


def test_partially_relevant_publication_is_included_at_the_default_minimum(criterion_run):
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(constraint_matches=[assessment("C1", "Unknown")], relevance_category="Partially relevant",
                      relevance_score=1)
    state = ResearchState.model_validate(criterion_run)
    assert state.relevant_publications() == state.publications
    assert state.retrieval_metrics().relevance_score_counts == {0: 0, 1: 1, 2: 0}


def test_minimum_score_of_two_excludes_partially_relevant_publications(criterion_run):
    criterion_run["collection_settings"] = {"min_relevance_score": 2}
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(constraint_matches=[assessment("C1", "No")], relevance_category="Partially relevant",
                      relevance_score=1, is_relevant=False)
    state = ResearchState.model_validate(criterion_run)
    assert state.relevant_publications() == []
    assert state.retrieval_metrics().relevant == 0


def test_unknown_evidence_is_partially_relevant_and_included(criterion_run):
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(evidence_match=assessment("E1", "Unknown"), relevance_category="Partially relevant",
                      relevance_score=1)
    state = ResearchState.model_validate(criterion_run)
    assert state.relevant_publications() == state.publications
    assert state.retrieval_metrics().relevance_category_counts["Partially relevant"] == 1


def test_title_only_publication_with_unknown_evidence_is_included_without_extracts(criterion_run):
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(screening_basis="title_only", evidence_match=assessment("E1", "Unknown"),
                      constraint_matches=[assessment("C1", "Unknown")], relevance_category="Partially relevant",
                      relevance_score=1, key_findings=[], publication_gaps=[])
    criterion_run["publications"][0]["abstract"] = None
    state = ResearchState.model_validate(criterion_run)
    publication, = state.relevant_publications()
    assert publication.screening_basis == "title_only" and publication.evidence_match.status == "Unknown"
    assert publication.key_findings == publication.publication_gaps == []


def test_title_only_publication_cannot_carry_findings(criterion_run):
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(screening_basis="title_only", key_findings=["Not reported in a title."])
    criterion_run["publications"][0]["abstract"] = None
    with pytest.raises(ValidationError, match="Title-only screening cannot contain findings"):
        ResearchState.model_validate(criterion_run)


def test_score_counts_and_mean_include_zero_scores(criterion_run):
    not_relevant = {
        "screening_basis": "title_and_abstract", "relevance_category": "Not relevant", "relevance_score": 0,
        "is_relevant": False, "topic_ids": ["T1"], "topic_matches": [assessment("T1", "Yes")],
        "constraint_matches": [assessment("C1", "Yes")], "evidence_match": assessment("E1", "No"),
    }
    row = criterion_run["iteration_history"][0]
    row["search"]["publication_ids"].append("W2")
    row["screening"]["W2"] = not_relevant
    criterion_run["publications"].append({
        "publication_id": "W2", "title": "Tree survey", "abstract": "No temperature results.",
        "screened_iteration": 1, **not_relevant,
    })
    state = ResearchState.model_validate(criterion_run)
    metrics = state.retrieval_metrics()
    assert metrics.relevance_score_counts == {0: 1, 1: 0, 2: 1}
    assert metrics.mean_relevance_score == 1.0
    assert (metrics.screened, metrics.relevant, metrics.relevance_rate) == (2, 1, 0.5)
    assert state.publications[1].relevance_score == 0 and state.publications[1].relevance_score is not None
    assert [publication.publication_id for publication in state.relevant_publications()] == ["W1"]


def test_mismatched_evidence_is_not_relevant(criterion_run):
    for record in (criterion_run["publications"][0], criterion_run["iteration_history"][0]["screening"]["W1"]):
        record.update(evidence_match=assessment("E1", "No"), relevance_category="Not relevant",
                      relevance_score=0, is_relevant=False)
    state = ResearchState.model_validate(criterion_run)
    assert state.relevant_publications() == []
    assert state.retrieval_metrics().relevance_category_counts["Not relevant"] == 1


@pytest.mark.parametrize("minimum", [3, 5])
def test_current_policy_rejects_a_minimum_above_two(criterion_run, minimum):
    criterion_run["collection_settings"] = {"min_relevance_score": minimum}
    with pytest.raises(ValidationError, match="0–2 relevance scale"):
        ResearchState.model_validate(criterion_run)


@pytest.mark.parametrize("saved_category", ["Directly relevant", "Highly relevant"])
def test_saved_v4_state_keeps_its_five_level_scale(criterion_run, saved_category):
    state = ResearchState.model_validate(as_legacy_scored_run(criterion_run, category=saved_category))
    assert state.publications[0].relevance_category == "Directly relevant"
    assert state.iteration_history[0].screening["W1"].relevance_category == "Directly relevant"
    restored = ResearchState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert restored.relevant_publications() == restored.publications
    assert restored.retrieval_metrics().relevance_score_counts == {1: 0, 2: 0, 3: 0, 4: 0, 5: 1}
    assert restored.retrieval_metrics().mean_relevance_score == 5
    assert restored.retrieval_metrics().relevance_category_counts == {
        "Directly relevant": 1, "Partially relevant": 0, "Contextually relevant": 0,
        "Marginally relevant": 0, "Not relevant": 0,
    }
    assert cumulative_metrics(restored)["highly_relevant_publications"] == 1
    assert restored.collection_settings.min_relevance_score == 3


def test_saved_v4_state_rejects_the_new_categories(criterion_run):
    with pytest.raises(ValidationError, match="Relevance category must match"):
        ResearchState.model_validate(as_legacy_scored_run(criterion_run, category="Fully relevant", score=5))


def test_saved_v4_state_rejects_a_score_of_zero(criterion_run):
    with pytest.raises(ValidationError, match="do not use a relevance score of 0"):
        ResearchState.model_validate(as_legacy_scored_run(criterion_run, category="Not relevant", score=0))


def test_previous_category_only_policy_keeps_its_original_metrics(criterion_run):
    criterion_run["policy_version"] = CATEGORICAL_POLICY_VERSION
    legacy = {"relevance_score": 4, "relevance_category": "Highly relevant", "mismatch_issues": [
        {"issue_type": "scope_mismatch", "description": "Historical field."},
    ], "is_relevant": None}
    criterion_run["publications"][0].update(legacy)
    criterion_run["iteration_history"][0]["screening"]["W1"].update(legacy)
    metrics = ResearchState.model_validate(criterion_run).retrieval_metrics()
    assert metrics.relevant is metrics.relevance_rate is None
    assert metrics.relevance_category_counts["Directly relevant"] == 1
    assert metrics.relevance_score_counts == {}
    assert metrics.mean_relevance_score is None


@pytest.mark.parametrize("updates,error", [
    ({"unknown_count": 1}, "counts must sum"),
    ({"coverage_rate": 0.5}, "fraction of confirmed matches"),
    ({"threshold_met": False}, "threshold flag"),
    ({"confirmed_match_count": 0, "total_assessed_publications": 0, "coverage_rate": 0.01}, "fraction of confirmed"),
])
def test_rejects_inconsistent_coverage_statistics(updates, error):
    with pytest.raises(ValidationError, match=error):
        CoverageDiagnostic.model_validate(diagnostic("T1", "topic") | updates)


def test_coverage_accepts_floating_point_rounding_and_threshold_equality():
    data = diagnostic("T1", "topic") | {
        "total_assessed_publications": 3, "unknown_count": 2, "coverage_rate": 0.3333333333,
        "threshold": 0.3333333333,
    }
    assert CoverageDiagnostic.model_validate(data).threshold_met


@pytest.mark.parametrize("changes,error", [
    ({"topic_matches": []}, "Topic assessments"),
    ({"topic_matches": [assessment("T9", "Yes")]}, "Topic assessments"),
    ({"constraint_matches": []}, "Constraint assessments"),
    ({"constraint_matches": [assessment("C1", "Yes"), assessment("C1", "Unknown")]}, "Constraint assessments"),
    ({"evidence_match": None}, "Evidence assessments"),
    ({"evidence_match": assessment("E2", "Yes")}, "Evidence assessments"),
    ({"relevance_category": "Other"}, "Fully relevant"),
    ({"relevance_category": "Directly relevant"}, "Relevance category must match"),
    ({"relevance_category": None}, "Relevance category must match"),
    ({"relevance_category": "Partially relevant"}, "Relevance category must match"),
    ({"relevance_score": None}, "Relevance score must match"),
    ({"relevance_score": 1}, "Relevance score must match"),
    ({"relevance_score": 4}, "must be 0, 1 or 2"),
    ({"relevance_score": 6}, "less than or equal to 5"),
    ({"is_relevant": False}, "Binary relevance must match"),
    ({"is_relevant": None}, "Binary relevance must match"),
    ({"topic_ids": []}, "confirmed topic matches"),
])
def test_criterion_history_rejects_invalid_assessments(criterion_run, changes, error):
    criterion_run["iteration_history"][0]["screening"]["W1"].update(changes)
    with pytest.raises(ValidationError, match=error):
        ResearchState.model_validate(criterion_run)


@pytest.mark.parametrize("ids", [
    [("T1", "topic"), ("C1", "constraint")],
    [("T1", "topic"), ("C1", "constraint"), ("E1", "evidence"), ("E1", "evidence")],
    [("T1", "topic"), ("C1", "topic"), ("E1", "evidence")],
    [("T2", "topic"), ("C1", "constraint"), ("E1", "evidence")],
])
def test_criterion_snapshots_require_exact_ids_and_types(criterion_run, ids):
    criterion_run["iteration_history"][0]["coverage_after"]["criteria"] = [diagnostic(*item) for item in ids]
    with pytest.raises(ValidationError, match="fixed criterion IDs and types"):
        ResearchState.model_validate(criterion_run)


@pytest.mark.parametrize("field,value,error", [
    ("research_topics", [], "fixed topics"),
    ("research_constraints", None, "constraint collection"),
    ("required_evidence", None, "required evidence"),
    ("required_evidence", " ", "must not be blank"),
    ("research_topics", [{"topic_id": "E1", "label": "Trees", "definition": "Urban trees."}], "must be unique"),
    ("research_topics", [{"topic_id": "T1", "label": "Trees", "definition": "Trees."}] * 2, "Duplicate research topic"),
    ("research_constraints",
     [{"constraint_id": "C1", "type": "period", "description": "Summer."}] * 2, "Duplicate research constraint"),
])
def test_fixed_criteria_required_before_retrieval(criterion_run, field, value, error):
    criterion_run[field] = value
    with pytest.raises(ValidationError, match=error):
        ResearchState.model_validate(criterion_run)


def test_criterion_partial_state_without_question_analysis_round_trips():
    state = ResearchState(
        research_question=QUESTION, policy_version=CRITERION_POLICY_VERSION,
        execution={"status": "failed", "termination_reason": "execution_failure", "failure_stage": "topic_identification"},
    )
    assert ResearchState.model_validate_json(state.model_dump_json()) == state


def test_criterion_publication_must_match_iteration_observation(criterion_run):
    criterion_run["publications"][0]["key_findings"] = ["Not present in the history."]
    with pytest.raises(ValidationError, match="must match its latest iteration observation"):
        ResearchState.model_validate(criterion_run)


@pytest.mark.parametrize("fields,error", [
    ({"relevance_score": 1}, "Relevance score must match"),
    ({"is_relevant": False}, "Binary relevance must match"),
])
def test_publication_relevance_must_match_its_assessment(criterion_run, fields, error):
    criterion_run["publications"][0].update(fields)
    with pytest.raises(ValidationError, match=error):
        ResearchState.model_validate(criterion_run)


@pytest.mark.parametrize("iteration,strategy", [(1, "Q2"), (2, "Q0"), (2, "Q4")])
def test_criterion_iterations_require_q0_then_q2(criterion_run, iteration, strategy):
    rows = criterion_run["iteration_history"]
    if iteration == 2:
        rows.append(rows[0] | {"iteration": 2, "search_strategy": strategy})
    else:
        rows[0]["search_strategy"] = strategy
    criterion_run["execution"].update(iteration=iteration, search_strategy=strategy)
    with pytest.raises(ValidationError, match="requires Q0 for the first iteration and Q2 thereafter"):
        ResearchState.model_validate(criterion_run)


def test_historical_aggregate_snapshots_and_scores_remain_readable(criterion_run):
    criterion_run["policy_version"] = "criterion-coverage-v2"
    criterion_run["execution"]["termination_reason"] = "query_strategies_exhausted"
    criterion_run["collection_settings"] = {"min_relevance_score": 4}
    after = criterion_run["iteration_history"][0]["coverage_after"]
    after.update(
        all_constraints=diagnostic("all_constraints", "constraint"),
        combined_topics=[diagnostic("T1", "topic")],
    )
    criterion_run["iteration_history"][0]["screening"]["W1"].update(
        relevance_category=None, relevance_score=None, is_relevant=None,
    )
    criterion_run["publications"][0].update(relevance_score=3, relevance_category=None, is_relevant=None, constraint_assessments=[
        {"constraint_id": "C1", "alignment": "match", "justification": "Explicit summer data."},
    ])
    state = ResearchState.model_validate(criterion_run)
    restored = ResearchState.model_validate_json(state.model_dump_json())
    snapshot = restored.iteration_history[0].coverage_after
    assert isinstance(snapshot, LegacyCoverageSnapshot)
    assert snapshot.all_constraints.criterion_id == "all_constraints"
    assert snapshot.combined_topics[0].criterion_id == "T1"
    assert restored.publications[0].relevance_category is None
    assert restored.publications[0].relevance_score == 3
    assert restored.retrieval_metrics().relevant == 0


def test_score_five_requires_a_scored_policy_version(criterion_run):
    as_legacy_scored_run(criterion_run)
    criterion_run["policy_version"] = CATEGORICAL_POLICY_VERSION
    criterion_run["iteration_history"][0]["screening"]["W1"]["is_relevant"] = None
    criterion_run["publications"][0]["is_relevant"] = None
    with pytest.raises(ValidationError, match="Historical assessments"):
        ResearchState.model_validate(criterion_run)


def test_historical_metrics_keep_score_four_as_highly_relevant(run):
    metrics = cumulative_metrics(run)
    assert metrics["highly_relevant_publications"] == 1
    assert metrics["relevant_publications"] == 1
    assert metrics["relevance_rate"] == 0.5
    assert "mean_relevance_score" not in metrics


@pytest.fixture
def run():
    return ResearchState.model_validate({
        "research_question": QUESTION,
        "policy_version": "test-policy",
        "execution": {
            "iteration": 3, "search_strategy": "Q4", "status": "completed",
            "termination_reason": "early_success", "api_calls": 8, "tokens_used": 900,
        },
        "retrieval_issues": [
            {"iteration": 1, "issue_type": "test-observation", "description": "Few distinct works",
             "source_component": "retrieval"},
            {"iteration": 2, "issue_type": "another-observation", "description": "Coverage is uneven",
             "source_component": "screening"},
        ],
        "iteration_history": [
            {
                "iteration": 1, "search_strategy": "Q2", "selection_reason": "Initial strategy",
                "search": {
                    "query": '"city trees" "summer temperatures"', "justification": "Keep phrases",
                    "outcome": "completed", "request_attempts": 2, "elapsed_seconds": 0.4,
                    "publication_ids": ["W1", "W2", "W1"],
                },
                "usage": {"api_calls": 4, "tokens_used": 700, "elapsed_seconds": 1.0},
            },
            {
                "iteration": 2, "search_strategy": "Q3", "selection_reason": "Try a different query",
                "known_issue_indices": [0],
                "search": {
                    "query": '"city trees" AND "summer temperatures"', "justification": "Join concepts",
                    "outcome": "completed", "request_attempts": 1, "elapsed_seconds": 0.2,
                    "publication_ids": ["W2", "W3"],
                },
                "usage": {"api_calls": 2, "tokens_used": 150, "elapsed_seconds": 0.5},
            },
            {
                "iteration": 3, "search_strategy": "Q4", "selection_reason": "Inspect another option",
                "known_issue_indices": [0, 1],
                "usage": {"api_calls": 1, "tokens_used": 50, "elapsed_seconds": 0.1},
            },
        ],
        "publications": [
            {"publication_id": "W1", "title": "Cities and tree cover", "relevance_score": 4,
             "abstract": "We measured daytime temperatures only.",
             "screened_iteration": 1, "publication_gaps": ["No nighttime measurements"]},
            {"publication_id": "W2", "title": "Street names", "relevance_score": 1,
             "screened_iteration": 2},
            {"publication_id": "W3", "title": "Summer heat"},
        ],
    })


def test_version_and_legacy_snapshot_are_isolated():
    snapshot = {
        "research_question": QUESTION,
        "plan": {"subquestions": [{"id": "subq1", "question": QUESTION}]},
        "search_history": [{"query": "city trees", "iteration": 1, "subquestion_id": "subq1"}],
    }
    legacy = LegacyResearchState.model_validate(snapshot)
    assert legacy.search_history[0].subquestion_id == "subq1"
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ResearchState.model_validate(snapshot)
    with pytest.raises(ValidationError, match="Input should be 2"):
        ResearchState(research_question=QUESTION, schema_version=1)


def test_serialization_preserves_decision_context_without_storing_derived_fields(run):
    restored = ResearchState.model_validate_json(run.model_dump_json())
    assert restored == run
    assert [entry.iteration for entry in restored.search_history] == [1, 2]
    selected = restored.iteration_history[1]
    assert selected.search_strategy == "Q3"
    assert selected.selection_reason == "Try a different query"
    assert [restored.retrieval_issues[index].description for index in selected.known_issue_indices] == [
        "Few distinct works",
    ]
    assert selected.search.query == '"city trees" AND "summer temperatures"'
    assert selected.usage.api_calls == 2
    assert selected.usage.tokens_used == 150
    assert selected.usage.elapsed_seconds == 0.5
    assert restored.publications[0].publication_gaps == ["No nighttime measurements"]
    assert restored.publications[1].screened_iteration == 2
    assert restored.publications[2].screened_iteration is None
    assert restored.execution.termination_reason == "early_success"
    assert restored.assessment_results.status == "pending"
    assert "search_history" not in restored.model_dump()
    assert "retrieval_metrics" not in restored.model_dump()


def test_metrics_deduplicate_across_and_within_searches(run):
    metrics = run.retrieval_metrics()
    first, second = metrics.searches
    assert (first.returned_records, first.duplicate_records, first.new_publication_ids) == (3, 1, ["W1", "W2"])
    assert (second.returned_records, second.duplicate_records, second.new_publication_ids) == (2, 1, ["W3"])
    assert (first.request_attempts, first.elapsed_seconds) == (2, 0.4)
    assert (metrics.distinct_publications, metrics.screened, metrics.unscreened, metrics.relevant) == (3, 2, 1, 1)
    assert metrics.relevance_rate == 0.5


@pytest.mark.parametrize("outcome,attempts", [
    ("completed", 1), ("failed", 1), ("budget_interrupted", 0),
])
def test_search_outcome_is_preserved_when_there_are_no_results(outcome, attempts):
    state = ResearchState.model_validate({
        "research_question": QUESTION,
        "policy_version": "test-policy",
        "execution": {"iteration": 1, "search_strategy": "Q0"},
        "iteration_history": [{
            "iteration": 1, "search_strategy": "Q0", "selection_reason": "Use the supplied question",
            "search": {
                "query": QUESTION, "justification": "Verbatim",
                "outcome": outcome, "request_attempts": attempts, "elapsed_seconds": 0.0,
            },
        }],
    })
    state = ResearchState.model_validate_json(state.model_dump_json())
    result = state.search_history[0].search
    assert result.outcome == outcome
    assert result.results_count == 0
    assert state.retrieval_metrics().relevance_rate is None


def test_merge_keeps_canonical_identity_and_screening_after_reload(run):
    batch = [
        Publication(publication_id="https://openalex.org/w1", title="Duplicate", doi="https://doi.org/10.1/Example"),
        Publication(publication_id="W4", title="Same DOI", doi="doi:10.1/example"),
        Publication(publication_id="W4", title="Same work with another DOI", doi="https://dx.doi.org/10.1/Alias"),
    ]
    assert run.merge_publications(batch) == ["W1", "W1", "W1"]
    restored = ResearchState.model_validate_json(run.model_dump_json())
    assert restored.merge_publications([
        Publication(publication_id="W4", title="Alias without DOI"),
        Publication(publication_id="W5", title="Match via alternate DOI", doi="10.1/ALIAS"),
    ]) == ["W1", "W1"]
    original = restored.publications[0]
    assert original.title == "Cities and tree cover"
    assert original.relevance_score == 4
    assert original.screened_iteration == 1
    assert original.alternate_work_ids == ["W4", "W5"]
    assert len(restored.publications) == 3


def test_merge_rejects_conflicting_id_and_doi_without_partial_changes():
    state = ResearchState(research_question=QUESTION, publications=[
        Publication(publication_id="W1", title="First", doi="10.1/first"),
        Publication(publication_id="W2", title="Second", doi="10.1/second"),
    ])
    before = state.model_dump()
    with pytest.raises(ValueError, match="conflicting canonical"):
        state.merge_publications([
            Publication(publication_id="W3", title="New work"),
            Publication(publication_id="W1", title="Conflicting record", doi="10.1/second"),
        ])
    assert state.model_dump() == before


def test_rejects_duplicate_doi_in_persisted_state():
    with pytest.raises(ValidationError, match="multiple works"):
        ResearchState(research_question=QUESTION, publications=[
            Publication(publication_id="W1", title="First", doi="https://doi.org/10.1/A"),
            Publication(publication_id="W2", title="Second", doi="doi:10.1/a"),
        ])


def test_rejects_dangling_publication_provenance(run):
    snapshot = run.model_dump()
    snapshot["iteration_history"][0]["search"]["publication_ids"].append("W90")
    with pytest.raises(ValidationError, match="unknown canonical publication"):
        ResearchState.model_validate(snapshot)


@pytest.mark.parametrize("index,error", [(1, "future"), (2, "unknown")])
def test_rejects_invalid_issue_references(run, index, error):
    snapshot = run.model_dump()
    snapshot["iteration_history"][0]["known_issue_indices"] = [index]
    with pytest.raises(ValidationError, match=f"{error} retrieval issue"):
        ResearchState.model_validate(snapshot)


def test_rejects_screening_before_retrieval(run):
    snapshot = run.model_dump()
    snapshot["publications"][2].update(relevance_score=2, screened_iteration=1)
    with pytest.raises(ValidationError, match="at or after publication retrieval"):
        ResearchState.model_validate(snapshot)


def test_rejects_screening_score_without_iteration():
    with pytest.raises(ValidationError, match="recorded together"):
        Publication(publication_id="W1", title="Work", relevance_score=1)


def test_current_state_matches_history_and_policy(run):
    snapshot = run.model_dump()
    snapshot["execution"]["search_strategy"] = "Q0"
    with pytest.raises(ValidationError, match="must match iteration history"):
        ResearchState.model_validate(snapshot)
    snapshot["policy_version"] = None
    with pytest.raises(ValidationError, match="requires a policy version"):
        ResearchState.model_validate(snapshot)


def test_original_question_and_final_assessment_round_trip(run):
    snapshot = run.model_dump()
    snapshot["research_question"] = f"  {QUESTION}  "
    snapshot["assessment_results"] = {
        "status": "completed",
        "synthesis": {
            "claims": [], "evidence_gaps": [], "limitations": [], "contradictions": [],
            "recommendations": [], "evidence_sufficient": False,
            "assessment": {"text": "The sample does not cover nighttime conditions", "citation_ids": ["W1"]},
        },
    }
    state = ResearchState.model_validate(snapshot)
    restored = ResearchState.model_validate_json(state.model_dump_json())
    assert restored.research_question == snapshot["research_question"]
    assert restored.assessment_results.synthesis.evidence_sufficient is False
    snapshot["assessment_results"]["status"] = "skipped_budget"
    with pytest.raises(ValidationError, match="Only a completed assessment"):
        ResearchState.model_validate(snapshot)


def test_budget_tracker_accepts_new_execution_counters():
    state = ResearchState(research_question=QUESTION, usage_limits={
        "max_api_calls": 1, "max_results_per_query": 6,
    })
    snapshot = state.model_dump()
    assert snapshot["retrieval_settings"]["openalex_page_size"] == 6
    assert "max_results_per_query" not in snapshot["usage_limits"]
    tracker = APIUsageTracker(snapshot["execution"], state.usage_limits)
    tracker.check_budget()
    tracker.record_openalex_call()
    with pytest.raises(BudgetExceededError, match="API call limit"):
        tracker.check_budget()
    assert ResearchState.model_validate(snapshot).execution.api_calls == 1


@pytest.mark.parametrize("field", ["max_results_per_query", "openalex_page_size"])
def test_saved_result_limit_migrates_without_overwriting_explicit_retrieval_settings(field):
    snapshot = {
        "research_question": QUESTION,
        "usage_limits": {"max_results_per_query": 6, "max_api_calls": 9},
        "retrieval_settings": {field: 10, "language": "en"},
    }

    state = ResearchState.model_validate(snapshot)

    assert state.retrieval_settings.openalex_page_size == 10
    assert state.retrieval_settings.language == "en"
    assert state.usage_limits.max_api_calls == 9
    assert snapshot["usage_limits"]["max_results_per_query"] == 6
    assert ResearchState.model_validate_json(state.model_dump_json()) == state


def test_incomplete_metadata_round_trips_and_preserves_distinct_screening_states(run):
    snapshot = run.model_dump()
    snapshot["retrieval_settings"]["work_types"] = ["article"]
    snapshot["publications"][1].update(
        relevance_score=3, relevance_justification="Based on the title alone. Some topical overlap.",
    )
    snapshot["publications"][2].update(
        title=None, abstract=None, screening_basis="not_assessable", screened_iteration=2,
    )
    snapshot["publications"].append({"publication_id": "W4", "title": None, "abstract": None})
    snapshot["iteration_history"][1]["search"]["publication_ids"].append("W4")
    snapshot["publications"][0]["key_findings"] = ["The study measured daytime temperatures."]
    state = ResearchState.model_validate(snapshot)
    restored = ResearchState.model_validate_json(state.model_dump_json())
    with_findings, without_findings, not_assessable, unscreened = restored.publications
    assert restored.retrieval_settings.work_types == ("article",)
    assert with_findings.key_findings and with_findings.screening_basis == "title_and_abstract"
    assert without_findings.relevance_score == 3 and without_findings.key_findings == []
    assert without_findings.screening_basis == "title_only"
    assert not_assessable.screening_basis == "not_assessable" and not_assessable.relevance_score is None
    assert unscreened.screening_basis is None and unscreened.relevance_score is None
    assert unscreened.title is unscreened.abstract is unscreened.work_type is unscreened.cited_by_count is None
    metrics = restored.retrieval_metrics()
    assert (metrics.screened, metrics.unscreened, metrics.not_assessable) == (2, 1, 1)


@pytest.mark.parametrize("fields,error", [
    ({"title": "Title", "screening_basis": "abstract_only", "relevance_score": 3},
     "does not match available"),
    ({"screening_basis": "not_assessable", "relevance_score": 1}, "Only assessed publications"),
    ({"screening_basis": "not_assessable", "topic_ids": ["T1"]}, "without an assessment"),
    ({"title": "Title", "screening_basis": "title_only", "relevance_score": 3, "key_findings": ["Finding"]},
     "cannot contain findings"),
])
def test_rejects_inconsistent_screening_basis(fields, error):
    with pytest.raises(ValidationError, match=error):
        Publication(publication_id="W1", screened_iteration=1, **fields)


def test_merge_fills_missing_metadata_without_conflating_null_and_zero():
    state = ResearchState(research_question=QUESTION, publications=[
        Publication(publication_id="W1"),
        Publication(publication_id="W2", cited_by_count=0),
    ])
    state.merge_publications([
        Publication(publication_id="W1", abstract="A summary", work_type="article", cited_by_count=6),
        Publication(publication_id="W2", cited_by_count=7),
    ])
    first, second = state.publications
    assert first.title is None and first.abstract == "A summary"
    assert first.work_type == "article" and first.cited_by_count == 6
    assert second.cited_by_count == 0
