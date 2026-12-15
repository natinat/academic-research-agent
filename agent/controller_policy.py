"""Deterministic retrieval policy and metrics derived from recorded outcomes."""

from collections import Counter

from agent.relevance import classify_criterion_matches
from agent.shared_state import (
    CoverageDiagnostic, CoverageSnapshot, CriterionMatches, EVIDENCE_CRITERION_ID, IterationRecord, LegacyCoverageSnapshot,
    RelevanceCategory, ResearchState, ScreeningObservation, mean_relevance_score, relevance_category_counts,
    relevance_score_counts,
)


def classify_relevance(assessment: CriterionMatches) -> RelevanceCategory:
    """Derive a new publication's relevance category (Fully, Partially or Not relevant) from its criterion assessments."""
    return classify_criterion_matches(assessment)


def criterion_coverage(state: ResearchState) -> CoverageSnapshot:
    """Calculate coverage from the distinct currently assessed publications."""
    # Count each assessed work once, including excluded papers. This shows
    # which criteria retrieval reached even when no single paper meets them all.
    assessed = [publication for publication in state.publications if publication.evidence_match is not None]
    settings = state.collection_settings
    match_target = settings.min_matches_per_criterion
    criteria = [
        ("topic", topic.topic_id, topic.definition, settings.min_topic_coverage)
        for topic in state.research_topics
    ]
    criteria.extend(
        ("constraint", constraint.constraint_id, constraint.description, settings.min_constraint_coverage)
        for constraint in state.research_constraints or ()
    )
    if state.required_evidence is not None:
        criteria.append(("evidence", EVIDENCE_CRITERION_ID, state.required_evidence, settings.min_evidence_coverage))

    total = len(assessed)
    counts = Counter()
    for publication in assessed:
        counts["evidence", EVIDENCE_CRITERION_ID, publication.evidence_match.status] += 1
        for match in publication.topic_matches:
            counts["topic", match.criterion_id, match.status] += 1
        for match in publication.constraint_matches:
            counts["constraint", match.criterion_id, match.status] += 1

    def diagnostic(kind, identifier, description, threshold):
        # Unknown matches cannot establish coverage, even when the inclusion
        # policy retains the paper for further assessment.
        yes = counts[kind, identifier, "Yes"]
        rate = yes / total if total else 0.0
        return CoverageDiagnostic(
            criterion_id=identifier, criterion_type=kind, description=description,
            confirmed_match_count=yes, explicit_mismatch_count=counts[kind, identifier, "No"],
            unknown_count=counts[kind, identifier, "Unknown"], total_assessed_publications=total,
            coverage_rate=rate,
            threshold=threshold if match_target is None else None,
            match_target=match_target,
            threshold_met=(yes >= match_target if match_target is not None else rate >= threshold),
        )

    return CoverageSnapshot(criteria=[diagnostic(*criterion) for criterion in criteria])


def requery_instructions(snapshot: CoverageSnapshot) -> list[str]:
    """Return query priorities for unmet coverage targets, or an empty list to stop."""
    unmet = [item for item in snapshot.targets if not item.threshold_met]
    topics = ", ".join(item.criterion_id for item in unmet if item.criterion_type == "topic")
    instructions = []
    if topics:
        instructions.append(f"Target the underrepresented research topics ({topics}).")
    constraints = ", ".join(item.criterion_id for item in unmet if item.criterion_type == "constraint")
    if constraints:
        instructions.append(f"Emphasize the required research constraints with unmet coverage targets ({constraints}).")
    if any(item.criterion_type == "evidence" for item in unmet):
        instructions.append("Emphasize the type of relationship or outcome described in the required evidence.")
    return instructions


def _coverage_metrics(snapshot: CoverageSnapshot) -> dict:
    entries = [item.model_dump() for item in snapshot.criteria]
    legacy = {}
    targets = snapshot.targets
    if isinstance(snapshot, LegacyCoverageSnapshot):
        legacy = {
            "all_constraints_coverage": snapshot.all_constraints.model_dump() if snapshot.all_constraints else None,
            "combined_topic_coverage": [item.model_dump() for item in snapshot.combined_topics],
        }
        targets = [item for item in targets if item.criterion_type != "constraint"]
        if snapshot.all_constraints is not None:
            targets.append(snapshot.all_constraints)
    return {
        "topic_coverage": [item for item in entries if item["criterion_type"] == "topic"],
        "constraint_coverage": [item for item in entries if item["criterion_type"] == "constraint"],
        "evidence_coverage": next((item for item in entries if item["criterion_type"] == "evidence"), None),
        "criteria_below_threshold": [item.model_dump() for item in targets if not item.threshold_met],
        **legacy,
    }


def _top_score(state: ResearchState) -> int:
    """Highest score on the run's scale: 2 (Fully relevant) now, 5 for saved criterion-coverage-v4 runs."""
    return max(state.relevance_scale.values())


def newly_relevant_ids(state: ResearchState, record: IterationRecord) -> set[str]:
    """Return works reaching the run's relevance threshold for the first time."""
    if state.uses_criterion_policy and not state.uses_scored_relevance:
        return set()
    minimum = state.collection_settings.min_relevance_score

    def is_relevant(assessment: ScreeningObservation) -> bool:
        if state.uses_scored_relevance:
            return assessment.is_relevant is True
        return (assessment.relevance_score or 0) >= minimum

    earlier = {
        pid for iteration in state.iteration_history[:record.iteration - 1]
        for pid, assessment in iteration.screening.items() if is_relevant(assessment)
    }
    return {pid for pid, assessment in record.screening.items() if is_relevant(assessment)} - earlier


def iteration_metrics(state: ResearchState, record: IterationRecord) -> dict:
    search = record.search
    ids = set(search.publication_ids) if search else set()
    seen = {
        pid for row in state.iteration_history[:record.iteration - 1]
        if row.search for pid in row.search.publication_ids
    }
    new_ids = ids - seen
    screening = list(record.screening.values())
    if state.uses_criterion_policy:
        relevance = {
            "assessed_publications": sum(item.screening_basis != "not_assessable" for item in screening),
            "not_assessable_publications": len(
                {pid for pid, item in record.validation_changes.items() if not item.eligible}
                | {pid for pid, item in record.screening.items() if item.screening_basis == "not_assessable"}
            ),
            "relevance_category_counts": relevance_category_counts(
                (item.relevance_category for item in screening), state.relevance_scale,
            ),
        }
    else:
        scored = [item.relevance_score for item in screening if item.relevance_score is not None]
        relevant = sum(score >= state.collection_settings.min_relevance_score for score in scored)
        relevance = {
            "relevant_publications": relevant if scored or not screening else None,
            "new_relevant_publications": len(newly_relevant_ids(state, record)),
            "relevance_rate": relevant / len(scored) if scored else None,
            "highly_relevant_publications": scored.count(4),
            "relevance_category_counts": dict(Counter(item.relevance_category for item in screening if item.relevance_category)),
            "unclassified_publications": sum(item.relevance_category is None and item.relevance_score is None for item in screening),
        }
    if state.uses_scored_relevance:
        score_counts = relevance_score_counts((item.relevance_score for item in screening), state.relevance_scale)
        relevant = sum(item.is_relevant is True for item in screening)
        scored_count = sum(score_counts.values())
        relevance.update(
            relevance_score_counts=score_counts,
            mean_relevance_score=mean_relevance_score(score_counts),
            relevant_publications=relevant,
            not_relevant_publications=scored_count - relevant,
            new_relevant_publications=len(newly_relevant_ids(state, record)),
            relevance_rate=relevant / scored_count if scored_count else None,
            highly_relevant_publications=score_counts[_top_score(state)],
        )
    validation = list(record.validation_changes.values())
    if search:
        validation.extend(item.validation for item in search.unidentified)
    returned = search.results_count if search else 0
    duplicates = len(search.publication_ids) - len(new_ids) if search else 0
    return {
        "retrieved_records": returned,
        "unique_publications": len(ids),
        "new_unique_publications": len(new_ids),
        "duplicate_records": duplicates,
        "duplication_rate": duplicates / returned if returned else None,
        "excluded_publications": sum(not item.eligible for item in validation),
        "screened_publications": relevance.get("assessed_publications", len(screening)),
        "unscreened_publications": len(record.pending_screening_ids),
        **relevance,
        "coverage_before": (record.coverage_before.model_dump() if isinstance(record.coverage_before, CoverageSnapshot)
                            else record.coverage_before),
        "coverage_after": (record.coverage_after.model_dump() if isinstance(record.coverage_after, CoverageSnapshot)
                           else record.coverage_after),
        **_coverage_metrics(record.coverage_after if isinstance(record.coverage_after, CoverageSnapshot)
                            else LegacyCoverageSnapshot(criteria=[])),
        "missing_metadata_frequency": dict(Counter(field for item in validation for field in item.missing_fields)),
        "usage": record.usage.model_dump() if record.usage else None,
    }


def cumulative_metrics(state: ResearchState) -> dict:
    metrics = state.retrieval_metrics()
    publications = state.publications
    unidentified = [item for row in state.search_history for item in row.search.unidentified]
    validation = [p.validation for p in publications if p.validation is not None]
    validation.extend(item.validation for item in unidentified)
    returned = sum(search.returned_records for search in metrics.searches)
    duplicates = sum(search.duplicate_records for search in metrics.searches)
    if state.uses_criterion_policy:
        coverage = criterion_coverage(state)
        relevance = {
            "assessed_publications": metrics.assessed,
            "not_assessable_publications": metrics.not_assessable,
            "relevance_category_counts": metrics.relevance_category_counts,
        }
    else:
        coverage = next(
            (row.coverage_after for row in reversed(state.iteration_history)
             if isinstance(row.coverage_after, CoverageSnapshot)),
            LegacyCoverageSnapshot(criteria=[]),
        )
        relevance = {
            "relevant_publications": metrics.relevant if metrics.relevance_rate is not None or not metrics.screened else None,
            "new_relevant_publications": len(set().union(*(
                newly_relevant_ids(state, row) for row in state.iteration_history
            ))),
            "relevance_rate": metrics.relevance_rate,
            "highly_relevant_publications": sum(p.relevance_score == 4 for p in publications),
            "relevance_category_counts": dict(Counter(p.relevance_category for p in publications if p.relevance_category)),
            "unclassified_publications": sum(p.evidence_match is not None and p.relevance_category is None for p in publications),
        }
    if state.uses_scored_relevance:
        relevant = metrics.relevant or 0
        relevance.update(
            relevance_score_counts=metrics.relevance_score_counts,
            mean_relevance_score=metrics.mean_relevance_score,
            relevant_publications=relevant,
            not_relevant_publications=sum(metrics.relevance_score_counts.values()) - relevant,
            new_relevant_publications=len(set().union(*(
                newly_relevant_ids(state, row) for row in state.iteration_history
            ))),
            relevance_rate=metrics.relevance_rate,
            highly_relevant_publications=metrics.relevance_score_counts[_top_score(state)],
        )
    return {
        "retrieved_records": returned,
        "unique_publications": metrics.distinct_publications,
        "new_unique_publications": sum(len(search.new_publication_ids) for search in metrics.searches),
        "duplicate_records": duplicates,
        "duplication_rate": duplicates / returned if returned else None,
        "excluded_publications": sum(not item.eligible for item in validation),
        "screened_publications": metrics.screened,
        "unscreened_publications": metrics.unscreened,
        **relevance,
        **_coverage_metrics(coverage),
        "missing_metadata_frequency": dict(Counter(field for item in validation for field in item.missing_fields)),
        "usage": {"api_calls": state.execution.api_calls, "tokens_used": state.execution.tokens_used,
                  "elapsed_seconds": state.execution.runtime_seconds},
    }
