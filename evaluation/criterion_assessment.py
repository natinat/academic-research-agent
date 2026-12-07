"""Validate and replay the current Controller-to-Assessment Judge contract."""

from time import perf_counter

from pydantic import TypeAdapter

from agent.api_usage import APIUsageTracker, UsageLimits
from agent.assessment_judge import ASSESSMENT_FORMAT_VERSION, ASSESSMENT_MODEL, EvidenceAssessment, validate_assessment_output
from agent.screening_judge import CriterionScreeningItem
from agent.shared_state import (
    EVIDENCE_CRITERION_ID, CoverageSnapshot, NonBlank, ResearchQuestionAnalysis, ResearchState,
    determine_screening_basis, validate_retrieval_criteria,
)


def prepare_inputs(research_question, analysis, publications, coverage):
    question = TypeAdapter(NonBlank).validate_python(research_question)
    fixed = ResearchQuestionAnalysis.model_validate(analysis)
    validate_retrieval_criteria(fixed.topics, fixed.constraints, fixed.required_evidence)
    snapshot = CoverageSnapshot.model_validate(coverage)
    topic_ids = {topic.topic_id for topic in fixed.topics}
    constraint_ids = {constraint.constraint_id for constraint in fixed.constraints}
    snapshot.validate_criterion_ids({
        **dict.fromkeys(topic_ids, "topic"), **dict.fromkeys(constraint_ids, "constraint"),
        EVIDENCE_CRITERION_ID: "evidence",
    })
    if not isinstance(publications, list):
        raise ValueError("Publications must be a list of Controller-selected evidence")
    if len({item.total_assessed_publications for item in snapshot.criteria}) != 1:
        raise ValueError("Coverage must use the same screened publication total for every criterion")
    if len(publications) > snapshot.criteria[0].total_assessed_publications:
        raise ValueError("Relevant publications cannot outnumber the screened publications in coverage")

    publication_ids = set()
    for publication in publications:
        if not isinstance(publication, dict):
            raise ValueError("Each publication must be a JSON object")
        if publication.get("is_relevant") is not True:
            raise ValueError("Only Controller-selected relevant publications may be assessed")
        observation = CriterionScreeningItem.model_validate({
            key: value for key, value in publication.items() if key in CriterionScreeningItem.model_fields
        })
        if observation.publication_id in publication_ids:
            raise ValueError("Duplicate publication IDs")
        publication_ids.add(observation.publication_id)
        basis = determine_screening_basis(publication.get("title"), publication.get("abstract"))
        if basis == "not_assessable" or observation.screening_basis != basis:
            raise ValueError(f"{observation.publication_id}: screening basis must match available metadata")
        observation.validate_criterion_ids(topic_ids, constraint_ids)
    return {
        "research_question": question,
        "analysis": fixed.model_dump(mode="json"),
        "publications": publications,
        "coverage": snapshot.model_dump(mode="json"),
    }


def inputs_from_state(state: ResearchState):
    if not state.uses_scored_relevance or not state.iteration_history:
        raise ValueError("Replay requires a criterion-based run with a final coverage snapshot")
    return prepare_inputs(
        state.research_question,
        {"topics": state.research_topics, "constraints": state.research_constraints,
         "required_evidence": state.required_evidence},
        [publication.model_dump(mode="json") for publication in state.relevant_publications()],
        state.iteration_history[-1].coverage_after,
    )


def evaluate_case(inputs, judge):
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, UsageLimits(max_api_calls=1))
    started = perf_counter()
    assessment, error_type = None, None
    status = "no_evidence"
    if inputs["publications"]:
        try:
            result = judge(**inputs, tracker=tracker)
            if result is None:
                raise ValueError("Assessment returned no result for nonempty evidence")
            assessment = EvidenceAssessment.model_validate(result.model_dump(mode="json"))
            validate_assessment_output(
                assessment,
                {topic["topic_id"] for topic in inputs["analysis"]["topics"]},
                {constraint["constraint_id"] for constraint in inputs["analysis"]["constraints"]},
                {publication["publication_id"] for publication in inputs["publications"]},
            )
            status = "completed"
        except Exception as error:
            status, error_type = "failed", type(error).__name__
            assessment = None
            if not usage["api_calls"]:
                tracker.record_openai_response(None)
    return {
        "assessment_format_version": ASSESSMENT_FORMAT_VERSION,
        "assessment_model": ASSESSMENT_MODEL if inputs["publications"] else None,
        "assessment_status": status,
        "assessment_error_type": error_type,
        "evidence_sufficient": (
            assessment.evidence_sufficient if assessment else False if status == "no_evidence" else None
        ),
        "assessment": assessment.model_dump(mode="json") if assessment else None,
        "coverage": inputs["coverage"],
        "usage": {**usage, "elapsed_seconds": perf_counter() - started},
    }
