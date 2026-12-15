"""Version-2 state for research centred on one original question."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from math import isclose
from typing import Annotated, Any, Iterable, Literal, Self
from uuid import UUID, uuid4

from pydantic import (
    AfterValidator, AliasChoices, AwareDatetime, BaseModel, BeforeValidator, ConfigDict, Field, StrictBool,
    field_validator, model_validator,
)

from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE, UsageLimits
from agent.assessment_judge import EvidenceAssessment
from agent.baseline_report import BaselineSynthesis
from agent.fixed_search import normal_doi, work_id
from agent.relevance import classify_criterion_matches


def _nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("Text must not be blank")
    return value


def _work_id(value: str) -> str:
    normalized = work_id(value)
    if normalized is None or int(normalized[1:]) == 0:
        raise ValueError("Expected an OpenAlex work ID")
    return normalized


def _integer_score(value: Any) -> Any:
    if type(value) is not int:
        raise ValueError("Relevance score must be an integer from 1 to 4")
    return value


NonBlank = Annotated[str, AfterValidator(_nonblank)]
WorkId = Annotated[str, AfterValidator(_work_id)]
RelevanceScore = Annotated[Literal[1, 2, 3, 4], BeforeValidator(_integer_score)]
# Stored criterion scores span the current 0–2 scale and the 1–5 scale of saved criterion-coverage-v4 runs.
CriterionRelevanceScore = Annotated[int, Field(strict=True, ge=0, le=5)]
Count = Annotated[int, Field(ge=0)]
Iteration = Annotated[int, Field(ge=1)]
Seconds = Annotated[float, Field(ge=0, allow_inf_nan=False)]
# Persisted history can also contain the strategies used before criterion-based retrieval.
SearchStrategy = Literal["Q0", "Q1", "Q2", "Q3", "Q4"]


class StateModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RetrievalIssue(StateModel):
    model_config = ConfigDict(frozen=True)

    iteration: Iteration
    issue_type: NonBlank
    description: NonBlank
    source_component: NonBlank
    topic_ids: list[NonBlank] = Field(default_factory=list)
    publication_ids: list[WorkId] = Field(default_factory=list)


class ResearchTopic(StateModel):
    model_config = ConfigDict(frozen=True)

    topic_id: NonBlank
    label: NonBlank
    definition: NonBlank


def validate_research_topics(topics: tuple[ResearchTopic, ...]) -> tuple[ResearchTopic, ...]:
    if len({topic.topic_id for topic in topics}) != len(topics):
        raise ValueError("Duplicate research topic IDs")
    return topics


ResearchTopics = Annotated[tuple[ResearchTopic, ...], AfterValidator(validate_research_topics)]


class ResearchConstraint(StateModel):
    model_config = ConfigDict(frozen=True)

    constraint_id: NonBlank
    type: NonBlank
    description: NonBlank


def _validate_research_constraints(constraints: tuple[ResearchConstraint, ...]) -> tuple[ResearchConstraint, ...]:
    if len({constraint.constraint_id for constraint in constraints}) != len(constraints):
        raise ValueError("Duplicate research constraint IDs")
    return constraints


ResearchConstraints = Annotated[tuple[ResearchConstraint, ...], AfterValidator(_validate_research_constraints)]


class ResearchQuestionAnalysis(StateModel):
    """Fixed criteria passed from the Planner to retrieval and screening."""

    model_config = ConfigDict(frozen=True)
    topics: ResearchTopics
    constraints: ResearchConstraints
    # Earlier screening samples may provide only topics and constraints.
    required_evidence: NonBlank | None = None

    @model_validator(mode="after")
    def require_topics(self) -> Self:
        if not self.topics:
            raise ValueError("Question analysis requires at least one research topic")
        return self


class ConstraintAssessment(StateModel):
    constraint_id: NonBlank
    alignment: Literal["match", "partial_match", "mismatch", "unknown"]
    justification: NonBlank


MatchStatus = Literal["Yes", "No", "Unknown"]
CriterionType = Literal["topic", "constraint", "evidence"]
RelevanceCategory = Literal["Fully relevant", "Partially relevant", "Not relevant"]
# Categories recorded by saved criterion-coverage-v3 and v4 runs.
LegacyRelevanceCategory = Literal[
    "Directly relevant", "Partially relevant", "Contextually relevant", "Marginally relevant", "Not relevant",
]
AnyRelevanceCategory = Literal[
    "Fully relevant", "Directly relevant", "Partially relevant", "Contextually relevant", "Marginally relevant",
    "Not relevant",
]


def _normalize_relevance_category(value: Any) -> Any:
    if value == "Highly relevant":
        return "Directly relevant"
    return value


StoredRelevanceCategory = Annotated[AnyRelevanceCategory, BeforeValidator(_normalize_relevance_category)]
RELEVANCE_SCORE_BY_CATEGORY: dict[RelevanceCategory, int] = {
    "Fully relevant": 2,
    "Partially relevant": 1,
    "Not relevant": 0,
}
LEGACY_RELEVANCE_SCORE_BY_CATEGORY: dict[LegacyRelevanceCategory, int] = {
    "Directly relevant": 5,
    "Partially relevant": 4,
    "Contextually relevant": 3,
    "Marginally relevant": 2,
    "Not relevant": 1,
}
DEFAULT_MIN_RELEVANCE_SCORE = 1
HISTORICAL_MIN_RELEVANCE_SCORE = 3
EVIDENCE_CRITERION_ID = "E1"
CRITERION_POLICY_VERSION = "criterion-coverage-v5"
LEGACY_SCORED_POLICY_VERSION = "criterion-coverage-v4"
CATEGORICAL_POLICY_VERSION = "criterion-coverage-v3"
CoverageThreshold = Annotated[float, Field(gt=0, le=1, allow_inf_nan=False)]


class CriterionMatch(StateModel):
    criterion_id: NonBlank
    status: MatchStatus
    justification: NonBlank


class CriterionMatches(StateModel):
    topic_matches: list[CriterionMatch] = Field(default_factory=list)
    constraint_matches: list[CriterionMatch] = Field(default_factory=list)
    evidence_match: CriterionMatch | None = None

    @property
    def confirmed_topic_ids(self) -> list[str]:
        return [match.criterion_id for match in self.topic_matches if match.status == "Yes"]

    def validate_criterion_ids(self, topic_ids: set[str], constraint_ids: set[str]) -> None:
        for kind, matches, expected in (
            ("topic", self.topic_matches, topic_ids),
            ("constraint", self.constraint_matches, constraint_ids),
            ("evidence", [self.evidence_match] if self.evidence_match else [], {EVIDENCE_CRITERION_ID}),
        ):
            ids = [match.criterion_id for match in matches]
            if len(set(ids)) != len(ids) or set(ids) != expected:
                raise ValueError(f"{kind.capitalize()} assessments must match the fixed criterion IDs exactly once")


def derive_relevance(
    category: AnyRelevanceCategory, minimum_score: int, scores: dict[str, int] = RELEVANCE_SCORE_BY_CATEGORY,
) -> tuple[int, bool]:
    score = scores[category]
    return score, score >= minimum_score


def classify_legacy_criterion_matches(assessment: CriterionMatches) -> LegacyRelevanceCategory:
    """Reproduce the five-category rule used by saved criterion-coverage-v3 and v4 runs."""
    if assessment.evidence_match is None:
        raise ValueError("Relevance classification requires an evidence assessment")
    if not assessment.confirmed_topic_ids:
        return "Not relevant"
    constraint_mismatch = any(match.status == "No" for match in assessment.constraint_matches)
    return {
        (False, False): "Directly relevant",
        (True, False): "Partially relevant",
        (False, True): "Contextually relevant",
        (True, True): "Marginally relevant",
    }[constraint_mismatch, assessment.evidence_match.status == "No"]


def validate_retrieval_criteria(
    topics: ResearchTopics, constraints: ResearchConstraints | None, evidence: str | None,
) -> None:
    if not topics or constraints is None or evidence is None or not evidence.strip():
        raise ValueError("Retrieval requires fixed topics, a constraint collection and nonblank required evidence")
    ids = [topic.topic_id for topic in topics] + [item.constraint_id for item in constraints] + [EVIDENCE_CRITERION_ID]
    if len(set(ids)) != len(ids):
        raise ValueError("Fixed research criterion IDs must be unique")


class CoverageDiagnostic(StateModel):
    criterion_id: NonBlank
    criterion_type: CriterionType
    description: NonBlank
    confirmed_match_count: Count
    explicit_mismatch_count: Count
    unknown_count: Count
    total_assessed_publications: Count
    coverage_rate: float = Field(ge=0, le=1)
    threshold: CoverageThreshold | None = None
    match_target: int | None = Field(default=None, ge=1, strict=True)
    threshold_met: bool

    @model_validator(mode="after")
    def validate_counts_and_rate(self) -> Self:
        total = self.total_assessed_publications
        if self.confirmed_match_count + self.explicit_mismatch_count + self.unknown_count != total:
            raise ValueError("Coverage match counts must sum to the total assessed publications")
        rate = self.confirmed_match_count / total if total else 0.0
        if not isclose(self.coverage_rate, rate, rel_tol=1e-9):
            raise ValueError("Coverage rate must equal the fraction of confirmed matches")
        if self.match_target is not None:
            if self.threshold is not None:
                raise ValueError("Count-based coverage must not specify a rate threshold")
            met = self.confirmed_match_count >= self.match_target
        else:
            if self.threshold is None:
                raise ValueError("Legacy coverage requires a rate threshold")
            met = self.coverage_rate >= self.threshold
        if self.threshold_met != met:
            raise ValueError("Coverage threshold flag must reflect the recorded target")
        return self


class CoverageSnapshot(StateModel):
    criteria: list[CoverageDiagnostic]

    @property
    def targets(self) -> list[CoverageDiagnostic]:
        return self.criteria

    def validate_criterion_ids(self, expected: dict[str, CriterionType]) -> None:
        recorded = {item.criterion_id: item.criterion_type for item in self.criteria}
        if len(recorded) != len(self.criteria) or recorded != expected:
            raise ValueError("Coverage diagnostics must match the fixed criterion IDs and types exactly once")


class LegacyCoverageSnapshot(CoverageSnapshot):
    """Aggregated diagnostics recorded by previous policy versions."""

    all_constraints: CoverageDiagnostic | None = None
    combined_topics: list[CoverageDiagnostic] = Field(default_factory=list)


MismatchType = Literal["constraint_mismatch", "relationship_mismatch", "terminology_mismatch", "scope_mismatch"]


class PublicationMismatch(StateModel):
    issue_type: MismatchType
    description: NonBlank


def validate_constraint_assessments(
    assessments: list[ConstraintAssessment], relevance_score: int | None,
    mismatch_issues: list[PublicationMismatch], *, expected_ids: set[str] | None = None,
) -> None:
    ids = {item.constraint_id for item in assessments}
    if len(ids) != len(assessments):
        raise ValueError("Duplicate constraint IDs in publication assessment")
    if expected_ids is not None:
        if ids - expected_ids:
            raise ValueError("Publication assessment references unknown constraint IDs")
        if expected_ids - ids:
            raise ValueError("Publication assessment is missing fixed constraint IDs")
    mismatched = any(item.alignment == "mismatch" for item in assessments)
    if mismatched and relevance_score == 4:
        raise ValueError("A publication with an explicitly mismatched constraint cannot receive relevance score 4")
    if expected_ids is not None or assessments:
        classifications = sum(issue.issue_type == "constraint_mismatch" for issue in mismatch_issues)
        if classifications != int(mismatched):
            raise ValueError("Constraint mismatch classification must reflect the explicit constraint assessments")


ScreeningBasis = Literal["title_and_abstract", "title_only", "abstract_only", "not_assessable"]


def determine_screening_basis(title: str | None, abstract: str | None) -> ScreeningBasis:
    if title and title.strip():
        return "title_and_abstract" if abstract and abstract.strip() else "title_only"
    return "abstract_only" if abstract and abstract.strip() else "not_assessable"


def validate_screening_classification(
    relevance_score: int | None, topic_ids: list[str], mismatch_issues: list[PublicationMismatch],
) -> None:
    if len(set(topic_ids)) != len(topic_ids):
        raise ValueError("Duplicate topic IDs in publication assessment")
    if relevance_score == 4 and mismatch_issues:
        raise ValueError("Publications with relevance score 4 cannot have mismatch issues")


class PublicationValidation(StateModel):
    missing_fields: list[str]
    screening_basis: ScreeningBasis
    eligible: bool
    exclusion_reason: Literal["missing_publication_id", "missing_title_and_abstract"] | None = None

    @model_validator(mode="after")
    def validate_eligibility(self) -> Self:
        if self.eligible != (self.exclusion_reason is None):
            raise ValueError("An ineligible publication requires an exclusion reason")
        return self


class UnidentifiedPublication(StateModel):
    rank: Iteration
    validation: PublicationValidation


class SearchRecord(StateModel):
    query: NonBlank
    justification: NonBlank
    outcome: Literal["completed", "failed", "budget_interrupted"]
    request_attempts: Count
    elapsed_seconds: Seconds
    # Ordered canonical IDs of identified works. Repeated IDs preserve duplicate hits.
    publication_ids: list[WorkId] = Field(default_factory=list)
    unidentified: list[UnidentifiedPublication] = Field(default_factory=list)
    unmerged_publication_ids: list[WorkId] = Field(default_factory=list)
    error_type: NonBlank | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        if self.outcome == "completed":
            if self.error_type is not None or not self.request_attempts:
                raise ValueError("A completed search requires an attempt and no error")
        elif self.publication_ids or self.unidentified or self.unmerged_publication_ids:
            raise ValueError("Only completed searches can contain publication references")
        return self

    @property
    def results_count(self) -> int:
        return len(self.publication_ids) + len(self.unidentified) + len(self.unmerged_publication_ids)


class IterationUsage(StateModel):
    """Run-counter deltas and elapsed time for one stage or iteration."""

    api_calls: Count
    tokens_used: Count
    elapsed_seconds: Seconds


class QueryAttempt(StateModel):
    strategy: SearchStrategy
    selection_reason: NonBlank
    outcome: Literal["accepted", "duplicate", "failed", "budget_interrupted"]
    query: str | None = None
    justification: str | None = None
    error_type: str | None = None
    api_calls: Count = 0


EligibleStrategy = Literal["Q1", "Q2", "Q3", "Q4"]


class ScreeningObservation(CriterionMatches):
    screening_basis: ScreeningBasis
    relevance_score: CriterionRelevanceScore | None = None
    relevance_category: StoredRelevanceCategory | None = None
    is_relevant: StrictBool | None = None
    relevance_justification: NonBlank | None = None
    key_findings: list[NonBlank] = Field(default_factory=list)
    publication_gaps: list[NonBlank] = Field(default_factory=list)
    topic_ids: list[NonBlank] = Field(default_factory=list)
    mismatch_issues: list[PublicationMismatch] = Field(default_factory=list)
    constraint_assessments: list[ConstraintAssessment] = Field(default_factory=list)
    research_methodology: NonBlank | None = None


class IterationRecord(StateModel):
    iteration: Iteration
    search_strategy: SearchStrategy
    selection_reason: NonBlank
    # Zero-based positions in the append-only retrieval issue log at selection time.
    known_issue_indices: list[Count] = Field(default_factory=list)
    search: SearchRecord | None = None
    usage: IterationUsage | None = None
    completed: bool = False
    query_attempts: list[QueryAttempt] = Field(default_factory=list)
    coverage_before: CoverageSnapshot | LegacyCoverageSnapshot | dict[str, Count] = Field(default_factory=dict)
    coverage_after: CoverageSnapshot | LegacyCoverageSnapshot | dict[str, Count] = Field(default_factory=dict)
    mismatch_support: dict[SearchStrategy, list[WorkId]] = Field(default_factory=dict)
    ranked_strategies: list[EligibleStrategy] = Field(default_factory=list)
    screening: dict[WorkId, ScreeningObservation] = Field(default_factory=dict)
    validation_changes: dict[WorkId, PublicationValidation] = Field(default_factory=dict)
    pending_screening_ids: list[WorkId] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_search_usage(self) -> Self:
        if self.search is not None and self.usage is not None:
            if self.search.request_attempts > self.usage.api_calls:
                raise ValueError("Search attempts cannot exceed iteration API calls")
            if self.search.elapsed_seconds > self.usage.elapsed_seconds:
                raise ValueError("Search time cannot exceed iteration time")
        if len(set(self.known_issue_indices)) != len(self.known_issue_indices):
            raise ValueError("Duplicate known issue indices")
        if self.ranked_strategies and (len(self.ranked_strategies) != 4 or len(set(self.ranked_strategies)) != 4):
            raise ValueError("A strategy ranking must contain Q1 through Q4 exactly once")
        return self


class Publication(CriterionMatches):
    publication_id: WorkId
    title: str | None = None
    abstract: str | None = None
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    work_type: str | None = None
    cited_by_count: Count | None = None
    alternate_work_ids: list[WorkId] = Field(default_factory=list)
    alternate_dois: list[NonBlank] = Field(default_factory=list)
    validation: PublicationValidation | None = None

    relevance_score: CriterionRelevanceScore | None = None
    relevance_category: StoredRelevanceCategory | None = None
    is_relevant: StrictBool | None = None
    screening_basis: ScreeningBasis | None = None
    screened_iteration: Iteration | None = None
    relevance_justification: NonBlank | None = None
    key_findings: list[NonBlank] = Field(default_factory=list)
    publication_gaps: list[NonBlank] = Field(default_factory=list)
    topic_ids: list[NonBlank] = Field(default_factory=list)
    mismatch_issues: list[PublicationMismatch] = Field(default_factory=list)
    constraint_assessments: list[ConstraintAssessment] = Field(default_factory=list)
    research_methodology: NonBlank | None = None

    @model_validator(mode="after")
    def validate_screening(self) -> Self:
        if self.relevance_score is not None and self.screened_iteration is None:
            raise ValueError("A screening score and its iteration must be recorded together")
        # Older version-2 assessed records did not serialize a basis.
        if self.screening_basis is None and self.relevance_score is not None:
            self.screening_basis = determine_screening_basis(self.title, self.abstract)
        if (self.screening_basis is None) != (self.screened_iteration is None):
            raise ValueError("A screening basis and its iteration must be recorded together")
        if self.screening_basis is not None and self.screening_basis != determine_screening_basis(self.title, self.abstract):
            raise ValueError("Screening basis does not match available publication content")
        assessable = self.screening_basis not in (None, "not_assessable")
        if assessable != (self.relevance_score is not None or self.evidence_match is not None):
            raise ValueError("Only assessed publications can have a relevance score")
        if not assessable and (
            self.relevance_justification or self.key_findings or self.publication_gaps
            or self.topic_ids or self.mismatch_issues
            or self.constraint_assessments or self.research_methodology
            or self.topic_matches or self.constraint_matches or self.evidence_match or self.relevance_category
            or self.is_relevant is not None
        ):
            raise ValueError("Publications without an assessment cannot contain screening conclusions")
        if self.screening_basis == "title_only" and (self.key_findings or self.publication_gaps):
            raise ValueError("Title-only screening cannot contain findings or publication gaps")
        if self.evidence_match is None:
            validate_screening_classification(self.relevance_score, self.topic_ids, self.mismatch_issues)
            validate_constraint_assessments(self.constraint_assessments, self.relevance_score, self.mismatch_issues)
        return self

    def _identity_keys(self) -> set[tuple[str, str]]:
        dois = (normal_doi(value) for value in (self.doi, *self.alternate_dois))
        return {("work", pid) for pid in (self.publication_id, *self.alternate_work_ids)} | {
            ("doi", doi) for doi in dois if doi
        }


def _publication_index(publications: Iterable[Publication]) -> dict[tuple[str, str], str]:
    index: dict[tuple[str, str], str] = {}
    canonical_ids: set[str] = set()
    for publication in publications:
        canonical = publication.publication_id
        if canonical in canonical_ids:
            raise ValueError(f"Duplicate canonical publication ID: {canonical}")
        canonical_ids.add(canonical)
        for key in publication._identity_keys():
            if key in index:
                raise ValueError(f"Publication identity belongs to multiple works: {key[1]}")
            index[key] = canonical
    return index


class ExecutionState(StateModel):
    iteration: Count = 0
    search_strategy: SearchStrategy | None = None
    api_calls: Count = 0
    tokens_used: Count = 0
    runtime_seconds: Seconds = 0.0
    planner_analysis_usage: IterationUsage | None = None
    retrieval_usage: IterationUsage | None = None
    screening_model: NonBlank | None = None
    status: Literal["not_started", "running", "completed", "failed"] = "not_started"
    termination_reason: Literal[
        "early_success", "max_iterations", "api_call_limit", "token_limit", "no_new_queries", "failed",
        "collection_target_met", "diminishing_returns", "iteration_limit_reached",
        "budget_exhausted", "no_viable_query", "execution_failure",
        "query_strategies_exhausted",
    ] | None = None
    failure_stage: str | None = None
    error_type: str | None = None


class RetrievalSettings(StateModel):
    openalex_page_size: int = Field(
        default=DEFAULT_OPENALEX_PAGE_SIZE, strict=True, ge=1, le=100,
        validation_alias=AliasChoices("openalex_page_size", "max_results_per_query"),
    )
    min_citations: Count = 0
    year_from: int | None = None
    year_to: int | None = None
    work_types: tuple[NonBlank, ...] = ()
    excluded_work_types: tuple[NonBlank, ...] = ()
    language: Literal["en"] | None = None

    @model_validator(mode="after")
    def validate_years(self) -> Self:
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from cannot exceed year_to")
        return self


class AssessmentResult(StateModel):
    status: Literal["pending", "completed", "no_evidence", "skipped_budget", "skipped_retrieval", "failed"] = "pending"
    synthesis: EvidenceAssessment | BaselineSynthesis | None = None
    explanation: NonBlank | None = None
    model: NonBlank | None = None
    usage: IterationUsage | None = None

    @model_validator(mode="after")
    def validate_synthesis(self) -> Self:
        if (self.status == "completed") != (self.synthesis is not None):
            raise ValueError("Only a completed assessment contains a synthesis")
        return self


class CollectionSettings(StateModel):
    # None preserves historical percentage-based runs; active controller sets 2.
    min_matches_per_criterion: int | None = Field(default=None, ge=1, strict=True)
    min_topic_coverage: CoverageThreshold = 0.30
    min_constraint_coverage: CoverageThreshold = 0.60
    min_evidence_coverage: CoverageThreshold = 0.60
    # Publications scoring at or above this minimum are included; saved v4 runs use their recorded 1–5 cutoff.
    min_relevance_score: CriterionRelevanceScore = DEFAULT_MIN_RELEVANCE_SCORE


class RunConfiguration(StateModel):
    """Resolved settings for an active workflow invocation."""

    usage_limits: UsageLimits
    retrieval_settings: RetrievalSettings
    collection_settings: CollectionSettings

    @field_validator("usage_limits")
    @classmethod
    def validate_run_limits(cls, limits: UsageLimits) -> UsageLimits:
        values = (limits.max_iterations, limits.max_api_calls, limits.max_tokens)
        if any(type(value) is not int or value < 1 for value in values):
            raise ValueError("Resource limits must be positive integers")
        return limits


class LegacyCollectionSettings(CollectionSettings):
    """Read settings from saved runs made under the preceding policy."""

    min_relevance_score: RelevanceScore = 3
    min_publications_per_topic: int = Field(default=1, ge=1, strict=True)
    min_relevance_rate: float = Field(default=0.60, ge=0, le=1, allow_inf_nan=False)
    diminishing_returns_iterations: int = Field(default=2, ge=1, strict=True)
    mismatch_tie_break: Literal["Q3", "Q4"] = "Q3"


class SearchMetrics(StateModel):
    iteration: Iteration
    search_strategy: SearchStrategy
    returned_records: Count
    new_publication_ids: list[WorkId]
    duplicate_records: Count
    request_attempts: Count
    elapsed_seconds: Seconds


class RetrievalMetrics(StateModel):
    searches: list[SearchMetrics]
    distinct_publications: Count
    screened: Count
    unscreened: Count
    not_assessable: Count
    relevance_category_counts: dict[AnyRelevanceCategory, Count] = Field(default_factory=dict)
    relevance_score_counts: dict[int, Count] = Field(default_factory=dict)
    mean_relevance_score: float | None = None
    relevant: Count | None = None
    relevance_rate: float | None = None

    @property
    def assessed(self) -> int:
        return self.screened


def relevance_category_counts(
    categories: Iterable[AnyRelevanceCategory | None], scale: dict[str, int] = RELEVANCE_SCORE_BY_CATEGORY,
) -> dict[AnyRelevanceCategory, int]:
    counts = Counter(categories)
    return {category: counts[category] for category in scale}


def relevance_score_counts(
    scores: Iterable[int | None], scale: dict[str, int] = RELEVANCE_SCORE_BY_CATEGORY,
) -> dict[int, int]:
    counts = Counter(scores)
    return {score: counts[score] for score in sorted(scale.values())}


def mean_relevance_score(score_counts: dict[int, int]) -> float | None:
    scored_count = sum(score_counts.values())
    return sum(score * count for score, count in score_counts.items()) / scored_count if scored_count else None


class ReportMetadata(StateModel):
    report_id: UUID
    report_generated_at: AwareDatetime
    report_sha256: Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]


class DraftReportMetadata(ReportMetadata):
    report_stage: Literal["draft"] = "draft"


class FinalReportMetadata(ReportMetadata):
    report_stage: Literal["final"] = "final"


class ResearchState(StateModel):
    schema_version: Literal[2] = 2
    run_id: UUID | None = None
    run_started_at: AwareDatetime | None = None
    research_question: NonBlank
    retrieval_settings: RetrievalSettings = Field(default_factory=RetrievalSettings)
    collection_settings: CollectionSettings | LegacyCollectionSettings = Field(default_factory=CollectionSettings)
    usage_limits: UsageLimits = Field(default_factory=UsageLimits)
    policy_version: NonBlank | None = None
    execution: ExecutionState = Field(default_factory=ExecutionState)
    iteration_history: list[IterationRecord] = Field(default_factory=list)
    retrieval_issues: list[RetrievalIssue] = Field(default_factory=list)
    research_topics: ResearchTopics = ()
    # None identifies previously saved runs without question-level constraint analysis.
    research_constraints: ResearchConstraints | None = None
    required_evidence: NonBlank | None = None
    publications: list[Publication] = Field(default_factory=list)
    assessment_results: AssessmentResult = Field(default_factory=AssessmentResult)

    draft_report: str | None = None
    draft_report_metadata: DraftReportMetadata | None = None
    verification_results: dict[str, Any] | None = None
    final_report: str | None = None
    final_report_metadata: FinalReportMetadata | None = None
    human_review_path: str | None = None

    def start_tracking(self) -> None:
        """Assign provenance once, before the first operation in the run."""
        if self.run_id is None:
            self.run_id = uuid4()
            self.run_started_at = datetime.now(timezone.utc)

    def record_draft_report(self, markdown: str) -> None:
        """Record the identity and digest of the exact Markdown returned by the writer."""
        metadata = DraftReportMetadata(
            report_id=uuid4(),
            report_generated_at=datetime.now(timezone.utc),
            report_sha256=sha256(markdown.encode("utf-8")).hexdigest(),
        )
        self.draft_report = markdown
        self.draft_report_metadata = metadata

    def record_final_report(self, markdown: str) -> None:
        self.final_report_metadata = FinalReportMetadata(
            report_id=uuid4(),
            report_generated_at=datetime.now(timezone.utc),
            report_sha256=sha256(markdown.encode("utf-8")).hexdigest(),
        )
        self.final_report = markdown

    @model_validator(mode="before")
    @classmethod
    def keep_historical_relevance_minimum(cls, data: Any) -> Any:
        """Saved runs made before the 0–2 scale defaulted to a minimum score of 3."""
        if not isinstance(data, dict) or data.get("policy_version") in (None, CRITERION_POLICY_VERSION):
            return data
        settings = data.get("collection_settings", {})
        if isinstance(settings, dict) and "min_relevance_score" not in settings:
            return {**data, "collection_settings": {**settings, "min_relevance_score": HISTORICAL_MIN_RELEVANCE_SCORE}}
        return data

    @model_validator(mode="before")
    @classmethod
    def migrate_openalex_page_size(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        limits = data.get("usage_limits")
        if not isinstance(limits, dict) or "max_results_per_query" not in limits:
            return data
        limits = limits.copy()
        limit = limits.pop("max_results_per_query")
        settings = data.get("retrieval_settings", {})
        if isinstance(settings, RetrievalSettings):
            settings = settings.model_dump(exclude_unset=True)
        if isinstance(settings, dict) and not {"openalex_page_size", "max_results_per_query"} & settings.keys():
            settings = {**settings, "openalex_page_size": limit}
        return {**data, "usage_limits": limits, "retrieval_settings": settings}

    @field_validator("usage_limits")
    @classmethod
    def validate_usage_limits(cls, limits: UsageLimits) -> UsageLimits:
        if limits.max_iterations < 1:
            raise ValueError("Iteration limit must be positive")
        if limits.max_api_calls < 0 or limits.max_tokens < 0:
            raise ValueError("API call and token limits must be non-negative")
        return limits

    @model_validator(mode="after")
    def validate_history(self) -> Self:
        if (self.run_id is None) != (self.run_started_at is None):
            raise ValueError("Run ID and start time must be recorded together")
        if self.draft_report_metadata is not None and (self.run_id is None or self.draft_report is None):
            raise ValueError("Draft metadata requires a tracked run and report text")
        if self.final_report_metadata is not None and (self.run_id is None or self.final_report is None):
            raise ValueError("Final report metadata requires a tracked run and report text")
        _publication_index(self.publications)
        self._validate_iteration_context()
        self._validate_publication_history()
        return self

    @property
    def uses_criterion_policy(self) -> bool:
        return self.policy_version in (CATEGORICAL_POLICY_VERSION, LEGACY_SCORED_POLICY_VERSION, CRITERION_POLICY_VERSION)

    @property
    def uses_scored_relevance(self) -> bool:
        return self.policy_version in (LEGACY_SCORED_POLICY_VERSION, CRITERION_POLICY_VERSION)

    @property
    def relevance_scale(self) -> dict[str, int]:
        """Category scores for this run: 2/1/0 now, the five-level scale for saved v3 and v4 runs."""
        if self.policy_version == CRITERION_POLICY_VERSION:
            return RELEVANCE_SCORE_BY_CATEGORY
        return LEGACY_RELEVANCE_SCORE_BY_CATEGORY

    def classify_relevance(self, assessment: CriterionMatches) -> AnyRelevanceCategory:
        if self.policy_version == CRITERION_POLICY_VERSION:
            return classify_criterion_matches(assessment)
        return classify_legacy_criterion_matches(assessment)

    def _validate_iteration_context(self) -> None:
        history = self.iteration_history
        if history and self.policy_version is None:
            raise ValueError("An iteration history requires a policy version")
        if [row.iteration for row in history] != list(range(1, len(history) + 1)):
            raise ValueError("Iteration history must be consecutive and ordered")
        strategy = history[-1].search_strategy if history else None
        if self.execution.iteration != len(history) or self.execution.search_strategy != strategy:
            raise ValueError("Current iteration and strategy must match iteration history")
        if any(issue.iteration > len(history) for issue in self.retrieval_issues):
            raise ValueError("Retrieval issues must reference recorded iterations")
        if self.policy_version is not None and not self.uses_scored_relevance and self.collection_settings.min_relevance_score == 5:
            raise ValueError("Historical collection settings use the 1–4 relevance scale")
        if self.policy_version == CRITERION_POLICY_VERSION and not (
            0 <= self.collection_settings.min_relevance_score <= max(RELEVANCE_SCORE_BY_CATEGORY.values())
        ):
            raise ValueError("Minimum relevance score must be on the 0–2 relevance scale")
        if self.policy_version != CRITERION_POLICY_VERSION and self.collection_settings.min_relevance_score == 0:
            raise ValueError("Historical collection settings do not use a relevance score of 0")
        if self.uses_criterion_policy:
            if self.execution.termination_reason not in (
                None, "collection_target_met", "iteration_limit_reached", "budget_exhausted",
                "no_viable_query", "execution_failure",
            ):
                raise ValueError("Termination reason is not supported by the criterion policy")
            if history:
                self._validate_criterion_iterations()
            return
        for record in history:
            for index in record.known_issue_indices:
                if index >= len(self.retrieval_issues):
                    raise ValueError("Strategy selection references an unknown retrieval issue")
                if self.retrieval_issues[index].iteration > record.iteration:
                    raise ValueError("Strategy selection references a future retrieval issue")

    def _validate_criterion_iterations(self) -> None:
        validate_retrieval_criteria(self.research_topics, self.research_constraints, self.required_evidence)
        expected: dict[str, CriterionType] = {topic.topic_id: "topic" for topic in self.research_topics}
        expected.update({item.constraint_id: "constraint" for item in self.research_constraints or ()})
        expected[EVIDENCE_CRITERION_ID] = "evidence"
        for record in self.iteration_history:
            strategy = "Q0" if record.iteration == 1 else "Q2"
            if record.search_strategy != strategy or any(attempt.strategy != strategy for attempt in record.query_attempts):
                raise ValueError("Criterion retrieval requires Q0 for the first iteration and Q2 thereafter")
            for snapshot in (record.coverage_before, record.coverage_after):
                if not isinstance(snapshot, CoverageSnapshot) or isinstance(snapshot, LegacyCoverageSnapshot):
                    raise ValueError("Criterion retrieval requires individual coverage snapshots")
                snapshot.validate_criterion_ids(expected)

    def _validate_publication_history(self) -> None:
        publication_ids = {publication.publication_id for publication in self.publications}
        topic_ids = {topic.topic_id for topic in self.research_topics}
        constraint_ids = (
            {constraint.constraint_id for constraint in self.research_constraints}
            if self.research_constraints is not None else None
        )
        for issue in self.retrieval_issues:
            if not set(issue.topic_ids) <= topic_ids or not set(issue.publication_ids) <= publication_ids:
                raise ValueError("Retrieval issue references an unknown topic or publication")
        first_retrieved = {}
        for record in self.search_history:
            for pid in record.search.publication_ids:
                if pid not in publication_ids:
                    raise ValueError(f"Search references unknown canonical publication: {pid}")
                first_retrieved.setdefault(pid, record.iteration)
        latest_screening: dict[str, tuple[int, ScreeningObservation]] = {}
        for record in self.iteration_history:
            support = {pid for ids in record.mismatch_support.values() for pid in ids}
            referenced = support | set(record.screening) | set(record.validation_changes) | set(record.pending_screening_ids)
            covered = {
                topic for snapshot in (record.coverage_before, record.coverage_after)
                if isinstance(snapshot, dict) for topic in snapshot
            }
            assigned = {topic for item in record.screening.values() for topic in item.topic_ids}
            if not referenced <= publication_ids or not (covered | assigned) <= topic_ids:
                raise ValueError("Iteration history references an unknown topic or publication")
            for pid, assessment in record.screening.items():
                self._validate_relevance_scale(assessment)
                if self.uses_criterion_policy:
                    if first_retrieved.get(pid, record.iteration + 1) > record.iteration:
                        raise ValueError("Screening must reference an iteration at or after publication retrieval")
                    self._validate_criterion_screening(assessment, topic_ids, constraint_ids or set())
                    latest_screening[pid] = (record.iteration, assessment)
                elif self.required_evidence is not None:
                    assessment.validate_criterion_ids(topic_ids, constraint_ids or set())
                else:
                    validate_constraint_assessments(
                        assessment.constraint_assessments, assessment.relevance_score,
                        assessment.mismatch_issues, expected_ids=constraint_ids,
                    )
        for publication in self.publications:
            self._validate_relevance_scale(publication)
            if not set(publication.topic_ids) <= topic_ids:
                raise ValueError("Publication references unknown research topic IDs")
            if publication.screened_iteration is None:
                if publication.publication_id in latest_screening:
                    _, observation = latest_screening[publication.publication_id]
                    if observation.screening_basis == determine_screening_basis(publication.title, publication.abstract):
                        raise ValueError("Unscreened publication conflicts with its screening history")
                continue
            retrieved = first_retrieved.get(publication.publication_id)
            if retrieved is None or not retrieved <= publication.screened_iteration <= len(self.iteration_history):
                raise ValueError("Screening must reference an iteration at or after publication retrieval")
            if self.uses_criterion_policy:
                self._validate_criterion_screening(publication, topic_ids, constraint_ids or set())
                latest = latest_screening.get(publication.publication_id)
                if publication.screening_basis == "not_assessable" and latest is None:
                    row = self.iteration_history[publication.screened_iteration - 1]
                    validation = row.validation_changes.get(publication.publication_id)
                    if validation is None or validation.eligible or validation.screening_basis != "not_assessable":
                        raise ValueError("Not-assessable publication must match its iteration validation")
                elif (latest is None or publication.screened_iteration != latest[0]
                      or publication.model_dump(include=set(ScreeningObservation.model_fields))
                      != latest[1].model_dump()):
                    raise ValueError("Publication screening must match its latest iteration observation")
            else:
                if self.required_evidence is not None and publication.screening_basis != "not_assessable":
                    publication.validate_criterion_ids(topic_ids, constraint_ids or set())
                if publication.relevance_score is not None:
                    if publication.evidence_match is not None:
                        validate_screening_classification(
                            publication.relevance_score, publication.topic_ids, publication.mismatch_issues,
                        )
                    validate_constraint_assessments(
                        publication.constraint_assessments, publication.relevance_score,
                        publication.mismatch_issues, expected_ids=constraint_ids,
                    )

    def _validate_relevance_scale(self, assessment: ScreeningObservation | Publication) -> None:
        if not self.uses_scored_relevance and (assessment.relevance_score == 5 or assessment.is_relevant is not None):
            raise ValueError("Historical assessments only support scores 1–4 and cannot store binary relevance")
        score = assessment.relevance_score
        if score is not None and self.policy_version == CRITERION_POLICY_VERSION and score not in self.relevance_scale.values():
            raise ValueError("Relevance scores must be 0, 1 or 2")
        if score == 0 and self.policy_version != CRITERION_POLICY_VERSION:
            raise ValueError("Historical assessments do not use a relevance score of 0")

    def _validate_criterion_screening(
        self, assessment: ScreeningObservation | Publication, topic_ids: set[str], constraint_ids: set[str],
    ) -> None:
        if assessment.screening_basis == "not_assessable":
            conclusions = assessment.model_dump(
                include=set(ScreeningObservation.model_fields) - {"screening_basis"}, exclude_defaults=True,
            )
            if conclusions:
                raise ValueError("Records without an assessment cannot contain screening conclusions")
            return
        if assessment.screening_basis == "title_only" and (assessment.key_findings or assessment.publication_gaps):
            raise ValueError("Title-only screening cannot contain findings or publication gaps")
        assessment.validate_criterion_ids(topic_ids, constraint_ids)
        category = self.classify_relevance(assessment)
        if assessment.relevance_category != category:
            raise ValueError("Relevance category must match the recorded criterion assessments")
        if self.uses_scored_relevance:
            score, relevant = derive_relevance(
                category, self.collection_settings.min_relevance_score, self.relevance_scale,
            )
            if assessment.relevance_score != score:
                raise ValueError("Relevance score must match the recorded relevance category")
            if assessment.is_relevant != relevant:
                raise ValueError("Binary relevance must match the score and configured minimum")
        if assessment.topic_ids != assessment.confirmed_topic_ids:
            raise ValueError("Screened topic IDs must reflect the confirmed topic matches")

    @property
    def search_history(self) -> list[IterationRecord]:
        """Chronological view of attempted searches, with the original decisions."""
        return [record for record in self.iteration_history if record.search is not None]

    def merge_publications(self, batch: Iterable[Publication]) -> list[str]:
        """Accumulate works and return canonical IDs in input order, including duplicates."""
        publications = {publication.publication_id: publication for publication in self.publications}
        index = _publication_index(self.publications)
        references = []
        for publication in batch:
            keys = publication._identity_keys()
            matches = {index[key] for key in keys if key in index}
            # Choosing either record here could attach findings to the wrong paper
            # and distort coverage across retrieval rounds.
            if len(matches) > 1:
                raise ValueError("Retrieved work links conflicting canonical publications")
            canonical = next(iter(matches), publication.publication_id)
            if canonical in publications:
                existing = publications[canonical]
                keys |= existing._identity_keys()
                doi = existing.doi if normal_doi(existing.doi) else publication.doi
                updates = {
                    "doi": doi,
                    "work_type": existing.work_type if (existing.work_type or "").strip() else publication.work_type,
                    "cited_by_count": (existing.cited_by_count if existing.cited_by_count is not None
                                       else publication.cited_by_count),
                    "title": existing.title if (existing.title or "").strip() else publication.title,
                    "abstract": existing.abstract if (existing.abstract or "").strip() else publication.abstract,
                    "authors": existing.authors if any(name.strip() for name in existing.authors) else publication.authors,
                    "publication_year": (existing.publication_year if existing.publication_year is not None
                                         else publication.publication_year),
                    "alternate_work_ids": sorted(value for kind, value in keys
                                                 if kind == "work" and value != canonical),
                    "alternate_dois": sorted(value for kind, value in keys
                                             if kind == "doi" and value != normal_doi(doi)),
                }
                if existing.screening_basis is not None and existing.screening_basis != determine_screening_basis(
                    updates["title"], updates["abstract"],
                ):
                    updates.update(
                        screening_basis=None, screened_iteration=None, relevance_score=None, is_relevant=None,
                        relevance_justification=None, key_findings=[], publication_gaps=[], topic_ids=[],
                        mismatch_issues=[],
                        constraint_assessments=[], research_methodology=None,
                        topic_matches=[], constraint_matches=[], evidence_match=None, relevance_category=None,
                    )
                publications[canonical] = existing.model_copy(update=updates)
            else:
                publications[canonical] = publication
            index.update(dict.fromkeys(keys, canonical))
            references.append(canonical)
        self.publications = list(publications.values())
        return references

    def relevant_publications(self) -> list[Publication]:
        """Select current relevant publications for downstream assessment."""
        if self.uses_scored_relevance:
            return [publication for publication in self.publications if publication.is_relevant is True]
        if self.uses_criterion_policy:
            return []
        minimum = self.collection_settings.min_relevance_score
        return [publication for publication in self.publications if (publication.relevance_score or 0) >= minimum]

    def retrieval_metrics(self) -> RetrievalMetrics:
        seen: set[str] = set()
        searches = []
        for record in self.search_history:
            search = record.search
            new_ids = [pid for pid in dict.fromkeys(search.publication_ids) if pid not in seen]
            seen.update(new_ids)
            searches.append(SearchMetrics(
                iteration=record.iteration,
                search_strategy=record.search_strategy,
                returned_records=search.results_count,
                new_publication_ids=new_ids,
                duplicate_records=len(search.publication_ids) - len(new_ids),
                request_attempts=search.request_attempts,
                elapsed_seconds=search.elapsed_seconds,
            ))
        screened = sum(publication.screening_basis not in (None, "not_assessable")
                       for publication in self.publications)
        not_assessable = sum(publication.screening_basis == "not_assessable" for publication in self.publications)
        relevance = {}
        if self.uses_criterion_policy:
            relevance["relevance_category_counts"] = relevance_category_counts(
                (publication.relevance_category for publication in self.publications), self.relevance_scale,
            )
        if self.uses_scored_relevance:
            score_counts = relevance_score_counts(
                (publication.relevance_score for publication in self.publications), self.relevance_scale,
            )
            relevance.update(relevance_score_counts=score_counts, mean_relevance_score=mean_relevance_score(score_counts))
        if self.uses_scored_relevance or not self.uses_criterion_policy:
            scored = [publication.relevance_score for publication in self.publications
                      if publication.relevance_score is not None]
            relevant = len(self.relevant_publications())
            relevance.update(relevant=relevant, relevance_rate=relevant / len(scored) if scored else None)
        return RetrievalMetrics(
            searches=searches,
            distinct_publications=len(self.publications),
            screened=screened,
            unscreened=len(self.publications) - screened - not_assessable,
            not_assessable=not_assessable,
            **relevance,
        )
