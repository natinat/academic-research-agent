
# Shared state models for the research process, including search records, publications, execution state, and overall research state.
from typing import Any, Literal
from pydantic import BaseModel, Field


class SearchRecord(BaseModel):
    query: str
    subquestion_id: str  # Legacy primary ID; retained for current Controller compatibility.
    subquestion_ids: list[str] = Field(default_factory=list)
    iteration: int
    results_count: int = 0


class Publication(BaseModel):
    publication_id: str
    title: str
    abstract: str = ""
    authors: list[str] = Field(default_factory=list)
    publication_year: int | None = None
    doi: str | None = None
    work_type: str | None = None
    cited_by_count: int | None = None
    relevance_score: int | None = None
    relevance_justification: str | None = None
    key_findings: list[str] = Field(default_factory=list)
    gaps_by_subquestion: dict[str, list[str]] = Field(default_factory=dict)
    retrieved_for_subquestion_ids: list[str] = Field(default_factory=list)


class ExecutionState(BaseModel):
    iteration: int = 0
    api_calls: int = 0
    tokens_used: int = 0
    runtime_seconds: float = 0.0
    unresolved_subquestion_ids: list[str] = Field(default_factory=list)

    status: Literal[
        "not_started",
        "running",
        "evidence_sufficient",
        "coverage_met",
        "operational_limit_reached",
        "no_new_queries",
        "failed",
    ] = "not_started"


class ResearchState(BaseModel):
    research_question: str = ""

    # Planner output
    plan: dict[str, Any] = Field(default_factory=dict)
    plan_history: list[dict[str, Any]] = Field(
        default_factory=list
    )

    # Retrieval: each pending query may target multiple subquestion IDs.
    pending_search_queries: list[dict[str, Any]] = Field(
        default_factory=list
    )
    search_history: list[SearchRecord] = Field(
        default_factory=list
    )
    publications: list[Publication] = Field(
        default_factory=list
    )

    # Evaluation
    publication_mappings: dict[str, list[str]] = Field(
        default_factory=dict
    )
    assessment_results: dict[str, Any] = Field(
        default_factory=dict
    )
    retrieval_diagnostics: dict[str, dict[str, Any]] = Field(default_factory=dict)

    # Reporting and verification
    draft_report: str | None = None
    verification_results: dict[str, Any] | None = None
    final_report: str | None = None
    human_review_path: str | None = None

    # Execution tracking
    execution: ExecutionState = Field(
        default_factory=ExecutionState
    )

    mapping_assessed_ids: list[str] = Field(default_factory=list)
