"""Deterministic strategy selection and fixture-driven search simulation."""

from typing import Callable, Iterable, Literal, NamedTuple

from pydantic import Field, model_validator

from . import planner_requery, planner_spider
from .planner_requery import SearchHistoryEntry, Strategy, StrictModel, validate_history

PlannerName = Literal["requery", "spider"]
PlannerRequest = planner_requery.PlannerRequeryRequest | planner_spider.PlannerRequeryRequest
PlannerPlan = planner_requery.RequeryPlan | planner_spider.RequeryPlan
PLANNERS = {"requery": planner_requery, "spider": planner_spider}

Trigger = Literal[
    "no_publications",
    "low_yield",
    "low_relevance",
    "evidence_gap",
    "high_duplication",
    "insufficient_boolean_improvement",
    "sufficient_evidence",
    "budget_exhausted",
]
Action = Strategy | Literal["stop"]

ACTIONS: dict[Trigger, Action] = {
    "no_publications": "S1",
    "low_yield": "S1",
    "low_relevance": "S1",
    "evidence_gap": "S2",
    "high_duplication": "S3",
    "insufficient_boolean_improvement": "S3",
    "sufficient_evidence": "stop",
    "budget_exhausted": "stop",
}


class SyntheticOutcome(StrictModel):
    trigger: Trigger
    scenario: str
    publication_count: int = Field(ge=0, strict=True)
    relevant_count: int = Field(ge=0, strict=True)
    duplicate_count: int = Field(ge=0, strict=True)
    evidence_gap: str | None = None

    @model_validator(mode="after")
    def validate_outcome(self):
        if not self.scenario.strip():
            raise ValueError("A trigger scenario must be nonblank.")
        if max(self.relevant_count, self.duplicate_count) > self.publication_count:
            raise ValueError("Relevance and duplicate counts cannot exceed total publications.")
        if self.evidence_gap is not None and not self.evidence_gap.strip():
            raise ValueError("Evidence gap must be nonblank when supplied.")
        if self.trigger == "evidence_gap" and (not self.evidence_gap or not self.relevant_count):
            raise ValueError("This trigger requires relevant publications and an explicit gap.")
        return self


def select_strategy(trigger: Trigger) -> Action:
    """Map one explicit fixture trigger without using counts or expected actions."""
    if not isinstance(trigger, str) or trigger not in ACTIONS:
        raise ValueError(f"Unknown synthetic trigger: {trigger!r}")
    return ACTIONS[trigger]


class SearchDecision(NamedTuple):
    action: Action
    request: PlannerRequest | None


def decide(
    question: str,
    history: list[SearchHistoryEntry],
    outcome: SyntheticOutcome,
    *,
    planner_name: PlannerName = "requery",
) -> SearchDecision:
    iteration = len(history) + 1
    validate_history(question, history, iteration)
    action = select_strategy(outcome.trigger)
    if action == "stop":
        return SearchDecision(action, None)
    if outcome.trigger == "insufficient_boolean_improvement" and history[-1].search_strategy not in (
        "S1", "S2",
    ):
        raise ValueError("Insufficient Boolean improvement requires a preceding Boolean search.")
    implementation = PLANNERS[planner_name]
    return SearchDecision(
        action,
        implementation.PlannerRequeryRequest(
            iteration=iteration,
            research_question=question,
            trigger_scenario=outcome.scenario,
            evidence_gap=outcome.evidence_gap,
            search_strategy=action,
            requery_instructions=implementation.STRATEGY_INSTRUCTIONS[action],
            # Each Planner validates the serialized history with its own request schema.
            search_history=[entry.model_dump(mode="json") for entry in history],
            max_queries=1,
        ),
    )


def initial_search(question: str) -> SearchHistoryEntry:
    return SearchHistoryEntry(
        iteration=1, trigger_scenario=None, search_strategy="S0", queries=[question]
    )


def run_simulation(
    question: str,
    outcomes: Iterable[SyntheticOutcome],
    planner: Callable[[PlannerRequest], PlannerPlan] | None = None,
    *,
    planner_name: PlannerName = "requery",
    prior_history: Iterable[SearchHistoryEntry] | None = None,
    log: list[dict] | None = None,
) -> dict:
    """Apply one recorded outcome per search, with an optional Planner callable override."""
    implementation = PLANNERS[planner_name]
    if planner is None:
        planner = implementation.plan_requery
    history = [initial_search(question)] if prior_history is None else list(prior_history)
    validate_history(question, history, len(history) + 1)
    entries = [] if log is None else log
    entries.append({
        "event": "start",
        "research_question": question,
        "history": [entry.model_dump(mode="json") for entry in history],
    })
    end_reason = "fixture_consumed"
    for outcome in outcomes:
        entry = {
            "event": "decision",
            "source_iteration": history[-1].iteration,
            "outcome": outcome.model_dump(mode="json"),
        }
        entries.append(entry)
        action, request = decide(question, history, outcome, planner_name=planner_name)
        entry["action"] = action
        if request is None:
            end_reason = outcome.trigger
            break
        entry["request"] = request.model_dump(mode="json")
        plan = planner(request)
        entry["plan"] = plan.model_dump(mode="json")
        implementation.validate_plan(request, plan)
        entry["validation"] = {"status": "passed"}
        if not plan.queries:
            end_reason = "no_valid_query"
            break
        history.append(SearchHistoryEntry(
            iteration=plan.iteration,
            trigger_scenario=request.trigger_scenario,
            search_strategy=plan.search_strategy,
            queries=[item.query for item in plan.queries],
        ))
    return {
        "research_question": question,
        "history": [entry.model_dump(mode="json") for entry in history],
        "log": entries,
        "end_reason": end_reason,
    }
