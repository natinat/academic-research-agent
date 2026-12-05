"""LEGACY action-based sufficiency benchmark; not the active Assessment Judge.

Controlled evaluation of sufficiency_judge.evaluate_sufficiency.

Run from the repository root:
    python -m evaluation.evaluate_sufficiency_consolidated

This calls the LLM once per scenario and therefore consumes API tokens.
All publications below are SYNTHETIC fixtures, not real bibliographic records.
Expected decisions are hypotheses for evaluation, not guaranteed model outputs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from archive.sufficiency_judge import evaluate_sufficiency

RESEARCH_QUESTION = "How can intelligent agents improve academic literature exploration?"


def publication(pid: str, title: str, abstract: str, score: int = 5) -> dict[str, Any]:
    return {
        "publication_id": pid,
        "title": title,
        "abstract": abstract,
        "publication_year": 2025,
        "cited_by_count": 10,
        "work_type": "article",
        "relevance_score": score,
    }


@dataclass(frozen=True)
class Scenario:
    name: str
    subquestion: str
    publications: list[dict[str, Any]]
    retrieval_history: str
    expected_action: str
    expected_score: int | None = None
    expected_gap: bool | None = None
    rationale: str = ""
    coverage_percentage: float = 100.0  # Illustrative overall coverage, not sufficiency ground truth.


SCENARIOS = [
    Scenario(
        name="Sufficient evidence — stop",
        subquestion="How can agents improve retrieval of academic publications?",
        publications=[
            publication("TEST-STOP-1", "Agent query planning evaluation", "Controlled comparison of iterative agent query planning against keyword search reports recall, precision and retrieval latency, including negative results."),
            publication("TEST-STOP-2", "Agent reranking across research domains", "Independent comparative study measures retrieval precision and recall across three scholarly disciplines and reports failure cases and generalisability limits."),
            publication("TEST-STOP-3", "User evaluation of agent-assisted scholarly search", "Researcher study compares agent-assisted and conventional scholarly search, measuring time to find relevant studies, usefulness and user trust."),
        ],
        retrieval_history="Several targeted retrieval searches completed; comparative, independent, and user-study evidence found for the current subquestion.",
        expected_action="stop",
        expected_gap=False,
        rationale="Complementary evidence directly addresses the bounded retrieval subquestion for preliminary exploration.",
    ),
    Scenario(
        name="Evidence gap — refine_search",
        subquestion="How can agents improve retrieval of academic publications?",
        publications=[
            publication("TEST-REF-1", "Planning search queries with language-model agents", "Proposes an iterative scholarly search architecture but provides no empirical comparison against conventional search."),
            publication("TEST-REF-2", "Conceptual framework for academic retrieval agents", "Describes query expansion and feedback but reports no precision, recall or user-study outcomes.", 4),
        ],
        retrieval_history="Initial retrieval only; no targeted searches for empirical evaluation have yet been attempted.",
        expected_action="refine_search",
        expected_gap=True,
        rationale="The subquestion remains appropriate, but evidence about effectiveness is missing.",
    ),
    Scenario(
        name="Emergent direction — revise_plan",
        subquestion="How can agents improve retrieval of academic publications?",
        publications=[
            publication("TEST-REV-1", "Agent-guided query reformulation", "Reports improvements in scholarly document retrieval but does not evaluate interpretation of the results."),
            publication("TEST-REV-2", "Agent-assisted research sensemaking", "Evaluates grouping, comparing and interpreting retrieved studies; this is a distinct post-retrieval research task, not a retrieval improvement."),
            publication("TEST-REV-3", "Organising conflicting scholarly evidence", "Evaluates an agent helping researchers compare findings and identify disagreements, suggesting a separate post-retrieval research direction.", 4),
        ],
        retrieval_history="Targeted searches for this subquestion repeatedly surfaced post-retrieval sensemaking as a distinct topic. No searches have been conducted for that topic as its own subquestion.",
        expected_action="revise_plan",
        expected_gap=True,
        rationale="Evidence suggests a new direction; this is a challenging test because the judge sees only one subquestion, not the complete plan.",
    ),
    Scenario(
        name="No supporting evidence — refine_search",
        subquestion="How do agents support reproducibility in academic literature exploration?",
        publications=[],
        retrieval_history="Initial search returned no relevant publications. Alternative search terms have not been tried.",
        expected_action="refine_search",
        expected_gap=True,
        rationale="An empty evidence set after one attempt is a search gap, not evidence that the research plan is wrong.",
    ),
]


def assess(scenario: Scenario, result: Any) -> dict[str, Any]:
    actual = result.model_dump()
    action = actual.get("recommended_action")
    score = actual.get("sufficiency_score")
    gaps = actual.get("unresolved_gaps") or []
    queries = actual.get("suggested_search_queries") or []
    revision = actual.get("suggested_subquestion_revision")

    checks = {"expected_action": action == scenario.expected_action}
    if scenario.expected_score is not None:
        checks["expected_score"] = score == scenario.expected_score
    if scenario.expected_gap is not None:
        checks["expected_gap_presence"] = bool(gaps) == scenario.expected_gap
    if action == "refine_search":
        checks["suggested_queries_present"] = bool(queries)
    if action == "revise_plan":
        checks["suggested_revision_present"] = bool(revision)

    return {
        "scenario": scenario.name,
        "expected_action": scenario.expected_action,
        "actual_action": action,
        "sufficiency_score": score,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "expected_reason": scenario.rationale,
        "judge_justification": actual.get("justification"),
        "unresolved_gaps": gaps,
        "suggested_search_queries": queries,
        "suggested_subquestion_revision": revision,
        "action_reasoning": actual.get("action_reasoning"),
    }


def main() -> None:
    print("LEGACY benchmark: action labels are not outputs of the current Assessment Judge.")
    outcomes = []
    for index, scenario in enumerate(SCENARIOS, start=1):
        print(f"\n[{index}/{len(SCENARIOS)}] {scenario.name}", flush=True)
        result = evaluate_sufficiency(
            research_question=RESEARCH_QUESTION,
            subquestion=scenario.subquestion,
            coverage_percentage=scenario.coverage_percentage,
            publications=scenario.publications,
            retrieval_history=scenario.retrieval_history,
        )
        outcome = assess(scenario, result)
        outcomes.append(outcome)
        print(json.dumps(outcome, indent=2, ensure_ascii=False))

    passed = sum(o["all_checks_pass"] for o in outcomes)
    print(f"\nSummary: {passed}/{len(outcomes)} scenarios passed all automated checks.")
    print("Review reasoning and evidence gaps manually; an action match alone does not prove quality.")


if __name__ == "__main__":
    main()
