"""Evaluate current question analysis, verbatim Q0, and coverage-guided Q2."""

import argparse
import json
import os
from pathlib import Path

from agent import planner
from agent.api_usage import APIUsageTracker, UsageLimits
from agent.shared_state import (
    EVIDENCE_CRITERION_ID, CollectionSettings, CoverageDiagnostic, CoverageSnapshot,
    ResearchQuestionAnalysis, validate_retrieval_criteria,
)

DEFAULT_INPUT = Path(__file__).with_name("criterion_planner_scenarios.json")
ANALYSIS_REVIEW = ("topic_scope", "explicit_constraint_preservation", "required_evidence_alignment")
Q2_REVIEW = ("terminology_preservation", "constraint_preservation", "question_alignment", "coverage_responsiveness")


def load_cases(path: Path) -> dict[str, str | planner.PlannerRequest]:
    data = json.loads(path.read_text(encoding="utf-8"))
    q0 = planner.PlannerRequest(research_question=data["research_question"], search_strategy="Q0")
    analysis = ResearchQuestionAnalysis.model_validate(data["fixed_analysis"])
    validate_retrieval_criteria(analysis.topics, analysis.constraints, analysis.required_evidence)
    settings = CollectionSettings()
    criteria = {
        topic.topic_id: ("topic", topic.definition, settings.min_topic_coverage) for topic in analysis.topics
    }
    criteria.update({
        item.constraint_id: ("constraint", item.description, settings.min_constraint_coverage)
        for item in analysis.constraints
    })
    criteria[EVIDENCE_CRITERION_ID] = ("evidence", analysis.required_evidence, settings.min_evidence_coverage)
    total = data["assessed_publications"]
    if type(total) is not int or total < 0:
        raise ValueError("assessed_publications must be a nonnegative integer")

    cases = {"question_analysis": q0.research_question, "initial_q0": q0}
    for name, counts in data["requeries"].items():
        if not name.strip() or name in cases or not isinstance(counts, dict) or counts.keys() != criteria.keys():
            raise ValueError(f"{name!r} must have a unique name and one count per fixed criterion")
        diagnostics = []
        for identifier, (kind, description, threshold) in criteria.items():
            confirmed = counts[identifier]
            if type(confirmed) is not int or not 0 <= confirmed <= total:
                raise ValueError(f"{name}: invalid confirmed matches for {identifier}")
            rate = confirmed / total if total else 0
            diagnostics.append(CoverageDiagnostic(
                criterion_id=identifier, criterion_type=kind, description=description,
                confirmed_match_count=confirmed, explicit_mismatch_count=0, unknown_count=total - confirmed,
                total_assessed_publications=total, coverage_rate=rate, threshold=threshold, threshold_met=rate >= threshold,
            ))
        snapshot = CoverageSnapshot(criteria=diagnostics)
        if all(item.threshold_met for item in snapshot.targets):
            raise ValueError(f"{name}: Q2 requires an unmet coverage target")
        cases[name] = planner.PlannerRequest(
            research_question=q0.research_question, search_strategy="Q2", research_topics=analysis.topics,
            research_constraints=analysis.constraints, required_evidence=analysis.required_evidence,
            coverage_diagnostics=snapshot, previous_queries=data["previous_queries"],
        )
    return cases


def evaluate(cases, saved_responses=None, model=None) -> dict:
    usage = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(usage, UsageLimits(max_api_calls=max(1, len(cases))))
    outcomes = []
    halted = False
    for name, request in cases.items():
        analysis = isinstance(request, str)
        operation = "analysis" if analysis else request.search_strategy
        review = ANALYSIS_REVIEW if analysis else Q2_REVIEW if operation == "Q2" else ()
        payload = {"research_question": request} if analysis else request.model_dump(mode="json")
        outcome = {"case": name, "operation": operation, "request": payload,
                   "human_review": dict.fromkeys(review)}
        if saved_responses is None and operation != "Q0":
            outcome["model"] = (
                planner.QUESTION_ANALYSIS_MODEL if analysis
                else model or os.getenv("PLANNER_MODEL") or planner.DEFAULT_PLANNER_MODEL
            )
        outcomes.append(outcome)
        if halted and operation != "Q0":
            outcome["status"] = "skipped"
            continue
        before = usage["api_calls"]
        try:
            if saved_responses is not None:
                raw = saved_responses[name]
                outcome["response"] = raw
            elif analysis:
                raw = planner.analyse_research_question(request, tracker).model_dump(mode="json")
            else:
                raw = planner.plan_research(request, tracker, model=model).model_dump(mode="json")
            outcome["response"] = raw
            if analysis:
                parsed = ResearchQuestionAnalysis.model_validate(raw)
                validate_retrieval_criteria(parsed.topics, parsed.constraints, parsed.required_evidence)
            else:
                planner.validate_query_plan(request, planner.QueryPlan.model_validate(raw))
            outcome["status"] = "accepted"
        except ValueError as error:
            outcome.update(status="validation_rejection", error_type=type(error).__name__)
        except Exception as error:
            outcome.update(status="service_error", error_type=type(error).__name__)
            halted = saved_responses is None
        finally:
            outcome["api_calls"] = usage["api_calls"] - before
    return {"outcomes": outcomes, "usage": usage}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--case", help="Select one scenario by name.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--validate", action="store_true", help="Validate and list scenarios offline.")
    modes.add_argument("--responses", type=Path, help="Evaluate a JSON object mapping case names to responses offline.")
    modes.add_argument("--live", action="store_true", help="Run the current Planner. Analysis and Q2 use paid API calls.")
    parser.add_argument("--model", help="Override the Q2 model in live mode.")
    parser.add_argument("--output", type=Path, help="Write results to a new JSON file.")
    args = parser.parse_args(argv)
    if args.model and not args.live:
        parser.error("--model requires --live")
    cases = load_cases(args.input)
    if args.case is not None:
        if args.case not in cases:
            parser.error(f"Unknown case: {args.case}")
        cases = {args.case: cases[args.case]}
    if args.validate:
        for name, request in cases.items():
            targets = [] if isinstance(request, str) or request.coverage_diagnostics is None else [
                item.criterion_id for item in request.coverage_diagnostics.criteria if not item.threshold_met
            ]
            print(f"{name}: unmet coverage targets {targets}")
        return 0
    if args.output is None:
        parser.error("--output is required")
    responses = None
    if args.responses:
        responses = json.loads(args.responses.read_text(encoding="utf-8"))
        if not isinstance(responses, dict) or set(cases) - responses.keys():
            parser.error("--responses must contain every selected case")
    with args.output.open("x", encoding="utf-8") as file:
        results = evaluate(cases, responses, args.model)
        json.dump(results, file, indent=2, ensure_ascii=False)
    return int(any(row["status"] != "accepted" for row in results["outcomes"]))


if __name__ == "__main__":
    raise SystemExit(main())
