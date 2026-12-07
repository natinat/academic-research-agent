"""Run live Planner calls on synthetic outcomes and save evidence for human review."""

import argparse
import json
import os
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from openai import OpenAI

# Support both module invocation and direct execution from the project root.
if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from agent.Experiments.controller_requery import (
    PLANNERS,
    PlannerName,
    SyntheticOutcome,
    run_simulation,
)
from agent.Experiments.planner_requery import SearchHistoryEntry

DIRECTORY = Path(__file__).resolve().parent
FIXTURES = {
    "scenarios": "requery_test_scenarios.json",
    "sequences": "requery_iteration_sequences.json",
}
REVIEW_CRITERIA = [
    "Strategy instruction adherence",
    "Research scope preservation",
    "Query formulation quality",
    "Meaningful query novelty",
    "Appropriate use of search history",
    "Justification quality",
]
SPIDER_REVIEW_CRITERIA = [
    "SPIDER component identification and framework suitability",
    "Concept completeness and correctness",
    "Explicit constraint preservation",
    "Semantic equivalence of alternative terms",
    "Correctness of mandatory and alternative concept relationships",
    "Boolean query correctness",
    "Trigger-specific adaptation",
    "Resource consumption",
]


def run_fixture_case(
    case: dict, planner=None, log: list[dict] | None = None, *, planner_name: PlannerName = "requery"
) -> dict:
    history = case["prior_history"]
    return run_simulation(
        case["research_question"],
        [SyntheticOutcome.model_validate(outcome) for outcome in case["outcomes"]],
        planner,
        planner_name=planner_name,
        prior_history=(
            [SearchHistoryEntry.model_validate(entry) for entry in history]
            if history is not None else None
        ),
        log=log,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", *FIXTURES], default="all")
    parser.add_argument("--planner", choices=PLANNERS, default="requery")
    parser.add_argument("--case", help="Run a single fixture by ID.")
    parser.add_argument("--provider", choices=("openai", "huggingface"), default="openai")
    parser.add_argument("--model", help="Defaults to gpt-4o-mini for OpenAI. Required for Hugging Face.")
    args = parser.parse_args()
    started_at = perf_counter()
    suites = list(FIXTURES) if args.suite == "all" else [args.suite]
    selections = []
    for suite in suites:
        fixture = json.loads((DIRECTORY / "fixtures" / FIXTURES[suite]).read_text(encoding="utf-8"))
        selections.extend(
            (suite, fixture["provenance"], case)
            for case in fixture["cases"]
            if args.case is None or case["id"] == args.case
        )
    if not selections:
        parser.error("No fixture matches the requested case and suite.")

    implementation = PLANNERS[args.planner]
    use_spider = args.planner == "spider"
    system_prompt = implementation.PLANNER_SYSTEM_PROMPT
    boolean_prompt = implementation.SPIDER_SYSTEM_PROMPT if use_spider else system_prompt
    load_dotenv(DIRECTORY.parents[1] / ".env")
    client_options = {"max_retries": 0}
    filename_suffix = ""
    if args.provider == "huggingface":
        if not args.model:
            parser.error("--model is required when using Hugging Face.")
        if not (api_key := os.getenv("HF_API_KEY")):
            parser.error("Set HF_API_KEY in the environment or repository-root .env.")
        client_options.update(api_key=api_key, base_url="https://router.huggingface.co/v1")
        filename_suffix = "_huggingface"
    model = args.model or "gpt-4o-mini"
    input_tokens = output_tokens = calls_without_usage = 0
    with OpenAI(**client_options) as client:
        results_dir = DIRECTORY / "results"
        results_dir.mkdir(exist_ok=True)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = results_dir / f"planner_{args.planner}{filename_suffix}_{timestamp}_{uuid4().hex}.jsonl"
        failures = 0
        with path.open("x", encoding="utf-8") as output:
            def save(record: dict) -> None:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                output.flush()

            save({
                "type": "evaluation",
                "experiment_version": "V3" if use_spider else "V2",
                "planner": args.planner,
                "provider": args.provider,
                "model": model,
                "temperature": 0,
                "system_prompt": boolean_prompt,
                "system_prompts": {"S1": boolean_prompt, "S2": boolean_prompt, "S3": system_prompt},
                "review_criteria": REVIEW_CRITERIA + (SPIDER_REVIEW_CRITERIA if use_spider else []),
            })
            for suite, provenance, case in selections:
                record = {
                    "type": "case",
                    "suite": suite,
                    "provenance": provenance,
                    "input": case,
                    "log": [],
                }

                def record_response(response) -> None:
                    record["log"][-1]["planner_response"] = response.model_dump(mode="json")

                planner_options = {}
                if use_spider:
                    def record_draft(draft) -> None:
                        record["log"][-1]["spider_draft"] = draft.model_dump(mode="json")

                    def record_query(query: str) -> None:
                        record["log"][-1]["constructed_query"] = query

                    planner_options.update(record_draft=record_draft, record_query=record_query)

                planner = partial(
                    implementation.plan_requery, client=client, model=model,
                    record_response=record_response, **planner_options,
                )
                try:
                    result = run_fixture_case(case, planner, record["log"], planner_name=args.planner)
                    record["history"] = result["history"]
                    record["end_reason"] = result["end_reason"]
                except Exception as error:
                    failures += 1
                    record["error"] = {"type": type(error).__name__, "message": str(error)}
                    if record["log"] and record["log"][-1]["event"] == "decision":
                        record["log"][-1]["validation"] = {
                            "status": "failed" if isinstance(error, ValueError) else "not_completed",
                            "error": record["error"],
                        }
                for entry in record["log"]:
                    if "request" not in entry:
                        continue
                    usage = entry.get("planner_response", {}).get("usage") or {}
                    input_count = usage.get("input_tokens")
                    output_count = usage.get("output_tokens")
                    if input_count is None or output_count is None:
                        calls_without_usage += 1
                    else:
                        input_tokens += input_count
                        output_tokens += output_count
                save(record)

            elapsed = round(perf_counter() - started_at, 3)
            total_tokens = input_tokens + output_tokens
            save({
                "type": "summary",
                "elapsed_seconds": elapsed,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "planner_calls_without_usage": calls_without_usage,
            })

    print(f"Saved {len(selections)} case records to {path}")
    print(f"Run time {elapsed:.3f} seconds")
    print(f"Reported tokens were {input_tokens:,} input, {output_tokens:,} output and {total_tokens:,} total.")
    if calls_without_usage:
        print(f"Token counts were unavailable for {calls_without_usage} Planner call(s).")
    if failures:
        print(f"{failures} cases failed. See the saved records for details.")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
