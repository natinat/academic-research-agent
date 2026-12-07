"""Command-line entry point for the preliminary academic literature agent.

Run from the project root: python -m archive.legacy_main
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

from archive.legacy_controller import ResearchController
from agent.input_parser import ResearchInput, parse_research_input
from archive.legacy_shared_state import ResearchState
from agent.report_write import write_report
from agent.baseline_report import save_adaptive_human_review


def _save_failed_run(state: dict, reports_dir: Path, stage: str, error: Exception) -> Path:
    """Save raw partial state even when final schema validation fails."""
    snapshot = dict(state)
    snapshot["execution"] = {**state.get("execution", {}), "status": "failed"}
    # Keep error metadata small; API exception messages may contain request data.
    payload = {"state": snapshot, "failure": {"stage": stage, "type": type(error).__name__}}
    reports_dir.mkdir(parents=True, exist_ok=True)
    stem = f"failed_research_state_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    path = reports_dir / f"{stem}.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    write_report(snapshot, output_path=reports_dir / f"{stem}.txt")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a preliminary academic literature search.")
    parser.add_argument("--question", help="Research request, including optional publication filters.")
    parser.add_argument("--max-iterations", type=int, default=1)
    parser.add_argument("--max-api-calls", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=15000)
    parser.add_argument("--openalex-page-size", "--max-results-per-query", type=int, default=3)
    parser.add_argument("--structured-input", action="store_true",
                        help="Use the exact question and explicit filters without the LLM input parser.")
    parser.add_argument("--min-citations", type=int, default=None)
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--reports-dir", type=Path, default=None)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    for name in ("max_iterations", "max_api_calls", "max_tokens", "openalex_page_size"):
        if getattr(args, name) < 1:
            raise ValueError(f"--{name.replace('_', '-')} must be at least 1")
    if not args.structured_input and any(
        value is not None for value in (args.min_citations, args.year_from, args.year_to)
    ):
        raise ValueError("Explicit filter flags require --structured-input.")

    print("Welcome to the Academic Research Agent!")
    user_request = args.question if args.question is not None else input(
        "Please share your research question.\n"
        "Optionally, you can specify a minimum number of citations "
        "and a publication year range:\n> "
    )
    if not user_request.strip():
        raise ValueError("Please provide a research question.")

    started = perf_counter()
    project_root = Path(__file__).resolve().parent.parent
    reports_dir = args.reports_dir or project_root / "reports"
    initial_question = user_request if args.structured_input else user_request.strip()
    state = ResearchState(research_question=initial_question).model_dump()
    stage = "input_parser"
    try:
        if args.structured_input:
            parsed = ResearchInput(
                research_question=user_request,
                min_citations=args.min_citations if args.min_citations is not None else 0,
                year_from=args.year_from,
                year_to=args.year_to,
            )
        else:
            parsed = parse_research_input(user_request.strip())
        state["research_question"] = parsed.research_question
        print("\nInterpreted research request:")
        print(parsed.model_dump_json(indent=2))

        stage = "controller"
        controller = ResearchController(
            max_iterations=args.max_iterations,
            max_api_calls=args.max_api_calls,
            max_tokens=args.max_tokens,
            openalex_page_size=args.openalex_page_size,
        )
        result = controller.run(
            research_question=parsed.research_question,
            state=state,
            min_citations=parsed.min_citations,
            year_from=parsed.year_from,
            year_to=parsed.year_to,
        )
        state = result
        state.setdefault("execution", {})["runtime_seconds"] = round(perf_counter() - started, 2)
        stage = "final_state_validation"
        validated = ResearchState.model_validate(result)
        reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        stage = "human_review_export"
        review_path = reports_dir / f"human_review_{timestamp}.csv"
        review_items = save_adaptive_human_review(validated.model_dump(), review_path)
        validated.human_review_path = str(review_path.resolve())
    except Exception as error:
        state.setdefault("execution", {})["runtime_seconds"] = round(perf_counter() - started, 2)
        try:
            path = _save_failed_run(state, reports_dir, stage, error)
            print(f"Partial run saved to: {path.resolve()}", file=sys.stderr)
        except Exception as save_error:
            print(f"Could not fully save partial run ({type(save_error).__name__}).", file=sys.stderr)
        raise
    reports_dir.mkdir(parents=True, exist_ok=True)
    state_path = reports_dir / f"research_state_{timestamp}.json"
    state_path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")

    execution = validated.execution
    print("\nExecution summary")
    print(f"Status: {execution.status}")
    print(f"Iterations: {execution.iteration}/{args.max_iterations}")
    print(f"API calls: {execution.api_calls}/{args.max_api_calls}")
    print(f"Tokens used: {execution.tokens_used}/{args.max_tokens}")
    print(f"Publications: {len(validated.publications)}")
    print(f"Unresolved subquestions: {', '.join(execution.unresolved_subquestion_ids) or 'None'}")
    print(f"State JSON: {state_path.resolve()}")
    print(f"Human review CSV: {review_path.resolve()} ({review_items} items)")
    print("Literature report: saved by the Controller in the reports directory")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
