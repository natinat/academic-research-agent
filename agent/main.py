"""Command-line entry point for original-question literature retrieval."""

import argparse
from pathlib import Path
from time import perf_counter

from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE, APIUsageTracker, UsageLimits
from agent.controller import ResearchController, resolve_run_configuration
from agent.input_parser import ResearchInput, parse_research_input
from agent.report_html import render_report_html
from agent.shared_state import RELEVANCE_SCORE_BY_CATEGORY, CollectionSettings, ResearchState, RunConfiguration


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Retrieve and screen literature for a research question.")
    parser.add_argument("--question", help="Research request, including optional publication filters.")
    parser.add_argument("--max-iterations", type=int, default=UsageLimits.max_iterations)
    parser.add_argument("--max-api-calls", type=int, default=UsageLimits.max_api_calls)
    parser.add_argument("--max-tokens", type=int, default=UsageLimits.max_tokens)
    parser.add_argument("--openalex-page-size", "--max-results-per-query", type=int,
                        default=DEFAULT_OPENALEX_PAGE_SIZE, help="Records requested on the first OpenAlex page per query.")
    for field in ("min_topic_coverage", "min_constraint_coverage", "min_evidence_coverage"):
        parser.add_argument("--" + field.replace("_", "-"), type=float,
                            default=CollectionSettings.model_fields[field].default)
    parser.add_argument("--min-relevance-score", type=int, choices=sorted(RELEVANCE_SCORE_BY_CATEGORY.values()),
                        default=CollectionSettings.model_fields["min_relevance_score"].default,
                        help="Minimum score for inclusion: 2 Fully relevant, 1 Partially relevant, 0 Not relevant "
                             "(default 1 includes fully and partially relevant publications).")
    parser.add_argument("--planner-model", help="Override the configured Planner model.")
    parser.add_argument("--structured-input", action="store_true",
                        help="Use the exact question and explicit filters without the LLM input parser.")
    parser.add_argument("--min-citations", type=int)
    parser.add_argument("--year-from", type=int)
    parser.add_argument("--year-to", type=int)
    parser.add_argument("--work-type", action="append", default=[], help="Repeat to allow multiple work types.")
    parser.add_argument("--reports-dir", type=Path)
    return parser


def main(argv=None, *, configuration: RunConfiguration | None = None) -> int:
    """Run the CLI, optionally with settings already resolved by the comparison runner."""
    args = build_parser().parse_args(argv)
    if not args.structured_input and any(
        value is not None for value in (args.min_citations, args.year_from, args.year_to)
    ):
        raise ValueError("Explicit citation and year flags require --structured-input.")
    if any(not kind.strip() for kind in args.work_type):
        raise ValueError("Work types must not be blank.")

    request = args.question if args.question is not None else input("Welcome to the Academic research helper.\n Please share your research question.\n You can choose to define a year range and a minimum number of citations.\n> ")
    if configuration is None:
        filters = {}
        if args.structured_input:
            filters = ResearchInput(
                research_question=request, min_citations=args.min_citations if args.min_citations is not None else 0,
                year_from=args.year_from, year_to=args.year_to,
            ).model_dump(exclude={"research_question"})
        configuration = resolve_run_configuration(
            UsageLimits(max_iterations=args.max_iterations, max_api_calls=args.max_api_calls, max_tokens=args.max_tokens),
            CollectionSettings(
                min_topic_coverage=args.min_topic_coverage, min_constraint_coverage=args.min_constraint_coverage,
                min_evidence_coverage=args.min_evidence_coverage, min_relevance_score=args.min_relevance_score,
            ),
            openalex_page_size=args.openalex_page_size, work_types=args.work_type, **filters,
        )
    controller = ResearchController(configuration=configuration, planner_model=args.planner_model)
    state = ResearchState(
        research_question=request, usage_limits=configuration.usage_limits,
        retrieval_settings=configuration.retrieval_settings, collection_settings=configuration.collection_settings,
    )
    state.start_tracking()
    started = perf_counter()
    parsed_filters = {}
    if not args.structured_input:
        counters = {"api_calls": 0, "tokens_used": 0}
        tracker = APIUsageTracker(counters, configuration.usage_limits)
        try:
            parsed = parse_research_input(request.strip(), tracker=tracker)
            state.research_question = parsed.research_question
            parsed_filters = parsed.model_dump(exclude={"research_question"})
        except (Exception, KeyboardInterrupt) as error:
            if not counters["api_calls"]:
                tracker.record_openai_response(None)
            state.execution.status = "failed"
            state.execution.termination_reason = "execution_failure"
            state.execution.failure_stage = "input_parser"
            state.execution.error_type = type(error).__name__
        state.execution.api_calls = counters["api_calls"]
        state.execution.tokens_used = counters["tokens_used"]

    timestamp = state.run_started_at.strftime("%Y%m%dT%H%M%S%fZ")
    state_filename = f"research_state_{timestamp}_{state.run_id}.json"
    if state.execution.status != "failed":
        state = controller.run(state.research_question, state, state_filename=state_filename, **parsed_filters)

    state.execution.runtime_seconds = perf_counter() - started
    directory = args.reports_dir or Path(__file__).resolve().parents[1] / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / state_filename
    path.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    print(f"Termination reason: {state.execution.termination_reason}")
    print(f"Iterations: {state.execution.iteration} | Publications: {len(state.publications)}")
    print(f"API calls: {state.execution.api_calls} | Tokens: {state.execution.tokens_used}")
    print(f"State JSON: {path.resolve()}")
    if state.final_report is not None:
        report_path = directory / f"report_{timestamp}_{state.run_id}.md"
        report_path.write_bytes(state.final_report.encode("utf-8"))
        html_path = report_path.with_suffix(".html")
        html_path.write_text(render_report_html(state.final_report), encoding="utf-8")
        print(f"Final report HTML: {html_path.resolve()}")
        print(f"Final report: {report_path.resolve()}")
    if state.execution.error_type == "KeyboardInterrupt":
        return 130
    return int(state.execution.status == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
