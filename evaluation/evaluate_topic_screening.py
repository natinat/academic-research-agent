"""Export blind annotations or evaluate the current Screening Judge on saved works."""

import argparse
import csv
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.baseline_report import spreadsheet_text
from agent.planner import analyse_research_question
from agent.publication_validator import validate_publication
from agent.screening_judge import (
    SCREENING_MODEL, CriterionScreeningItem, evaluate_criterion_screening_batch,
)
from agent.shared_state import (
    ResearchQuestionAnalysis, ResearchState, determine_screening_basis, validate_retrieval_criteria,
)
from evaluation import screening_benchmark

DEFAULT_BATCH_SIZE = 4

INPUT_COLUMNS = (
    "publication_id", "research_question", "fixed_topics", "fixed_constraints", "screening_basis", "title", "abstract",
)
HUMAN_COLUMNS = (
    "human_relevance_score", "human_relevance_justification", "human_topic_ids", "human_key_findings",
    "human_publication_gaps", "human_constraint_assessments", "human_research_methodology",
    "human_constraint_mismatch", "human_relationship_mismatch", "human_terminology_mismatch", "human_scope_mismatch",
    "human_notes",
)
CRITERION_INPUT_COLUMNS = (*INPUT_COLUMNS, "required_evidence")
CRITERION_HUMAN_COLUMNS = (
    "human_topic_matches", "human_constraint_matches", "human_evidence_match",
    "human_key_findings", "human_publication_gaps", "human_research_methodology", "human_notes",
)


def _load_sample(state_path: Path, analysis_path: Path | None):
    state = ResearchState.model_validate_json(state_path.read_text(encoding="utf-8"))
    if analysis_path is None:
        if state.research_constraints is None:
            raise ValueError("This state predates constraint analysis. Supply reviewed fixed inputs with --analysis.")
        analysis = ResearchQuestionAnalysis(
            topics=state.research_topics, constraints=state.research_constraints,
            required_evidence=state.required_evidence,
        )
    else:
        payload = json.loads(analysis_path.read_text(encoding="utf-8"))
        if payload.pop("research_question", None) != state.research_question:
            raise ValueError("Fixed topics and constraints must belong to the saved research question")
        analysis = ResearchQuestionAnalysis.model_validate(payload)
    publications = []
    for work in sorted(state.publications, key=lambda work: work.publication_id):
        publication = {"publication_id": work.publication_id, "title": work.title, "abstract": work.abstract}
        if analysis.required_evidence is not None:
            validation = work.validation if work.validation is not None else validate_publication(work)
            publication["validation"] = validation.model_dump()
        publications.append(publication)
    return state.research_question, analysis, publications


def write_template(
    output: Path, question: str = "", analysis: ResearchQuestionAnalysis | None = None,
    publications: Sequence[dict] = (),
) -> None:
    """Write a new blind CSV. Existing reviews keep their data."""
    topics = json.dumps([topic.model_dump() for topic in analysis.topics], ensure_ascii=False) if analysis else "[]"
    constraints = (
        json.dumps([constraint.model_dump() for constraint in analysis.constraints], ensure_ascii=False)
        if analysis else "[]"
    )
    evidence = analysis.required_evidence if analysis else None
    columns = CRITERION_INPUT_COLUMNS + CRITERION_HUMAN_COLUMNS if evidence else INPUT_COLUMNS + HUMAN_COLUMNS
    with output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for work in publications:
            validation = work.get("validation")
            basis = (validation["screening_basis"] if validation is not None
                     else determine_screening_basis(work["title"], work["abstract"]))
            row = {
                "publication_id": work["publication_id"], "title": work["title"], "abstract": work["abstract"],
                "research_question": question, "fixed_topics": topics, "fixed_constraints": constraints,
                "screening_basis": basis,
            }
            if evidence:
                row["required_evidence"] = evidence
            writer.writerow({key: spreadsheet_text(value) for key, value in row.items()})


def _screen_criterion_sample(question, analysis, batch, tracker):
    eligible = [work for work in batch if work["validation"]["eligible"]]
    screened = evaluate_criterion_screening_batch(question, analysis, eligible, tracker).results if eligible else []
    by_id = {item.publication_id: item for item in screened}
    return [
        by_id[work["publication_id"]] if work["validation"]["eligible"] else CriterionScreeningItem(
            publication_id=work["publication_id"], screening_basis="not_assessable", topic_matches=[],
            constraint_matches=[], evidence_match=None, key_findings=[], publication_gaps=[], research_methodology=None,
        )
        for work in batch
    ]


def _screen_sample(question, analysis, publications, *, batch_size=DEFAULT_BATCH_SIZE):
    counters = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(counters, UsageLimits())
    rows, errors = [], []
    started = perf_counter()
    for start in range(0, len(publications), batch_size):
        batch = publications[start:start + batch_size]
        batch_started = perf_counter()
        try:
            screened = _screen_criterion_sample(question, analysis, batch, tracker)
        except Exception as error:
            errors.append({
                "publication_ids": [work["publication_id"] for work in batch],
                "error_type": type(error).__name__, "elapsed_seconds": perf_counter() - batch_started,
            })
            if isinstance(error, BudgetExceededError):
                break
        else:
            rows.extend(item.model_dump() for item in screened)
    return {
        "research_question": question, **analysis.model_dump(mode="json"),
        "model": SCREENING_MODEL,
        "publications": rows, "errors": errors, "elapsed_seconds": perf_counter() - started, **counters,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    question_parser = modes.add_parser("analyze-question", help="Run the Planner's question analysis.")
    question_parser.add_argument("--question", required=True)
    for mode in ("template", "screen"):
        command = modes.add_parser(mode, help="Export offline review rows." if mode == "template" else
                                   "Run publication screening only on saved metadata.")
        command.add_argument("--state", type=Path, required=mode == "screen")
        command.add_argument("--analysis", type=Path, help="Reviewed topics, constraints and required evidence.")
        if mode == "screen":
            command.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    for command in modes.choices.values():
        command.add_argument("--output", type=Path, required=True)
    benchmark = modes.add_parser("benchmark", help="Compare criterion assessments with labelled synthetic cases.")
    benchmark.add_argument("--input", type=Path, default=screening_benchmark.DEFAULT_INPUT)
    benchmark_mode = benchmark.add_mutually_exclusive_group(required=True)
    benchmark_mode.add_argument("--validate", action="store_true", help="Validate the synthetic cases offline.")
    benchmark_mode.add_argument("--results", type=Path, help="Compare saved screening results offline.")
    benchmark_mode.add_argument("--live", action="store_true", help="Run the current Screening Judge with paid API calls.")
    benchmark.add_argument("--output", type=Path, help="Write results and reference comparisons to a new JSON file.")
    benchmark.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args(argv)
    if args.mode in {"screen", "benchmark"} and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.mode == "benchmark":
        question, analysis, works, reference = screening_benchmark.load_benchmark(args.input)
        if args.validate:
            print(f"{len(works)} publications validated, {sum(work['validation']['eligible'] for work in works)} assessable")
            return 0
        if args.output is None:
            parser.error("--output is required for benchmark results")
        saved = json.loads(args.results.read_text(encoding="utf-8")) if args.results else None
        if saved is not None:
            comparison = screening_benchmark.compare_results(question, analysis, reference, saved)
        with args.output.open("x", encoding="utf-8") as file:
            if saved is None:
                results = _screen_sample(question, analysis, works, batch_size=args.batch_size)
                comparison = screening_benchmark.compare_results(question, analysis, reference, results)
            else:
                results = saved
            results["benchmark"] = comparison
            json.dump(results, file, indent=2, ensure_ascii=False)
        return int(bool(results.get("errors")) or any(row["status"] != "matched" for row in comparison["outcomes"]))
    if args.mode == "analyze-question":
        with args.output.open("x", encoding="utf-8") as file:
            analysis = analyse_research_question(args.question)
            json.dump({"research_question": args.question, **analysis.model_dump(mode="json")},
                      file, indent=2, ensure_ascii=False)
        return 0
    if args.mode == "template" and args.state is None:
        if args.analysis is not None:
            parser.error("--analysis requires --state")
        write_template(args.output)
        return 0
    question, analysis, publications = _load_sample(args.state, args.analysis)
    if args.mode == "template":
        write_template(args.output, question, analysis, publications)
        return 0
    try:
        validate_retrieval_criteria(analysis.topics, analysis.constraints, analysis.required_evidence)
    except ValueError as error:
        parser.error(f"{error}. Supply reviewed criteria with --analysis for older states.")
    with args.output.open("x", encoding="utf-8") as file:
        results = _screen_sample(question, analysis, publications, batch_size=args.batch_size)
        json.dump(results, file, indent=2, ensure_ascii=False)
    return int(bool(results["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
