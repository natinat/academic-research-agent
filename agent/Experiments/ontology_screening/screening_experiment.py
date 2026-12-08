"""Compare the criterion Screening Judge with and without local ontology references."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import get_args

from openai import APIError
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.shared_state import EVIDENCE_CRITERION_ID, MatchStatus, validate_retrieval_criteria
from evaluation.evaluate_topic_screening import _load_sample, _screen_criterion_sample

from . import experimental_judge as screening_judge
from .population_ontology import DEFAULT_MAX_ENTRIES, DEFAULT_WORKBOOK, MIN_SIMILARITY, PopulationOntology

BATCH_SIZE = 4
STATUSES = get_args(MatchStatus)
OUTPUT_FILES = (
    "baseline_results.json", "ontology_results.json", "ontology_retrieval_log.json", "comparison_results.json",
)


class ScreeningUsageTracker(APIUsageTracker):
    def __init__(self, limits):
        super().__init__({"api_calls": 0, "tokens_used": 0}, limits)
        self.token_breakdown = {"input_tokens": 0, "output_tokens": 0}
        self.responses_with_token_breakdown = 0

    def record_openai_response(self, response):
        super().record_openai_response(response)
        usage = getattr(response, "usage", None)
        breakdown = {name: getattr(usage, name, None) for name in self.token_breakdown}
        if all(value is not None for value in breakdown.values()):
            self.responses_with_token_breakdown += 1
            for name, value in breakdown.items():
                self.token_breakdown[name] += value

    def summary(self):
        return {
            "api_calls": self.execution["api_calls"],
            "total_tokens": self.execution["tokens_used"],
            **{
                name: total if self.responses_with_token_breakdown else None
                for name, total in self.token_breakdown.items()
            },
            "responses_with_token_breakdown": self.responses_with_token_breakdown,
        }


def retrieve_references(ontology, analysis, publications, max_entries):
    started = perf_counter()
    references, lookups = {}, []
    for work in publications:
        if not work["validation"]["eligible"]:
            continue
        pid = work["publication_id"]
        for constraint in analysis.constraints:
            entries = ontology.retrieve(work, constraint, max_entries=max_entries)
            lookups.append({
                "publication_id": pid,
                "constraint_id": constraint.constraint_id,
                "screening_basis": work["validation"]["screening_basis"],
                "entries": entries,
            })
            if entries:
                references.setdefault(pid, []).extend(entries)
    log = {
        "ontology": ontology.provenance,
        "max_entries_per_publication_constraint": max_entries,
        "minimum_similarity": MIN_SIMILARITY,
        "elapsed_seconds": perf_counter() - started,
        "publications_with_references": len(references),
        "unique_constraints_with_references": len({row["constraint_id"] for row in lookups if row["entries"]}),
        "pairs_with_references": sum(bool(row["entries"]) for row in lookups),
        "pairs_without_references": sum(not row["entries"] for row in lookups),
        "lookups": lookups,
    }
    return references, log


def _screen_batch(question, analysis, batch, tracker, references):
    knowledge = [entry for work in batch for entry in references.get(work["publication_id"], ())]
    eligible = [work for work in batch if work["validation"]["eligible"]]
    excluded = [work for work in batch if not work["validation"]["eligible"]]
    screened = screening_judge.evaluate_criterion_screening_batch(
        question, analysis, eligible, tracker, reference_knowledge=knowledge,
    ).results if eligible else []
    excluded_rows = _screen_criterion_sample(question, analysis, excluded, tracker)
    by_id = {item.publication_id: item for item in [*screened, *excluded_rows]}
    return [by_id[work["publication_id"]] for work in batch]


def screen_configuration(question, analysis, publications, limits, *, references=None):
    """Use one independent budget for each arm, with the same four-publication batches."""
    mode = "baseline" if references is None else "ontology-enhanced"
    tracker = ScreeningUsageTracker(limits)
    rows, errors = [], []
    started = perf_counter()
    for start in range(0, len(publications), BATCH_SIZE):
        batch = publications[start:start + BATCH_SIZE]
        batch_started = perf_counter()
        before = tracker.execution["api_calls"]
        try:
            rows.extend(_screen_batch(question, analysis, batch, tracker, references or {}))
        except Exception as error:
            if isinstance(error, APIError) and tracker.execution["api_calls"] == before:
                tracker.record_openai_response(None)
            errors.append({
                "publication_ids": [work["publication_id"] for work in batch],
                "error_type": type(error).__name__,
                "provider_status": getattr(error, "status_code", None),
                "provider_code": getattr(error, "code", None),
                "elapsed_seconds": perf_counter() - batch_started,
            })
            if isinstance(error, BudgetExceededError):
                break
    returned = {row.publication_id for row in rows}
    return {
        "configuration": mode,
        "research_question": question,
        **analysis.model_dump(mode="json"),
        "model": screening_judge.SCREENING_MODEL,
        "model_settings": screening_judge.SCREENING_MODEL_SETTINGS,
        "batch_size": BATCH_SIZE,
        "resource_limits": asdict(limits),
        "usage": tracker.summary(),
        "elapsed_seconds": perf_counter() - started,
        "publications": [row.model_dump(mode="json") for row in rows],
        "errors": errors,
        "incomplete_publication_ids": [
            work["publication_id"] for work in publications if work["publication_id"] not in returned
        ],
    }


def _index_matches(result):
    matches = {}
    for work in result["publications"]:
        pid = work["publication_id"]
        for match in [*work["topic_matches"], *work["constraint_matches"], work["evidence_match"]]:
            if match is not None:
                matches[pid, match["criterion_id"]] = match
    return matches


def _metrics(expected, predicted):
    if not expected:
        return None
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=STATUSES, zero_division=0,
    )
    return {
        "accuracy": sum(a == b for a, b in zip(expected, predicted)) / len(expected),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "per_status": {
            status: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for status, p, r, f, n in zip(STATUSES, precision, recall, f1, support)
        },
        "confusion_matrix": {
            "labels": list(STATUSES),
            "rows_expected_columns_predicted": confusion_matrix(expected, predicted, labels=STATUSES).tolist(),
        },
    }


def compare_results(analysis, publications, baseline, enhanced, annotations=None):
    kinds = {topic.topic_id: "topic" for topic in analysis.topics}
    kinds.update({constraint.constraint_id: "constraint" for constraint in analysis.constraints})
    kinds[EVIDENCE_CRITERION_ID] = "evidence"
    before, after = _index_matches(baseline), _index_matches(enhanced)
    rows = []
    summaries = {kind: Counter() for kind in ("topic", "constraint", "evidence")}
    for work in publications:
        if not work["validation"]["eligible"]:
            continue
        pid = work["publication_id"]
        for criterion_id, kind in kinds.items():
            first, second = before.get((pid, criterion_id)), after.get((pid, criterion_id))
            if first is None or second is None:
                transition = "incomplete"
            elif first["status"] == second["status"]:
                transition = "unchanged"
            else:
                transition = f"{first['status']}_to_{second['status']}"
            summaries[kind][transition] += 1
            rows.append({
                "publication_id": pid, "criterion_id": criterion_id, "criterion_type": kind,
                "baseline": first, "ontology_enhanced": second, "transition": transition,
            })
    metrics = None
    if annotations is not None:
        paired = [key for key in annotations if key in before and key in after]
        expected = [annotations[key] for key in paired]
        metrics = {
            "annotated_pairs": len(annotations),
            "paired_assessments": len(paired),
            "baseline": _metrics(expected, [before[key]["status"] for key in paired]),
            "ontology_enhanced": _metrics(expected, [after[key]["status"] for key in paired]),
        }
    deltas = {}
    for key in ("api_calls", "total_tokens", "input_tokens", "output_tokens"):
        first, second = baseline["usage"][key], enhanced["usage"][key]
        deltas[key] = second - first if first is not None and second is not None else None
    deltas["screening_elapsed_seconds"] = enhanced["elapsed_seconds"] - baseline["elapsed_seconds"]
    return {
        "transition_counts_by_criterion_type": summaries,
        "criterion_comparisons": rows,
        "ontology_minus_baseline": deltas,
        "human_reference_metrics": metrics,
    }


def _load_annotations(path, analysis, publications):
    data = json.loads(path.read_text(encoding="utf-8"))
    assessable = {work["publication_id"] for work in publications if work["validation"]["eligible"]}
    constraint_ids = {item.constraint_id for item in analysis.constraints}
    if not isinstance(data, dict):
        raise ValueError("Human annotations must map publication IDs to constraint statuses")
    annotations = {}
    for pid, statuses in data.items():
        if pid not in assessable or not isinstance(statuses, dict):
            raise ValueError(f"Invalid annotated publication: {pid}")
        for criterion_id, status in statuses.items():
            if criterion_id not in constraint_ids or status not in STATUSES:
                raise ValueError(f"Invalid annotation for {pid}, {criterion_id}")
            annotations[pid, criterion_id] = status
    return annotations


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--ontology", type=Path, default=DEFAULT_WORKBOOK)
    parser.add_argument("--max-entries", type=int, default=DEFAULT_MAX_ENTRIES)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-api-calls", type=int, default=UsageLimits.max_api_calls)
    parser.add_argument("--max-tokens", type=int, default=UsageLimits.max_tokens)
    parser.add_argument("--configuration", choices=("baseline", "ontology-enhanced", "both"), default="both")
    parser.add_argument("--human-annotations", type=Path, help="Reviewed constraint statuses for paired comparison.")
    args = parser.parse_args(argv)
    if min(args.max_entries, args.max_api_calls, args.max_tokens) < 1:
        parser.error("Entry, API call, and token limits must be positive")
    if args.human_annotations and args.configuration != "both":
        parser.error("--human-annotations requires --configuration both")
    baseline_path, enhanced_path, log_path, comparison_path = [args.output_dir / name for name in OUTPUT_FILES]
    try:
        if any(path.exists() for path in (baseline_path, enhanced_path, log_path, comparison_path)):
            raise ValueError("Choose an output directory without existing experiment results")
        question, analysis, publications = _load_sample(args.state, None)
        validate_retrieval_criteria(analysis.topics, analysis.constraints, analysis.required_evidence)
        annotations = _load_annotations(args.human_annotations, analysis, publications) if args.human_annotations else None
        load_started = perf_counter()
        # Validate enhanced inputs before spending either arm's budget.
        ontology = PopulationOntology(args.ontology) if args.configuration != "baseline" else None
        load_elapsed = perf_counter() - load_started
        args.output_dir.mkdir(parents=True, exist_ok=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    limits = UsageLimits(max_api_calls=args.max_api_calls, max_tokens=args.max_tokens)
    results = []
    if args.configuration != "ontology-enhanced":
        baseline = screen_configuration(question, analysis, publications, limits)
        _write_json(baseline_path, baseline)
        results.append(baseline)
    if ontology is not None:
        references, log = retrieve_references(ontology, analysis, publications, args.max_entries)
        log["ontology_load_seconds"] = load_elapsed
        _write_json(log_path, log)
        enhanced = screen_configuration(question, analysis, publications, limits, references=references)
        enhanced["ontology_retrieval"] = {key: value for key, value in log.items() if key != "lookups"}
        _write_json(enhanced_path, enhanced)
        results.append(enhanced)
    if args.configuration == "both":
        comparison = compare_results(analysis, publications, baseline, enhanced, annotations)
        _write_json(comparison_path, comparison)
    return int(any(result["errors"] or result["incomplete_publication_ids"] for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
