"""Compare OpenAlex query formats using question-specific human annotations.

Enter 0 for non-relevant, 1 for relevant, 2 for highly relevant, or leave
the score blank for unjudged works. Precision@10 uses ten as the denominator
and is unavailable when any retrieved rank is unjudged. Yield and unique
contribution count confirmed relevant works. Mean scores use judged works.
Aggregated precision, mean relevance and Jaccard are means across questions.
"""

import argparse
import csv
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .evaluate_query_formats import FORMATS, LIMIT


def read_csv(path: Path, columns: tuple[str, ...]) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(columns).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} requires columns {', '.join(columns)}.")
        return list(reader)


def mean_available(values) -> float | None:
    available = [value for value in values if value is not None]
    return mean(available) if available else None


def load_run_data(run_dir: Path, annotations_path: Path) -> tuple[dict, dict, dict]:
    runs = {}
    for row in read_csv(run_dir / "retrieval_runs.csv",
                        ("question_id", "query_format", "retrieved_count", "api_seconds", "error")):
        key = (row["question_id"], row["query_format"])
        if key in runs or key[1] not in FORMATS:
            raise ValueError(f"Duplicate or invalid retrieval run {key}.")
        runs[key] = row
    qids = {qid for qid, _ in runs}
    if not qids or set(runs) != {(qid, query_format) for qid in qids for query_format in FORMATS}:
        raise ValueError("Retrieval runs must contain all five formats for each question.")

    ranked = defaultdict(dict)
    for row in read_csv(run_dir / "retrieval_results.csv", ("question_id", "query_format", "rank", "openalex_id")):
        key = (row["question_id"], row["query_format"])
        rank = int(row["rank"])
        if key not in runs or not 1 <= rank <= LIMIT or rank in ranked[key] or not row["openalex_id"]:
            raise ValueError(f"Invalid or duplicate retrieval rank {rank} for {key}.")
        ranked[key][rank] = row["openalex_id"]
    for key, run in runs.items():
        if sorted(ranked[key]) != list(range(1, int(run["retrieved_count"]) + 1)):
            raise ValueError(f"Ranked results do not match the retrieved count for {key}.")
        if run["error"] and ranked[key]:
            raise ValueError(f"Failed retrieval {key} has ranked results.")

    retrieved_pairs = {(qid, work_id) for (qid, _), ranks in ranked.items() for work_id in ranks.values()}
    scores = {}
    for row in read_csv(annotations_path, ("question_id", "openalex_id", "relevance_score")):
        pair = (row["question_id"], row["openalex_id"])
        if pair not in retrieved_pairs or pair in scores:
            raise ValueError(f"Unmatched or duplicate annotation for {pair}.")
        raw_score = (row["relevance_score"] or "").strip()
        if raw_score not in ("", "0", "1", "2"):
            raise ValueError(f"Invalid relevance score for {pair}. Use 0, 1, 2 or blank.")
        scores[pair] = int(raw_score) if raw_score else None
    return runs, ranked, scores


def calculate_metrics(runs: dict, ranked: dict, scores: dict) -> dict:
    questions, overlaps = [], []
    for qid in sorted({key[0] for key in runs}):
        complete_retrieval = all(not runs[qid, fmt]["error"] for fmt in FORMATS)
        publications = {fmt: set(ranked[qid, fmt].values()) for fmt in FORMATS}
        for fmt in FORMATS:
            failed = bool(runs[qid, fmt]["error"])
            ids = [work_id for _, work_id in sorted(ranked[qid, fmt].items())]
            labels = [scores.get((qid, work_id)) for work_id in ids]
            annotated = [score for score in labels if score is not None]
            relevant = sum(score > 0 for score in annotated)
            missing = len(labels) - len(annotated)
            unique_contribution = None
            if complete_retrieval:
                others = set().union(*(publications[other] for other in FORMATS if fmt != other))
                unique_contribution = sum(
                    (scores.get((qid, work_id)) or 0) > 0 for work_id in publications[fmt] - others
                )
            questions.append({
                "question_id": qid,
                "query_format": fmt,
                "retrieval_successful": not failed,
                "retrieved_count": len(ids),
                "annotated_count": len(annotated),
                "missing_annotations": missing,
                "non_relevant_count": len(annotated) - relevant,
                "precision_at_10": relevant / LIMIT if not failed and missing == 0 else None,
                "relevant_publication_yield": relevant if not failed else None,
                "mean_relevance_score": mean_available(annotated),
                "unique_relevant_publication_contribution": unique_contribution,
                "api_seconds": float(runs[qid, fmt]["api_seconds"]),
            })
        for left, right in combinations(FORMATS, 2):
            shared = union = jaccard = None
            if not (runs[qid, left]["error"] or runs[qid, right]["error"]):
                shared = len(publications[left] & publications[right])
                union = len(publications[left] | publications[right])
                if union:
                    jaccard = shared / union
            overlaps.append({
                "question_id": qid, "query_format_a": left, "query_format_b": right,
                "shared_publications": shared, "union_publications": union, "jaccard": jaccard,
            })

    aggregates = []
    for fmt in FORMATS:
        rows = [row for row in questions if row["query_format"] == fmt]
        precision = [row["precision_at_10"] for row in rows if row["precision_at_10"] is not None]
        yield_counts = [row["relevant_publication_yield"] for row in rows
                        if row["relevant_publication_yield"] is not None]
        contributions = [row["unique_relevant_publication_contribution"] for row in rows
                         if row["unique_relevant_publication_contribution"] is not None]
        aggregates.append({
            "query_format": fmt,
            "question_count": len(rows),
            "successful_queries": len(yield_counts),
            "annotated_count": sum(row["annotated_count"] for row in rows),
            "missing_annotations": sum(row["missing_annotations"] for row in rows),
            "non_relevant_count": sum(row["non_relevant_count"] for row in rows),
            "precision_at_10": mean_available(precision),
            "questions_in_precision": len(precision),
            "relevant_publication_yield": sum(yield_counts) if yield_counts else None,
            "mean_relevance_score": mean_available(row["mean_relevance_score"] for row in rows),
            "questions_with_relevance_scores": sum(row["mean_relevance_score"] is not None for row in rows),
            "unique_relevant_publication_contribution": sum(contributions) if contributions else None,
            "questions_in_unique_contribution": len(contributions),
            "total_api_seconds": sum(row["api_seconds"] for row in rows),
            "mean_api_seconds": mean(row["api_seconds"] for row in rows),
        })

    overlap_aggregates = []
    for left, right in combinations(FORMATS, 2):
        rows = [row for row in overlaps if (row["query_format_a"], row["query_format_b"]) == (left, right)]
        valid = [row for row in rows if row["shared_publications"] is not None]
        overlap_aggregates.append({
            "query_format_a": left, "query_format_b": right,
            "questions_compared": len(valid),
            "questions_in_mean_jaccard": sum(row["jaccard"] is not None for row in valid),
            "shared_question_publication_pairs": sum(row["shared_publications"] for row in valid) if valid else None,
            "mean_jaccard": mean_available(row["jaccard"] for row in valid),
        })
    return {
        "metrics_per_question": questions,
        "metrics_by_format": aggregates,
        "overlap_per_question": overlaps,
        "overlap_by_format_pair": overlap_aggregates,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--annotations", type=Path, help="Defaults to publication_annotations.csv in the run directory.")
    parser.add_argument("--output", type=Path, help="Defaults to analysis.json in the run directory.")
    args = parser.parse_args()
    annotations = args.annotations or args.run_dir / "publication_annotations.csv"
    output = args.output or args.run_dir / "analysis.json"
    try:
        report = calculate_metrics(*load_run_data(args.run_dir, annotations))
        with output.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved query-format analysis to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
