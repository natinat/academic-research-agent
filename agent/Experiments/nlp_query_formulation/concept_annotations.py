"""Export blind references and analyse human-scored concept extractions."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

STRUCTURED_FILE = "structured_results.json"
REFERENCE_FILE = "generalisation_reference_annotations.csv"
EXTRACTION_FILE = "generalisation_extraction_results.csv"
QUESTION_FIELDS = ("question_id", "research_question")
REFERENCE_FIELDS = (*QUESTION_FIELDS, "expected_concepts", "expected_constraints",
                    "expected_constraint_associations", "annotation_notes")
CONCEPT_FIELDS = ("human_correct_concepts", "human_incorrect_concepts", "human_missing_concepts",
                  "human_incomplete_concepts")
CONSTRAINT_FIELDS = ("human_constraints_preserved", "human_constraints_total")
EXTRACTION_FIELDS = (*QUESTION_FIELDS, "extraction_method", "extracted_concepts", "related_attributes",
                     "unresolved_candidates", "mean_processing_ms", *CONCEPT_FIELDS, *CONSTRAINT_FIELDS,
                     "annotation_notes")
METHODS = {"baseline": "spacy", "treatment": "combined"}
CONCEPT_METRICS = ("concept_precision", "concept_recall", "concept_f1")


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_annotation_files(run_dir: Path, questions: list[dict]) -> None:
    references, extractions = [], []
    for question in questions:
        key = {"question_id": question["question_id"], "research_question": question["question"]}
        references.append(key)
        for method, phase in METHODS.items():
            native = method == "baseline"
            concepts = question["native_noun_chunks"] if native else question["final_concepts"]
            related = [
                {"concept": {key: concept[key] for key in ("text", "start_char", "end_char_exclusive")},
                 "attributes": concept["related"]}
                for concept in concepts if concept["related"]
            ]
            extractions.append({
                **key,
                "extraction_method": method,
                "extracted_concepts": json.dumps(
                    [{key: value for key, value in concept.items() if key != "related"} for concept in concepts],
                    ensure_ascii=False,
                ),
                "related_attributes": json.dumps(related, ensure_ascii=False),
                "unresolved_candidates": json.dumps([] if native else question["unresolved"], ensure_ascii=False),
                "mean_processing_ms": question["timing"][phase]["mean_ms"],
            })
    _write_csv(run_dir / REFERENCE_FILE, REFERENCE_FIELDS, references)
    _write_csv(run_dir / EXTRACTION_FILE, EXTRACTION_FIELDS, extractions)


def _read_annotations(path: Path, fields: tuple[str, ...], questions: dict[str, str], *, by_method: bool) -> dict:
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not set(fields).issubset(reader.fieldnames or ()):
            raise ValueError(f"{path.name} is missing required columns.")
        for row in reader:
            question_id = row["question_id"]
            if question_id not in questions or row["research_question"] != questions[question_id]:
                raise ValueError(f"{path.name} has an unknown question or modified text for {question_id!r}.")
            key = question_id
            if by_method:
                method = row["extraction_method"]
                if method not in METHODS:
                    raise ValueError(f"{path.name} has an unknown extraction method {method!r}.")
                key = (question_id, method)
            if key in rows:
                raise ValueError(f"{path.name} contains a duplicate annotation for {key!r}.")
            rows[key] = row
    return rows


def _count(row: dict, field: str, question_id: str, method: str) -> int | None:
    value = (row.get(field) or "").strip()
    if not value:
        return None
    if not value.isdecimal():
        raise ValueError(f"{question_id} {method} {field} must be a nonnegative integer or blank.")
    return int(value)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _concept_metrics(correct: int, incorrect: int, missing: int, incomplete: int) -> dict:
    predicted = correct + incorrect + incomplete
    expected = correct + missing + incomplete
    return {
        "concept_precision": _rate(correct, predicted),
        "concept_recall": _rate(correct, expected),
        "concept_f1": _rate(2 * correct, predicted + expected) if predicted and expected else None,
        "phrase_completeness": _rate(correct, correct + incomplete),
    }


def _aggregate(rows: list[dict], timing: dict) -> dict:
    concept_rows = [row for row in rows if row["concept_annotation_complete"]]
    constraint_rows = [row for row in rows if row["constraint_annotation_complete"]]
    concept_totals = [sum(row["human_counts"][field] for row in concept_rows) for field in CONCEPT_FIELDS]
    preserved, constraints = [sum(row["human_counts"][field] for row in constraint_rows) for field in CONSTRAINT_FIELDS]
    micro = _concept_metrics(*concept_totals)
    macro = {}
    defined = {}
    for metric in CONCEPT_METRICS:
        values = [row[metric] for row in rows if row[metric] is not None]
        macro[metric] = mean(values) if values else None
        defined[metric] = len(values)
    repeatable = sum(row["repeatable"] for row in rows)
    return {
        "question_count": len(rows),
        "concept_questions_scored": len(concept_rows),
        "constraint_questions_scored": len(constraint_rows),
        "macro_questions_per_metric": defined,
        "micro": {metric: micro[metric] for metric in CONCEPT_METRICS},
        "macro": macro,
        "phrase_completeness": micro["phrase_completeness"],
        "constraint_preservation_rate": _rate(preserved, constraints),
        "unresolved_candidates": sum(row["unresolved_candidates"] for row in rows),
        "processing_time": timing,
        "repeatable_questions": repeatable,
        "repeatability_rate": _rate(repeatable, len(rows)),
    }


def analyse_annotations(reference_path: Path, extraction_path: Path, report: dict) -> dict:
    """Score only human counts and retain machine observations from the run report."""
    questions = {row["question_id"]: row["question"] for row in report["questions"]}
    references = _read_annotations(reference_path, REFERENCE_FIELDS, questions, by_method=False)
    extractions = _read_annotations(extraction_path, EXTRACTION_FIELDS, questions, by_method=True)
    rows = []
    for question in report["questions"]:
        qid = question["question_id"]
        reference = references.get(qid, {})
        concepts_named = bool((reference.get("expected_concepts") or "").strip())
        constraints_named = all((reference.get(field) or "").strip()
                                for field in ("expected_constraints", "expected_constraint_associations"))
        for method, phase in METHODS.items():
            extraction = extractions.get((qid, method), {})
            counts = {field: _count(extraction, field, qid, method)
                      for field in (*CONCEPT_FIELDS, *CONSTRAINT_FIELDS)}
            concept_counts = [counts[field] for field in CONCEPT_FIELDS]
            preserved, constraints = (counts[field] for field in CONSTRAINT_FIELDS)
            if preserved is not None and constraints is not None and preserved > constraints:
                raise ValueError(f"{qid} {method} preserves more constraints than its annotated total.")
            concepts_complete = concepts_named and all(count is not None for count in concept_counts)
            constraints_complete = constraints_named and preserved is not None and constraints is not None
            rows.append({
                "question_id": qid,
                "research_question": question["question"],
                "extraction_method": method,
                "human_counts": counts,
                "concept_annotation_complete": concepts_complete,
                "constraint_annotation_complete": constraints_complete,
                **_concept_metrics(*(concept_counts if concepts_complete else (0, 0, 0, 0))),
                "constraint_preservation_rate": _rate(preserved, constraints) if constraints_complete else None,
                "unresolved_candidates": 0 if method == "baseline" else len(question["unresolved"]),
                "processing_time": {key: value for key, value in question["timing"][phase].items()
                                    if key != "samples_ms"},
                "repeatable": question["repeatability"][method]["identical"],
            })
    return {
        "by_question": rows,
        "by_method": {
            method: _aggregate([row for row in rows if row["extraction_method"] == method], report["timing"][phase])
            for method, phase in METHODS.items()
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--reference", type=Path, help="Defaults to the reference CSV in the run directory.")
    parser.add_argument("--extractions", type=Path, help="Defaults to the extraction CSV in the run directory.")
    parser.add_argument("--output", type=Path, help="Defaults to analysis.json in the run directory.")
    args = parser.parse_args(argv)
    output = args.output or args.run_dir / "analysis.json"
    try:
        report = json.loads((args.run_dir / STRUCTURED_FILE).read_text(encoding="utf-8"))
        results = analyse_annotations(
            args.reference or args.run_dir / REFERENCE_FILE,
            args.extractions or args.run_dir / EXTRACTION_FILE,
            report,
        )
        with output.open("x", encoding="utf-8") as file:
            json.dump(results, file, ensure_ascii=False, indent=2)
            file.write("\n")
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Saved concept extraction analysis to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
