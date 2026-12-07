"""Compare native spaCy noun chunks with supplementary concept extraction."""

import argparse
import json
from dataclasses import asdict
from datetime import datetime, timezone
from platform import python_version
from statistics import mean, median
from time import perf_counter

import spacy

from .concept_extractor import Concept, extract_concepts
from .concept_annotations import STRUCTURED_FILE, write_annotation_files
from .explore_nlp import DIRECTORY, MODEL, REPETITIONS, TARGET_MS, WARMUP_TEXT, describe_question

DATASETS = {
    "development": "research_questions.json",
    "generalisation": "generalisation_questions.json",
}


def describe_span(text: str, span) -> dict:
    record = {**asdict(span), "text": text[span.start_char:span.end_char_exclusive]}
    target = record.pop("qualifies", None)
    if target is not None:
        start, end = target
        record["qualifies"] = {"text": text[start:end], "start_char": start, "end_char_exclusive": end}
    return record


def describe_concept(doc, concept: Concept) -> dict:
    span = doc[concept.start_token:concept.end_token_exclusive]
    return {
        "text": span.text,
        "start_char": span.start_char,
        "end_char_exclusive": span.end_char,
        "start_token": concept.start_token,
        "end_token_exclusive": concept.end_token_exclusive,
        "head_token": concept.head_token,
        "rules": list(concept.rules),
        "related": [describe_span(doc.text, item) for item in concept.related],
    }


def timing_summary(samples: list[float]) -> dict:
    return {"mean_ms": mean(samples), "median_ms": median(samples), "max_ms": max(samples)}


def evaluate(nlp, questions: list[str], *, question_ids: list[str] | None = None) -> tuple[list[dict], dict]:
    if question_ids is None:
        question_ids = [f"D{number:02d}" for number in range(1, len(questions) + 1)]
    extract_concepts(nlp(WARMUP_TEXT))
    phases = ("spacy", "rules", "combined")
    all_samples = {phase: [] for phase in phases}
    results = []
    for question_id, question in zip(question_ids, questions, strict=True):
        samples = {phase: [] for phase in phases}
        baseline_mismatches, treatment_mismatches = [], []
        for index in range(REPETITIONS):
            started = perf_counter()
            doc = nlp(question)
            parsed = perf_counter()
            stages, unresolved = extract_concepts(doc)
            finished = perf_counter()
            samples["spacy"].append((parsed - started) * 1000)
            samples["rules"].append((finished - parsed) * 1000)
            samples["combined"].append((finished - started) * 1000)
            native_analysis = describe_question(doc)
            baseline_snapshot = (native_analysis, stages["R1"])
            treatment_snapshot = (native_analysis, stages, unresolved)
            if index == 0:
                first_baseline, first_treatment = baseline_snapshot, treatment_snapshot
            else:
                if baseline_snapshot != first_baseline:
                    baseline_mismatches.append(index + 1)
                if treatment_snapshot != first_treatment:
                    treatment_mismatches.append(index + 1)
        for phase in phases:
            all_samples[phase].extend(samples[phase])
        by_rule = {label: [describe_concept(doc, concept) for concept in concepts]
                   for label, concepts in stages.items()}
        results.append({
            "question_id": question_id,
            "question": question,
            "native_analysis": native_analysis,
            "native_noun_chunks": by_rule["R1"],
            "final_concepts": by_rule["R5"],
            "intermediate_by_rule": by_rule,
            "unresolved": [describe_span(doc.text, item) for item in unresolved],
            "repeatability": {
                "baseline": {"identical": not baseline_mismatches, "differing_passes": baseline_mismatches},
                "treatment": {"identical": not treatment_mismatches, "differing_passes": treatment_mismatches},
            },
            "timing": {phase: {**timing_summary(samples[phase]), "samples_ms": samples[phase]}
                       for phase in phases},
        })
    return results, {phase: timing_summary(samples) for phase, samples in all_samples.items()}


def print_comparison(report: dict) -> None:
    for result in report["questions"]:
        print(f"\n{result['question_id']} {result['question']}")
        print("  Native noun chunks  " + (", ".join(chunk["text"] for chunk in result["native_noun_chunks"]) or "(none)"))
        print("  Supplemented concepts")
        for concept in result["final_concepts"]:
            sources = ", ".join(concept["rules"])
            details = []
            for item in concept["related"]:
                description = f"{item['role'].replace('_', ' ')} {item['text']}"
                if "qualifies" in item and item["qualifies"]["text"] != concept["text"]:
                    description += f" applies to {item['qualifies']['text']}"
                details.append(description)
            print(f"    {concept['text']} [{sources}]" + (f" ({'; '.join(details)})" if details else ""))
        for issue in result["unresolved"]:
            print(f"  Review [{issue['rule']}] {issue['text']!r} ({issue['reason']})")
        combined = result["timing"]["combined"]
        print(f"  Combined mean / median / maximum  "
              f"{combined['mean_ms']:.3f} / {combined['median_ms']:.3f} / {combined['max_ms']:.3f} ms")
        for method, status in result["repeatability"].items():
            if not status["identical"]:
                print(f"  {method} differed from the first pass on runs {status['differing_passes']}")
    print(f"\nTiming across {report['timed_passes']} passes (mean / median / maximum)")
    for phase, stats in report["timing"].items():
        print(f"  {phase:8} {stats['mean_ms']:.3f} / {stats['median_ms']:.3f} / {stats['max_ms']:.3f} ms")
    print(f"Combined processing under {TARGET_MS} ms for every pass  "
          f"{'yes' if report['all_passes_under_target'] else 'no'}")
    for method, count in report["repeatable_questions"].items():
        print(f"Repeatable {method} output for {count}/{len(report['questions'])} questions")


def load_dataset(dataset: str) -> tuple[list[str], list[str]]:
    data = json.loads((DIRECTORY / "fixtures" / DATASETS[dataset]).read_text(encoding="utf-8"))
    if dataset == "development":
        return [f"D{number:02d}" for number in range(1, len(data) + 1)], data
    ids = [row["question_id"] for row in data]
    if ids != [f"Q{number:02d}" for number in range(1, 21)]:
        raise ValueError("The generalisation dataset must contain Q01 through Q20 in order.")
    return ids, [row["research_question"] for row in data]


def write_json(path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="development")
    args = parser.parse_args(argv)
    ids, questions = load_dataset(args.dataset)
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    nlp = spacy.load(MODEL)
    model_loading_ms = (perf_counter() - started) * 1000
    results, timing = evaluate(nlp, questions, question_ids=ids)
    report = {
        "dataset": args.dataset,
        "started_at_utc": started_at.isoformat(),
        "python_version": python_version(),
        "spacy_version": spacy.__version__,
        "model_name": MODEL,
        "model_version": nlp.meta["version"],
        "model_loading_ms": model_loading_ms,
        "warmup_count": 1,
        "repetitions_per_question": REPETITIONS,
        "timed_passes": REPETITIONS * len(questions),
        "target_combined_ms": TARGET_MS,
        "all_passes_under_target": timing["combined"]["max_ms"] < TARGET_MS,
        "timing": timing,
        "repeatable_questions": {
            method: sum(result["repeatability"][method]["identical"] for result in results)
            for method in ("baseline", "treatment")
        },
        "questions": results,
    }
    results_dir = DIRECTORY / "results"
    results_dir.mkdir(exist_ok=True)
    stamp = started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    if args.dataset == "development":
        output = results_dir / f"concept_extraction_{stamp}.json"
        write_json(output, report)
    else:
        run_dir = results_dir / f"generalisation_{stamp}"
        run_dir.mkdir()
        output = run_dir / STRUCTURED_FILE
        write_json(output, report)
        write_annotation_files(run_dir, results)
        summary = {key: value for key, value in report.items() if key != "questions"}
        summary["question_count"] = len(results)
        summary["unresolved_candidates"] = sum(len(result["unresolved"]) for result in results)
        write_json(run_dir / "execution_summary.json", summary)
    print_comparison(report)
    print(f"Saved results to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
