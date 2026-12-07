"""Explore native spaCy annotations for five research questions."""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from platform import python_version
from statistics import mean, median
from time import perf_counter

DIRECTORY = Path(__file__).resolve().parent
MODEL = "en_core_web_sm"
TARGET_MS = 100
REPETITIONS = 10
WARMUP_TEXT = "The research team reviewed the study."


def describe_question(doc) -> dict:
    return {
        "question": doc.text,
        "tokens": [
            {
                "index": token.i,
                "text": token.text,
                "start_char": token.idx,
                "end_char_exclusive": token.idx + len(token.text),
                "lemma": token.lemma_,
                "pos": token.pos_,
                "tag": token.tag_,
                "dependency": token.dep_,
                "head_index": token.head.i,
                "head_text": token.head.text,
            }
            for token in doc
        ],
        "noun_phrases": [
            {
                "text": chunk.text,
                "start_token": chunk.start,
                "end_token_exclusive": chunk.end,
                "start_char": chunk.start_char,
                "end_char_exclusive": chunk.end_char,
            }
            for chunk in doc.noun_chunks
        ],
        "entities": [
            {
                "text": entity.text,
                "label": entity.label_,
                "start_token": entity.start,
                "end_token_exclusive": entity.end,
                "start_char": entity.start_char,
                "end_char_exclusive": entity.end_char,
            }
            for entity in doc.ents
        ],
    }


def print_summary(report: dict, output_path: Path) -> None:
    print(f"Python {report['python_version']} | spaCy {report['spacy_version']} | "
          f"{report['model_name']} {report['model_version']}")
    print(f"Model loaded in {report['model_loading_ms']:.2f} ms")
    for number, result in enumerate(report["questions"], 1):
        print(f"\n{number}. {result['question']}")
        print(f"   Over {report['repetitions_per_question']} runs "
              f"mean {result['mean_processing_ms']:.2f} ms | "
              f"median {result['median_processing_ms']:.2f} ms")
        phrases = ", ".join(chunk["text"] for chunk in result["noun_phrases"]) or "(none)"
        print(f"   Noun phrases  {phrases}")
        entities = ", ".join(f"{entity['text']} [{entity['label']}]" for entity in result["entities"])
        print(f"   Entities  {entities or '(none)'}")
        print("   Dependencies (token → head)")
        for token in result["tokens"]:
            print(f"     {token['text']} [{token['index']}] "
                  f"—{token['dependency']}→ {token['head_text']} [{token['head_index']}]")
    print(f"\nAcross all {report['timed_passes']} runs "
          f"mean {report['mean_processing_ms']:.2f} ms | "
          f"Median {report['median_processing_ms']:.2f} ms | "
          f"Slowest {report['max_processing_ms']:.2f} ms")
    print(f"Under {report['target_processing_ms']} ms for every run  "
          f"{'yes' if report['all_questions_under_target'] else 'no'}")
    print(f"Saved results to {output_path}")


def main() -> int:
    try:
        import spacy
    except ModuleNotFoundError as error:
        if error.name != "spacy":
            raise
        print("Install spaCy in the existing virtual environment. See the experiment README.", file=sys.stderr)
        return 1

    questions = json.loads((DIRECTORY / "fixtures" / "research_questions.json").read_text(encoding="utf-8"))
    started_at = datetime.now(timezone.utc)
    started = perf_counter()
    try:
        nlp = spacy.load(MODEL)
    except OSError as error:
        print(f"Could not load {MODEL}. See the experiment README for setup.\n{error}", file=sys.stderr)
        return 1
    model_loading_ms = (perf_counter() - started) * 1000

    nlp(WARMUP_TEXT)
    results = []
    for question in questions:
        question_timings = []
        for _ in range(REPETITIONS):
            started = perf_counter()
            doc = nlp(question)
            question_timings.append((perf_counter() - started) * 1000)
        results.append({
            **describe_question(doc),
            "processing_times_ms": question_timings,
            "mean_processing_ms": mean(question_timings),
            "median_processing_ms": median(question_timings),
        })

    timings = [duration for result in results for duration in result["processing_times_ms"]]
    slowest = max(timings)
    report = {
        "started_at_utc": started_at.isoformat(),
        "python_version": python_version(),
        "spacy_version": spacy.__version__,
        "model_name": MODEL,
        "model_version": nlp.meta["version"],
        "model_loading_ms": model_loading_ms,
        "warmup_count": 1,
        "repetitions_per_question": REPETITIONS,
        "timed_passes": len(timings),
        "mean_processing_ms": mean(timings),
        "median_processing_ms": median(timings),
        "max_processing_ms": slowest,
        "target_processing_ms": TARGET_MS,
        "all_questions_under_target": slowest < TARGET_MS,
        "questions": results,
    }
    results_dir = DIRECTORY / "results"
    results_dir.mkdir(exist_ok=True)
    timestamp = started_at.strftime("%Y%m%dT%H%M%S.%fZ")
    output_path = results_dir / f"nlp_exploration_{timestamp}.json"
    with output_path.open("x", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.write("\n")
    print_summary(report, output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
