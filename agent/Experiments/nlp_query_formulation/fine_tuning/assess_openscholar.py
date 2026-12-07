"""Audit the pinned OpenScholar corpus and reproduce the research-question sample."""

import argparse
import csv
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

REVISION = "8e83d7e833d7e8c205d40faecd8a9e7942d84aa8"
SOURCE_SHA256 = "2b93c428b70fdde1f538bf2ecb57275fd00ae5855e43f5015c3d04ba21b3a798"
SEED = 20261205
SUBJECTS_BY_STRATUM = {
    "Computing and information": ("computer science", "information science", "robotics", "computational linguistics"),
    "Engineering and built environment": ("engineering", "architecture", "energy policy", "transportation studies",
                                          "technology studies"),
    "Health and clinical sciences": ("medicine", "immunology", "physiology", "nutrition science", "toxicology"),
    "Life sciences": ("biology", "neuroscience", "plant science"),
    "Physical and mathematical sciences": ("physics", "math", "chemistry", "earth sciences"),
    "Environment, agriculture and food": ("environmental science", "agriculture", "food science", "nutrition"),
    "Social sciences and education": ("psychology", "social sciences", "urban studies", "education",
                                      "applied linguistics", "communications"),
    "Business and economics": ("business", "finance", "marketing", "tourism studies"),
    "Arts and humanities": ("literature", "arts", "theology", "digital humanities"),
    "Research methods and science studies": ("research methodology", "research methods", "philosophy of science",
                                            "science policy", "research ethics", "science and technology studies"),
}
INTENT_QUOTAS = {"Paper Finding": 1, "Literature Understanding": 4}
REVIEW_EXCLUSIONS = {
    1936: "Resistance could refer to several different material properties.",
    2168: "Requests generic worked examples without a specific research question.",
    8043: "Near-overlap with row 29353 on changes in gene expression after allergen challenge.",
    14617: "Asks about a particular software tool for an unspecified workflow.",
    40763: "The issue being investigated is unclear.",
    44926: "Near-duplicate of row 14994.",
    48077: "Two independent questions are joined without a clear boundary.",
    49637: "Administrative grant application question.",
    51293: "The object being delivered is unspecified.",
    52633: "Very broad trend inventory spanning eight unrelated topics.",
}
CSV_FIELDS = ("question_id", "research_question", "academic_discipline", "query_intent", "original_dataset_id")
SOURCE_FIELDS = ("query", "Subject", "Query Intents")

WORD = re.compile(r"\b\w+\b")
QUESTION_OPENING = re.compile(
    r"^(?:what|which|who|whom|whose|when|where|why|how|is|are|was|were|can|could|"
    r"do|does|did|have|has|had|will|would|should|may|might)\b",
    re.IGNORECASE,
)
REQUEST_OPENING = re.compile(
    r"^(?:please\s+)?(?:find|search|list|provide|give|tell|show|explain|describe|compare|summari[sz]e|"
    r"write|draft|rewrite|rephrase|translate|proofread|edit|recommend|suggest|help|make|generate)\b",
    re.IGNORECASE,
)
EDITING_REQUEST = re.compile(
    r"^(?:(?:can|could|would) you\s+|please\s+)*"
    r"(?:rewrite|rephrase|translate|proofread|polish|paraphrase|"
    r"(?:write|draft)\s+(?:(?:me|an?|the)\s+)*(?:e-?mail|cover letter|résumé|resume|blog post)\b|"
    r"(?:fix|correct|check)\s+(?:the|my)\s+(?:grammar|spelling)\b)",
    re.IGNORECASE,
)
CONTEXT_POINTER = re.compile(
    r"\b(?:see attached|the attached|the above|the following (?:text|paragraph|document)|"
    r"this (?:paper|article|document|paragraph|file)|as follows)\b|\[(?:insert|placeholder)\b",
    re.IGNORECASE,
)
CONTACT_OR_LINK = re.compile(r"https?://|\b[^\s@]+@[^\s@]+\.[A-Za-z]{2,}\b", re.IGNORECASE)


def canonical_query(query: str) -> str:
    value = unicodedata.normalize("NFKC", query).casefold().translate(str.maketrans("’‘“”–—", "''\"\"--"))
    return " ".join(value.split()).rstrip("?.!").rstrip()


def query_form(query: str) -> str:
    if not query:
        return "blank"
    if QUESTION_OPENING.match(query) or query.endswith("?"):
        return "interrogative cue"
    if REQUEST_OPENING.match(query):
        return "request opening"
    return "other form"


def duplicate_stats(counts: Counter) -> dict:
    return {
        "distinct_queries": len(counts),
        "duplicate_groups": sum(count > 1 for count in counts.values()),
        "rows_beyond_first": sum(count - 1 for count in counts.values()),
    }


def describe_corpus(rows: list[dict]) -> dict:
    raw_counts, normalized_counts = Counter(), Counter()
    subjects, intents, forms, flags = Counter(), Counter(), Counter(), Counter()
    flag_examples = {}
    for row_id, row in enumerate(rows, 1):
        raw = row["query"]
        query = raw.strip()
        raw_counts[raw] += 1
        normalized_counts[canonical_query(raw)] += 1
        subjects[row["Subject"]] += 1
        intents[row["Query Intents"]] += 1
        forms[query_form(query)] += 1
        checks = {
            "blank": not query,
            "four_words_or_fewer_without_final_question_mark": bool(query)
            and len(WORD.findall(query)) <= 4 and not query.endswith("?"),
            "without_final_question_mark": bool(query) and not query.endswith("?"),
            "editing_or_non_research_writing_opening": bool(EDITING_REQUEST.match(query)),
            "context_pointer": bool(CONTEXT_POINTER.search(query)),
        }
        for flag, matches in checks.items():
            if matches:
                flags[flag] += 1
                examples = flag_examples.setdefault(flag, [])
                if len(examples) < 3:
                    examples.append(row_id)
    return {
        "rows": len(rows),
        "schema": dict.fromkeys(SOURCE_FIELDS, "string"),
        "academic_discipline_counts": dict(subjects.most_common()),
        "query_intent_counts": dict(intents.most_common()),
        "query_form_counts": dict(forms.most_common()),
        "quality_flag_counts": {flag: flags[flag] for flag in checks},
        "first_matching_row_numbers_by_flag": flag_examples,
        "duplicates_exact": duplicate_stats(raw_counts),
        "duplicates_normalized": duplicate_stats(normalized_counts),
    }


def eligible(row: dict) -> bool:
    query = row["query"]
    return (
        query == query.strip()
        and query.endswith("?")
        and 7 <= len(WORD.findall(query)) <= 80
        and "\n" not in query and "\r" not in query
        and bool(QUESTION_OPENING.match(query))
        and not EDITING_REQUEST.match(query)
        and not CONTEXT_POINTER.search(query)
        and not CONTACT_OR_LINK.search(query)
    )


def sample_questions(rows: list[dict]) -> list[tuple[str, int, dict]]:
    order = list(enumerate(rows, 1))
    random.Random(SEED).shuffle(order)
    seen = set()
    selection = []
    for stratum, subjects in SUBJECTS_BY_STRATUM.items():
        per_subject = Counter()
        for intent, quota in INTENT_QUOTAS.items():
            remaining = quota
            for row_id, row in order:
                subject = row["Subject"]
                if (row["Query Intents"] != intent or subject not in subjects or per_subject[subject] >= 2
                        or row_id in REVIEW_EXCLUSIONS or not eligible(row)):
                    continue
                key = canonical_query(row["query"])
                if key in seen:
                    continue
                seen.add(key)
                selection.append((stratum, row_id, row))
                per_subject[subject] += 1
                remaining -= 1
                if remaining == 0:
                    break
            if remaining:
                raise ValueError(f"{stratum} has too few eligible rows for {intent}.")
    return selection


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local queries.jsonl from the pinned Hugging Face revision.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    source = args.source.read_bytes()
    checksum = hashlib.sha256(source).hexdigest()
    if checksum != SOURCE_SHA256:
        parser.error(f"Source SHA-256 {checksum} does not match the pinned revision.")
    rows = [json.loads(line) for line in source.splitlines()]
    if not rows or any(set(row) != set(SOURCE_FIELDS) or any(not isinstance(value, str) for value in row.values())
                       for row in rows):
        parser.error("Expected the three OpenScholar string fields on every row.")
    stats = describe_corpus(rows)
    sample = sample_questions(rows)
    stats.update({
        "source_revision": REVISION,
        "source_bytes": len(source),
        "source_sha256": checksum,
        "random_seed": SEED,
        "sample_stratum_counts": dict(Counter(stratum for stratum, _, _ in sample)),
        "sample_subject_counts": dict(Counter(row["Subject"] for _, _, row in sample)),
        "sample_intent_counts": dict(Counter(row["Query Intents"] for _, _, row in sample)),
        "sample_review_exclusions": REVIEW_EXCLUSIONS,
    })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "openscholar_sample_50.csv").open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for _, row_id, row in sample:
            writer.writerow({
                "question_id": f"OSQ-{row_id:05d}",
                "research_question": row["query"],
                "academic_discipline": row["Subject"],
                "query_intent": row["Query Intents"],
                "original_dataset_id": "",
            })
    with (args.output_dir / "dataset_statistics.json").open("x", encoding="utf-8") as output:
        json.dump(stats, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
