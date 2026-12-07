"""Prepare reproducible, disjoint OpenScholar splits for the parser pilot."""

import argparse
import csv
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

import spacy

from ..explore_nlp import MODEL
from .assess_openscholar import (
    CONTACT_OR_LINK, CONTEXT_POINTER, EDITING_REQUEST, QUESTION_OPENING, REVISION,
    SEED, SOURCE_FIELDS, SOURCE_SHA256, WORD, canonical_query,
)

DIRECTORY = Path(__file__).resolve().parent
TRAINING_QUOTAS = {
    "Computer science and engineering": 200,
    "Medicine and health": 200,
    "Psychology and social sciences": 150,
    "Natural sciences": 150,
    "Economics and business": 100,
    "Education and humanities": 100,
    "Other disciplines": 100,
}
DOMAIN_SUBJECTS = {
    "Computer science and engineering": (
        "computer science", "information science", "robotics", "computational linguistics", "engineering",
        "architecture", "energy policy", "transportation studies", "technology studies", "control theory",
        "biomedical informatics", "nanotechnology",
    ),
    "Medicine and health": (
        "medicine", "immunology", "physiology", "nutrition science", "toxicology", "nutrition", "gerontology",
        "pharmacognosy", "sports science", "occupational health",
    ),
    "Psychology and social sciences": (
        "psychology", "social sciences", "urban studies", "communications", "organizational behavior",
        "sociology", "political science",
    ),
    "Natural sciences": (
        "biology", "neuroscience", "plant science", "physics", "chemistry", "earth sciences",
        "environmental science", "agriculture", "food science", "marine science",
    ),
    "Economics and business": (
        "business", "finance", "marketing", "tourism studies", "economics", "tourism and hospitality management",
    ),
    "Education and humanities": ("education", "applied linguistics", "literature", "arts", "theology", "digital humanities"),
    "Other disciplines": (
        "math", "research methodology", "research methods", "philosophy of science", "science policy",
        "research ethics", "science and technology studies", "bioethics", "biostatistics", "law", "international law",
    ),
}
SUBJECT_TO_DOMAIN = {subject: domain for domain, subjects in DOMAIN_SUBJECTS.items() for subject in subjects}
SPLIT_SIZES = {"training": 1000, "validation": 100, "test": 100}
INTENTS = {"Literature Understanding", "Paper Finding"}
FEATURE_TARGETS = {
    "multiword_nominal": 0.60, "nominal_compound": 0.40, "possessive": 0.09, "numerical": 0.12,
    "age": 0.03, "coordination": 0.24, "comparative": 0.15, "infinitive": 0.15, "gerund": 0.20,
    "prepositional": 0.65, "temporal": 0.10, "geographic": 0.10,
}
CSV_FIELDS = ("question_id", "research_question", "original_subject_label", "academic_domain",
              "query_intent", "source_row_id", "dataset_split")
INCOMPLETE_ENDING = re.compile(r"\b(?:and|or|the|between|such as|e\.g\.|i\.e\.)\s*\?$", re.IGNORECASE)
EXTERNAL_CONTEXT = re.compile(
    r"\b(?:the (?:above|below|attached|previous)\b|(?:this|that) (?:study|table|figure|file|dataset|code|variable)\b|"
    r"ibid\b|as (?:noted|shown) above\b|given (?:this|the above)\b)",
    re.IGNORECASE,
)
OFF_TASK = re.compile(
    r"^(?:(?:can|could|would|will) (?:you|anyone)\s+(?:please\s+)?|(?:please\s+)?)"
    r"(?:write|draft|rewrite|proofread|translate|debug|summari[sz]e|generate (?:code|an? image)|"
    r"help me with my (?:homework|assignment)|recommend (?:a|some) (?:restaurant|hotel))\b",
    re.IGNORECASE,
)
PERSONAL_ADVICE = re.compile(
    r"^how (?:can|should) (?:I|(?:an? )?individual|someone) (?:choose|decide|manage|deal)\b",
    re.IGNORECASE,
)
AGE_CUE = re.compile(r"\b(?:aged|age group|years? old|year-old|years? of age)\b", re.IGNORECASE)
COMPARISON_CUE = re.compile(r"\b(?:compar\w+|versus|vs\.?|differences?|than|in contrast)\b", re.IGNORECASE)
TEMPORAL_CUE = re.compile(
    r"\b(?:before|after|during|since|between (?:19|20)\d{2}|early|late|long[- ]term|short[- ]term|"
    r"(?:19|20)\d{2}|past \w+ (?:years?|months?))\b",
    re.IGNORECASE,
)
TEMPLATE_OPENING = re.compile(
    r"^(?:what (?:are|is) (?:the )?(?:effects?|impact|relationship|differences?|"
    r"role|benefits?|challenges?|best|most)|(?:are|is) there (?:any )?(?:studies|research|papers|evidence)|"
    r"(?:can|could|would) you (?:please )?(?:find|recommend|suggest|explain)|\w+ \w+)",
    re.IGNORECASE,
)
YEAR_ENTITY = re.compile(r"\b(?:year|month|week|day|since|during|spring|summer|autumn|winter)", re.IGNORECASE)


@dataclass(frozen=True)
class Question:
    row_id: int
    text: str
    subject: str
    domain: str
    intent: str


@dataclass(frozen=True)
class Candidate:
    question: Question
    features: frozenset[str]
    template: str


@dataclass(frozen=True)
class Signature:
    normalized: str
    token_text: str
    content: frozenset[str]


def signature(text: str, stop_words: set[str]) -> Signature:
    normalized = canonical_query(text)
    words = WORD.findall(normalized)
    content = frozenset(word for word in words if word not in stop_words or word.isdecimal())
    return Signature(normalized, " ".join(words), content or frozenset(words))


def near_duplicate(left: Signature, right: Signature) -> bool:
    if left.token_text == right.token_text:
        return True
    shared = len(left.content & right.content)
    if shared < 2:
        return False
    similarity = shared / (len(left.content) + len(right.content) - shared)
    if similarity >= 0.84 and shared >= 4:
        return True
    if similarity < 0.55:
        return False
    lengths = len(left.token_text), len(right.token_text)
    if 2 * min(lengths) / sum(lengths) < 0.88:
        return False
    # Check both directions because the longest-block tie break can be order-dependent.
    return max(SequenceMatcher(None, a, b, autojunk=False).ratio()
               for a, b in ((left.token_text, right.token_text), (right.token_text, left.token_text))) >= 0.88


class NeighbourIndex:
    def __init__(self) -> None:
        self.signatures = []
        self.by_word = defaultdict(set)

    def add(self, candidate: Signature) -> None:
        index = len(self.signatures)
        self.signatures.append(candidate)
        for word in candidate.content:
            self.by_word[word].add(index)

    def matches(self, candidate: Signature) -> bool:
        neighbours = set().union(*(self.by_word.get(word, ()) for word in candidate.content))
        return any(near_duplicate(candidate, self.signatures[index]) for index in neighbours)


def load_benchmark() -> list[str]:
    fixtures = DIRECTORY.parent / "fixtures"
    development = json.loads((fixtures / "research_questions.json").read_text(encoding="utf-8"))
    generalisation = json.loads((fixtures / "generalisation_questions.json").read_text(encoding="utf-8"))
    return development + [item["research_question"] for item in generalisation]


def eligibility_issue(row: dict) -> str | None:
    text = row["query"]
    if (text != text.strip() or "\n" in text or "\r" in text or not text.endswith("?")
            or not QUESTION_OPENING.match(text) or not 7 <= len(WORD.findall(text)) <= 80):
        return "outside_standalone_question_form"
    if EDITING_REQUEST.match(text) or OFF_TASK.match(text) or PERSONAL_ADVICE.match(text):
        return "editing_or_non_research_cue"
    if CONTEXT_POINTER.search(text) or EXTERNAL_CONTEXT.search(text) or CONTACT_OR_LINK.search(text):
        return "context_or_reference_cue"
    if (INCOMPLETE_ENDING.search(text) or text.endswith(("...?", "…?"))
            or any(text.count(left) != text.count(right) for left, right in ("()", "[]", "{}"))):
        return "incomplete_or_unbalanced"
    if text.count("?") != 1:
        return "multiple_question_marks"
    if row["Query Intents"] not in INTENTS:
        return "intent_outside_sampling_scope"
    if row["Subject"] not in SUBJECT_TO_DOMAIN:
        return "subject_outside_domain_mapping"
    return None


def eligible_questions(rows: list[dict], benchmark: list[str], stop_words: set[str]) -> tuple[list[Question], Counter, int]:
    benchmark_index = NeighbourIndex()
    benchmark_exact = set(benchmark)
    benchmark_normalized = {canonical_query(text) for text in benchmark}
    for text in benchmark:
        benchmark_index.add(signature(text, stop_words))

    excluded = Counter()
    screened = []
    for row_id, row in enumerate(rows, 1):
        issue = eligibility_issue(row)
        if issue:
            excluded[issue] += 1
        else:
            subject = row["Subject"]
            screened.append(Question(row_id, row["query"], subject, SUBJECT_TO_DOMAIN[subject], row["Query Intents"]))
    random.Random(SEED).shuffle(screened)

    corpus_index = NeighbourIndex()
    seen_exact, seen_normalized = set(), set()
    kept = []
    for question in screened:
        key = signature(question.text, stop_words)
        if question.text in benchmark_exact:
            excluded["benchmark_exact"] += 1
        elif key.normalized in benchmark_normalized:
            excluded["benchmark_normalized"] += 1
        elif benchmark_index.matches(key):
            excluded["benchmark_near_duplicate"] += 1
        elif question.text in seen_exact:
            excluded["corpus_exact_duplicate"] += 1
        elif key.normalized in seen_normalized:
            excluded["corpus_normalized_duplicate"] += 1
        elif corpus_index.matches(key):
            excluded["corpus_near_duplicate"] += 1
        else:
            kept.append(question)
            corpus_index.add(key)
        seen_exact.add(question.text)
        seen_normalized.add(key.normalized)
    return kept, excluded, len(screened)


def classify_structure(doc, question: Question) -> Candidate:
    flags = {
        "multiword_nominal": any(len(span) >= 2 for span in doc.noun_chunks),
        "nominal_compound": any(token.dep_ == "compound" and token.head.pos_ in {"NOUN", "PROPN"} for token in doc),
        "possessive": any(token.dep_ == "poss" or token.tag_ in {"POS", "PRP$"} for token in doc),
        "numerical": any(token.like_num for token in doc),
        "age": bool(AGE_CUE.search(doc.text)),
        "coordination": any(token.dep_ == "conj" for token in doc),
        "comparative": bool(COMPARISON_CUE.search(doc.text)) or any(token.tag_ in {"JJR", "RBR"} for token in doc),
        "infinitive": any(token.tag_ == "TO" and token.head.pos_ == "VERB" for token in doc),
        "gerund": any(token.tag_ == "VBG" for token in doc),
        "prepositional": any(token.dep_ == "prep" for token in doc),
        "temporal": bool(TEMPORAL_CUE.search(doc.text))
        or any(entity.label_ == "DATE" and YEAR_ENTITY.search(entity.text) for entity in doc.ents),
        "geographic": any(entity.label_ in {"GPE", "LOC"} for entity in doc.ents),
    }
    opening = TEMPLATE_OPENING.match(doc.text)
    root = next(token for token in doc if token.dep_ == "ROOT")
    template = f"{opening[0].lower() if opening else doc[0].lower_} | {root.lemma_.lower()}"
    return Candidate(question, frozenset(feature for feature, found in flags.items() if found), template)


def choose_splits(candidates: list[Candidate]) -> dict[str, list[Candidate]]:
    # Reserve one numerical age example for each split before filling domain slots.
    # This applies the same coverage rule to all splits without inspecting test text.
    age_examples = [candidate for candidate in candidates if {"age", "numerical"} <= candidate.features]
    if len(age_examples) < len(SPLIT_SIZES):
        raise ValueError("Too few numerical age examples to cover all three splits.")
    reserved = dict(zip(SPLIT_SIZES, age_examples[:len(SPLIT_SIZES)], strict=True))
    pools = defaultdict(list)
    for candidate in candidates:
        pools[candidate.question.domain].append(candidate)
    chosen = {split: [] for split in SPLIT_SIZES}
    for domain, training in TRAINING_QUOTAS.items():
        quotas = {"training": training, "validation": training // 10, "test": training // 10}
        pool = pools[domain]
        if len(pool) < sum(quotas.values()):
            raise ValueError(f"{domain} has {len(pool)} eligible rows for {sum(quotas.values())} slots.")
        features = defaultdict(Counter)
        subjects = defaultdict(Counter)
        intents = defaultdict(Counter)
        templates = Counter()
        targets = {split: {key: math.ceil(share * size) for key, share in FEATURE_TARGETS.items()}
                   for split, size in quotas.items()}
        cap = max(3, math.ceil(sum(quotas.values()) * 0.15))
        prefilled = set()

        def place(split: str, item: Candidate) -> None:
            chosen[split].append(item)
            features[split].update(item.features)
            subjects[split][item.question.subject] += 1
            intents[split][item.question.intent] += 1
            templates[item.template] += 1

        for split, item in reserved.items():
            if item.question.domain == domain:
                pool.remove(item)
                place(split, item)
                prefilled.add(split)
        for _ in range(quotas["validation"]):
            for split in ("validation", "test") + ("training",) * 10:
                if split in prefilled:
                    prefilled.remove(split)
                    continue
                missing = {key for key, target in targets[split].items() if features[split][key] < target}
                missing_papers = intents[split]["Paper Finding"] < math.ceil(quotas[split] * 0.15)

                def priority(candidate: Candidate) -> tuple:
                    spread = candidate.features & missing
                    return (
                        templates[candidate.template] < cap,
                        sum(2 if name in {"age", "possessive", "geographic", "temporal"} else 1 for name in spread),
                        missing_papers and candidate.question.intent == "Paper Finding",
                        -templates[candidate.template],
                        -subjects[split][candidate.question.subject],
                    )

                position, item = max(enumerate(pool), key=lambda pair: priority(pair[1]))
                if templates[item.template] >= cap:
                    raise ValueError(f"{domain} could not meet quota under the template cap of {cap}.")
                pool.pop(position)
                place(split, item)
    for split, items in chosen.items():
        missing_cues = FEATURE_TARGETS.keys() - set().union(*(item.features for item in items))
        if missing_cues:
            raise ValueError(f"{split} is missing linguistic coverage for {sorted(missing_cues)}.")
        items.sort(key=lambda item: item.question.row_id)
    return chosen


def verify_splits(splits: dict[str, list[Candidate]], benchmark: list[str], stop_words: set[str]) -> dict:
    collections = {split: [item.question.text for item in items] for split, items in splits.items()}
    collections["benchmark"] = benchmark
    keys = {group: [signature(text, stop_words) for text in texts] for group, texts in collections.items()}
    row_ids = [item.question.row_id for group in splits.values() for item in group]
    if len(set(row_ids)) != len(row_ids):
        raise ValueError("A source row was assigned more than once.")
    checks = {}
    for left, right in combinations(collections, 2):
        exact = len(set(collections[left]) & set(collections[right]))
        normalized = len({key.normalized for key in keys[left]} & {key.normalized for key in keys[right]})
        near = sum(a.normalized != b.normalized and near_duplicate(a, b) for a in keys[left] for b in keys[right])
        checks[f"{left}_vs_{right}"] = {"exact": exact, "normalized": normalized, "near": near}
    for split, expected in SPLIT_SIZES.items():
        if len(keys[split]) != expected:
            raise ValueError(f"{split} must contain {expected} questions.")
        exact = len(collections[split]) - len(set(collections[split]))
        normalized = len(keys[split]) - len({key.normalized for key in keys[split]})
        near = sum(a.normalized != b.normalized and near_duplicate(a, b) for a, b in combinations(keys[split], 2))
        checks[f"within_{split}"] = {"exact": exact, "normalized": normalized, "near": near}
    if any(count for check in checks.values() for count in check.values()):
        raise ValueError(f"Dataset isolation check failed. {checks}")
    return checks


def describe_split(items: list[Candidate]) -> dict:
    return {
        "rows": len(items),
        "academic_domains": dict(Counter(item.question.domain for item in items)),
        "original_subject_labels": dict(Counter(item.question.subject for item in items).most_common()),
        "query_intents": dict(Counter(item.question.intent for item in items)),
        "linguistic_cues": {feature: sum(feature in item.features for item in items) for feature in FEATURE_TARGETS},
        "most_common_templates": dict(Counter(item.template for item in items).most_common(10)),
    }


def write_splits(output: Path, splits: dict[str, list[Candidate]], summary: dict) -> None:
    directory = output / "datasets"
    directory.mkdir(parents=True, exist_ok=False)
    split_checksums = {}
    for split, items in splits.items():
        path = directory / f"{split}_questions.csv"
        with path.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for item in items:
                question = item.question
                writer.writerow(dict(zip(CSV_FIELDS, (
                    f"OSQ-{question.row_id:05d}", question.text, question.subject, question.domain,
                    question.intent, question.row_id, split,
                ), strict=True)))
        split_checksums[split] = hashlib.sha256(path.read_bytes()).hexdigest()
    with (output / "dataset_summary.json").open("x", encoding="utf-8") as file:
        json.dump({**summary, "split_csv_sha256": split_checksums}, file, ensure_ascii=False, indent=2)
        file.write("\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Local queries.jsonl from the pinned OpenScholar revision.")
    parser.add_argument("--output-dir", type=Path, default=DIRECTORY)
    args = parser.parse_args(argv)
    source = args.source.read_bytes()
    checksum = hashlib.sha256(source).hexdigest()
    if checksum != SOURCE_SHA256:
        parser.error(f"Source SHA-256 {checksum} differs from the pinned revision.")
    rows = [json.loads(line) for line in source.splitlines()]
    if not rows or any(set(row) != set(SOURCE_FIELDS) or any(not isinstance(value, str) for value in row.values())
                       for row in rows):
        parser.error("Expected the three OpenScholar string fields on every row.")
    benchmark = load_benchmark()
    nlp = spacy.load(MODEL)
    eligible, exclusions, screened_count = eligible_questions(rows, benchmark, nlp.Defaults.stop_words)
    candidates = [classify_structure(doc, question)
                  for doc, question in zip(nlp.pipe(question.text for question in eligible), eligible, strict=True)]
    splits = choose_splits(candidates)
    checks = verify_splits(splits, benchmark, nlp.Defaults.stop_words)
    summary = {
        "source": "allenai/openscilm_queries",
        "source_revision": REVISION,
        "source_sha256": checksum,
        "source_licence": "CC-BY-4.0",
        "random_seed": SEED,
        "spacy_version": spacy.__version__,
        "model": MODEL,
        "model_version": nlp.meta["version"],
        "original_rows": len(rows),
        "quality_screened_rows_before_deduplication": screened_count,
        "eligible_rows": len(eligible),
        "eligible_by_domain": dict(Counter(question.domain for question in eligible)),
        "eligible_by_intent": dict(Counter(question.intent for question in eligible)),
        "exclusion_counts": dict(sorted(exclusions.items())),
        "eligible_rows_not_selected": len(eligible) - sum(SPLIT_SIZES.values()),
        "reference_benchmark_rows": len(benchmark),
        "training_domain_quotas": TRAINING_QUOTAS,
        "domain_subject_mapping": DOMAIN_SUBJECTS,
        "splits": {split: describe_split(items) for split, items in splits.items()},
        "duplicate_checks": checks,
    }
    write_splits(args.output_dir, splits, summary)
    print(json.dumps({key: summary[key] for key in ("eligible_rows", "eligible_by_domain", "exclusion_counts")}, indent=2))
    print(f"Saved datasets and summary to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
