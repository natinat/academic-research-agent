"""Supplement spaCy noun chunks with conservative linguistic rules."""

import re
from dataclasses import dataclass, replace

from spacy.tokens import Doc

NOMINAL_POS = {"NOUN", "PROPN"}
PRENOMINAL_DEPENDENCIES = {"amod", "compound", "flat", "nmod", "nummod", "poss", "det"}
VERBAL_DEPENDENCIES = {"aux", "auxpass", "dobj", "obj", "nsubj", "nsubjpass"}
POSSESSIVE_MARKERS = {"'s", "’s", "'", "’"}
NUMBER = r"\d+(?:[.,]\d+)?"
QUANTITY = re.compile(
    rf"(?<![\w.])(?:(?P<age>aged|ages?)\s+)?"
    rf"(?:(?P<context>at least|at most|up to|older than|younger than|after|before|within|during|for|over|under)\s+)?"
    rf"(?P<value>between\s+{NUMBER}\s+and\s+{NUMBER}|(?:from\s+|[<>]=?\s*|[≤≥]\s*)?{NUMBER}"
    rf"(?:\s*[-–—]\s*{NUMBER}|\s+to\s+{NUMBER}|\+)?)"
    rf"(?P<unit>[-\s]*(?:years?|months?|weeks?|days?|hours?|minutes?|seconds?|mg|kg|g|mL|L|%))?"
    rf"(?P<old>[-\s]+old|\s+of\s+age)?(?:\s+(?:or|and)\s+(?:older|younger|over|under|up))?(?!\w|[.,]\d)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RelatedSpan:
    role: str
    start_char: int
    end_char_exclusive: int
    rule: str
    qualifies: tuple[int, int] | None = None


@dataclass(frozen=True)
class Concept:
    start_token: int
    end_token_exclusive: int
    head_token: int
    rules: tuple[str, ...]
    related: tuple[RelatedSpan, ...] = ()


@dataclass(frozen=True)
class Ambiguity:
    rule: str
    start_char: int
    end_char_exclusive: int
    reason: str


def r1_native_chunks(doc: Doc) -> list[Concept]:
    return [Concept(chunk.start, chunk.end, chunk.root.i, ("R1",)) for chunk in doc.noun_chunks]


def _span(doc: Doc, concept: Concept):
    return doc[concept.start_token:concept.end_token_exclusive]


def _concept_order(concept: Concept) -> tuple[int, int]:
    return concept.start_token, concept.end_token_exclusive


def _extend_with_clause(doc, concept, clause, absorbed):
    related = (*concept.related, RelatedSpan("completing_clause", clause.start_char, clause.end_char, "R3"))
    for other in absorbed:
        source = _span(doc, other)
        related += (RelatedSpan("clause_component", source.start_char, source.end_char, "R3"), *other.related)
    rules = {"R3", *concept.rules, *(rule for other in absorbed for rule in other.rules)}
    return replace(
        concept, end_token_exclusive=clause.end, rules=tuple(sorted(rules)), related=related,
    )


def r2_recover_omitted_nouns(doc: Doc, concepts: list[Concept]) -> tuple[list[Concept], list[Ambiguity]]:
    recovered, unresolved = [], []
    for concept in concepts:
        if doc[concept.head_token].pos_ == "PRON":
            source = _span(doc, concept)
            unresolved.append(Ambiguity("R2", source.start_char, source.end_char, "Pronoun has no resolved referent."))
        else:
            recovered.append(concept)

    covered = {index for concept in recovered for index in range(*_concept_order(concept))}
    quantity_units = [match.span("unit") for match in QUANTITY.finditer(doc.text) if match["unit"]]
    for noun in reversed(doc):
        if noun.pos_ not in NOMINAL_POS or noun.i in covered:
            continue
        if any(start <= noun.idx < end for start, end in quantity_units):
            continue
        start = noun.i
        while start > noun.sent.start:
            modifier = doc[start - 1]
            if modifier.dep_ not in PRENOMINAL_DEPENDENCIES or not start <= modifier.head.i <= noun.i:
                break
            start -= 1
        if any(child.dep_ in VERBAL_DEPENDENCIES for child in noun.children):
            adjacent = next((concept for concept in recovered
                             if concept.end_token_exclusive == noun.i
                             and doc[concept.head_token].head == noun), None)
            source = doc[adjacent.start_token if adjacent else start:noun.i + 1]
            unresolved.append(Ambiguity(
                "R2", source.start_char, source.end_char, "Noun POS conflicts with verb-like dependents.",
            ))
            continue
        if any(start <= index < noun.i for index in covered):
            source = doc[start:noun.i + 1]
            unresolved.append(Ambiguity(
                "R2", source.start_char, source.end_char, "Recovered phrase would overlap an existing candidate.",
            ))
            continue
        recovered.append(Concept(start, noun.i + 1, noun.i, ("R2",)))
        covered.update(range(start, noun.i + 1))
    return sorted(recovered, key=_concept_order), unresolved


def r3_extend_clauses(doc: Doc, concepts: list[Concept]) -> tuple[list[Concept], list[Ambiguity]]:
    extended = list(concepts)
    unresolved = []
    for concept in concepts:
        if concept not in extended:
            continue
        head = doc[concept.head_token]
        clauses = [
            child for child in head.children
            if child.pos_ == "VERB" and (
                child.dep_ in {"relcl", "acl:relcl"}
                or (child.dep_ in {"acl", "xcomp"} and any(token.tag_ == "TO" for token in child.children))
            )
        ]
        if not clauses:
            continue
        start, end = clauses[0].left_edge.i, clauses[0].right_edge.i + 1
        while end > start and doc[end - 1].is_punct:
            end -= 1
        source = doc[start:end]
        overlapping = [other for other in extended if other != concept
                       and other.start_token < end and start < other.end_token_exclusive]
        absorbed = [other for other in overlapping if start <= other.start_token
                    and other.end_token_exclusive <= end]
        contiguous = {token.i for token in clauses[0].subtree if token.i < end} == set(range(start, end))
        conflicting_objects = sum(child.dep_ in {"dobj", "obj"} for child in clauses[0].children) > 1
        if (len(clauses) != 1 or start != concept.end_token_exclusive or not contiguous
                or conflicting_objects or any(token.text in {",", ";", ":", "—"} for token in source)
                or overlapping != absorbed):
            unresolved.extend(
                Ambiguity("R3", doc[clause.left_edge.i:clause.right_edge.i + 1].start_char,
                          doc[clause.left_edge.i:clause.right_edge.i + 1].end_char,
                          "Clause boundary or scope is unclear.")
                for clause in clauses
            )
            continue
        extended = [other for other in extended if other != concept and other not in absorbed]
        extended.append(_extend_with_clause(doc, concept, source, absorbed))
    return sorted(extended, key=_concept_order), unresolved


def r4_separate_possessors(doc: Doc, concepts: list[Concept]) -> tuple[list[Concept], list[Ambiguity]]:
    separated, unresolved = [], []
    for concept in concepts:
        head = doc[concept.head_token]
        possessors = [token for token in head.children if token.dep_ in {"poss", "nmod:poss"}]
        if not possessors:
            for token in doc[concept.start_token:head.i]:
                if (token.text in POSSESSIVE_MARKERS and token.i > concept.start_token
                        and doc[token.i - 1].pos_ in NOMINAL_POS and not doc[token.i - 1].whitespace_):
                    unresolved.append(Ambiguity(
                        "R4", doc[token.i - 1].idx, token.idx + len(token), "Possessive marker lacks a matching dependency.",
                    ))
            separated.append(concept)
            continue

        possessor = possessors[0]
        left, right = possessor.left_edge.i, possessor.right_edge.i + 1
        detached_marker = (
            0 < right < head.i and doc[right].text in POSSESSIVE_MARKERS and not doc[right - 1].whitespace_
        )
        if (len(possessors) != 1 or left != concept.start_token or not left < right <= head.i or detached_marker
                or {token.i for token in possessor.subtree} != set(range(left, right))):
            source = _span(doc, concept)
            unresolved.append(Ambiguity("R4", source.start_char, source.end_char, "Possessor boundary is unclear."))
            separated.append(concept)
            continue

        modifier_end = right
        if doc[right - 1].text in POSSESSIVE_MARKERS:
            modifier_end -= 1
        modifier = doc[left:modifier_end]
        related = concept.related + (RelatedSpan("possessor", modifier.start_char, modifier.end_char, "R4"),)
        if modifier_end != right:
            marker = doc[modifier_end:right]
            related += (RelatedSpan("possessive_marker", marker.start_char, marker.end_char, "R4"),)
        separated.append(replace(
            concept, start_token=right, rules=(*concept.rules, "R4"), related=related,
        ))
    return separated, unresolved


def r5_preserve_numerical_constraints(doc: Doc, concepts: list[Concept]) -> tuple[list[Concept], list[Ambiguity]]:
    constrained = list(concepts)
    unresolved = []
    targets = []
    for index, concept in enumerate(concepts):
        source = _span(doc, concept)
        if doc[concept.head_token].pos_ in NOMINAL_POS:
            targets.append((index, source))
        for related in concept.related:
            if related.role in {"clause_component", "possessor"}:
                span = doc.char_span(related.start_char, related.end_char_exclusive)
                if span is not None and span.root.pos_ in NOMINAL_POS:
                    targets.append((index, span))
    for match in QUANTITY.finditer(doc.text):
        age = bool(match["age"] or match["old"] or (match["context"] or "").lower() in {"older than", "younger than"})
        start, end = match.span()
        start_value, end_value = match.span("value")
        role = "age_constraint" if age else "numerical_constraint"
        candidates = [(index, source) for index, source in targets
                      if source.start_char <= start_value < end_value <= source.end_char]
        if age:
            adjacent = [(index, source) for index, source in targets
                        if source.end_char <= start and doc.text[source.end_char:start].isspace()]
            if adjacent:
                candidates = adjacent
        if not candidates:
            numeric = doc.char_span(start_value, end_value, alignment_mode="expand")
            heads = {token.head.i for token in numeric or ()
                     if token.dep_ in {"nummod", "quantmod", "npadvmod"}}
            candidates = [(index, source) for index, source in targets if source.root.i in heads]
        # If both an expanded concept and a nested component match, preserve the
        # narrower target so the constraint stays associated with the right noun.
        candidates = [(index, source) for index, source in candidates
                      if not any(other_index == index and source.start <= other.start
                                 and other.end <= source.end and len(other) < len(source)
                                 for other_index, other in candidates)]
        if len(candidates) != 1:
            unresolved.append(Ambiguity("R5", start, end, "Numerical expression has no unambiguous concept attachment."))
            continue
        index, source = candidates[0]
        target = constrained[index]
        rules = target.rules if "R5" in target.rules else (*target.rules, "R5")
        attachment = RelatedSpan(role, start, end, "R5", (source.start_char, source.end_char))
        constrained[index] = replace(
            target, rules=rules, related=(*target.related, attachment),
        )
    return constrained, unresolved


def extract_concepts(doc: Doc) -> tuple[dict[str, list[Concept]], list[Ambiguity]]:
    stages = {"R1": r1_native_chunks(doc)}
    unresolved = []
    concepts = stages["R1"]
    for label, rule in (
        ("R2", r2_recover_omitted_nouns),
        ("R3", r3_extend_clauses),
        ("R4", r4_separate_possessors),
        ("R5", r5_preserve_numerical_constraints),
    ):
        concepts, issues = rule(doc, concepts)
        stages[label] = concepts
        unresolved.extend(issues)
    return stages, unresolved
