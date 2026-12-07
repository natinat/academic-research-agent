"""Verify the supplementary rules with offline linguistic examples."""

import json

import pytest

spacy = pytest.importorskip("spacy")

from agent.Experiments.nlp_query_formulation import evaluate_concept_extraction as evaluator
from agent.Experiments.nlp_query_formulation.concept_extractor import (
    extract_concepts,
    r1_native_chunks,
    r2_recover_omitted_nouns,
    r3_extend_clauses,
    r4_separate_possessors,
    r5_preserve_numerical_constraints,
)


@pytest.fixture(scope="module")
def nlp():
    if not spacy.util.is_package(evaluator.MODEL):
        pytest.skip(f"Install {evaluator.MODEL} to run concept extraction tests.")
    return spacy.load(evaluator.MODEL)


def describe(doc, concepts):
    return [evaluator.describe_concept(doc, concept) for concept in concepts]


def test_r1_preserves_native_noun_chunks_and_offsets(nlp):
    doc = nlp("Can public libraries improve digital literacy?")
    native = describe(doc, r1_native_chunks(doc))
    assert [item["text"] for item in native] == [chunk.text for chunk in doc.noun_chunks]
    assert [item["text"] for item in native] == ["public libraries", "digital literacy"]
    assert all(item["rules"] == ["R1"] for item in native)
    assert all(doc.text[item["start_char"]:item["end_char_exclusive"]] == item["text"] for item in native)


def test_r2_recovers_adjacent_dependency_linked_modifiers(nlp):
    doc = spacy.tokens.Doc(
        nlp.vocab, words=["Urban", "gardening", "reduces", "stress", "."],
        spaces=[True, True, True, False, False], heads=[1, 2, 2, 2, 2],
        deps=["amod", "amod", "ROOT", "dobj", "punct"], pos=["ADJ", "NOUN", "VERB", "NOUN", "PUNCT"],
    )
    initial = r1_native_chunks(doc)
    assert [concept["text"] for concept in describe(doc, initial)] == ["stress"]
    recovered, unresolved = r2_recover_omitted_nouns(doc, initial)
    assert [(item["text"], item["rules"]) for item in describe(doc, recovered)] == [
        ("Urban gardening", ["R2"]), ("stress", ["R1"]),
    ]
    assert not unresolved


def test_r2_flags_verb_like_nouns_for_review(nlp):
    doc = spacy.tokens.Doc(
        nlp.vocab, words=["Do", "cycling", "programs", "improve", "sleep", "?"],
        spaces=[True, True, True, True, False, False], heads=[3, 2, 3, 3, 3, 3],
        deps=["aux", "compound", "nsubj", "ROOT", "dobj", "punct"],
        pos=["AUX", "NOUN", "NOUN", "NOUN", "NOUN", "PUNCT"],
    )
    initial = r1_native_chunks(doc)
    recovered, unresolved = r2_recover_omitted_nouns(doc, initial)
    assert recovered == initial
    issue, = unresolved
    assert "improve" in doc.text[issue.start_char:issue.end_char_exclusive]
    assert issue.rule == "R2"


def test_r3_completes_an_infinitive_and_preserves_its_object(nlp):
    doc = nlp("The plan to reduce stress has improved retention.")
    initial = r1_native_chunks(doc)
    result, unresolved = r3_extend_clauses(doc, initial)
    plan, retention = describe(doc, result)
    assert plan["text"] == "The plan to reduce stress"
    assert plan["rules"] == ["R1", "R3"]
    assert [(item["role"], item["text"]) for item in plan["related"]] == [
        ("completing_clause", "to reduce stress"), ("clause_component", "stress"),
    ]
    assert retention["text"] == "retention" and retention["rules"] == ["R1"]
    assert not unresolved
    assert len(initial) == 3


def test_r3_preserves_native_concepts_when_clause_scope_is_unclear(nlp):
    doc = spacy.tokens.Doc(
        nlp.vocab, words=["Workers", ",", "who", "wear", "gloves", ",", "reported", "discomfort", "."],
        spaces=[False, True, True, True, False, True, True, False, False],
        heads=[6, 0, 3, 0, 3, 0, 6, 6, 6],
        deps=["nsubj", "punct", "nsubj", "relcl", "dobj", "punct", "ROOT", "dobj", "punct"],
        pos=["NOUN", "PUNCT", "PRON", "VERB", "NOUN", "PUNCT", "VERB", "NOUN", "PUNCT"],
    )
    initial = r1_native_chunks(doc)
    result, unresolved = r3_extend_clauses(doc, initial)
    assert result == initial
    issue, = unresolved
    assert doc.text[issue.start_char:issue.end_char_exclusive] == "who wear gloves"


def test_r3_keeps_candidates_when_parser_assigns_conflicting_objects(nlp):
    doc = nlp("The plan to reduce stress improved retention.")
    initial = r1_native_chunks(doc)
    result, unresolved = r3_extend_clauses(doc, initial)
    assert result == initial
    issue, = unresolved
    assert "stress improved retention" in doc.text[issue.start_char:issue.end_char_exclusive]


def test_r4_separates_possessor_but_keeps_association_and_marker(nlp):
    doc = nlp("Do managers' efforts to reduce workplace stress improve retention?")
    extended, _ = r3_extend_clauses(doc, r1_native_chunks(doc))
    separated, unresolved = r4_separate_possessors(doc, extended)
    efforts, retention = describe(doc, separated)
    assert efforts["text"] == "efforts to reduce workplace stress"
    assert efforts["rules"] == ["R1", "R3", "R4"]
    assert [(item["role"], item["text"]) for item in efforts["related"] if item["rule"] == "R4"] == [
        ("possessor", "managers"), ("possessive_marker", "'"),
    ]
    assert retention["text"] == "retention"
    assert not unresolved


def test_r4_preserves_a_missing_possessive_dependency_for_review(nlp):
    doc = spacy.tokens.Doc(
        nlp.vocab, words=["Nurses", "’", "decisions", "matter", "."],
        spaces=[False, True, True, False, False], heads=[2, 2, 3, 3, 3],
        deps=["compound", "punct", "nsubj", "ROOT", "punct"],
        pos=["NOUN", "PUNCT", "NOUN", "VERB", "PUNCT"],
    )
    initial = r1_native_chunks(doc)
    separated, unresolved = r4_separate_possessors(doc, initial)
    assert separated == initial
    assert [doc.text[item.start_char:item.end_char_exclusive] for item in unresolved] == ["Nurses’"]


@pytest.mark.parametrize("age", ["aged 18–30 years", "aged at least 18 years", "aged 21 or older", "aged 65+"])
def test_r5_preserves_complete_age_text_and_local_target(nlp, age):
    doc = nlp(f"Does active commuting improve cardiovascular health in adults {age}?")
    result, unresolved = r5_preserve_numerical_constraints(doc, r1_native_chunks(doc))
    adults = next(item for item in describe(doc, result) if item["text"] == "adults")
    constraint, = adults["related"]
    assert (constraint["role"], constraint["text"], constraint["qualifies"]["text"]) == (
        "age_constraint", age, "adults",
    )
    assert adults["rules"] == ["R1", "R5"]
    assert not unresolved


def test_r5_preserves_units_and_flags_unattached_ranges(nlp):
    doc = nlp("Does a 5 mg dose improve patient outcomes after 6 weeks?")
    result, unresolved = r5_preserve_numerical_constraints(doc, r1_native_chunks(doc))
    assert not unresolved
    assert [(item["text"], item["qualifies"]["text"])
            for concept in describe(doc, result) for item in concept["related"]] == [
        ("5 mg", "a 5 mg dose"), ("after 6 weeks", "6 weeks"),
    ]
    ambiguous = nlp("Did outcomes improve between 2010 and 2020?")
    initial = r1_native_chunks(ambiguous)
    result, unresolved = r5_preserve_numerical_constraints(ambiguous, initial)
    assert result == initial
    assert [ambiguous.text[item.start_char:item.end_char_exclusive] for item in unresolved] == [
        "between 2010 and 2020",
    ]


def test_r5_attaches_to_the_nested_concept_when_the_outer_phrase_also_matches(nlp):
    doc = nlp("What helps workers who care for older adults aged 65 or older?")
    stages, _ = extract_concepts(doc)
    concepts = describe(doc, stages["R5"])
    constraint, = [item for concept in concepts for item in concept["related"] if item["rule"] == "R5"]
    assert constraint["text"] == "aged 65 or older"
    assert constraint["qualifies"]["text"] == "older adults"


def test_baseline_questions_preserve_valid_chunks_and_review_uncertainty(nlp):
    fixture = evaluator.DIRECTORY / "fixtures" / "research_questions.json"
    questions = json.loads(fixture.read_text(encoding="utf-8"))
    extracted = []
    for doc in nlp.pipe(questions):
        stages, issues = extract_concepts(doc)
        assert list(stages) == ["R1", "R2", "R3", "R4", "R5"]
        native, final = describe(doc, stages["R1"]), describe(doc, stages["R5"])
        assert [item["text"] for item in native] == [chunk.text for chunk in doc.noun_chunks]
        assert all(left["end_char_exclusive"] <= right["start_char"] for left, right in zip(final, final[1:]))
        for item in [*final, *(link for concept in final for link in concept["related"])]:
            assert doc.text[item["start_char"]:item["end_char_exclusive"]] == item["text"]
        extracted.append((final, [evaluator.describe_span(doc.text, issue) for issue in issues]))

    assert [item["text"] for item in extracted[0][0]] == ["remote working", "employee productivity", "wellbeing"]
    assert extracted[1][0][1]["related"][0]["text"] == "aged 1-3"
    assert extracted[2][1][0]["text"] == "fraud detection approaches"
    assert [item["text"] for item in extracted[3][0]] == ["video games", "ability to solve problems"]
    assert any("impact" in issue["text"] for issue in extracted[3][1])
    assert [item["text"] for item in extracted[4][0]] == ["intelligent agents", "academic literature exploration"]


def test_evaluation_warms_up_once_and_times_both_phases(nlp, monkeypatch):
    questions = ["Can public libraries improve digital literacy?", "The plan to reduce stress improved retention."]
    calls = []

    def parse(text):
        calls.append(text)
        return nlp(text)

    clock = iter(base + offset for base in range(20) for offset in (0, 0.002, 0.003))
    monkeypatch.setattr(evaluator, "perf_counter", lambda: next(clock))
    results, timings = evaluator.evaluate(parse, questions)
    assert calls == [evaluator.WARMUP_TEXT] + [question for question in questions for _ in range(10)]
    for phase, milliseconds in (("spacy", 2), ("rules", 1), ("combined", 3)):
        assert timings[phase] == pytest.approx({"mean_ms": milliseconds, "median_ms": milliseconds, "max_ms": milliseconds})
        for result in results:
            assert result["timing"][phase]["samples_ms"] == pytest.approx([milliseconds] * 10)
