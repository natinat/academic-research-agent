"""Verify generalisation reporting, repeatability and human scoring."""

import csv
import json
from shutil import copytree
from unittest.mock import Mock

import pytest

from agent.Experiments.nlp_query_formulation import concept_annotations as annotations

spacy = pytest.importorskip("spacy")

from agent.Experiments.nlp_query_formulation import evaluate_concept_extraction as evaluator
from agent.Experiments.nlp_query_formulation.concept_extractor import Ambiguity


@pytest.fixture(scope="module")
def nlp():
    if not spacy.util.is_package(evaluator.MODEL):
        pytest.skip(f"Install {evaluator.MODEL} to run concept evaluation tests.")
    return spacy.load(evaluator.MODEL)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def rewrite_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_default_and_generalisation_cli_generate_expected_artifacts(tmp_path, monkeypatch, nlp):
    copytree(evaluator.DIRECTORY / "fixtures", tmp_path / "fixtures")
    monkeypatch.setattr(evaluator, "DIRECTORY", tmp_path)
    load = Mock(return_value=nlp)
    monkeypatch.setattr(evaluator.spacy, "load", load)

    assert evaluator.main([]) == 0
    load.assert_called_once_with(evaluator.MODEL)
    development, = (tmp_path / "results").glob("concept_extraction_*.json")
    old_run = development.read_bytes()
    assert len(json.loads(old_run)["questions"]) == 5

    load.reset_mock()
    assert evaluator.main(["--dataset", "generalisation"]) == 0
    load.assert_called_once_with(evaluator.MODEL)
    assert development.read_bytes() == old_run
    run_dir, = (tmp_path / "results").glob("generalisation_*")
    assert {path.name for path in run_dir.iterdir()} == {
        annotations.STRUCTURED_FILE, annotations.REFERENCE_FILE, annotations.EXTRACTION_FILE, "execution_summary.json",
    }
    report = json.loads((run_dir / annotations.STRUCTURED_FILE).read_text())
    summary = json.loads((run_dir / "execution_summary.json").read_text())
    assert report["timed_passes"] == summary["timed_passes"] == 200
    assert report["repeatable_questions"] == {"baseline": 20, "treatment": 20}
    assert summary["question_count"] == 20
    assert [row["question_id"] for row in report["questions"]] == [f"Q{number:02d}" for number in range(1, 21)]
    references = read_csv(run_dir / annotations.REFERENCE_FILE)
    assert len(references) == 20
    assert tuple(references[0]) == annotations.REFERENCE_FIELDS
    assert all(not row[field] for row in references for field in annotations.REFERENCE_FIELDS[2:])
    extractions = read_csv(run_dir / annotations.EXTRACTION_FILE)
    assert len(extractions) == 40
    assert tuple(extractions[0]) == annotations.EXTRACTION_FIELDS
    assert all(not row[field] for row in extractions for field in (*annotations.CONCEPT_FIELDS,
                                                                  *annotations.CONSTRAINT_FIELDS, "annotation_notes"))

    article = report["questions"][1]
    assert article["native_analysis"]["question"] == article["question"]
    assert "40–60" in article["native_analysis"]["question"]
    assert set(article["intermediate_by_rule"]) == {"R1", "R2", "R3", "R4", "R5"}
    row = next(item for item in extractions if item["question_id"] == "Q02" and item["extraction_method"] == "treatment")
    expected_attributes = [
        attribute for concept in article["final_concepts"] for attribute in concept["related"]
    ]
    assert [attribute for concept in json.loads(row["related_attributes"])
            for attribute in concept["attributes"]] == expected_attributes
    assert any(attribute["qualifies"]["text"] == "adults" for attribute in expected_attributes)


def test_repeatability_checks_native_and_rule_outputs_separately(nlp, monkeypatch):
    calls = 0
    question = "Can public libraries improve digital literacy?"
    original_extractor = evaluator.extract_concepts

    def parse(text):
        nonlocal calls
        doc = nlp(text)
        if text == question:
            calls += 1
            if calls == 2:
                doc[0].lemma_ = "Native lemma changed"
        return doc

    def extract(doc):
        stages, issues = original_extractor(doc)
        if doc.text == question and calls == 3:
            issues.append(Ambiguity("R2", 0, 3, "Rule output changed."))
        return stages, issues

    monkeypatch.setattr(evaluator, "extract_concepts", extract)
    results, _ = evaluator.evaluate(parse, [question])
    assert calls == 10
    assert results[0]["repeatability"] == {
        "baseline": {"identical": False, "differing_passes": [2]},
        "treatment": {"identical": False, "differing_passes": [2, 3]},
    }


def test_analysis_distinguishes_zeros_and_missing_scores(tmp_path, nlp):
    ids, questions = evaluator.load_dataset("generalisation")
    results, timing = evaluator.evaluate(nlp, questions[:4], question_ids=ids[:4])
    report = {"questions": results, "timing": timing}
    annotations.write_annotation_files(tmp_path, results)
    reference_file = tmp_path / annotations.REFERENCE_FILE
    extraction_file = tmp_path / annotations.EXTRACTION_FILE
    references = read_csv(reference_file)
    for row in references[:3]:
        row.update(expected_concepts="Human reference", expected_constraints="[]",
                   expected_constraint_associations="[]")
    rewrite_csv(reference_file, references)
    extractions = read_csv(extraction_file)
    for row in extractions:
        if row["extraction_method"] == "baseline":
            values = {
                "Q01": (2, 1, 1, 1, 1, 2),
                "Q02": (1, 0, 3, 0, 0, 0),
                "Q03": (0, 0, 0, 0, 0, 0),
                "Q04": (1, 0, 0, "", 0, ""),
            }[row["question_id"]]
            row.update(zip((*annotations.CONCEPT_FIELDS, *annotations.CONSTRAINT_FIELDS), values, strict=True))
    rewrite_csv(extraction_file, extractions)

    analysis = annotations.analyse_annotations(reference_file, extraction_file, report)
    rows = {(row["question_id"], row["extraction_method"]): row for row in analysis["by_question"]}
    assert rows["Q01", "baseline"]["concept_precision"] == 0.5
    assert rows["Q01", "baseline"]["phrase_completeness"] == pytest.approx(2 / 3)
    assert rows["Q01", "baseline"]["constraint_preservation_rate"] == 0.5
    zero = rows["Q03", "baseline"]
    assert zero["concept_annotation_complete"] and zero["constraint_annotation_complete"]
    assert zero["concept_recall"] is None and zero["constraint_preservation_rate"] is None
    assert zero["human_counts"]["human_correct_concepts"] == 0
    missing = rows["Q04", "baseline"]
    assert not missing["concept_annotation_complete"] and not missing["constraint_annotation_complete"]
    assert missing["concept_precision"] is None and missing["human_counts"]["human_incomplete_concepts"] is None
    baseline = analysis["by_method"]["baseline"]
    assert baseline["micro"] == pytest.approx(dict(concept_precision=3 / 5, concept_recall=3 / 8, concept_f1=6 / 13))
    assert baseline["macro"] == pytest.approx(dict(concept_precision=0.75, concept_recall=0.375, concept_f1=0.45))
    assert baseline["concept_questions_scored"] == 3
    assert baseline["macro_questions_per_metric"]["concept_f1"] == 2
    assert baseline["repeatable_questions"] == 4
    assert baseline["processing_time"] == timing["spacy"]
    assert analysis["by_method"]["treatment"]["micro"]["concept_f1"] is None

    (tmp_path / annotations.STRUCTURED_FILE).write_text(json.dumps(report), encoding="utf-8")
    assert annotations.main([str(tmp_path)]) == 0
    assert json.loads((tmp_path / "analysis.json").read_text()) == analysis

    extractions[0]["human_constraints_preserved"] = "3"
    rewrite_csv(extraction_file, extractions)
    with pytest.raises(ValueError, match="more constraints"):
        annotations.analyse_annotations(reference_file, extraction_file, report)
