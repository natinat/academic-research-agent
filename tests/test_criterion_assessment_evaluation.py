"""Offline checks for criterion assessment and candidate evaluation tools."""

import csv
import json
from unittest.mock import Mock

import pytest
from openpyxl import load_workbook

from agent.assessment_judge import EvidenceAssessment
from agent.controller import MATCH_TARGET_PER_CRITERION
from evaluation import evaluate_assessment as workbook
from evaluation import evaluate_evidence_sufficiency as sufficiency
from evaluation import prepare_sufficiency_publications as candidates


TEMPLATE = sufficiency.DEFAULT_INPUT.parent / "data" / "assessment_evaluation_template_v3.xlsx"


def output_for(research_question, analysis, publications, coverage, tracker):
    statement = {"text": "The retrieved evidence does not establish a general effect.",
                 "citation_ids": [publications[0]["publication_id"]]}
    return EvidenceAssessment(
        topic_assessments=[dict(statement, criterion_id=topic["topic_id"]) for topic in analysis["topics"]],
        constraint_assessments=[
            dict(statement, criterion_id=constraint["constraint_id"]) for constraint in analysis["constraints"]
        ],
        required_evidence_assessment=dict(statement, criterion_id="E1"),
        treatment_type_assessment=statement, executive_summary=statement, evidence_sufficient=False,
        synthesised_findings=[statement], evidence_strengths=[], evidence_limitations=[], evidence_gaps=[],
        consistency_assessment=statement, future_recommendations=[],
    )


def test_json_cases_use_current_contract_and_skip_the_empty_cases(monkeypatch, tmp_path):
    judge = Mock(side_effect=output_for)
    monkeypatch.setattr(sufficiency, "evaluate_assessment", judge)
    assert sufficiency.main(["--validate"]) == 0
    judge.assert_not_called()
    output = tmp_path / "out.json"
    assert sufficiency.main(["--live", "--output", str(output)]) == 0
    saved = json.loads(output.read_text())
    # Publications without confirmed required evidence are never selected, leaving two cases without evidence.
    assert len(saved) == 6 and judge.call_count == 4
    assert all(row["assessment_format_version"] == 3 for row in saved)
    empty = [row for row in saved if row["case"] in ("coverage_with_evidence_gaps", "no_evidence")]
    assert len(empty) == 2
    for row in empty:
        assert row["assessment_status"] == "no_evidence" and row["assessment_model"] is None
        assert row["assessment"] is None and row["evidence_sufficient"] is False
    for call in judge.call_args_list:
        assert set(call.kwargs) == {"research_question", "analysis", "publications", "coverage", "tracker"}
        assert all(publication["is_relevant"] is True for publication in call.kwargs["publications"])
    completed = next(row for row in saved if row["assessment_status"] == "completed")
    assert completed["assessment"]["synthesised_findings"][0]["citation_ids"] == ["W1"]
    before = output.read_bytes()
    with pytest.raises(SystemExit):
        sufficiency.main(["--live", "--output", str(output)])
    assert output.read_bytes() == before and judge.call_count == 4


def test_assessment_templates_mirror_current_coverage_and_separate_sufficiency():
    cases = json.loads(sufficiency.DEFAULT_INPUT.read_text())["cases"]
    book = load_workbook(TEMPLATE, read_only=True)
    try:
        rows = list(book[workbook.TAB].values)[1:]
    finally:
        book.close()
    for row, case in zip(rows, cases, strict=True):
        assert row[:2] == (case["research_question"], case["name"])
        assert all(value is None for value in row[5:])
        for field, cell in zip(("analysis", "coverage", "publications"), row[2:5]):
            assert json.loads(cell) == case[field]
        for diagnostic in case["coverage"]["criteria"]:
            assert diagnostic["match_target"] == MATCH_TARGET_PER_CRITERION == 1
            assert diagnostic["threshold"] is None
            assert diagnostic["threshold_met"] == (diagnostic["confirmed_match_count"] >= 1)

    split, direct = cases[-2:]
    assert split["coverage"] == direct["coverage"]
    assert all(c["threshold_met"] for c in split["coverage"]["criteria"])
    for case, sufficient in ((split, False), (direct, True)):
        assert case["expected_evidence_sufficient"] is sufficient
        assert any(all(m["status"] == "Yes" for m in
                       [*p["topic_matches"], *p["constraint_matches"], p["evidence_match"]])
                   for p in case["publications"]) is sufficient


def test_rejects_bad_screening_basis_in_any_json_case_before_calls(monkeypatch, tmp_path):
    data = json.loads(sufficiency.DEFAULT_INPUT.read_text())
    data["cases"][-1]["publications"][0]["abstract"] = None
    source = tmp_path / "input.json"
    source.write_text(json.dumps(data))
    judge = Mock()
    monkeypatch.setattr(sufficiency, "evaluate_assessment", judge)
    output = tmp_path / "out.json"
    with pytest.raises(ValueError, match="screening basis"):
        sufficiency.main(["--input", str(source), "--output", str(output), "--live"])
    judge.assert_not_called()
    assert not output.exists()


def test_workbook_checkpoints_current_results_and_preserves_input(monkeypatch, tmp_path):
    source, output = tmp_path / "input.xlsx", tmp_path / "out.xlsx"
    book = load_workbook(TEMPLATE)
    sheet = book[workbook.TAB]
    columns = {cell.value: cell.column for cell in sheet[1]}
    sheet.cell(3, columns["assessment_synthesised_findings"], "Stale model output")
    sheet.cell(5, columns["human_grounding_notes"], "Original reviewer note")
    book.save(source)
    book.close()
    before = source.read_bytes()

    def assess(**inputs):
        if assess_mock.call_count == 1:
            return output_for(**inputs)
        result = output_for(**inputs)
        result.synthesised_findings[0].citation_ids = ["unknown"]
        return result

    assess_mock = Mock(side_effect=assess)
    monkeypatch.setattr(workbook, "evaluate_assessment", assess_mock)
    assert workbook.main(["--input", str(source), "--validate"]) == 0
    assess_mock.assert_not_called()
    assert workbook.main(["--input", str(source), "--rows", "3", "4", "5", "--live", "--output", str(output)]) == 1
    assert assess_mock.call_count == 2 and source.read_bytes() == before
    book = load_workbook(output)
    try:
        sheet = book[workbook.TAB]
        cols = {cell.value: cell.column for cell in sheet[1]}
        assert [sheet.cell(row, cols["assessment_status"]).value for row in (3, 4, 5)] == [
            "no_evidence", "completed", "failed",
        ]
        assert sheet.cell(4, cols["assessment_model"]).value == "gpt-6-luna"
        assert sheet.cell(3, cols["assessment_synthesised_findings"]).value is None
        assert sheet.cell(5, cols["assessment_synthesised_findings"]).value is None
        assert sheet.cell(5, cols["assessment_error_type"]).value == "ValueError"
        assert sheet.cell(5, cols["human_grounding_notes"]).value == "Original reviewer note"
    finally:
        book.close()


def test_candidate_export_merges_duplicate_works_with_query_provenance(monkeypatch, tmp_path):
    fetch = Mock(side_effect=[
        [{"publication_id": "W1", "title": "Candidate"}],
        [{"publication_id": "https://openalex.org/W1", "abstract": "An abstract."}],
    ])
    monkeypatch.setattr(candidates, "retrieve_publications", fetch)
    path = tmp_path / "candidates.csv"
    args = ["--question", " Question? ", "--query", "Reviewed requery", "--output", str(path)]
    assert candidates.main(args) == 0
    with path.open(encoding="utf-8-sig", newline="") as file:
        row, = csv.DictReader(file)
    assert row["publication_id"] == "W1" and row["screening_basis"] == "title_and_abstract"
    assert json.loads(row["retrieval_queries"]) == [" Question? ", "Reviewed requery"]
    assert fetch.call_args_list[0].kwargs["language"] == "en"
    with pytest.raises(SystemExit):
        candidates.main(args)
    assert fetch.call_count == 2
