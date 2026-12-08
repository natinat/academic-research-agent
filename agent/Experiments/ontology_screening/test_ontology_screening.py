"""Offline checks for retrieval, paired screening and experiment outputs."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openpyxl import Workbook

from agent.shared_state import ResearchQuestionAnalysis, ResearchState
from agent.Experiments.ontology_screening import experimental_judge as judge
from agent.Experiments.ontology_screening import screening_experiment as experiment
from agent.Experiments.ontology_screening.population_ontology import (
    BCIO_COMMIT, DEFAULT_WORKBOOK, PopulationOntology,
)

QUESTION = "How do toddlers sleep?"
ANALYSIS = ResearchQuestionAnalysis(
    topics=[{"topic_id": "T1", "label": "Sleep", "definition": "Sleep outcomes."}],
    constraints=[{"constraint_id": "C1", "type": "population", "description": "Toddlers."}],
    required_evidence="Reported sleep outcomes.",
)


@pytest.fixture
def workbook(tmp_path):
    file = tmp_path / "population.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["ID", "Label", "Definition", "Parent", "REL 'is about'", "Synonyms"])
    sheet.append(["TEST:02", "toddler", "A young child.", "child", "person", None])
    sheet.append(["TEST:01", "toddler", "A young child.", "child", "person", None])
    sheet.append(["TEST:03", "adult", "An adult person.", "person", None, None])
    book.save(file)
    book.close()
    return file


def publication(pid="W1", basis="title_only"):
    return {
        "publication_id": pid, "title": "Sleep in toddlers", "abstract": "Unrelated adult survey.",
        "validation": {"screening_basis": basis, "eligible": True, "missing_fields": ["abstract"]},
    }


def test_loads_pinned_bcio_workbook():
    ontology = PopulationOntology(DEFAULT_WORKBOOK)
    assert ontology.provenance["repository_commit"] == BCIO_COMMIT
    assert len(ontology.entries) == 975
    teenager = next(entry for entry in ontology.entries if entry.ontology_id == "ADDICTO:0001050")
    assert teenager.relationships["Parent"].strip() == "person"
    assert "13 and 19" in teenager.definition


def test_retrieval_is_deterministic_linked_and_limited(workbook):
    ontology = PopulationOntology(workbook)
    constraint, = ANALYSIS.constraints
    hits = ontology.retrieve(publication(), constraint)
    assert hits == ontology.retrieve(publication(), constraint)
    assert [entry["ontology_id"] for entry in hits] == ["TEST:01", "TEST:02"]
    assert {(entry["publication_id"], entry["constraint_id"]) for entry in hits} == {("W1", "C1")}
    assert hits[0]["relationships"] == {"Parent": "child", "REL 'is about'": "person"}
    assert hits[0]["definition"] == "A young child."
    assert hits[0]["score"] > 0
    assert ontology.retrieve(publication(), constraint, max_entries=1) == hits[:1]
    with pytest.raises(ValueError, match="positive integer"):
        ontology.retrieve(publication(), constraint, max_entries=0)


def test_no_entries_when_terms_or_allowed_text_are_missing(workbook):
    ontology = PopulationOntology(workbook)
    constraint, = ANALYSIS.constraints
    assert ontology.retrieve(publication(basis="abstract_only"), constraint) == []
    work = {**publication(), "title": None}
    assert ontology.retrieve(work, constraint) == []
    work["title"] = "Quartz diffraction"
    assert ontology.retrieve(work, constraint) == []


def test_invalid_workbook_and_missing_file(tmp_path):
    file = tmp_path / "bad.xlsx"
    with pytest.raises(FileNotFoundError):
        PopulationOntology(file)
    file.write_text("invalid", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid population ontology workbook"):
        PopulationOntology(file)
    book = Workbook()
    book.active.append(["Label", "Definition"])
    book.save(file)
    book.close()
    with pytest.raises(ValueError, match="requires unique"):
        PopulationOntology(file)


def mock_judge(monkeypatch, *, invalid=False):
    def respond(**kwargs):
        context = json.loads(kwargs["input"][1]["content"])
        enhanced = bool(context.get("reference_knowledge"))
        result = []
        for work in context["publications"]:
            def match(criterion_id, status):
                return {"criterion_id": criterion_id, "status": status, "justification": "Mock assessment."}

            result.append({
                "publication_id": work["publication_id"],
                "topic_matches": [match("T1", "No" if enhanced else "Yes")],
                "constraint_matches": [match("C9" if invalid else "C1", "Yes" if enhanced else "Unknown")],
                "evidence_match": match("E1", "Unknown" if enhanced else "No"),
                "key_findings": [], "publication_gaps": [], "research_methodology": "Survey.",
            })
        response = judge.CriterionScreeningResult.model_validate({
            "results": [dict(row, screening_basis=work["screening_basis"])
                        for row, work in zip(result, context["publications"], strict=True)],
        })
        return SimpleNamespace(
            output_parsed=response,
            usage=SimpleNamespace(input_tokens=20 if enhanced else 10, output_tokens=5,
                                  total_tokens=25 if enhanced else 15),
        )

    parse = Mock(side_effect=respond)
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse


def test_reference_changes_only_prompt_and_context(monkeypatch, workbook):
    parse = mock_judge(monkeypatch)
    work = publication()
    references = PopulationOntology(workbook).retrieve(work, ANALYSIS.constraints[0])
    original = judge.evaluate_criterion_screening_batch(QUESTION, ANALYSIS, [work])
    enhanced = judge.evaluate_criterion_screening_batch(QUESTION, ANALYSIS, [work], reference_knowledge=references)
    assert parse.call_count == 2
    before, after = [call.kwargs for call in parse.call_args_list]
    assert before["input"][0]["content"] == judge.CRITERION_SCREENING_INSTRUCTIONS
    assert after["input"][0]["content"] == judge.CRITERION_SCREENING_INSTRUCTIONS + judge.ONTOLOGY_REFERENCE_INSTRUCTIONS
    before_context, after_context = [json.loads(call["input"][1]["content"]) for call in (before, after)]
    assert after_context.pop("reference_knowledge") == references
    assert before_context == after_context == {
        "research_topics": [item.model_dump() for item in ANALYSIS.topics],
        "research_constraints": [item.model_dump() for item in ANALYSIS.constraints],
        "required_evidence": {"criterion_id": "E1", "description": ANALYSIS.required_evidence},
        "research_question": QUESTION,
        "publications": [{"publication_id": "W1", "screening_basis": "title_only", "title": work["title"], "abstract": None}],
    }
    assert before["text_format"].model_json_schema() == after["text_format"].model_json_schema()
    for setting in ("model", "temperature", "reasoning", "service_tier"):
        assert before[setting] == after[setting]
    assert original.results[0].screening_basis == enhanced.results[0].screening_basis == "title_only"


@pytest.mark.parametrize("knowledge", [None, [{"publication_id": "W1", "constraint_id": "C1"}]])
def test_wrong_criterion_id_still_rejected(monkeypatch, knowledge):
    parse = mock_judge(monkeypatch, invalid=True)
    with pytest.raises(ValueError, match="fixed criterion IDs"):
        judge.evaluate_criterion_screening_batch(QUESTION, ANALYSIS, [publication()], reference_knowledge=knowledge)
    parse.assert_called_once()


@pytest.fixture
def state_path(tmp_path):
    path = tmp_path / "state.json"
    publications = [{"publication_id": f"W{i}", "title": "Sleep in toddlers"} for i in (1, 3, 4, 5, 6)]
    publications.insert(1, {"publication_id": "W2"})
    state = ResearchState(
        research_question=QUESTION, research_topics=ANALYSIS.topics, research_constraints=ANALYSIS.constraints,
        required_evidence=ANALYSIS.required_evidence, publications=publications,
    )
    path.write_text(state.model_dump_json(), encoding="utf-8")
    return path


def test_paired_cli_records_budget_stops_and_comparison(tmp_path, state_path, workbook, monkeypatch):
    parse = mock_judge(monkeypatch)
    annotations = tmp_path / "human.json"
    annotations.write_text(json.dumps({"W1": {"C1": "Yes"}, "W5": {"C1": "Unknown"}}), encoding="utf-8")
    output = tmp_path / "output"
    assert experiment.main([
        "--state", str(state_path), "--ontology", str(workbook), "--output-dir", str(output),
        "--max-entries", "1", "--max-api-calls", "1", "--max-tokens", "200", "--human-annotations", str(annotations),
    ]) == 1
    assert parse.call_count == 2
    baseline, enhanced, log, comparison = [
        json.loads((output / name).read_text(encoding="utf-8")) for name in experiment.OUTPUT_FILES
    ]
    assert baseline["resource_limits"] == enhanced["resource_limits"]
    assert baseline["resource_limits"]["max_api_calls"] == 1
    assert baseline["usage"]["api_calls"] == enhanced["usage"]["api_calls"] == 1
    assert baseline["usage"]["total_tokens"] == 15 and enhanced["usage"]["total_tokens"] == 25
    assert all(result["incomplete_publication_ids"] == ["W5", "W6"] for result in (baseline, enhanced))
    assert all(result["errors"][0]["error_type"] == "BudgetExceededError" for result in (baseline, enhanced))
    assert baseline["publications"][1]["screening_basis"] == "not_assessable"
    assert baseline["publications"][1]["constraint_matches"] == []
    assert log["publications_with_references"] == 5
    assert all(len(row["entries"]) == 1 for row in log["lookups"])
    assert comparison["transition_counts_by_criterion_type"] == {
        "constraint": {"Unknown_to_Yes": 3, "incomplete": 2},
        "topic": {"Yes_to_No": 3, "incomplete": 2},
        "evidence": {"No_to_Unknown": 3, "incomplete": 2},
    }
    assert comparison["ontology_minus_baseline"]["input_tokens"] == 10
    assert comparison["human_reference_metrics"]["paired_assessments"] == 1
    assert comparison["human_reference_metrics"]["ontology_enhanced"]["accuracy"] == 1


def test_enhanced_preflight_rejects_missing_ontology_before_api(tmp_path, state_path, monkeypatch):
    parse = mock_judge(monkeypatch)
    with pytest.raises(SystemExit, match="2"):
        experiment.main(["--state", str(state_path), "--ontology", str(tmp_path / "missing.xlsx"),
                         "--output-dir", str(tmp_path / "output")])
    parse.assert_not_called()


def test_baseline_only_does_not_load_ontology(tmp_path, state_path, monkeypatch):
    parse = mock_judge(monkeypatch)
    output = tmp_path / "output"
    assert experiment.main(["--state", str(state_path), "--ontology", str(tmp_path / "missing.xlsx"),
                            "--output-dir", str(output), "--configuration", "baseline"]) == 0
    assert {path.name for path in output.iterdir()} == {"baseline_results.json"}
    assert parse.call_count == 2


def test_enhanced_only_logs_empty_retrieval_without_extra_calls(tmp_path, workbook, monkeypatch):
    parse = mock_judge(monkeypatch)
    state = ResearchState(
        research_question=QUESTION, research_topics=ANALYSIS.topics, research_constraints=ANALYSIS.constraints,
        required_evidence=ANALYSIS.required_evidence, publications=[{"publication_id": "W1", "title": "Quartz"}],
    )
    path = tmp_path / "state.json"
    path.write_text(state.model_dump_json(), encoding="utf-8")
    output = tmp_path / "output"
    assert experiment.main(["--state", str(path), "--ontology", str(workbook), "--output-dir", str(output),
                            "--configuration", "ontology-enhanced"]) == 0
    assert {file.name for file in output.iterdir()} == {"ontology_results.json", "ontology_retrieval_log.json"}
    log = json.loads((output / "ontology_retrieval_log.json").read_text(encoding="utf-8"))
    assert log["pairs_without_references"] == 1 and log["lookups"][0]["entries"] == []
    parse.assert_called_once()
    assert parse.call_args.kwargs["input"][0]["content"] == judge.CRITERION_SCREENING_INSTRUCTIONS
