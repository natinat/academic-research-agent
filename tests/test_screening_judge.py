"""Offline tests for relevance, evidence and per-subquestion gap extraction."""
import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from agent import screening_judge as judge

RQ = "How do AI agents support academic literature exploration?"
SUBQUESTIONS = [
    {"id": "subq1", "question": "How do agents retrieve scholarly work?"},
    {"id": "subq2", "question": "How do agents filter scholarly work?"},
]
PAPERS = [
    {"publication_id": "W1", "title": "Agent search", "abstract": "Agents retrieve scholarly work.",
     "retrieved_for_subquestion_ids": ["subq1"]},
    {"publication_id": "W2", "title": "Agent filtering", "abstract": "Agents filter scholarly work.",
     "retrieved_for_subquestion_ids": ["subq2"]},
]

def item(pid, score=4, findings=None, gaps=None):
    if gaps is None:
        gaps = {sqid: [] for p in PAPERS if p["publication_id"] == pid
                for sqid in p["retrieved_for_subquestion_ids"]}
    return judge.ScreeningItem(
        publication_id=pid, relevance_score=score,
        relevance_justification="Directly relevant to the question.",
        key_findings=["Reported a retrieval method"] if findings is None else findings,
        gaps_by_subquestion=gaps,
    )

def mock_llm(monkeypatch, *items):
    parse = Mock(return_value=SimpleNamespace(output_parsed=judge.BatchScreeningResult(results=list(items))))
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse

def test_valid_batch_extracts_evidence_and_subquestion_gaps(monkeypatch):
    parse = mock_llm(monkeypatch, item("W1", gaps={"subq1": ["No comparison with keyword search"]}),
                     item("W2", score=2))
    result = judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS)
    assert [r.publication_id for r in result.results] == ["W1", "W2"]
    assert result.results[0].key_findings == ["Reported a retrieval method"]
    assert result.results[0].gaps_by_subquestion == {"subq1": ["No comparison with keyword search"]}
    assert result.results[1].gaps_by_subquestion == {"subq2": []}
    assert result.results[1].relevance_score == 2
    assert "mapped_subquestion_ids" not in result.results[0].model_dump()
    assert parse.call_count == 1

@pytest.mark.parametrize("results", [
    [item("W1")],
    [item("W1"), item("W1")],
    [item("W1"), item("WRONG")],
])
def test_missing_duplicate_or_unknown_publication_ids(monkeypatch, results):
    mock_llm(monkeypatch, *results)
    with pytest.raises(ValueError, match="missing, duplicate or unexpected"):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS)

def test_too_many_findings_rejected(monkeypatch):
    mock_llm(monkeypatch, item("W1", findings=["one", "two", "three", "four"]))
    with pytest.raises(ValueError, match="Too many findings"):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS[:1])

@pytest.mark.parametrize("gaps,message", [
    ({}, "Gap subquestion IDs do not match"),
    ({"subq2": []}, "Gap subquestion IDs do not match"),
    ({"subq1": [], "subq2": []}, "Gap subquestion IDs do not match"),
    ({"subq1": ["one", "two", "three"]}, "Too many gaps"),
    ({"subq1": [" "]}, "Empty gap"),
])
def test_invalid_subquestion_gaps_rejected(monkeypatch, gaps, message):
    mock_llm(monkeypatch, item("W1", gaps=gaps))
    with pytest.raises(ValueError, match=message):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS[:1])

def test_missing_parsed_response_rejected(monkeypatch):
    parse = mock_llm(monkeypatch)
    parse.return_value = SimpleNamespace(output_parsed=None)
    with pytest.raises(ValueError, match="no parsed result"):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS[:1])

def test_duplicate_input_ids_rejected_before_llm(monkeypatch):
    parse = mock_llm(monkeypatch)
    with pytest.raises(ValueError, match="Duplicate publication IDs"):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, [PAPERS[0], PAPERS[0]])
    parse.assert_not_called()

def test_empty_batch_skips_llm(monkeypatch):
    parse = mock_llm(monkeypatch)
    assert judge.evaluate_screening_batch(RQ, SUBQUESTIONS, []).results == []
    parse.assert_not_called()

def test_screening_context_uses_original_question_and_retrieval_subquestions(monkeypatch):
    parse = mock_llm(monkeypatch, item("W1"), item("W2"))
    judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS)
    context = json.loads(parse.call_args.kwargs["input"][1]["content"])
    assert context["research_question"] == RQ
    assert context["publications"][0]["publication_id"] == "W1"
    assert context["publications"][0]["subquestions"] == [SUBQUESTIONS[0]]
    assert context["publications"][1]["subquestions"] == [SUBQUESTIONS[1]]


def test_api_response_schema_has_only_closed_objects(monkeypatch):
    from openai.lib._pydantic import to_strict_json_schema

    parse = mock_llm(monkeypatch, item("W1"))
    judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS[:1])
    schema = to_strict_json_schema(parse.call_args.kwargs["text_format"])

    def check(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(node.get("properties", {}))
            for value in node.values():
                check(value)
        elif isinstance(node, list):
            for value in node:
                check(value)

    check(schema)


def test_api_gap_entries_convert_to_existing_dictionary(monkeypatch):
    payload = {
        "results": [{
            "publication_id": "W1", "relevance_score": 4,
            "relevance_justification": "Relevant", "key_findings": ["Finding"],
            "gaps_by_subquestion": [
                {"subquestion_id": "subq1", "gaps": ["No baseline comparison"]},
                {"subquestion_id": "subq2", "gaps": []},
            ],
        }],
    }
    def parse_response(**kwargs):
        wire_payload = {"results": {f"publication_{i}": item for i, item in enumerate(payload["results"], 1)}}
        return SimpleNamespace(output_parsed=kwargs["text_format"].model_validate_json(json.dumps(wire_payload)))
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse_response)))
    publications = [{**PAPERS[0], "retrieved_for_subquestion_ids": ["subq1", "subq2"]}]
    result = judge.evaluate_screening_batch(RQ, SUBQUESTIONS, publications)
    assert isinstance(result, judge.BatchScreeningResult)
    assert result.results[0].gaps_by_subquestion == {
        "subq1": ["No baseline comparison"], "subq2": [],
    }


@pytest.mark.parametrize("entries,message", [
    ([{"subquestion_id": "subq1", "gaps": []}] * 2, "Duplicate gap subquestion IDs"),
    ([], "Gap subquestion IDs do not match"),
    ([{"subquestion_id": "subq2", "gaps": []}], "Gap subquestion IDs do not match"),
])
def test_api_gap_conversion_preserves_id_validation(monkeypatch, entries, message):
    response = judge.BatchScreeningResponse(results=[judge.ScreeningResponseItem(
        publication_id="W1", relevance_score=4, relevance_justification="Relevant",
        key_findings=["Finding"], gaps_by_subquestion=entries,
    )])
    parse = mock_llm(monkeypatch)
    parse.return_value = SimpleNamespace(output_parsed=response)
    with pytest.raises(ValueError, match=message):
        judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS[:1])


def test_api_schema_requires_one_slot_per_publication(monkeypatch):
    from openai.lib._pydantic import to_strict_json_schema
    from pydantic import ValidationError
    from copy import deepcopy

    parse = mock_llm(monkeypatch, item('W1'), item('W2'))
    judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS)
    model = parse.call_args.kwargs['text_format']
    schema = to_strict_json_schema(model)
    slots = schema['$defs']['ScreeningPublications']
    assert set(slots['required']) == {'publication_1', 'publication_2'}
    assert schema['$defs']['ScreeningPublication1']['properties']['publication_id']['const'] == 'W1'
    assert schema['$defs']['ScreeningPublication2']['properties']['publication_id']['const'] == 'W2'
    entry = {'publication_id': 'W1', 'relevance_score': 4,
             'relevance_justification': 'Relevant', 'key_findings': ['Finding'],
             'gaps_by_subquestion': [{'subquestion_id': 'subq1', 'gaps': []}]}
    payload = {'results': {'publication_1': entry,
                          'publication_2': {**entry, 'publication_id': 'W2',
                                            'gaps_by_subquestion': [{'subquestion_id': 'subq2', 'gaps': []}]}}}
    response = model.model_validate(payload)
    for invalid in [
        {'results': {'publication_1': entry}},
        {'results': {'publication_1': entry, 'publication_2': entry}},
        {'results': {'publication_1': {**entry, 'publication_id': 'UNKNOWN'}, 'publication_2': entry}},
    ]:
        with pytest.raises(ValidationError):
            model.model_validate(invalid)
    assert isinstance(response, judge.BatchScreeningResponse)
    parse.return_value = SimpleNamespace(output_parsed=response)
    result = judge.evaluate_screening_batch(RQ, SUBQUESTIONS, PAPERS)
    assert [item.publication_id for item in result.results] == ['W1', 'W2']
    assert result.results[0].gaps_by_subquestion == {'subq1': []}
