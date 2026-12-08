"""Check the SDK-generated request schemas without contacting OpenAI."""
import pytest
from openai.lib._pydantic import to_strict_json_schema

from agent.assessment_judge import EvidenceAssessment
from agent.input_parser import ResearchInput
from agent.planner import QueryPlan, ResearchPlan, ResearchQuestionAnalysisResponse
from agent.screening_judge import _batch_response_format
from tests.api_schema_checks import assert_closed_schema


@pytest.mark.parametrize('model', [
    ResearchInput, QueryPlan, ResearchPlan, ResearchQuestionAnalysisResponse, EvidenceAssessment,
])
def test_structured_response_schema(model):
    assert_closed_schema(to_strict_json_schema(model))


def test_criterion_batch_schema_binds_multiple_publication_ids():
    schema = to_strict_json_schema(_batch_response_format(["W2", "W1"]))
    assert_closed_schema(schema)
    defs = schema["$defs"]
    slots = defs["ScreeningPublications"]
    assert slots["required"] == ["publication_1", "publication_2"]
    for index, publication_id in enumerate(("W2", "W1"), 1):
        item = defs[f"ScreeningPublication{index}"]
        assert item["properties"]["publication_id"]["const"] == publication_id
        assert {"topic_matches", "constraint_matches", "evidence_match"} <= set(item["required"])


def test_schema_guard_catches_arbitrary_dictionary_keys():
    from archive.legacy_screening_judge import BatchScreeningResult
    with pytest.raises(AssertionError):
        assert_closed_schema(to_strict_json_schema(BatchScreeningResult))
