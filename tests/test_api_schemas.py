"""Check the SDK-generated request schemas without contacting OpenAI."""
import pytest
from openai.lib._pydantic import to_strict_json_schema

from agent.assessment_judge import EvidenceAssessment
from agent.input_parser import ResearchInput
from agent.planner import QueryPlan, ResearchPlan, ResearchQuestionAnalysisResponse
from agent.screening_judge import BatchScreeningResponse
from tests.api_schema_checks import assert_closed_schema


@pytest.mark.parametrize('model', [
    ResearchInput, QueryPlan, ResearchPlan, ResearchQuestionAnalysisResponse, BatchScreeningResponse, EvidenceAssessment,
])
def test_structured_response_schema(model):
    assert_closed_schema(to_strict_json_schema(model))


def test_schema_guard_catches_arbitrary_dictionary_keys():
    from archive.legacy_screening_judge import BatchScreeningResult
    with pytest.raises(AssertionError):
        assert_closed_schema(to_strict_json_schema(BatchScreeningResult))
