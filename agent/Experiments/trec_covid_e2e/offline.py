"""Offline stand-in for the OpenAI client, used by the dry run and the tests.

It answers `responses.parse` with synthetic structured outputs built for the
requested response format, so the production Planner, Screening Judge and
Assessment Judge functions run unchanged without network access.
"""

import hashlib
import json
from types import SimpleNamespace


def _status(seed: str, options=("Yes", "No", "Unknown")) -> str:
    return options[int(hashlib.sha256(seed.encode()).hexdigest(), 16) % len(options)]


def synthetic_response(model, messages, text_format):
    """Deterministic synthetic content shaped like each production response format."""
    context = json.loads(messages[-1]["content"])
    name = text_format.__name__
    if name == "ResearchQuestionAnalysisResponse":
        return {
            "topics": [{"topic_id": "T1", "label": "Main topic", "definition": "The topic of the research question."}],
            "constraints": [{"constraint_id": "C1", "type": "population", "description": "The specified population."}],
            "required_evidence": "Reported findings that answer the research question.",
        }
    if name == "BatchScreeningResponse":
        slots = {}
        for index, publication in enumerate(context["publications"], 1):
            pid = publication["publication_id"]
            title_only = publication["screening_basis"] == "title_only"
            slots[f"publication_{index}"] = {
                "publication_id": pid,
                "topic_matches": [{"criterion_id": t["topic_id"], "status": _status(pid + t["topic_id"], ("Yes", "Yes", "No")),
                                   "justification": "Synthetic offline judgement."} for t in context["research_topics"]],
                "constraint_matches": [{"criterion_id": c["constraint_id"], "status": _status(pid + c["constraint_id"]),
                                        "justification": "Synthetic offline judgement."}
                                       for c in context["research_constraints"]],
                "evidence_match": {"criterion_id": "E1", "status": _status(pid + "E1"),
                                   "justification": "Synthetic offline judgement."},
                "key_findings": [] if title_only else ["Synthetic offline finding."],
                "publication_gaps": [],
                "research_methodology": None,
            }
        return {"results": slots}
    if name == "EvidenceAssessment":
        cited = [context["publications"][0]["publication_id"]]
        statement = {"text": "Synthetic offline assessment.", "citation_ids": cited}
        return {
            "topic_assessments": [dict(statement, criterion_id=t["topic_id"]) for t in context["topics"]],
            "constraint_assessments": [dict(statement, criterion_id=c["constraint_id"]) for c in context["constraints"]],
            "required_evidence_assessment": dict(statement, criterion_id="E1"),
            "treatment_type_assessment": statement, "executive_summary": statement, "evidence_sufficient": False,
            "synthesised_findings": [statement], "evidence_strengths": [], "evidence_limitations": [],
            "evidence_gaps": [], "consistency_assessment": statement, "future_recommendations": [],
        }
    raise ValueError(f"No synthetic response for {name}")


class FakeOpenAI:
    """Records every request; `responder` may raise to simulate API or validation failures."""

    def __init__(self, responder=synthetic_response, tokens=(1_000, 500)):
        self.requests = []
        self.responder = responder
        self.tokens = tokens
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, *, model, input, text_format, **options):
        self.requests.append({"model": model, "input": input, "format": text_format.__name__, "options": options})
        data = self.responder(model, input, text_format)
        parsed = text_format.model_validate(data)
        prompt, completion = self.tokens
        usage = SimpleNamespace(input_tokens=prompt, output_tokens=completion, total_tokens=prompt + completion)
        return SimpleNamespace(output_parsed=parsed, usage=usage, model=model)


class OfflineCrossref:
    """Crossref stand-in: every lookup fails as an unreachable request, without network access."""

    def __init__(self):
        self.calls = []

    def __call__(self, url, timeout):
        import requests

        self.calls.append(url)
        raise requests.ConnectionError("Offline run: Crossref not contacted")
