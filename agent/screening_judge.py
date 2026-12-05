"""Combined relevance, evidence and gap extraction. Filter publications by relevance.

Standalone: not yet connected to controller.py. One OpenAI call per batch.
"""

import json
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, create_model

from agent.api_usage import APIUsageTracker

load_dotenv()
client = OpenAI()


class ScreeningItem(BaseModel):
    publication_id: str
    relevance_score: Literal[1, 2, 3, 4]
    relevance_justification: str
    key_findings: list[str]
    gaps_by_subquestion: dict[str, list[str]]


class BatchScreeningResult(BaseModel):
    results: list[ScreeningItem]


class SubquestionGaps(BaseModel):
    subquestion_id: str
    gaps: list[str]


class ScreeningResponseItem(BaseModel):
    """API representation without arbitrary dictionary keys."""
    publication_id: str
    relevance_score: Literal[1, 2, 3, 4]
    relevance_justification: str
    key_findings: list[str]
    gaps_by_subquestion: list[SubquestionGaps]


class BatchScreeningResponse(BaseModel):
    results: list[ScreeningResponseItem]


def _batch_response_format(publication_ids: list[str]) -> type[BatchScreeningResponse]:
    """Require exactly one response slot for each supplied publication."""
    slots = {}
    for index, pid in enumerate(publication_ids, 1):
        item_format = create_model(
            f'ScreeningPublication{index}', __base__=ScreeningResponseItem,
            publication_id=(Literal[pid], ...),
        )
        slots[f'publication_{index}'] = (item_format, ...)
    results_format = create_model('ScreeningPublications', **slots)
    return create_model(
        'BatchScreeningResponse', __base__=BatchScreeningResponse,
        results=(results_format, ...),
    )


SCREENING_INSTRUCTIONS = """Evaluate academic publications for PRELIMINARY literature exploration,
not a systematic review. Evaluate EACH publication independently using ONLY its
supplied title and abstract. Do not invent methods, findings, or limitations.

A. RELEVANCE TO THE OVERALL RESEARCH QUESTION
Evaluate relevance to the OVERALL research question,
independently of the existing subquestions.

1 = Not relevant:
No meaningful contribution to the research question.

2 = Weakly relevant:
Related concepts or methods, but no substantive
contribution to answering the research question.

3 = Moderately relevant:
Provides meaningful, potentially transferable insights,
but does not directly investigate a central aspect
of the research question.

4 = Highly relevant:
Directly investigates or provides strong evidence
about at least one central aspect of the research question,
even if that aspect is not represented in the existing
subquestions.

IMPORTANT:
- Do not reduce relevance because a publication addresses
  only one dimension of a broader research question.

B. EVIDENCE EXTRACTION
Extract 1-2 short sentences that concisely describe the publication's key
findings, methods, or contributions relevant to the research question,
supported only by the title or abstract.

Findings can also include gaps or limitations found in the study's own
scope. Treat these as findings, not gaps.

Identify and extract up to 2 gaps between the publication and the
subquestion it addresses.

Gaps will be used to inform future research directions.
If no gaps are identifiable, return an empty list.
The judge must return one gap list per supplied subquestion ID, using [] when no gap is identifiable.
"""


def evaluate_screening_batch(
    research_question: str,
    subquestions: list[dict],
    publications: list[dict],
    tracker: APIUsageTracker | None = None,
) -> BatchScreeningResult:
    """Screen one batch of publication dicts with publication_id/title/abstract.

    The caller controls batch size and number of calls. This function does not
    filter results or decide which research directions deserve exploration.
    """
    if not publications:
        return BatchScreeningResult(results=[])

    expected_ids = [p["publication_id"] for p in publications]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate publication IDs in input batch")
    valid_sq_ids = [sq["id"] for sq in subquestions]
    if len(valid_sq_ids) != len(set(valid_sq_ids)):
        raise ValueError("Duplicate subquestion IDs in input")

    context = {
        "research_question": research_question,
        "publications": [
            {
                "publication_id": p["publication_id"],
                "title": p["title"],
                "abstract": p["abstract"],
                "subquestions": [
                    sq for sq in subquestions
                    if sq["id"] in p.get("retrieved_for_subquestion_ids", [])
                ],
            }
            for p in publications
        ],
    }

    if tracker is not None:
        tracker.check_budget()

    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": SCREENING_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        text_format=_batch_response_format(expected_ids),
        temperature=0,
    )

    if tracker is not None:
        tracker.record_openai_response(response)

    result = response.output_parsed
    if result is None:
        raise ValueError("Screening judge returned no parsed result")

    if isinstance(result, BatchScreeningResponse):
        items = []
        response_items = (
            [getattr(result.results, name) for name in type(result.results).model_fields]
            if isinstance(result.results, BaseModel) else result.results
        )
        for item in response_items:
            ids = [entry.subquestion_id for entry in item.gaps_by_subquestion]
            if len(ids) != len(set(ids)):
                raise ValueError("Duplicate gap subquestion IDs")
            items.append(ScreeningItem(
                **item.model_dump(exclude={"gaps_by_subquestion"}),
                gaps_by_subquestion={
                    entry.subquestion_id: entry.gaps
                    for entry in item.gaps_by_subquestion
                },
            ))
        result = BatchScreeningResult(results=items)

    returned_ids = [item.publication_id for item in result.results]
    if len(returned_ids) != len(expected_ids) or set(returned_ids) != set(expected_ids):
        raise ValueError("Batch screening returned missing, duplicate or unexpected publication IDs")

    valid_sq_set = set(valid_sq_ids)
    for item in result.results:
        if len(item.key_findings) > 3:
            raise ValueError("Too many findings")

        publication = next(
            p for p in publications
            if p["publication_id"] == item.publication_id
        )
        allowed_ids = set(publication.get("retrieved_for_subquestion_ids", []))

        if set(item.gaps_by_subquestion) != allowed_ids:
            raise ValueError("Gap subquestion IDs do not match supplied IDs")

        if any(len(gaps) > 2 for gaps in item.gaps_by_subquestion.values()):
            raise ValueError("Too many gaps for a subquestion")

        if any(
            not gap.strip()
            for gaps in item.gaps_by_subquestion.values()
            for gap in gaps
        ):
            raise ValueError("Empty gap")

    return result
