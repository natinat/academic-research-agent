
from openai import OpenAI
from pydantic import BaseModel
from typing import Literal
from dotenv import load_dotenv
from agent.api_usage import APIUsageTracker

load_dotenv()

client = OpenAI()


class RelevanceResult(BaseModel):
    score: Literal[1, 2, 3, 4, 5]
    justification: str
    key_findings: list[str]
    limitations: list[str]

class BatchRelevanceItem(RelevanceResult):
    publication_id: str


class BatchRelevanceResult(BaseModel):
    results: list[BatchRelevanceItem]


SYSTEM_PROMPT = """
Evaluate the relevance of an academic publication to a research
question, using only its title and abstract.

Scoring rubric:
1 = Not relevant: no meaningful contribution to the research question.
2 = Weakly relevant: related concepts or methods, but no substantive
    contribution to answering the research question.
3 = Moderately relevant: identifiable findings, methods or insights
    that meaningfully inform the research question, even if the
    publication's primary focus differs.
4 = Highly relevant: strongly addresses a central aspect of the
    research question, with directly applicable evidence.
5 = Directly relevant: specifically investigates the research
    question or a very closely related problem.

Principles:
- Evaluate relevance to the complete research question, not keyword overlap.
- Base assessments only on the title and abstract.
- Do not infer findings, methods or applications unsupported by the evidence.
- Research from other domains can be relevant when it offers clearly
  transferable methods or insights.
- Borderline 2 vs 3: assign 3 only when the abstract establishes a
  substantive contribution to the research question.
- Use the examples to calibrate scores.

Return a score and a concise justification grounded in the title and
abstract.

EVIDENCE EXTRACTION
Also extract a concise, reusable evidence assessment. Downstream judges
reuse these fields, so they must faithfully represent the publication.

key_findings: up to 3 findings, methods or contributions relevant to the
research question. Each must be supported by the title or abstract, one
concise sentence, and not invented. Empty list if no relevant evidence.

limitations: up to 2 limitations explicitly stated in the abstract or
clearly identifiable from its scope. Do not invent methodological
weaknesses. Empty list if none identifiable.
"""


FEW_SHOT_EXAMPLES = """
Example 1 — Weakly relevant (2)
Research question: What are the mental health effects of smoking
among young adults?
Title: Smoking Prevalence Among University Students
Abstract: This study surveys smoking frequency and tobacco
consumption patterns among 800 university students.
Score: 2
Justification: Examines smoking in the target population but
provides no evidence about mental health effects.

Example 2 — Moderately relevant (3)
Research question: How can intelligent agents improve academic
literature exploration?
Title: LLM-Based Query Reformulation for Web Search
Abstract: This study evaluates LLM-generated query reformulations
for general web search, reporting improvements in retrieval
precision across several benchmark datasets.
Score: 3
Justification: Provides transferable evidence about query
reformulation, a capability relevant to literature exploration,
although intelligent agents and academic research are not examined.

Example 3 — Directly relevant (5)
Research question: How does remote working affect employee
productivity?
Title: The Effects of Remote Work on Employee Productivity
Abstract: This study compares productivity outcomes for 1,200
employees working remotely and in offices over twelve months,
reporting differences in completed tasks and work quality.
Score: 5
Justification: Directly examines the relationship between remote
working and employee productivity using empirical evidence.
"""


def evaluate_relevance(
    research_question: str,
    title: str,
    abstract: str,
    tracker: APIUsageTracker | None = None,
) -> RelevanceResult:

    if tracker is not None:
        tracker.check_budget()

    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": FEW_SHOT_EXAMPLES,
            },
            {
                "role": "user",
                "content": f"""
Research question:
{research_question}

Publication title:
{title}

Publication abstract:
{abstract}

Evaluate relevance and extract reusable evidence.
""",
            },
        ],
        text_format=RelevanceResult,
        temperature=0,
    )

    if tracker is not None:
        tracker.record_openai_response(response)

    return response.output_parsed

def evaluate_relevance_batch(
    research_question: str,
    publications: list[dict],
    tracker: APIUsageTracker | None = None,
) -> BatchRelevanceResult:
    import json

    if not publications:
        return BatchRelevanceResult(results=[])

    if tracker is not None:
        tracker.check_budget()

    publication_contexts = [
        {
            "publication_id": p["publication_id"],
            "title": p["title"],
            "abstract": p["abstract"],
        }
        for p in publications
    ]

    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {
                "role": "system",
                "content": (
                    SYSTEM_PROMPT
                    + "\nEvaluate each publication independently. "
                    + "Return exactly one result per publication, "
                    + "preserving its publication_id."
                ),
            },
            {
                "role": "user",
                "content": FEW_SHOT_EXAMPLES,
            },
            {
                "role": "user",
                "content": (
                    f"Research question:\n{research_question}\n\n"
                    "Evaluate each publication and extract reusable "
                    "evidence:\n"
                    + json.dumps(
                        publication_contexts,
                        ensure_ascii=False,
                    )
                ),
            },
        ],
        text_format=BatchRelevanceResult,
        temperature=0,
    )

    if tracker is not None:
        tracker.record_openai_response(response)

    result = response.output_parsed

    expected_ids = {
        p["publication_id"] for p in publications
    }
    returned_ids = [
        item.publication_id for item in result.results
    ]

    if (
        len(returned_ids) != len(expected_ids)
        or set(returned_ids) != expected_ids
    ):
        raise ValueError(
            "Batch relevance response has missing, "
            "duplicate or unexpected publication IDs."
        )

    return result