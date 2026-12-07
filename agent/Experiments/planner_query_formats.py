"""Historical Q0–Q4 planner preserved for query-format and comparison runs."""

import json
import os
import re
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from agent.api_usage import APIUsageTracker

SearchStrategy = Literal["Q0", "Q1", "Q2", "Q3", "Q4"]
client: OpenAI | None = None


class PlannerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    research_question: str
    search_strategy: SearchStrategy
    identified_issues: list[str] = Field(default_factory=list)
    previous_queries: list[str] = Field(default_factory=list)

    @field_validator("research_question")
    @classmethod
    def require_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Research question cannot be empty.")
        return value


class QueryPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    justification: str

    @field_validator("query", "justification")
    @classmethod
    def require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Query and justification must be nonempty.")
        return value


PLANNER_SYSTEM_PROMPT = """Formulate one query for preliminary academic literature
exploration using the standard OpenAlex search endpoint. The Controller assigns
search_strategy. Apply that strategy exactly.

The research_question is the original, fixed research question. Use identified_issues
and previous_queries to address retrieval problems where possible within the assigned
strategy. Keep the original intent, essential concepts and explicit population,
numerical, geographical, temporal and domain constraints. Do not invent requirements
or introduce unsupported concepts. Avoid reproducing previous queries for Q1–Q4.
When identified_issues includes requery_instructions, prioritize those coverage gaps
and use the supplied topic IDs, criterion definitions and diagnostics to choose search terms.

Q0 — Original question
Use the research question exactly as provided. The application handles this strategy.

Q1 — Extracted concepts
Remove unnecessary interrogative wording and non-essential language. Keep essential
concepts, meaningful multiword expressions and explicit constraints. Use the original
terminology without quotation marks, synonyms, alternative terms or Boolean operators.

Q2 — Phrase search
Extract the essential concepts and keep the original terminology. Enclose meaningful
multiword phrases in straight double quotation marks and leave single words unquoted.
Preserve explicit constraints. Do not introduce synonyms, alternatives or explicit
Boolean operators.

Q3 — Boolean search
Use uppercase Boolean operators for the relationships between essential concepts and
constraints. Use parentheses for alternatives where necessary and straight double
quotation marks for meaningful multiword phrases. Keep original terminology without
synonym expansion. Avoid unnecessary restrictions. When outcomes are independently
relevant, group them as alternatives unless joint evidence is required.

Q4 — Boolean expansion
Follow Q3. Add established synonyms, spelling variations or equivalent terms where
useful. Group equivalents with OR and connect required concept groups with AND.
Keep related but distinct concepts separate and preserve the specificity of every
explicit constraint. Avoid expansion into unrelated topics.

Illustrative formulations. Adapt the query to the actual question and retrieval issues.

Research question: How does remote working affect employee productivity and wellbeing?
Q0: How does remote working affect employee productivity and wellbeing?
Q1: remote working employee productivity wellbeing
Q2: "remote working" "employee productivity" wellbeing
Q3: "remote working" AND (productivity OR wellbeing)
Q4: ("remote working" OR telework OR "working from home") AND (productivity OR wellbeing OR "well-being")

Research question: What are the sleeping habits of children aged 1 to 3 years?
Q0: What are the sleeping habits of children aged 1 to 3 years?
Q1: sleeping habits children aged 1 to 3 years
Q2: "sleeping habits" children "1 to 3 years"
Q3: "sleeping habits" AND children AND "1 to 3 years"
Q4: ("sleeping habits" OR "sleep patterns" OR "sleep behaviour" OR "sleep behavior") AND children AND ("1 to 3 years" OR "1-3 years" OR "12 to 36 months")
Preserve the age constraint. Preschool children is a broader population.

Research question: How has fraud detection in the financial sector evolved from rule-based systems to machine learning approaches?
Q0: How has fraud detection in the financial sector evolved from rule-based systems to machine learning approaches?
Q1: fraud detection financial sector rule-based systems machine learning
Q2: "fraud detection" "financial sector" "rule-based systems" "machine learning"
Q3: "fraud detection" AND "financial sector" AND ("rule-based systems" OR "machine learning")
Q4: "fraud detection" AND ("financial sector" OR "financial services" OR "financial industry") AND ("rule-based systems" OR "rule-based approaches" OR "machine learning")
Preserve machine learning as a specific concept. Artificial intelligence is broader.

Return only the query and a concise justification of how it was formulated and how
it addresses any applicable identified issues.
"""


def _query_key(value: str) -> str:
    return " ".join(value.casefold().split())


class DuplicateQueryError(ValueError):
    def __init__(self, plan: QueryPlan):
        super().__init__("Planner returned a previously executed search query.")
        self.plan = plan


def plan_research(
    request: PlannerRequest, tracker: APIUsageTracker | None = None, *, model: str | None = None,
) -> QueryPlan:
    """Apply the assigned strategy within the existing API usage budget."""
    global client
    if request.search_strategy == "Q0":
        return QueryPlan(
            query=request.research_question,
            justification="Q0 uses the original research question verbatim.",
        )

    if tracker is not None:
        tracker.check_budget()
    if client is None:
        load_dotenv()
        client = OpenAI(max_retries=0)
    model = model or os.getenv("PLANNER_MODEL") or "gpt-6-luna"
    settings = {"reasoning": {"effort": "none"}, "service_tier": "default"} if (
        model == "gpt-6-luna" or model.startswith("gpt-6-luna-")
    ) else {}
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(request.model_dump(), ensure_ascii=False)},
        ],
        text_format=QueryPlan,
        temperature=0,
        **settings,
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    if response.output_parsed is None:
        raise ValueError("Planner returned no structured query plan.")
    plan = QueryPlan.model_validate(response.output_parsed)
    segments = plan.query.split('"')
    if len(segments) % 2 == 0 or any(mark in plan.query for mark in ("“", "”")):
        raise ValueError("Use balanced straight double quotes for search phrases.")
    if request.search_strategy == "Q1" and len(segments) > 1:
        raise ValueError("Q1 does not allow phrase quotes.")
    if request.search_strategy in {"Q1", "Q2"} and re.search(r"\b(?:AND|OR|NOT)\b", " ".join(segments[::2])):
        raise ValueError("Q1 and Q2 do not allow explicit Boolean operators.")
    if _query_key(plan.query) in {_query_key(query) for query in request.previous_queries}:
        raise DuplicateQueryError(plan)
    return plan
