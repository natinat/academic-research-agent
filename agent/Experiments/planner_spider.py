"""Structured query generation for the standalone adaptive search experiment."""

import re
from pathlib import Path
from typing import Callable, Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, model_validator

Strategy = Literal["S1", "S2", "S3"]
HistoryStrategy = Literal["S0", "S1", "S2", "S3"]

STRATEGY_INSTRUCTIONS: dict[Strategy, str] = {
    "S1": """Boolean concept search:
1. Identify the substantive concepts in the original research question. Distinguish
   mandatory concepts from independently relevant outcomes, interventions or comparison
   groups. Do not make generic relationship words (impact, influence, effect, factors,
   determinants) mandatory unless they meaningfully distinguish the requested evidence.
2. Expand each concept using up to three academically appropriate terms in total,
   including the original term. Apply the semantic equivalence rules below; do not
   invent alternatives to fill the limit.
3. Apply the Boolean formulation rules below. A paper need not address every independent
   outcome or comparison group to contribute relevant evidence.
4. For no results or low retrieval yield, prioritise recall: use valid equivalent terms
   and avoid unnecessary mandatory concept blocks. For low relevance, prioritise precision:
   use specific, unambiguous terminology and retain necessary domain context. In either
   case preserve the original research scope and explicit constraints.
5. Address the current trigger and explain how the formulation responds to it.""",
    "S2": """Targeted Boolean search:
1. Identify the explicit evidence gap and formulate a query that directly targets it.
2. Retain the defining concepts and explicit constraints applicable to the gap. Do not
   require unrelated independent outcomes to appear in the same publication.
3. Apply the semantic equivalence and Boolean formulation rules below. Distinct aspects
   of the gap may be alternatives if each independently contributes relevant evidence;
   do not present those aspects as synonyms.
4. Avoid generic mandatory relationship words unless necessary to distinguish the evidence.
5. Use previous searches to avoid repeating an ineffective approach. Explain how the new
   query targets the gap without introducing new research objectives.""",
    "S3": """Semantic search:
1. Express the remaining information need as a concise, connected natural-language query.
2. Consider the original question, the evidence gap if supplied, and previous search attempts.
3. Preserve the original scope and explicit constraints. Do not broaden or substitute concepts.
4. Do not use Boolean operators or disconnected keyword lists.
5. Explain how semantic retrieval addresses the current trigger. A change of retrieval
   mechanism can be meaningful even when the wording resembles an earlier standard query.""",
}

PLANNER_SYSTEM_PROMPT = """You formulate requery candidates for a preliminary academic literature
exploration experiment. The Controller assigns the strategy. Follow that assignment and its
instructions. Query generation is your role; strategy selection, subquestion generation and
evidence assessment are handled elsewhere.

Inputs:
- iteration is the current search attempt number. Echo it in the output.
- research_question is the original question. Preserve its defining concepts, relationships,
  population, named entities, outcomes and explicit restrictions.
- trigger_scenario explains why another search was requested.
- evidence_gap gives the specific remaining information need when one was identified.
- search_strategy is the assigned approach. Echo it in the output.
- requery_instructions contain the detailed rules for that approach.
- search_history lists earlier iterations, their triggers and strategies, and the queries used.
  Read these together to see how prior searches approached the question. Address the current
  trigger with a meaningfully different query when appropriate. For standard search, avoid
  cosmetic rewrites and repeat queries. Semantic search can use the same wording as a standard
  search because it uses a different mechanism, but avoid repeating a prior semantic query.
- max_queries is a hard limit on the number of queries to return.

S0 is the initial direct search and only appears in history. S1 is Boolean concept search for
low yield or relevance. S2 is targeted Boolean search for a known evidence gap. S3 uses semantic
search when Boolean attempts stagnate or duplication is high.

Semantic equivalence rules (S1 and S2):
- Alternatives within a synonym group must preserve the meaning and specificity of the original
  concept. Do not substitute broader or narrower categories, related outcomes or ambiguous terms.
- Preserve explicit numerical, demographic, temporal and domain-specific constraints. If no
  suitable equivalent exists, retain the original term without expansion.
- Acceptable examples: remote working / telecommuting; employee productivity / worker productivity.
- Unacceptable examples: children aged 1-3 / young children (broader age range);
  employee productivity / output (ambiguous and broader); employee wellbeing / job satisfaction
  (related but distinct); machine learning / deep learning (narrower category).
- A near-equivalent is acceptable only if it preserves the constraints in the particular question.
  For example, adolescents alone must not replace an explicitly specified teenage age range.

Boolean formulation rules (S1 and S2):
- Use OR within groups of equivalent terms and parentheses around alternatives.
- Use AND between concepts that must coexist for a publication to be relevant. Use OR between
  independently relevant outcomes or comparison groups when evidence on either can contribute
  to answering the question. Keep these alternatives distinct from synonym expansion.
- For example, a question about remote working, employee productivity and employee wellbeing
  may use ("remote working" OR telecommuting) AND ("employee productivity" OR "employee wellbeing")
  when evidence on either outcome is relevant. Require both outcomes only when their joint
  occurrence is essential to the question.
- Always enclose multi-word search terms in double quotation marks. Use uppercase Boolean
  operators outside quoted terms and balanced parentheses. This formatting rule applies only
  to Boolean queries, not semantic search.

Final self-check before returning (within the same response):
- Does the query preserve the original research scope and all applicable explicit constraints?
- For Boolean queries, are synonym alternatives semantically equivalent, independently relevant
  concepts combined appropriately, unnecessary mandatory terms excluded, and all multi-word
  search terms quoted?
- Does the query address the current trigger and any targeted evidence gap?
- Does it offer a meaningful change relative to prior searches, considering the retrieval mechanism?
- Does it comply with the assigned strategy and query budget?
Revise the query before returning if any check fails.

Use the supplied observations and gap without inventing evidence or adding research objectives.
Return the iteration, assigned strategy, queries with a justification for each, and overall
reasoning. Explain how the query addresses the trigger and relevant previous attempts. If no valid
query can be generated, return an empty query list and explain why in reasoning.
"""


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchHistoryEntry(StrictModel):
    iteration: int = Field(ge=1)
    trigger_scenario: str | None
    search_strategy: HistoryStrategy
    queries: list[str] = Field(min_length=1, max_length=1)

    @model_validator(mode="after")
    def validate_entry(self):
        if not self.queries[0].strip():
            raise ValueError("History queries must be nonblank.")
        if self.iteration == 1:
            if self.search_strategy != "S0" or self.trigger_scenario is not None:
                raise ValueError("Iteration 1 must use S0 with no trigger.")
        elif self.search_strategy == "S0" or not (self.trigger_scenario or "").strip():
            raise ValueError("Prior requeries require a requery strategy and a trigger.")
        return self


class PlannerRequeryRequest(StrictModel):
    iteration: int = Field(ge=2)
    research_question: str
    trigger_scenario: str
    evidence_gap: str | None = None
    search_strategy: Strategy
    requery_instructions: str
    search_history: list[SearchHistoryEntry]
    max_queries: Literal[1] = 1

    @model_validator(mode="after")
    def validate_request(self):
        if not self.research_question.strip() or not self.trigger_scenario.strip():
            raise ValueError("Research question and trigger must be nonblank.")
        if self.evidence_gap is not None and not self.evidence_gap.strip():
            raise ValueError("Evidence gap must be nonblank when supplied.")
        if self.search_strategy == "S2" and self.evidence_gap is None:
            raise ValueError("S2 requires an explicit evidence gap.")
        if self.requery_instructions != STRATEGY_INSTRUCTIONS[self.search_strategy]:
            raise ValueError("Use the authoritative instructions for the assigned strategy.")
        validate_history(self.research_question, self.search_history, self.iteration)
        return self


def validate_history(
    question: str, history: list[SearchHistoryEntry], next_iteration: int
) -> None:
    if [entry.iteration for entry in history] != list(range(1, next_iteration)):
        raise ValueError("History must contain every prior iteration in order.")
    if not history or history[0].queries != [question]:
        raise ValueError("S0 must use the unchanged original question.")


class RequeryQuery(StrictModel):
    query: str
    justification: str


class RequeryPlan(StrictModel):
    iteration: int
    search_strategy: Strategy
    queries: list[RequeryQuery]
    reasoning: str


class SpiderConcept(StrictModel):
    id: str
    component: Literal["S", "PI", "D", "E", "R", "CONTEXT"]
    source_text: str
    terms: list[str]


class SpiderAnalysis(StrictModel):
    concepts: list[SpiderConcept]
    # Each block contains alternative concept IDs; all blocks are mandatory.
    required_blocks: list[list[str]]
    justification: str


class SpiderDraft(StrictModel):
    iteration: int
    search_strategy: Strategy
    analysis: SpiderAnalysis | None
    reasoning: str


class SpiderRequeryPlan(RequeryPlan):
    spider_analysis: SpiderAnalysis | None = None


SPIDER_SYSTEM_PROMPT = """You are the query planning component of a preliminary academic
literature exploration agent. The controller selects S1 or S2; do not change it.
Use an adapted SPIDER framework to identify concepts, not to write a Boolean string.
S = Sample; PI = Phenomenon of Interest; D = Design; E = Evaluation (outcomes,
experiences or effects); R = Research type. CONTEXT is an additional category for
explicit domain or setting constraints not naturally represented by SPIDER.
Do not invent missing components, methods, research types or population restrictions.
For S1 use the original question; for S2 target the supplied evidence gap while
retaining applicable original constraints. Read trigger and history. For low yield
avoid unnecessary mandatory blocks; for low relevance retain specific domain context.
Extract substantive concepts with unique IDs and verbatim source_text from the question
or gap. Supply one to three unquoted equivalent search terms per concept; do not force
synonyms. Preserve specificity: output is not equivalent to employee productivity,
young children is not equivalent to children aged 1-3, AI is not equivalent to ML.
Do not make generic relationship words such as influence or effect mandatory.
Represent Boolean logic as required_blocks: AND between blocks, OR between concept
IDs within each block, OR between terms within each concept. Independent outcomes
belong in the same alternative block unless joint evidence is explicitly required.
For example remote work and productivity and wellbeing can be represented as
[[remote_work], [productivity, wellbeing]]. Include finance as a mandatory context
for financial fraud detection. Keep nighttime sleep when targeting a nighttime gap.
Every extracted concept must appear exactly once in the blocks. Do not output raw
Boolean syntax in terms. Python handles quoting and parentheses. Explain how the
structure addresses the trigger and previous searches. Echo iteration and strategy.
If no valid plan exists, return null analysis and explain why. The request's strategy
instructions describe the search objective; this system prompt defines the structured
output instead of a final query string. Return only the specified structured output.

Semantic equivalence rules (S1 and S2):
- Alternatives within a synonym group must preserve the meaning and specificity of the original
  concept. Do not substitute broader or narrower categories, related outcomes or ambiguous terms.
- Preserve explicit numerical, demographic, temporal and domain-specific constraints. If no
  suitable equivalent exists, retain the original term without expansion.
- Acceptable examples: remote working / telecommuting; employee productivity / worker productivity.
- Unacceptable examples: children aged 1-3 / young children (broader age range);
  employee productivity / output (ambiguous and broader); employee wellbeing / job satisfaction
  (related but distinct); machine learning / deep learning (narrower category).
- A near-equivalent is acceptable only if it preserves the constraints in the particular question.
  For example, adolescents alone must not replace an explicitly specified teenage age range.

Boolean formulation rules (S1 and S2):
- Use OR within groups of equivalent terms and parentheses around alternatives.
- Use AND between concepts that must coexist for a publication to be relevant. Use OR between
  independently relevant outcomes or comparison groups when evidence on either can contribute
  to answering the question. Keep these alternatives distinct from synonym expansion.
- For example, a question about remote working, employee productivity and employee wellbeing
  may use ("remote working" OR telecommuting) AND ("employee productivity" OR "employee wellbeing")
  when evidence on either outcome is relevant. Require both outcomes only when their joint
  occurrence is essential to the question.
- Python enforces double quotation marks for multi-word terms, uppercase Boolean operators
  and balanced parentheses. Return unquoted terms and structured blocks, not Boolean syntax.

Final self-check before returning (within the same response):
- Does the query preserve the original research scope and all applicable explicit constraints?
- For Boolean queries, are synonym alternatives semantically equivalent, independently relevant
  concepts combined appropriately, unnecessary mandatory terms excluded, and all terms supplied without raw Boolean syntax for Python to format?
- Does the query address the current trigger and any targeted evidence gap?
- Does it offer a meaningful change relative to prior searches, considering the retrieval mechanism?
- Does it comply with the assigned strategy and query budget?
Revise the structured analysis before returning if any check fails.

"""


def build_spider_query(analysis: SpiderAnalysis, request: PlannerRequeryRequest) -> str:
    concepts = {}
    sources = (request.research_question.casefold(), (request.evidence_gap or "").casefold())
    for concept in analysis.concepts:
        if not concept.id.strip() or concept.id in concepts:
            raise ValueError("Concept IDs must be unique and nonblank.")
        source_text = concept.source_text.casefold()
        if not source_text.strip() or not any(source_text in source for source in sources):
            raise ValueError("Concept source_text must occur in the question or gap.")
        if not 1 <= len(concept.terms) <= 3:
            raise ValueError("Each concept requires one to three terms.")
        terms = []
        for raw in concept.terms:
            term = " ".join(raw.split())
            if not term or re.search(r'["()\\]|\b(?:AND|OR|NOT)\b', term):
                raise ValueError("Search terms must be nonblank and contain no Boolean syntax.")
            if term.casefold() in [t.strip('"').casefold() for t in terms]:
                raise ValueError("Duplicate term in concept.")
            terms.append(f'"{term}"' if " " in term else term)
        concepts[concept.id] = "(" + " OR ".join(terms) + ")" if len(terms) > 1 else terms[0]
    ids = [cid for block in analysis.required_blocks for cid in block]
    if not ids or any(not block for block in analysis.required_blocks) or len(ids) != len(set(ids)) or set(ids) != set(concepts):
        raise ValueError("Every concept must occur exactly once in nonempty blocks.")
    if not analysis.justification.strip():
        raise ValueError("Missing SPIDER justification.")
    blocks = ["(" + " OR ".join(concepts[cid] for cid in block) + ")" if len(block) > 1 else concepts[block[0]] for block in analysis.required_blocks]
    return " AND ".join(blocks)


def _query_key(query: str, strategy: HistoryStrategy) -> tuple[bool, str]:
    return strategy == "S3", " ".join(query.casefold().split())


def validate_plan(request: PlannerRequeryRequest, plan: RequeryPlan) -> None:
    if plan.iteration != request.iteration or plan.search_strategy != request.search_strategy:
        raise ValueError("Planner changed the iteration or assigned strategy.")
    if len(plan.queries) > request.max_queries:
        raise ValueError("Planner exceeded the query budget.")
    if not plan.reasoning.strip():
        raise ValueError("Missing overall reasoning.")
    seen = {
        _query_key(query, entry.search_strategy)
        for entry in request.search_history
        for query in entry.queries
    }
    for item in plan.queries:
        if not item.query.strip() or not item.justification.strip():
            raise ValueError("Query and justification must be nonblank.")
        key = _query_key(item.query, plan.search_strategy)
        if key in seen:
            raise ValueError("Duplicate query for the same retrieval mechanism.")
        seen.add(key)


def _plan_direct(
    request: PlannerRequeryRequest,
    *,
    client: OpenAI | None = None,
    model: str = "gpt-4o-mini",
    record_response: Callable[[object], None] | None = None,
) -> RequeryPlan:
    if client is None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        client = OpenAI(max_retries=0)
    # Create separately so the evaluation can record the response even if parsing fails.
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": request.model_dump_json()},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": RequeryPlan.__name__,
                "schema": RequeryPlan.model_json_schema(),
                "strict": True,
            }
        },
        temperature=0,
    )
    if record_response is not None:
        record_response(response)
    if response.status != "completed" or not response.output_text:
        raise ValueError("Planner returned no complete structured plan.")
    plan = RequeryPlan.model_validate_json(response.output_text)
    validate_plan(request, plan)
    return plan

def plan_requery(
    request: PlannerRequeryRequest,
    *,
    client: OpenAI | None = None,
    model: str = "gpt-4o-mini",
    record_response: Callable[[object], None] | None = None,
    record_draft: Callable[[SpiderDraft], None] | None = None,
    record_query: Callable[[str], None] | None = None,
) -> RequeryPlan:
    if not isinstance(request, PlannerRequeryRequest):
        raise TypeError("Use a SPIDER Planner request.")
    if request.search_strategy == "S3":
        return _plan_direct(request, client=client, model=model, record_response=record_response)
    if client is None:
        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
        client = OpenAI(max_retries=0)
    response = client.responses.create(
        model=model,
        input=[{"role": "system", "content": SPIDER_SYSTEM_PROMPT},
               {"role": "user", "content": request.model_dump_json()}],
        text={"format": {"type": "json_schema", "name": "SpiderDraft",
                         "schema": SpiderDraft.model_json_schema(), "strict": True}},
        temperature=0,
    )
    if record_response is not None:
        record_response(response)
    if response.status != "completed" or not response.output_text:
        raise ValueError("Planner returned no complete structured plan.")
    draft = SpiderDraft.model_validate_json(response.output_text)
    if record_draft is not None:
        record_draft(draft)
    queries = []
    if draft.analysis is not None:
        query = build_spider_query(draft.analysis, request)
        if record_query is not None:
            record_query(query)
        queries.append(RequeryQuery(query=query, justification=draft.analysis.justification))
    plan = SpiderRequeryPlan(iteration=draft.iteration, search_strategy=draft.search_strategy,
                            queries=queries, reasoning=draft.reasoning, spider_analysis=draft.analysis)
    validate_plan(request, plan)
    return plan
