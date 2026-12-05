
# Zero-shot Sufficiency judge for academic publications using OpenAI's API.

# 1. Imports and client initialization
from typing import Literal
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from agent.api_usage import APIUsageTracker

load_dotenv()
client = OpenAI()

# 2. Structured output definitions
class EvidenceGap(BaseModel):
    gap: str
    explanation: str


class SufficiencyResult(BaseModel):
    sufficiency_score: Literal[0, 1, 2]
    justification: str
    unresolved_gaps: list[EvidenceGap]
    recommended_action: Literal[
        "refine_search",
        "revise_plan",
        "stop"
    ]
    suggested_search_queries: list[str]
    suggested_subquestion_revision: str | None
    action_reasoning: str



# 3. LLM instructions
EVIDENCE_METADATA_INSTRUCTIONS = """
Evaluate whether the retrieved publications give sufficient evidence
for the current subquestion of a research question. The goal is
preliminary literature exploration, not a systematic review.

SCOPE
- Judge only against the current subquestion; use the research question
  for context only.
- Do not treat topics covered by other subquestions as gaps.
- Recommend more retrieval only for gaps that materially affect
  answering this subquestion.
- Use only the supplied titles, structured assessments, metadata,
  relevance scores, coverage information and retrieval history.
  Key findings and limitations were extracted from abstracts by the
  relevance judge; omitted information may exist in the originals.

CRITERIA
1. Recency
- Judge recency per subquestion; separate foundational research from
  topics needing recent empirical evidence.
- Flag recent-evidence gaps when relevant. No universal year cutoff.

2. Citations
- Contextual only, not a direct indicator of quality.
- Account qualitatively for publication age; do not penalise recent
  publications for few citations.
- Do not infer scholarly impact or percentiles without comparison data.

3. Relevance and sufficiency
- Relevance scores (1-4: 1 not relevant, 2 weakly relevant,
  3 moderately relevant, 4 highly relevant) reflect the
  overall research question, not necessarily the subquestion.
- Assess each publication's contribution to the subquestion from its
  title, key findings, relevance justification and limitations.
- Check that the most important aspects of the subquestion are supported.
- Relevance scores, citation counts and publication quantity are not
  measures of quality or sufficiency.
- A highly relevant publication may still provide insufficient evidence
  for the subquestion; judge sufficiency from the actual findings.
- Use the supplied coverage information; do not recalculate it.
- Identify specific unresolved gaps (missing perspectives, methods,
  empirical findings, recent developments) that materially affect a
  preliminary answer. Distinguish gaps in the retrieved evidence from
  gaps in the wider literature.
- Do not add research objectives merely to justify retrieval.

SUFFICIENCY SCORE (one per subquestion)
0 = Insufficient: publications do not meaningfully address the
    subquestion, or substantial gaps prevent a useful preliminary
    assessment.
1 = Partial: meaningful evidence, but important gaps remain that could
    materially improve the preliminary assessment.
2 = Sufficient: adequate, relevant, appropriately current evidence for
    a useful preliminary assessment; further retrieval not essential.
- 2 does not imply comprehensive coverage or consensus. Do not require
  every perspective or study type. If a useful preliminary answer is
  supported, assign 2 even if more research could add completeness.
- Reserve 1 for gaps that materially limit answer quality.

RECOMMENDED ACTION (exactly one)
refine_search: subquestion is clear and well scoped but important gaps
remain.
- Identify the gaps; suggest 1-3 targeted queries (alternative
  terminology, narrower focus, missing perspectives) and explain how
  they address the gaps.
- Do not repeat previously unsuccessful queries without meaningful change.

revise_plan: the subquestion itself needs reformulation, or retrieved
findings show the plan should change. Examples:
- Subquestion combines distinct objectives, or is poorly aligned with
  the research question.
- Repeated retrieval failed and the history points to a specific problem
  with the subquestion's scope or formulation.
- Evidence reveals an important dimension not represented by existing
  subquestions, suggests replacing/reformulating a subquestion, or
  reveals distinct directions warranting separate subquestions.
When recommending:
- Cite the specific findings that justify the change.
- Explain why refining the search would not suffice.
- Propose a concrete new, revised or replacement subquestion aligned
  with the overall research question.
- Do not recommend it merely because evidence is insufficient, few
  publications were retrieved, or the subquestion is broad/ambiguous.

stop: subquestion is appropriately formulated and evidence suffices for
preliminary exploration. This does not imply a comprehensive review.

DECISION ORDER
1. Evaluate the evidence for the current subquestion.
2. If specific findings reveal a significant new research direction
   that requires changing the research plan, and refining the existing
   search would not suffice, recommend revise_plan.
3. Else if evidence is sufficient for preliminary exploration,
   recommend stop.
4. Else recommend refine_search.

Base recommendations on research needs, not operational constraints;
the Python controller applies the final decision with API-call,
iteration and token limits.

OUTPUT
- Sufficiency score (0-2)
- Brief evidence-grounded justification
- Specific unresolved gaps
- Recommended action and reasoning
- refine_search: 1-3 suggested queries; otherwise an empty list
- revise_plan: suggested subquestion reformulation; otherwise null
Do not invent findings, missing studies or unsupported conclusions.
"""

# 4. Function that calls the LLM
def evaluate_sufficiency(
    research_question: str,
    subquestion: str,
    coverage_percentage: float,
    publications: list[dict],
    retrieval_history: str = "No previous retrieval history provided.",
    tracker: APIUsageTracker | None = None,
) -> SufficiencyResult:

    import json
    publication_contexts = [
    {
        "publication_id": p["publication_id"],
        "title": p["title"],
        "publication_year": p.get("publication_year"),
        "cited_by_count": p.get("cited_by_count"),
        "work_type": p.get("work_type"),
        "relevance_score": p.get("relevance_score"),
        "relevance_justification": p.get("relevance_justification"),
        "key_findings": p.get("key_findings", []),
        "limitations": p.get("limitations", []),
    }
    for p in publications
    ]
   
    user_prompt = f"""
Research question:
{research_question}

Subquestion:
{subquestion}

Overall subquestion coverage:
{coverage_percentage}%

Supporting publications:
{json.dumps(publication_contexts, ensure_ascii=False)}

Retrieval history:
{retrieval_history}

Evaluate the sufficiency of the available evidence
for this subquestion.
"""
    if tracker is not None:
        tracker.check_budget()
    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {
                "role": "system",
                "content": EVIDENCE_METADATA_INSTRUCTIONS,
            },
            {
                "role": "user",
                "content": user_prompt,
            },
        ],
        text_format=SufficiencyResult,
        temperature=0,
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    return response.output_parsed