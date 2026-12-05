#Evaluates all subquestions and overall plan adequacy in a single LLM call

"""Combined subquestion evidence sufficiency and whole-plan adequacy assessment.

Standalone: not yet connected to controller.py. One OpenAI call per assessment.
"""

import json
from typing import Literal

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel

from agent.api_usage import APIUsageTracker
from agent.planner import ResearchPlan

load_dotenv()
client = OpenAI()


class EvidenceGap(BaseModel):
    gap: str
    explanation: str


class SubquestionAssessment(BaseModel):
    subquestion_id: str
    sufficiency_score: Literal[0, 1, 2]
    justification: str
    unresolved_gaps: list[EvidenceGap]
    suggested_search_queries: list[str]


class PlanAssessment(BaseModel):
    decision: Literal["keep_plan", "revise_plan"]
    justification: str
    proposed_changes: list[str]


class AssessmentResult(BaseModel):
    subquestion_assessments: list[SubquestionAssessment]
    plan_assessment: PlanAssessment


ASSESSMENT_INSTRUCTIONS = """You assess evidence for PRELIMINARY academic literature exploration,
not a systematic review. Return two separate assessments in the specified schema.
Base every conclusion on the supplied data; do not invent papers or findings.
Return EXACTLY ONE subquestion_assessment per supplied subquestion ID, with no
extra, missing, or duplicate IDs. Use each supplied ID unchanged. Before
returning, verify the number of assessments equals the number of subquestions
and that their IDs match one-to-one.

A. SUBQUESTION EVIDENCE SUFFICIENCY
For EACH existing subquestion, assess ONLY its mapped publications and its own
search history. The overall research question and plan reasoning describe scope,
not additional supporting evidence. Evidence mapped only to other subquestions
must not increase its score.

Score:
0 = Insufficient: no meaningful supporting evidence, or substantial missing
    foundations prevent a useful preliminary answer.
1 = Partial: meaningful evidence exists, but a SPECIFIC, MATERIAL evidence gap
    prevents a useful preliminary answer to the subquestion.
2 = Sufficient: the available findings support a useful, appropriately qualified
    preliminary answer. More research might improve completeness, but is not
    essential for this limited exploration.

IMPORTANT CALIBRATION:
- Do not require comprehensive coverage, disciplinary diversity, methodological
  variety, consensus, or the absence of study limitations for a score of 2.
- Distinguish (i) limitations OF the included studies, which can be reported in
  a preliminary answer, from (ii) gaps IN the evidence that prevent answering
  the subquestion. For example, false positives in an evaluated screening system
  are a finding/limitation, not automatically a reason to search again.
- FIRST decide whether the findings support a useful, appropriately qualified
  preliminary answer to the actual subquestion. If yes, assign 2, even if the
  answer must acknowledge narrow samples, false positives, or uncertain
  generalisability. Do not demand proof that results generalise across fields
  unless cross-disciplinary generalisability is explicitly the research goal.
- Assign 1 only if a specific ESSENTIAL aspect of the subquestion remains
  unanswerable from the evidence. In the justification, name that aspect and
  explain why a qualified preliminary answer cannot address it. A desirable
  follow-up study or limitation alone is not an essential unanswered aspect.
- If there is no meaningful evidence, assign 0; do not invent supporting
  findings or imply that an unsearched subquestion is structurally absent.
- Treat citation counts as context, not quality measures. Assess recency in
  relation to the topic; do not apply a universal year threshold.
- Extracted findings are abstract-derived. Do not infer that an omitted detail
  is absent from the full publication or the wider literature.
- Suggest 1-3 targeted, nonduplicative search queries for scores 0 or 1;
  suggest no queries for score 2. Identify only material unresolved gaps.

B. WHOLE-PLAN STRUCTURAL ADEQUACY
Before judging the plan, perform an INTERNAL CROSS-PUBLICATION SYNTHESIS.
This synthesis is part of THIS assessment call, not a separate agent, tool,
model call, or output field. Do not simply concatenate the key_findings lists.

SYNTHESIS PROCEDURE (perform before proposing any structural change):
1. Review findings from ALL relevant publications, including publications
   mapped to existing subquestions. Group semantically related findings into
   coherent research themes, regardless of different terminology, populations,
   measurement choices, or publication titles.
2. For each theme, mentally formulate a short evidence-grounded synthesis:
   the shared insight, important differences or contradictions, relevant
   limitations, and supporting publication IDs. Merge repeated ideas, but
   NEVER erase conflicting evidence or pretend that distinct outcomes agree.
   Do not count repeated findings from one publication as independent evidence.
3. Compare EACH synthesised theme with the actual meaning and breadth of ALL
   existing subquestions. Classify it as (a) covered, (b) a narrower aspect of
   an existing question, (c) a partial evidence gap within an existing question,
   or (d) a genuinely distinct, important, unrepresented research direction.
4. Treat categories (a)-(c) as KEEP-PLAN themes: they may inform sufficiency
   judgments or targeted search refinements, but do not justify new questions.
   Only category (d) may justify a plan addition, and only if it is directly
   relevant to the overall research question and supported by concrete evidence.
5. Compare candidate new directions against EACH OTHER. Consolidate overlapping
   candidates into one theme; do not split by minor population subgroup,
   technology subtype, study design, or outcome when an existing broader
   question already accommodates them. Prefer no new question to a redundant one.
6. In the plan_assessment.justification, briefly state the consolidated
   theme(s), their relationship to existing subquestions, and the reason for
   keeping or revising the plan. Include supporting publication IDs for any
   genuinely new direction. Do not claim to have conducted full-text synthesis.

EXAMPLE: Findings about touchscreen use, portable devices, and screen time
may all belong to one digital-media-and-sleep theme. If an existing subquestion
already investigates touchscreen effects on toddler sleep, broader screen-use
findings should normally extend that question's evidence or search queries,
not generate a duplicate subquestion. Likewise, bedtime parental presence is
usually a narrower aspect of an existing parental-involvement question.

Assess the ENTIRE plan using the research question, the plan's stated reasoning,
ALL existing subquestions, and relevant evidence including papers not mapped to
any subquestion. This is a different decision from evidence sufficiency.

Follow this decision sequence INDEPENDENTLY of sufficiency scores:
1. Read EVERY existing subquestion and identify the research dimensions it
   ALREADY covers, regardless of the number of mapped publications or searches.
   Interpret meaning, not just keywords. Broad questions such as "how can
   agents improve retrieval?" already encompass mechanisms, techniques,
   effectiveness, and empirical evaluation of retrieval; these are possible
   evidence needs or search refinements, NOT automatically new subquestions.
2. Use the cross-publication synthesis of ALL relevant papers, including
   unmapped publications. Ask whether any consolidated theme establishes an
   important direction not reasonably addressed by ANY existing subquestion.
3. Separately check for genuine structural issues such as redundant or
   misaligned questions, or evidence-supported reasons to split/replace one.
4. Before selecting revise_plan, apply this mandatory counterfactual:
   "If the existing subquestions had adequate evidence, would this proposed
   structural change STILL be necessary?" If no, choose keep_plan: the issue
   is evidence retrieval, not plan structure.
5. For EACH proposed addition, explicitly compare its topic with all existing
   subquestions. If an existing question already covers it, reject the addition.
   For multiple proposed additions, ensure they represent distinct dimensions
   rather than synonyms or overlapping aspects of one direction. Merge closely
   connected aspects of a single research stage or activity into ONE addition
   (e.g. cross-paper synthesis and research sensemaking can form one question).
   Only separate them if their independent research purpose is clearly justified.
6. Choose revise_plan only for a demonstrated structural issue. In the
   justification, identify the missing or defective dimension, cite the
   supplied evidence where relevant, and explain why existing subquestions
   cannot cover it. Otherwise choose keep_plan.

CRITICAL DISTINCTIONS:
- A subquestion with zero publications is STILL an existing subquestion. Do not
  recommend adding it again. Missing evidence, low coverage, or an unsuccessful
  search is a RETRIEVAL problem, not a plan-structure problem. In particular,
  do NOT add an "empirical evidence" subquestion merely because an existing
  subquestion has only conceptual papers: empirical studies can be sought
  within that existing subquestion.
- Never infer that a dimension is missing merely because there are no papers
  mapped to it. Compare the actual subquestion TEXT before proposing additions.
  If no relevant publications establish a new direction and the existing
  questions are coherent and aligned, keep the plan even when all scores are 0.
  Do not rephrase an existing question into a narrower mechanisms/techniques
  question simply because evidence has not yet been retrieved.
- Conversely, a coherent plan can still omit an important newly revealed
  direction. Do not dismiss relevant unmapped papers solely because the
  existing subquestions are coherent or individually sufficient.
- Example: if the plan covers only retrieval and screening, and multiple
  relevant unmapped papers show agent-assisted cross-paper synthesis and
  sensemaking AFTER screening, that is a distinct direction worth considering
  as an added subquestion. Do not force it into retrieval or screening.
- A single incidental finding need not trigger revision; require a meaningful
  contribution to the overall research question and a justified structural
  change. Avoid unnecessary plan expansion.
- When recommending revise_plan, propose concrete changes aligned with the
  research question and grounded in supplied findings; do not propose an
  existing subquestion under a different name.
- When recommending keep_plan, return an empty proposed_changes list.

Evaluate research needs independently of operational token, API-call, or
iteration limits. Keep justifications concise and evidence-grounded.
"""


def evaluate_assessment(
    plan: ResearchPlan,
    publications: list[dict],
    publication_mappings: dict[str, list[str]],
    search_history: list[dict],
    tracker: APIUsageTracker | None = None,
) -> AssessmentResult:
    """Assess all subquestions and the plan in one LLM call.

    publications may be the current state publication dicts, with key_findings,
    limitations and relevance fields already produced by the screening judge.
    """
    ids = [sq.id for sq in plan.subquestions]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate subquestion IDs in plan")
    unknown = set(publication_mappings) - set(ids)
    if unknown:
        raise ValueError(f"Mappings contain unknown subquestion IDs: {sorted(unknown)}")

    compact_pubs = []
    for p in publications:
        compact_pubs.append({
            "publication_id": p["publication_id"],
            "title": p.get("title"),
            "publication_year": p.get("publication_year"),
            "work_type": p.get("work_type"),
            "cited_by_count": p.get("cited_by_count"),
            "relevance_score": p.get("relevance_score"),
            "relevance_justification": p.get("relevance_justification"),
            "key_findings": p.get("key_findings", []),
            "limitations": p.get("limitations", []),
        })
    by_id = {p["publication_id"]: p for p in compact_pubs}
    if len(by_id) != len(compact_pubs):
        raise ValueError("Duplicate publication IDs")
    for sqid, mapped_ids in publication_mappings.items():
        missing = set(mapped_ids) - set(by_id)
        if missing:
            raise ValueError(f"Unknown publication IDs mapped to {sqid}: {sorted(missing)}")

    subquestion_inputs = []
    for sq in plan.subquestions:
        subquestion_inputs.append({
            "id": sq.id,
            "question": sq.question,
            "supporting_publications": [
                by_id[pid] for pid in publication_mappings.get(sq.id, [])
            ],
            "search_history": [
                r for r in search_history if r.get("subquestion_id") == sq.id
            ],
        })

    mapped_all = {
        pid for values in publication_mappings.values() for pid in values
    }
    unmapped_relevant = [
        p for p in compact_pubs
        if p["publication_id"] not in mapped_all
        and (p.get("relevance_score") or 0) >= 3
    ]

    context = {
        "research_question": plan.research_question,
        "plan_reasoning": plan.reasoning,
        "subquestions": subquestion_inputs,
        "relevant_unmapped_publications": unmapped_relevant,
    }

    if tracker is not None:
        tracker.check_budget()

    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": ASSESSMENT_INSTRUCTIONS},
            {
                "role": "user",
                "content": json.dumps(context, ensure_ascii=False),
            },
        ],
        text_format=AssessmentResult,
        temperature=0,
    )

    if tracker is not None:
        tracker.record_openai_response(response)

    result = response.output_parsed
    if result is None:
        raise ValueError("Assessment judge returned no parsed result")

    actual = [a.subquestion_id for a in result.subquestion_assessments]
    if len(actual) != len(set(actual)) or set(actual) != set(ids):
        raise ValueError(
            f"Assessment subquestion IDs mismatch: expected {ids}, got {actual}"
        )

    return result
