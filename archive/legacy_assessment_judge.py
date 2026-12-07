"""Historical subquestion assessment used by format-2 evaluations.

Uses the baseline's structured output contract, without a second extraction API call.
"""
import json
from dotenv import load_dotenv
from openai import OpenAI
from agent.api_usage import APIUsageTracker
from archive.legacy_planner import ResearchPlan
from agent.baseline_report import BaselineSynthesis, SYNTHESIS_INSTRUCTIONS, synthesis_response_format

ASSESSMENT_FORMAT_VERSION = 2
# Stable import name, now representing the version-2 output contract.
EvidenceAssessment = BaselineSynthesis

load_dotenv()
client: OpenAI | None = None


def _get_client() -> OpenAI:
    global client
    if client is None:
        client = OpenAI()
    return client

ADAPTIVE_ASSESSMENT_INSTRUCTIONS = SYNTHESIS_INSTRUCTIONS + """

ADAPTIVE WORKFLOW — VERIFICATION AND SYNTHESIS IN ONE RESPONSE:
- The supplied screening key_findings and gaps_by_subquestion are provisional
  publication-level extracts, NOT independently established facts.
- First compare each provisional finding and gap with that publication's title
  and abstract. Discard contradicted or unsupported extracts; qualify overstatements,
  population mismatches, outcome mismatches and causal claims. Do not assume a
  screening relevance score proves a finding is supported.
- Then synthesise the verified or appropriately qualified extracts across the
  supplied publications. Do not repeat the same finding as multiple claims.
- Use the abstracts to check the screening extracts, NOT to redo exhaustive
  publication-level extraction. This verification and synthesis are one API call.
- An evidence gap means evidence missing or insufficient IN THE RETRIEVED SAMPLE
  relative to the original research question or a subquestion. It is not a
  claim that the broader literature lacks evidence.
- A limitation means a methodological, measurement, population, setting or
  generalisability constraint that affects confidence in a reported finding.
  Do not duplicate the same statement in both gaps and limitations: express
  distinct implications where warranted.
- Recommendations must address supported gaps or limitations, not speculative
  literature-wide absences. Cite the publications that establish the concern.
- Retrieval associations indicate search targets, not demonstrated support for
  a subquestion. Coverage counts are operational context, not sufficiency proof.
- Keep the EXACT baseline output categories and citation rules. Return only
  the structured synthesis; do not expose internal verification notes.
"""


def evaluate_assessment(
    plan: ResearchPlan,
    publications: list[dict],
    publication_mappings: dict[str, list[str]],
    coverage_counts: dict[str, int],
    execution_status: str,
    tracker: APIUsageTracker | None = None,
) -> EvidenceAssessment | None:
    """One final LLM call; screened extracts are checked against their abstracts."""
    sqids = [sq.id for sq in plan.subquestions]
    if len(sqids) != len(set(sqids)):
        raise ValueError("Duplicate subquestion IDs")
    if set(publication_mappings) - set(sqids):
        raise ValueError("Unknown subquestion IDs in publication mappings")
    if set(coverage_counts) != set(sqids):
        raise ValueError("Coverage counts must include exactly the planned subquestions")
    by_id = {p["publication_id"]: p for p in publications}
    if len(by_id) != len(publications):
        raise ValueError("Duplicate publication IDs")
    if any((p.get("relevance_score") or 0) < 3 for p in publications):
        raise ValueError("Only screened-relevant publications may be assessed")
    for sqid in sqids:
        mapped = publication_mappings.get(sqid, [])
        if set(mapped) - set(by_id):
            raise ValueError(f"Unknown mapped publication for {sqid}")
        if coverage_counts[sqid] != len(set(mapped)):
            raise ValueError(f"Coverage count inconsistent with mappings for {sqid}")

    if not publications:
        return None
    for publication in publications:
        for field in ('title', 'abstract'):
            value = publication.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f'Assessment verification requires a nonempty {field} for every publication.')

    context = {
        "research_question": plan.research_question,
        "subquestions": [sq.model_dump() for sq in plan.subquestions],
        "coverage_counts": coverage_counts,
        "execution_status": execution_status,
        "publications": [
            {
                "publication_id": p["publication_id"],
                "title": p.get("title"),
                "abstract": p.get("abstract"),
                "key_findings": p.get("key_findings", []),
                "gaps_by_subquestion": p.get("gaps_by_subquestion", {}),
                "relevance_score": p.get("relevance_score"),
                "retrieved_for_subquestion_ids": p.get("retrieved_for_subquestion_ids", []),
            }
            for p in publications
        ],
    }
    if tracker is not None:
        tracker.check_budget()
    response = _get_client().responses.parse(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": ADAPTIVE_ASSESSMENT_INSTRUCTIONS},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        text_format=synthesis_response_format(publications),
        temperature=0,
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    if response.output_parsed is None:
        raise ValueError("Assessment Judge returned no parsed result")
    return response.output_parsed
