"""Post-loop qualitative evidence assessment; one LLM call, no retrieval decisions."""
import json
from typing import Annotated

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from agent.api_usage import APIUsageTracker

ASSESSMENT_FORMAT_VERSION = 3
ASSESSMENT_MODEL = "gpt-6-luna"
NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class AssessmentModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CitedStatement(AssessmentModel):
    text: NonBlank
    citation_ids: list[NonBlank]


class CriterionAssessment(CitedStatement):
    criterion_id: NonBlank


class EvidenceAssessment(AssessmentModel):
    """Qualitative assessment and concise report content."""

    topic_assessments: list[CriterionAssessment]
    constraint_assessments: list[CriterionAssessment]
    required_evidence_assessment: CriterionAssessment
    treatment_type_assessment: CitedStatement
    executive_summary: CitedStatement
    evidence_sufficient: bool
    synthesised_findings: list[CitedStatement] = Field(max_length=2)
    evidence_strengths: list[CitedStatement] = Field(max_length=2)
    evidence_limitations: list[CitedStatement] = Field(max_length=2)
    evidence_gaps: list[CitedStatement] = Field(max_length=2)
    consistency_assessment: CitedStatement
    future_recommendations: list[CitedStatement] = Field(max_length=2)


ADAPTIVE_ASSESSMENT_INSTRUCTIONS = """
# Role
Assess the retrieved evidence collectively against the research question.
Coverage describes all screened publications; qualitative assessment concerns
only the supplied relevant publications. Do not recalculate coverage, change
screening decisions or initiate retrieval.

# Evidence grounding
- Check screening findings and gaps against titles and abstracts. Discard
  unsupported extracts and qualify overstatements, scope and causal claims.
- Verify that reported findings apply to the population, context and
  other constraints specified in the research question. Independently
  confirmed topic, constraint and evidence matches do not establish
  that the findings jointly satisfy these criteria.
- Do not attribute findings from an unmatched population or context
  to the requested population or context.
- Do not repeat publication-level screening or exhaustive extraction.
- Missing information is not proof that an aspect was not investigated.
- Use title-only records as context, not as evidence of reported findings.

# Qualitative assessment
1. Topics: Assess breadth and depth of findings for each topic.
2. Constraints: Assess applicability to each specified constraint.
   Distinguish full and partial alignment and whether matching
   subgroup findings are reported.
   When assessing numerical constraints, consider both explicit
   numerical values and semantically equivalent descriptions.
   Partial alignment requires overlap beyond a shared boundary
   value. For example, age ranges of 0–5 and 5–12 do not qualify
   as partial alignment, whereas 3–8 and 5–12 do.
   Recognise commonly understood population categories, such as
   infants, toddlers, adolescents and adults, when their meaning
   establishes full or partial alignment with the specified
   constraint.
   Do not require explicit numerical values when semantic
   alignment can be established.
   Do not infer constraint alignment from indirect indicators,
   such as mean age, author affiliation or publication location.
3. Required evidence: Assess directness and strength independently
   of topic and constraint alignment. A positive match does not
   establish overall evidence sufficiency.
4. Treatment types: Assess appropriateness, diversity and balance. Distinguish
   observational exposures from interventions. Greater diversity is not always
   better. State when not applicable or not reported.
5. Findings: Synthesise supported results, preserving context, qualifications
   and positive, negative and null findings.
6. Limitations: Identify factors affecting confidence in or
   applicability of existing findings. Unlike gaps, limitations
   concern existing evidence. Avoid duplication across categories.
7. Strengths: Identify supported evidence strengths, such as direct
   measurement, sample size, complementary findings or methodological
   diversity. Do not merely repeat findings.
   Avoid expressing the same concern in both categories.
8. Evidence sufficient: True only when the evidence supports a
   qualified answer addressing the question and its scope.
   Coverage thresholds alone do not establish sufficiency.

# Report outputs
- Executive summary: Answer the question with relevant qualifications.
- Evidence sufficient: True only when evidence supports a qualified answer
  addressing the question and its scope, regardless of coverage thresholds.
- Synthesised findings: Up to 2 distinct supported findings.
- Evidence strengths: Up to 2 supported strengths.
- Evidence limitations: Up to 2 limitations affecting confidence or applicability.
- Evidence gaps: Up to 2 persistent gaps in the retrieved evidence.
- State each substantive limitation or evidence gap once across both lists.
  Merge overlapping points and retain their supporting citations. Keep distinct
  limitations and gaps separate when they add information.
- Consistency assessment: Describe agreement, contradictions or insufficient comparability in up to 2 sentences.
  Distinguish contradictory findings from insufficient comparability. Differences in populations, settings or
  methodologies do not alone establish inconsistency.
- Future recommendations: Up to 2 directions addressing supported gaps or
  limitations. Advisory only.
Include treatment diversity in strengths, limitations or recommendations where
relevant. Avoid unnecessary repetition; the summary may synthesise key findings.

# Output rules
- Return only the structured assessment, with exactly one assessment per fixed
  criterion using its original ID.
- Limit each statement to 2 concise sentences. Prioritise significance over
  quantity; return empty lists when no items are supported.
- Cite necessary, exact publication IDs without duplicates.
- Cite supporting publications for all publication-derived claims.
- Every synthesised finding must have supporting citations.
- Empty citations are permitted for collection-level metrics,
  unavailable evidence or non-applicable assessments when no
  specific publication supports the statement.
"""


load_dotenv()
client: OpenAI | None = None


def _get_client() -> OpenAI:
    global client
    if client is None:
        client = OpenAI()
    return client


def validate_assessment_output(result: EvidenceAssessment, topic_ids: set[str],
                               constraint_ids: set[str], publication_ids: set[str]) -> None:
    """Validate criterion and citation references against the supplied assessment inputs."""
    for items, expected in ((result.topic_assessments, topic_ids),
                            (result.constraint_assessments, constraint_ids)):
        ids = [item.criterion_id for item in items]
        if len(ids) != len(expected) or set(ids) != expected:
            raise ValueError("Assessment must include each fixed criterion exactly once")
    if result.required_evidence_assessment.criterion_id != "E1":
        raise ValueError("Required evidence assessment must use E1")
    statements = [*result.topic_assessments, *result.constraint_assessments,
                  result.required_evidence_assessment, result.treatment_type_assessment,
                  result.executive_summary, *result.synthesised_findings,
                  *result.evidence_strengths, *result.evidence_limitations,
                  *result.evidence_gaps, result.consistency_assessment,
                  *result.future_recommendations]
    for item in statements:
        if set(item.citation_ids) - publication_ids:
            raise ValueError("Assessment cites an unknown publication ID")
        if len(item.citation_ids) != len(set(item.citation_ids)):
            raise ValueError("Duplicate citation IDs in assessment statement")
    # A finding needs a traceable source. An absence of evidence across
    # the collection may have no individual publication to cite.
    if any(not item.citation_ids for item in result.synthesised_findings):
        raise ValueError("Synthesised findings require publication citations")


def evaluate_assessment(
    research_question: str,
    analysis: dict,
    publications: list[dict],
    coverage: dict,
    tracker: APIUsageTracker | None = None,
) -> EvidenceAssessment | None:
    """Consume serialized fixed criteria, relevant publications and final coverage.

    Caller supplies Controller-selected relevant publications and the final
    CoverageSnapshot.model_dump(mode='json'). No coverage is recalculated.
    """
    if not publications:
        return None
    topics = analysis["topics"]
    constraints = analysis["constraints"]
    evidence = analysis["required_evidence"]
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("Required evidence must be supplied")
    topic_ids = {t["topic_id"] for t in topics}
    constraint_ids = {c["constraint_id"] for c in constraints}
    expected = topic_ids | constraint_ids | {"E1"}
    if not topics or len(expected) != len(topics) + len(constraints) + 1:
        raise ValueError("Missing topics or duplicate criterion IDs")
    coverage_ids = [c["criterion_id"] for c in coverage["criteria"]]
    if len(coverage_ids) != len(expected) or set(coverage_ids) != expected:
        raise ValueError("Final coverage must contain every fixed criterion exactly once")
    publication_ids = {p["publication_id"] for p in publications}
    if len(publication_ids) != len(publications):
        raise ValueError("Duplicate publication IDs")
    # Reject accidental inclusion of the full retrieval pool. Coverage uses
    # all screened papers, but synthesis must respect the Controller selection.
    if any(p.get("is_relevant") is not True for p in publications):
        raise ValueError("Only Controller-selected relevant publications may be assessed")
    fields = ("publication_id", "title", "abstract", "screening_basis",
              "topic_matches", "constraint_matches", "evidence_match",
              "key_findings", "publication_gaps", "research_methodology",
              "treatment_type", "treatment_types", "relevance_score", "relevance_category")
    context = {
        "research_question": research_question,
        "topics": topics,
        "constraints": constraints,
        "required_evidence": {"criterion_id": "E1", "description": evidence},
        "coverage": coverage,
        "publications": [{k: p[k] for k in fields if k in p} for p in publications],
    }
    if tracker is not None:
        tracker.check_budget()
    response = _get_client().responses.parse(
        model=ASSESSMENT_MODEL,
        input=[{"role": "system", "content": ADAPTIVE_ASSESSMENT_INSTRUCTIONS},
               {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
        text_format=EvidenceAssessment,
        temperature=0,
        reasoning={"effort": "none"},
        service_tier="default",
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    result = response.output_parsed
    if result is None:
        raise ValueError("Assessment Judge returned no parsed result")
    validate_assessment_output(result, topic_ids, constraint_ids, publication_ids)
    return result
