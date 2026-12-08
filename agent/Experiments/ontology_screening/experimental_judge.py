"""Pinned criterion judge used by the recorded ontology screening experiment."""

import json
from typing import Literal, Self, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, create_model, model_validator

from agent.api_usage import APIUsageTracker
from agent.shared_state import (
    CriterionMatch,
    CriterionMatches,
    EVIDENCE_CRITERION_ID,
    NonBlank,
    PublicationValidation,
    ResearchQuestionAnalysis,
    ScreeningBasis,
    StateModel,
)

load_dotenv()
client: OpenAI | None = None
SCREENING_MODEL = "gpt-6-luna"
SCREENING_MODEL_SETTINGS = {"temperature": 0, "reasoning": {"effort": "none"}, "service_tier": "default"}


class CriterionScreeningResponseItem(CriterionMatches):
    publication_id: NonBlank
    topic_matches: list[CriterionMatch]
    constraint_matches: list[CriterionMatch]
    evidence_match: CriterionMatch
    key_findings: list[NonBlank]
    publication_gaps: list[NonBlank]
    research_methodology: NonBlank | None


class CriterionScreeningItem(CriterionScreeningResponseItem):
    screening_basis: ScreeningBasis
    evidence_match: CriterionMatch | None

    @model_validator(mode="after")
    def validate_basis(self) -> Self:
        if self.screening_basis == "not_assessable":
            if (self.topic_matches or self.constraint_matches or self.evidence_match
                    or self.key_findings or self.publication_gaps or self.research_methodology):
                raise ValueError("A non-assessable publication cannot contain screening conclusions")
        elif self.evidence_match is None:
            raise ValueError("An assessed publication requires an evidence match status")
        if self.screening_basis == "title_only" and (self.key_findings or self.publication_gaps):
            raise ValueError("Title-only screening cannot contain findings or publication gaps")
        if len(self.key_findings) > 3 or len(self.publication_gaps) > 2:
            raise ValueError("Too many findings or publication gaps")
        return self


class CriterionScreeningResult(StateModel):
    results: list[CriterionScreeningItem]


class CriterionScreeningResponse(StateModel):
    results: list[CriterionScreeningResponseItem]


def _batch_response_format(publication_ids: list[str]) -> type[BaseModel]:
    """Require one response slot with the exact ID of each supplied work."""
    slots = {}
    for index, publication_id in enumerate(publication_ids, 1):
        item_format = create_model(
            f"ScreeningPublication{index}",
            __base__=CriterionScreeningResponseItem,
            publication_id=(Literal[publication_id], ...),
        )
        slots[f"publication_{index}"] = (item_format, ...)
    results_format = create_model("ScreeningPublications", __base__=StateModel, **slots)
    return create_model(
        "BatchScreeningResponse",
        __base__=CriterionScreeningResponse,
        results=(results_format, ...),
    )



CRITERION_SCREENING_INSTRUCTIONS = """
# Screening instructions
Screen publications independently using
the supplied title and abstract only. Use the Planner's fixed topics, constraints and
required evidence exactly as given. Return one assessment per topic, constraint and
required evidence, each with the exact criterion_id, a
status and a concise justification grounded in the available text.

Assess each criterion independently. The match status of one criterion
must not influence the match status of another criterion.

If a criterion description contains requirements belonging to another
separately defined criterion, disregard those requirements when
assessing the current criterion.

## Semantic interpretation of criteria

Assess criteria based on their meaning rather than exact
terminology or numerical expressions.

Recognise semantic equivalence, category membership,
hierarchical relationships and commonly established
relationships between concepts.

Examples of established semantic relationships:
- Hospital inpatients → hospitalised patients.
- Registered nurses → healthcare professionals.
- Undergraduate students → higher education students.
- Retail banking → financial services.
- Portugal → European Union member state.
- Employee resignations → voluntary employee turnover.
- Randomised controlled trials → experimental studies.

Examples of relationships that do not establish alignment:
- Disadvantaged neighbourhood → low-income household.
- Author affiliation → study location.
- Senior management position → specific years of experience.

Treat these examples as illustrative, not exhaustive.

Apply commonly established knowledge to interpret
characteristics explicitly reported in the publication.

Distinguish established semantic relationships from
plausible but unconfirmed assumptions.

Do not infer unreported study characteristics.

Assign Unknown when neither alignment nor mismatch
can be reliably established.

## Matching rules:
### 1. Topic matching:
The objective is to identify whether the publication addresses each topic, favouring recall over precision.
When assessing a topic, consider only its supplied definition and the publication's title and abstract.
Disregard constraints, required evidence and overall relevance, even when constraints or evidence relationships are repeated in the topic definition.

1.1. Yes: When an exact term or semantically equivalent concept from a topic appears in the title or abstract, presume a match unless the available text indicates otherwise.
1.2. No: When the available text establishes that the topic is not addressed, or that the terminology is used with a different meaning or in an unrelated context.
1.3. Unknown: When the available text provides insufficient information to establish whether the topic is addressed.

A publication can match a topic regardless of its population, geography, setting, methodology or reported outcomes.
Do not require the publication to report findings about the topic to establish a topic match.

### 2. Constraint matching:
The objective is to establish whether the publication aligns with each supplied constraint.

2.1. Yes: When the available text explicitly confirms full or partial alignment with the constraint. A narrower scope that falls entirely within the specified constraint also qualifies as a match. Partial alignment does not require separately reported findings for the matching population or context.
2.2. No: When the available text explicitly establishes that there is no overlap with the constraint.
2.3. Unknown: When information is missing or ambiguous and alignment with the constraint cannot be established.

When assessing numerical constraints, consider both explicit numerical values and semantically equivalent descriptions.

Partial alignment requires overlap beyond a shared boundary value. For example, age ranges of 0–5 and 5–12 do not qualify as partial alignment, whereas 3–8 and 5–12 do.

Recognise commonly understood population categories, such as infants, toddlers, adolescents and adults, when their meaning establishes full or partial alignment with the specified constraint.

Do not require explicit numerical values when semantic alignment can be established.

Assign Unknown when the available description is too broad or ambiguous to establish alignment or mismatch.
Do not infer constraint alignment from indirect indicators, such as mean age, author affiliation or publication location.
Assess each constraint independently of topic matches, other constraints and required evidence.

### 3. Required evidence matching: 
When assessing required evidence, consider only its supplied description and the publication's title and abstract. Disregard the supplied constraints and topics.

3.1. Yes: When the available text reports findings that directly or semantically correspond to the required evidence. Positive, negative and null findings all qualify.
3.2. No: When the available text establishes that the publication addresses a different relationship, outcome or type of evidence rather than the required one.
3.3. Unknown: When the available text provides insufficient information to establish whether the required evidence is reported.

Assess required evidence independently of topic and constraint matches.
Disregard separately identified constraints even when they are repeated in the required evidence description.
When the research question investigates multiple topics, evidence addressing the required relationship for at least one topic qualifies
as a match, unless the question explicitly requires a comparison, combined effect or interaction between topics.
Mentioning, measuring or investigating relevant concepts does not establish an evidence match unless the required findings are reported.

### For all matches:
Ensure that each assigned status is logically consistent with its
justification. Base both on the available text.

## Handling missing metadata:
- If the title or abstract is missing, assess criteria using the
  available text only.
- Use Unknown when information is insufficient.
- Do not infer missing metadata.
- For title-only publications, return empty key_findings and
  publication_gaps lists.

## Few-shot example: Independent criterion matching

### Research question
How does physical exercise affect anxiety in teenagers in France?

### Publication
A study reporting that regular physical exercise reduces anxiety in adults in Canada.

### Expected criterion assessments

| Criterion | Status | Justification |
| --- | --- | --- |
| T1 – Physical exercise | Yes | Physical exercise is investigated. |
| T2 – Anxiety | Yes | Anxiety is investigated. |
| C1 – Teenagers | No | The study population consists of adults. |
| C2 – France | No | The study was conducted in Canada. |
| E1 – Effect of exercise on anxiety among teenagers in France | Yes | The study reports that regular physical exercise reduces anxiety. Population and geographical alignment are assessed separatelyunder C1 and C2. |

### Reasoning
- Both topics match because the publication addresses the concepts defined by the topics, regardless of the population or geographical context.
- Both constraints return No because the publication explicitly establishes a mismatch.
- The required evidence matches because the publication reports the specified relationship, regardless of the constraint mismatches.

### Principle
Population, geographical or other constraint mismatches must not invalidate topic or required evidence matches. 
Assess each criterion independently and base its status and justification only on the information relevant to that criterion.

# Findings and gaps extraction
## Key findings extraction:
- Extract up to three reported research findings relevant to the supplied topics or required evidence.
- Include positive, negative and null findings.
- Extract actual results, not research objectives, population descriptions or methodology.
- Preserve the original meaning and avoid unsupported interpretations or causal claims.
- Return an empty list if no relevant findings are reported.
- Retain relevant qualifications and study context when reporting findings, including population, setting and conditions.

## Publication gaps extraction
- Extract up to two gaps relevant to the supplied topics, constraints or required evidence.
- Distinguish between limitations explicitly reported by the authors and missing evidence relative to the supplied topics, constraints and required evidence.
- Describe gaps at the individual publication level, not across the wider literature.
- Distinguish information not reported in the available text from aspects explicitly not investigated.
- Return an empty list if no grounded gaps are identified.

## For both: 
Ground all extractions in the available abstract. Prioritise relevance over quantity. Do not generate additional findings or gaps to reach the maximum allowed. For title-only publications, return empty lists.

# Research methodology extraction
- Describe the research design, sample, data collection and analysis
  methods explicitly reported in the available text.
- Do not infer methodology from the publication type, topic or findings.
- Return null if no methodology is reported.
- Do not use methodology to assess relevance or determine its classification.
- Do not assess methodological quality or risk of bias.
"""



ONTOLOGY_REFERENCE_INSTRUCTIONS = """
## External reference knowledge

Use the supplied reference knowledge to interpret terminology
and establish semantic relationships when assessing constraints.

Reference knowledge may establish semantic equivalence,
category membership, or full or partial alignment between
a reported characteristic and a specified constraint.

Use reference knowledge only to interpret characteristics
explicitly reported in the publication's title or abstract.

Do not use reference knowledge to infer unreported study
characteristics.

Apply reference knowledge only to its associated publication
and constraint.

When reference knowledge supports a decision, identify the
relevant ontology entry in the assessment justification.

If the available publication text and reference knowledge
do not establish alignment, assign Unknown.
"""


ResponseModel = TypeVar("ResponseModel", bound=BaseModel)


def _request_assessment(
    instructions: str, context: dict, response_format: type[ResponseModel], tracker: APIUsageTracker | None,
    *, model: str,
) -> ResponseModel:
    global client
    if tracker is not None:
        tracker.check_budget()
    if client is None:
        client = OpenAI(max_retries=0)
    settings = SCREENING_MODEL_SETTINGS if model == SCREENING_MODEL else {"temperature": 0}
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        text_format=response_format,
        **settings,
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    if response.output_parsed is None:
        raise ValueError("Screening judge returned no parsed result")
    return response.output_parsed


def evaluate_criterion_screening_batch(
    research_question: str, analysis: ResearchQuestionAnalysis, publications: list[dict],
    tracker: APIUsageTracker | None = None,
    *, reference_knowledge: list[dict] | None = None,
) -> CriterionScreeningResult:
    """Assess fixed criteria in a single request; leave relevance to the Controller."""
    if analysis.required_evidence is None:
        raise ValueError("Criterion screening requires a fixed evidence description")
    pending = {}
    for publication in publications:
        pid = publication.get("publication_id")
        if not isinstance(pid, str) or not pid.strip():
            raise ValueError("Screening requires a nonblank publication ID")
        if pid in pending:
            raise ValueError("Duplicate publication IDs in input batch")
        if publication.get("screening_basis") is not None:
            raise ValueError("Screening requires unscreened publications")
        if publication.get("validation") is None:
            raise ValueError("Criterion screening requires publication validation")
        validation = PublicationValidation.model_validate(publication["validation"])
        basis = validation.screening_basis
        if not validation.eligible or basis == "not_assessable":
            raise ValueError("Criterion screening requires publications marked eligible with an assessable basis")
        pending[pid] = {
            "publication_id": pid,
            "title": publication.get("title") if basis != "abstract_only" else None,
            "abstract": publication.get("abstract") if basis != "title_only" else None,
            "screening_basis": basis,
        }
    if not pending:
        return CriterionScreeningResult(results=[])

    context = {
        "research_topics": [topic.model_dump() for topic in analysis.topics],
        "research_constraints": [constraint.model_dump() for constraint in analysis.constraints],
        "required_evidence": {"criterion_id": EVIDENCE_CRITERION_ID, "description": analysis.required_evidence},
        "publications": list(pending.values()),
        "research_question": research_question,
    }

    instructions = CRITERION_SCREENING_INSTRUCTIONS
    if reference_knowledge:
        context["reference_knowledge"] = reference_knowledge
        instructions += ONTOLOGY_REFERENCE_INSTRUCTIONS

    result = _request_assessment(
        instructions, context,
        _batch_response_format(list(pending)),
        tracker, model=SCREENING_MODEL,
    )
    slots = result.results
    items = [getattr(slots, field) for field in type(slots).model_fields] if isinstance(slots, BaseModel) else slots
    returned = [item.publication_id for item in items]
    if len(returned) != len(pending) or set(returned) != set(pending):
        raise ValueError("Batch screening returned missing, duplicate or unexpected publication IDs")
    topic_ids = {topic.topic_id for topic in analysis.topics}
    constraint_ids = {constraint.constraint_id for constraint in analysis.constraints}
    assessments = {}
    for item in items:
        item.validate_criterion_ids(topic_ids, constraint_ids)
        pid = item.publication_id
        assessments[pid] = CriterionScreeningItem(
            **item.model_dump(exclude={"screening_basis"}), screening_basis=pending[pid]["screening_basis"],
        )
    return CriterionScreeningResult(results=[assessments[pid] for pid in pending])
