"""Screen publications against predefined research criteria."""

import json
from collections.abc import Sequence
from typing import Literal, Self, TypeVar

from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, create_model, model_validator

from agent.api_usage import APIUsageTracker
from agent.shared_state import (
    ConstraintAssessment,
    CriterionMatch,
    CriterionMatches,
    EVIDENCE_CRITERION_ID,
    NonBlank,
    PublicationMismatch,
    PublicationValidation,
    RelevanceScore,
    ResearchConstraint,
    ResearchQuestionAnalysis,
    ResearchTopic,
    ScreeningBasis,
    StateModel,
    determine_screening_basis,
    validate_constraint_assessments,
    validate_screening_classification,
)

load_dotenv()
client: OpenAI | None = None
SCREENING_MODEL = "gpt-6-luna"
LEGACY_SCREENING_MODEL = "gpt-4o-mini"


class ScreeningMismatch(PublicationMismatch):
    issue_type: Literal["relationship_mismatch", "terminology_mismatch", "scope_mismatch"]


class ScreeningResponseItem(StateModel):
    publication_id: NonBlank
    relevance_score: RelevanceScore
    relevance_justification: NonBlank
    key_findings: list[NonBlank]
    publication_gaps: list[NonBlank]
    topic_ids: list[NonBlank]
    mismatch_issues: list[ScreeningMismatch]
    constraint_assessments: list[ConstraintAssessment]
    research_methodology: NonBlank | None


class ScreeningItem(ScreeningResponseItem):
    screening_basis: ScreeningBasis
    relevance_score: RelevanceScore | None
    relevance_justification: NonBlank | None
    mismatch_issues: list[PublicationMismatch]

    @model_validator(mode="after")
    def validate_assessment(self) -> Self:
        if self.screening_basis == "not_assessable":
            if (self.relevance_score is not None or self.relevance_justification is not None
                    or self.key_findings or self.publication_gaps or self.topic_ids or self.mismatch_issues
                    or self.constraint_assessments or self.research_methodology):
                raise ValueError("A non-assessable publication cannot contain screening conclusions")
        elif self.relevance_score is None or self.relevance_justification is None:
            raise ValueError("An assessed publication requires a score and justification")
        if self.screening_basis == "title_only" and (self.key_findings or self.publication_gaps):
            raise ValueError("Title-only screening cannot contain findings or publication gaps")
        if len(self.key_findings) > 3:
            raise ValueError("Too many findings")
        if len(self.publication_gaps) > 2:
            raise ValueError("Too many publication gaps")
        validate_screening_classification(self.relevance_score, self.topic_ids, self.mismatch_issues)
        validate_constraint_assessments(
            self.constraint_assessments, self.relevance_score, self.mismatch_issues,
            expected_ids={assessment.constraint_id for assessment in self.constraint_assessments},
        )
        return self


class BatchScreeningResult(StateModel):
    results: list[ScreeningItem]


class BatchScreeningResponse(StateModel):
    results: list[ScreeningResponseItem]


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


class TitleOnlyMismatch(ScreeningMismatch):
    title_quote: NonBlank


class TitleOnlyConstraintAssessment(ConstraintAssessment):
    title_quote: NonBlank | None


def _batch_response_format(bases: dict[str, ScreeningBasis], *, criterion_based: bool = False) -> type[BaseModel]:
    """Require one response slot with the exact ID of each supplied work."""
    slots = {}
    for index, (publication_id, basis) in enumerate(bases.items(), 1):
        fields = {"publication_id": (Literal[publication_id], ...)}
        if basis == "title_only" and not criterion_based:
            fields["mismatch_issues"] = (list[TitleOnlyMismatch], ...)
            fields["constraint_assessments"] = (list[TitleOnlyConstraintAssessment], ...)
        item_format = create_model(
            f"ScreeningPublication{index}",
            __base__=CriterionScreeningResponseItem if criterion_based else ScreeningResponseItem,
            **fields,
        )
        slots[f"publication_{index}"] = (item_format, ...)
    results_format = create_model("ScreeningPublications", __base__=StateModel, **slots)
    return create_model(
        "BatchScreeningResponse",
        __base__=CriterionScreeningResponse if criterion_based else BatchScreeningResponse,
        results=(results_format, ...),
    )


CRITERION_SCREENING_INSTRUCTIONS = """
# Screening instructions
Screen publications independently using
the supplied title and abstract only. Use the Planner's fixed topics, constraints and
required evidence exactly as given. Return one assessment per topic, constraint and
required evidence, each with the exact criterion_id, a
status and a concise justification grounded in the available text.

Assess each criterion independently. A mismatch on one criterion does not
automatically affect any other assessment. 

## Matching rules:
### 1. Topic matching:
The objective is to identify whether the publication addresses each topic, favouring recall over precision.
When assessing a topic, consider only its supplied definition and the publication's title and abstract.
Disregard the supplied constraints, required evidence and overall relevance.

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

Do not infer constraint alignment from indirect indicators, such as mean age, author affiliation or publication location.
Assess each constraint independently of topic matches, other constraints and required evidence.

### 3. Required evidence matching: 
When assessing required evidence, consider only its supplied description and the publication's title and abstract. Disregard the supplied constraints and topics.

3.1. Yes: When the available text reports findings that directly or semantically correspond to the required evidence. Positive, negative and null findings all qualify.
3.2. No: When the available text establishes that the publication addresses a different relationship, outcome or type of evidence rather than the required one.
3.3. Unknown: When the available text provides insufficient information to establish whether the required evidence is reported.

Assess required evidence independently of topic and constraint matches.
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
| E1 – Effect of exercise on anxiety | Yes | The study reports that regular physical exercise reduces anxiety. |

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
    settings = {"reasoning": {"effort": "none"}, "service_tier": "default"} if model == SCREENING_MODEL else {}
    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": instructions},
            {"role": "user", "content": json.dumps(context, ensure_ascii=False)},
        ],
        text_format=response_format,
        temperature=0,
        **settings,
    )
    if tracker is not None:
        tracker.record_openai_response(response)
    if response.output_parsed is None:
        raise ValueError("Screening judge returned no parsed result")
    return response.output_parsed


def evaluate_screening_batch(
    research_question: str,
    research_topics: Sequence[ResearchTopic | dict],
    publications: list[dict],
    tracker: APIUsageTracker | None = None,
    *,
    research_constraints: Sequence[ResearchConstraint | dict] = (),
) -> BatchScreeningResult:
    """Screen previously unscreened works in one request against the fixed topics."""
    if not publications:
        return BatchScreeningResult(results=[])
    if not research_question.strip():
        raise ValueError("Research question must not be blank")
    expected_ids = [publication["publication_id"] for publication in publications]
    if len(expected_ids) != len(set(expected_ids)):
        raise ValueError("Duplicate publication IDs in input batch")
    if any(publication.get("screening_basis") is not None or publication.get("relevance_score") is not None
           for publication in publications):
        raise ValueError("Screening requires unscreened publications")

    pending = {}
    assessments = {}
    for publication_id, publication in zip(expected_ids, publications):
        title, abstract = publication.get("title"), publication.get("abstract")
        basis = determine_screening_basis(title, abstract)
        if basis == "not_assessable":
            assessments[publication_id] = ScreeningItem(
                publication_id=publication_id, screening_basis=basis, relevance_score=None,
                relevance_justification=None, key_findings=[], publication_gaps=[], topic_ids=[], mismatch_issues=[],
                constraint_assessments=[], research_methodology=None,
            )
        else:
            pending[publication_id] = {
                "publication_id": publication_id, "title": title, "abstract": abstract, "screening_basis": basis,
            }
    if not pending:
        return BatchScreeningResult(results=list(assessments.values()))

    analysis = ResearchQuestionAnalysis(topics=research_topics, constraints=research_constraints)
    context = {
        "research_question": research_question,
        "research_topics": [topic.model_dump() for topic in analysis.topics],
        "research_constraints": [constraint.model_dump() for constraint in analysis.constraints],
        "publications": list(pending.values()),
    }
    result = _request_assessment(
         CRITERION_SCREENING_INSTRUCTIONS, context,
        _batch_response_format({pid: row["screening_basis"] for pid, row in pending.items()}), tracker,
        model=LEGACY_SCREENING_MODEL,
    )
    response_items = result.results
    if isinstance(response_items, BaseModel):
        response_items = [
            getattr(response_items, name) for name in type(response_items).model_fields
        ]
    returned_ids = [item.publication_id for item in response_items]
    if len(returned_ids) != len(pending) or set(returned_ids) != set(pending):
        raise ValueError("Batch screening returned missing, duplicate or unexpected publication IDs")

    topic_ids = {topic.topic_id for topic in analysis.topics}
    constraint_ids = {constraint.constraint_id for constraint in analysis.constraints}
    for item in response_items:
        if not set(item.topic_ids) <= topic_ids:
            raise ValueError("Publication assessment references unknown research topic IDs")
        row = pending[item.publication_id]
        assessments[item.publication_id] = _screening_item(item, row["screening_basis"], row["title"], constraint_ids)
    return BatchScreeningResult(results=[assessments[pid] for pid in expected_ids])


def _screening_item(
    item: ScreeningResponseItem, basis: ScreeningBasis, title: str | None, constraint_ids: set[str],
) -> ScreeningItem:
    data = item.model_dump(exclude={"mismatch_issues", "screening_basis", "constraint_assessments"})
    mismatches = [
        PublicationMismatch.model_validate(issue.model_dump(exclude={"title_quote"}))
        for issue in item.mismatch_issues
    ]
    if basis == "title_only":
        for issue in item.mismatch_issues:
            quote = getattr(issue, "title_quote", None)
            if not quote or not title or quote not in title:
                raise ValueError("Title-only mismatch requires an exact supporting quotation from the title")
        for assessment in item.constraint_assessments:
            quote = getattr(assessment, "title_quote", None)
            if assessment.alignment != "unknown" and (not quote or not title or quote not in title):
                raise ValueError("Title-only constraint alignment requires an exact supporting quotation from the title")
        data["relevance_justification"] = f"Based on the title alone. {item.relevance_justification}"
    constraints = [
        ConstraintAssessment.model_validate(assessment.model_dump(exclude={"title_quote"}))
        for assessment in item.constraint_assessments
    ]
    conflicts = [assessment for assessment in constraints if assessment.alignment == "mismatch"]
    if conflicts:
        mismatches.append(PublicationMismatch(
            issue_type="constraint_mismatch",
            description=" ".join(f"{assessment.constraint_id}: {assessment.justification}" for assessment in conflicts),
        ))
    validate_constraint_assessments(constraints, item.relevance_score, mismatches, expected_ids=constraint_ids)
    return ScreeningItem(
        **data, screening_basis=basis, mismatch_issues=mismatches, constraint_assessments=constraints,
    )


def evaluate_criterion_screening_batch(
    research_question: str, analysis: ResearchQuestionAnalysis, publications: list[dict],
    tracker: APIUsageTracker | None = None,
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

    result = _request_assessment(
        CRITERION_SCREENING_INSTRUCTIONS, context,
        _batch_response_format({pid: item["screening_basis"] for pid, item in pending.items()}, criterion_based=True),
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
