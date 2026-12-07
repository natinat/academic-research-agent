"""Offline tests for publication screening against fixed research criteria."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from openai.lib._pydantic import to_strict_json_schema
from pydantic import ValidationError

from agent import planner, screening_judge as judge
from agent.api_usage import APIUsageTracker, BudgetExceededError, UsageLimits
from agent.publication_validator import validate_publication
from agent.shared_state import ResearchQuestionAnalysis, ResearchState
from tests.api_schema_checks import assert_closed_schema


QUESTION = "How does remote working affect employee productivity and wellbeing?"
TOPICS = [
    {"topic_id": "T1", "label": "Employee productivity", "definition": "Work output under remote working."},
    {"topic_id": "T2", "label": "Employee wellbeing", "definition": "Employee wellbeing under remote working."},
]
PAPERS = [
    {"publication_id": "W1", "title": "Remote output", "abstract": "Remote employees completed more tasks."},
    {"publication_id": "W2", "title": "Work elsewhere", "abstract": "Contractors reported task output and wellbeing."},
    {"publication_id": "W3", "title": "Network monitoring", "abstract": "Remote devices reported their network status."},
]
MISMATCH = {
    "issue_type": "scope_mismatch",
    "description": "The participants were contractors rather than employees.",
}


def item(publication_id="W1", **changes):
    return {
        "publication_id": publication_id,
        "relevance_score": 4,
        "relevance_justification": "The abstract describes work output.",
        "key_findings": ["Remote employees completed more tasks."],
        "publication_gaps": [],
        "topic_ids": ["T1"],
        "mismatch_issues": [],
        "constraint_assessments": [],
        "research_methodology": None,
        **changes,
    }


def mock_response(monkeypatch, payload, tokens=11, *, component=judge):
    def respond(**kwargs):
        response_format = kwargs["text_format"]
        assert_closed_schema(to_strict_json_schema(response_format))
        parsed = response_format.model_validate_json(json.dumps(payload)) if payload is not None else None
        return SimpleNamespace(output_parsed=parsed, usage=SimpleNamespace(total_tokens=tokens))

    parse = Mock(side_effect=respond)
    monkeypatch.setattr(component, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    return parse


def mock_batch(monkeypatch, *items):
    return mock_response(monkeypatch, {
        "results": {f"publication_{number}": assessment for number, assessment in enumerate(items, 1)},
    })


def request_context(parse):
    return json.loads(parse.call_args.kwargs["input"][1]["content"])


def test_one_batch_classifies_zero_one_or_multiple_topics(monkeypatch):
    parse = mock_batch(
        monkeypatch,
        item(publication_gaps=["No shift-level breakdown is reported."]),
        item("W2", relevance_score=3, topic_ids=["T1", "T2"], mismatch_issues=[
            MISMATCH,
            {"issue_type": "relationship_mismatch", "description": "No comparison of remote and on-site workers."},
        ]),
        item("W3", relevance_score=1, key_findings=[], topic_ids=[], mismatch_issues=[]),
    )
    result = judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS)
    first, second, third = result.results
    assert first.relevance_score == 4 and first.topic_ids == ["T1"]
    assert first.publication_gaps == ["No shift-level breakdown is reported."]
    assert second.topic_ids == ["T1", "T2"]
    assert [issue.issue_type for issue in second.mismatch_issues] == [
        "scope_mismatch", "relationship_mismatch",
    ]
    assert third.relevance_score == 1 and third.topic_ids == [] and third.mismatch_issues == []
    assert request_context(parse) == {
        "research_question": QUESTION, "research_topics": TOPICS, "research_constraints": [],
        "publications": [{**paper, "screening_basis": "title_and_abstract"} for paper in PAPERS],
    }
    assert parse.call_args.kwargs["model"] == "gpt-4o-mini"
    assert parse.call_args.kwargs["temperature"] == 0
    parse.assert_called_once()


@pytest.mark.parametrize("score", [1, 2, 3])
@pytest.mark.parametrize("issues", [[], [MISMATCH]])
def test_below_four_accepts_applicable_or_empty_mismatch_list(monkeypatch, score, issues):
    mock_batch(monkeypatch, item(relevance_score=score, mismatch_issues=issues))
    result = judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:1])
    assert [issue.model_dump() for issue in result.results[0].mismatch_issues] == issues


@pytest.mark.parametrize("changes,message", [
    ({"mismatch_issues": [MISMATCH]}, "score 4 cannot have mismatch issues"),
    ({"relevance_score": 3, "mismatch_issues": [{**MISMATCH, "issue_type": "different_topic"}]}, "scope_mismatch"),
    ({"relevance_score": 3, "mismatch_issues": [{**MISMATCH, "description": ""}]}, "Text must not be blank"),
    ({"topic_ids": ["T9"]}, "unknown research topic IDs"),
    ({"topic_ids": ["T1", "T1"]}, "Duplicate topic IDs"),
    ({"relevance_score": 5}, "Input should be 1, 2, 3 or 4"),
    ({"relevance_score": True}, "Relevance score must be an integer"),
    ({"key_findings": ["One", "Two", "Three", "Four"]}, "Too many findings"),
    ({"publication_gaps": ["One", "Two", "Three"]}, "Too many publication gaps"),
])
def test_invalid_assessment_rejected(monkeypatch, changes, message):
    mock_batch(monkeypatch, item(**changes))
    with pytest.raises(ValueError, match=message):
        judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:1])


@pytest.mark.parametrize("payload", [
    {"publication_1": item()},
    {"publication_1": item(), "publication_2": item()},
    {"publication_1": item(), "publication_2": item("W3")},
    {"publication_1": item(), "publication_2": item("W2"), "publication_3": item("W3")},
])
def test_missing_duplicate_unexpected_or_extra_publication_ids(monkeypatch, payload):
    mock_response(monkeypatch, {"results": payload})
    with pytest.raises(ValidationError):
        judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:2])


def test_batch_id_validation_also_checks_parsed_list(monkeypatch):
    parsed = judge.BatchScreeningResponse(results=[judge.ScreeningResponseItem(**item())])
    parse = Mock(return_value=SimpleNamespace(output_parsed=parsed))
    monkeypatch.setattr(judge, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    with pytest.raises(ValueError, match="missing, duplicate or unexpected"):
        judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:2])


def test_invalid_input_and_empty_batch_skip_api(monkeypatch):
    parse = mock_response(monkeypatch, None)
    with pytest.raises(ValueError, match="Duplicate publication IDs"):
        judge.evaluate_screening_batch(QUESTION, TOPICS, [PAPERS[0], PAPERS[0]])
    with pytest.raises(ValueError, match="Duplicate research topic IDs"):
        judge.evaluate_screening_batch(QUESTION, [TOPICS[0], TOPICS[0]], PAPERS[:1])
    with pytest.raises(ValueError, match="unscreened publications"):
        judge.evaluate_screening_batch(QUESTION, TOPICS, [{**PAPERS[0], "relevance_score": 1}])
    assert judge.evaluate_screening_batch(QUESTION, TOPICS, []).results == []
    parse.assert_not_called()


def test_no_parsed_response_is_rejected(monkeypatch):
    mock_response(monkeypatch, None)
    with pytest.raises(ValueError, match="no parsed result"):
        judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:1])


def test_planner_question_analysis_and_screening_share_run_budget(monkeypatch):
    counters = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(counters, UsageLimits(max_api_calls=2))
    plan = mock_response(monkeypatch, {
        "topics": TOPICS, "constraints": [], "required_evidence": "Evidence of an association with the outcome.",
    }, tokens=17, component=planner)
    topics = planner.analyse_research_question(QUESTION, tracker).topics
    # A returned response consumes budget even when its semantic validation fails.
    parse = mock_batch(monkeypatch, item(mismatch_issues=[MISMATCH]))
    with pytest.raises(ValueError, match="score 4 cannot have mismatch issues"):
        judge.evaluate_screening_batch(QUESTION, topics, PAPERS[:1], tracker)
    assert counters == {"api_calls": 2, "tokens_used": 28}
    with pytest.raises(BudgetExceededError):
        planner.analyse_research_question(QUESTION, tracker)
    with pytest.raises(BudgetExceededError):
        judge.evaluate_screening_batch(QUESTION, topics, PAPERS[:1], tracker)
    parse.assert_called_once()
    plan.assert_called_once()


def test_screening_round_trips_in_shared_state(monkeypatch):
    mock_batch(monkeypatch, item(
        relevance_score=3, publication_gaps=["The abstract gives no sample size."], mismatch_issues=[MISMATCH],
    ))
    assessment = judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:1]).results[0]
    state = ResearchState(
        research_question=QUESTION, research_topics=TOPICS, policy_version="test-policy",
        execution={"iteration": 1, "search_strategy": "Q2"},
        iteration_history=[{
            "iteration": 1, "search_strategy": "Q2", "selection_reason": "Initial search",
            "search": {
                "query": "remote working productivity", "justification": "Use core terms",
                "outcome": "completed", "request_attempts": 1, "elapsed_seconds": 0.1,
                "publication_ids": ["W1", "W2"],
            },
        }],
        publications=[{**PAPERS[0], **assessment.model_dump(), "screened_iteration": 1}, PAPERS[1]],
        retrieval_issues=[{
            "iteration": 1, "issue_type": "test_retrieval_issue", "description": "An iteration-level observation",
            "source_component": "controller",
        }],
    )
    restored = ResearchState.model_validate_json(state.model_dump_json())
    assert restored == state
    assert [topic.model_dump() for topic in restored.research_topics] == TOPICS
    assert restored.publications[0].topic_ids == ["T1"]
    assert restored.publications[0].mismatch_issues[0].issue_type == "scope_mismatch"
    assert restored.publications[0].publication_gaps == ["The abstract gives no sample size."]
    assert restored.publications[1].relevance_score is None
    assert restored.retrieval_issues[0].issue_type == "test_retrieval_issue"
    snapshot = restored.model_dump()
    snapshot["publications"][0]["topic_ids"] = ["T99"]
    with pytest.raises(ValidationError, match="unknown research topic IDs"):
        ResearchState.model_validate(snapshot)


def test_mixed_screening_bases_make_one_call_and_preserve_order(monkeypatch):
    title_only = {"publication_id": "W4", "title": "Productivity among remote-working contractors"}
    no_content = {"publication_id": "W5", "title": "  ", "abstract": None}
    abstract_only = {"publication_id": "W6", "title": None, "abstract": PAPERS[0]["abstract"]}
    parse = mock_batch(
        monkeypatch, item("W4", relevance_score=3, key_findings=[],
                         mismatch_issues=[{**MISMATCH, "title_quote": "remote-working contractors"}]),
        item("W6"), item("W1"),
    )
    results = judge.evaluate_screening_batch(
        QUESTION, TOPICS, [title_only, no_content, abstract_only, PAPERS[0]],
    ).results
    assert [row.publication_id for row in results] == ["W4", "W5", "W6", "W1"]
    assert [row.screening_basis for row in results] == [
        "title_only", "not_assessable", "abstract_only", "title_and_abstract",
    ]
    assert results[0].relevance_justification.startswith("Based on the title alone.")
    assert results[0].relevance_score == 3 and results[0].topic_ids == ["T1"]
    assert results[0].key_findings == results[0].publication_gaps == []
    assert results[0].mismatch_issues[0].model_dump() == MISMATCH
    assert results[1].relevance_score is None and results[1].relevance_justification is None
    assert results[1].topic_ids == results[1].key_findings == results[1].publication_gaps == []
    assert results[1].mismatch_issues == []
    assert results[2].key_findings
    sent = request_context(parse)["publications"]
    assert [paper["publication_id"] for paper in sent] == ["W4", "W6", "W1"]
    assert sent[0]["abstract"] is None and sent[1]["title"] is None
    parse.assert_called_once()


def test_title_only_can_be_highly_relevant_with_no_findings(monkeypatch):
    mock_batch(monkeypatch, item(key_findings=[]))
    result = judge.evaluate_screening_batch(
        QUESTION, TOPICS, [{"publication_id": "W1", "title": "Remote working and employee productivity"}],
    ).results[0]
    assert result.screening_basis == "title_only"
    assert result.relevance_score == 4 and result.topic_ids == ["T1"] and result.key_findings == []


@pytest.mark.parametrize("changes,message", [
    ({"key_findings": ["Invented finding"]}, "Title-only screening cannot contain"),
    ({"publication_gaps": ["Invented gap"]}, "Title-only screening cannot contain"),
    ({"mismatch_issues": [MISMATCH]}, "title_quote"),
    ({"mismatch_issues": [{**MISMATCH, "title_quote": "contractors"}]}, "exact supporting quotation"),
])
def test_title_only_rejects_findings_gaps_and_unsubstantiated_mismatch(monkeypatch, changes, message):
    payload = item(relevance_score=3, key_findings=[])
    payload.update(changes)
    mock_batch(monkeypatch, payload)
    with pytest.raises(ValueError, match=message):
        judge.evaluate_screening_batch(
            QUESTION, TOPICS, [{"publication_id": "W1", "title": "Remote productivity", "abstract": " "}],
        )


def test_only_non_assessable_results_skip_model_and_budget(monkeypatch):
    parse = mock_response(monkeypatch, None)
    counters = {"api_calls": 0, "tokens_used": 0}
    tracker = APIUsageTracker(counters, UsageLimits(max_api_calls=0))
    result = judge.evaluate_screening_batch(QUESTION, [], [{"publication_id": "W1"}], tracker)
    assert result.results[0].screening_basis == "not_assessable"
    assert result.results[0].relevance_score is None
    assert counters == {"api_calls": 0, "tokens_used": 0}
    parse.assert_not_called()


FIXED_CONSTRAINTS = [
    {"constraint_id": "C1", "type": "age", "description": "Children aged 1 to 3 years."},
    {"constraint_id": "C2", "type": "geography", "description": "Studies in the Netherlands."},
]
SLEEP_QUESTION = "What influences sleep in children aged 1 to 3 years in the Netherlands?"


def alignment(constraint_id, value, justification="Reported in the available publication text.", **extra):
    return {"constraint_id": constraint_id, "alignment": value, "justification": justification, **extra}


def test_one_batch_assesses_all_alignments_extracts_methods_and_derives_mismatch(monkeypatch):
    papers = [
        {"publication_id": "W1", "title": "Toddler sleep", "abstract":
         "A survey of 120 children aged 1 to 3 in the Netherlands."},
        {"publication_id": "W2", "title": "Sleep patterns", "abstract":
         "Participants aged 1 to 5 showed variable sleep patterns."},
        {"publication_id": "W3", "title": "Sleep timing", "abstract":
         "Children aged 6 to 10 from Germany were included."},
    ]
    match = [alignment("C1", "match"), alignment("C2", "match")]
    overlap = [alignment("C1", "partial_match", "Ages 1 to 5 overlap with ages 1 to 3."),
               alignment("C2", "unknown", "No country specified.")]
    conflict = [alignment("C1", "mismatch", "The study includes children aged 6 to 10."),
                alignment("C2", "mismatch", "The participants were in Germany.")]
    parse = mock_batch(
        monkeypatch, item(constraint_assessments=match, research_methodology="Survey of 120 children."),
        item("W2", relevance_score=3, constraint_assessments=overlap),
        item("W3", relevance_score=2, constraint_assessments=conflict, mismatch_issues=[MISMATCH]),
    )
    first, second, third = judge.evaluate_screening_batch(
        SLEEP_QUESTION, TOPICS, papers, research_constraints=FIXED_CONSTRAINTS,
    ).results
    assert first.research_methodology == "Survey of 120 children."
    assert first.relevance_score == 4 and first.mismatch_issues == []
    assert [entry.model_dump() for entry in second.constraint_assessments] == overlap
    assert second.mismatch_issues == [] and second.research_methodology is None
    derived, = [issue for issue in third.mismatch_issues if issue.issue_type == "constraint_mismatch"]
    assert "C1:" in derived.description and "C2:" in derived.description
    assert {issue.issue_type for issue in third.mismatch_issues} == {"constraint_mismatch", "scope_mismatch"}
    assert request_context(parse)["research_constraints"] == FIXED_CONSTRAINTS
    parse.assert_called_once()


@pytest.mark.parametrize("assessments,score,message", [
    ([alignment("C1", "match")], 3, "missing fixed constraint"),
    ([alignment("C1", "match"), alignment("C3", "unknown")], 3, "unknown constraint IDs"),
    ([alignment("C1", "match"), alignment("C1", "match")], 3, "Duplicate constraint IDs"),
    ([alignment("C1", "mismatch"), alignment("C2", "match")], 4, "cannot receive relevance score 4"),
    ([alignment("C1", "unknown"), alignment("C2", "unverified")], 3, "partial_match"),
])
def test_invalid_constraint_assessments_are_rejected(monkeypatch, assessments, score, message):
    mock_batch(monkeypatch, item(relevance_score=score, constraint_assessments=assessments))
    with pytest.raises(ValueError, match=message):
        judge.evaluate_screening_batch(SLEEP_QUESTION, TOPICS, PAPERS[:1], research_constraints=FIXED_CONSTRAINTS)


def test_constraint_mismatch_cannot_be_submitted_directly_by_model(monkeypatch):
    mock_batch(monkeypatch, item(relevance_score=2, mismatch_issues=[{
        "issue_type": "constraint_mismatch", "description": "Country not mentioned.",
    }]))
    with pytest.raises(ValueError, match="scope_mismatch"):
        judge.evaluate_screening_batch(QUESTION, TOPICS, PAPERS[:1])


def test_title_only_methodology_and_unknown_constraint_monkeypatched(monkeypatch):
    paper = {"publication_id": "W1", "title": "Sleep among children aged 6 to 10: a randomised trial"}
    parse = mock_batch(monkeypatch, item(
        relevance_score=3, key_findings=[], research_methodology="Randomised trial.",
        constraint_assessments=[
            alignment("C1", "mismatch", title_quote="children aged 6 to 10"),
            alignment("C2", "unknown", "No country specified.", title_quote=None),
        ],
    ))
    result, = judge.evaluate_screening_batch(
        SLEEP_QUESTION, TOPICS, [paper], research_constraints=FIXED_CONSTRAINTS,
    ).results
    assert result.screening_basis == "title_only" and result.research_methodology == "Randomised trial."
    assert result.key_findings == result.publication_gaps == []
    assert [issue.issue_type for issue in result.mismatch_issues] == ["constraint_mismatch"]
    parse.assert_called_once()


def test_title_only_constraint_cannot_cite_missing_content(monkeypatch):
    mock_batch(monkeypatch, item(
        relevance_score=3, key_findings=[],
        constraint_assessments=[alignment("C1", "mismatch", title_quote="aged 6 to 10")],
    ))
    with pytest.raises(ValueError, match="exact supporting quotation"):
        judge.evaluate_screening_batch(
            SLEEP_QUESTION, TOPICS, [{"publication_id": "W1", "title": "Sleep among young children"}],
            research_constraints=FIXED_CONSTRAINTS[:1],
        )


def test_abstract_only_and_non_assessable_constraint_outputs(monkeypatch):
    parse = mock_batch(monkeypatch, item(
        research_methodology="Analysis of longitudinal survey data.",
        constraint_assessments=[alignment("C1", "match"), alignment("C2", "unknown")],
    ))
    abstract_only, excluded = judge.evaluate_screening_batch(
        SLEEP_QUESTION, TOPICS,
        [{"publication_id": "W1", "abstract": "We analysed longitudinal survey data for children aged 1 to 3."},
         {"publication_id": "W2"}],
        research_constraints=FIXED_CONSTRAINTS,
    ).results
    assert abstract_only.screening_basis == "abstract_only" and abstract_only.research_methodology
    assert excluded.screening_basis == "not_assessable" and excluded.constraint_assessments == []
    assert excluded.research_methodology is None
    assert len(request_context(parse)["publications"]) == 1


def criterion_item(pid="W1", **changes):
    return {
        "publication_id": pid,
        "topic_matches": [{"criterion_id": "T1", "status": "Yes", "justification": "Directly studies sleep."}],
        "constraint_matches": [
            {"criterion_id": "C1", "status": "Unknown", "justification": "Ages are not specified."},
            {"criterion_id": "C2", "status": "No", "justification": "The participants were outside the Netherlands."},
        ],
        "evidence_match": {"criterion_id": "E1", "status": "Yes", "justification": "Reports a sleep outcome."},
        "key_findings": [], "publication_gaps": [], "research_methodology": None, **changes,
    }


def criterion_analysis():
    return ResearchQuestionAnalysis(
        topics=TOPICS[:1], constraints=FIXED_CONSTRAINTS,
        required_evidence="Studies reporting factors associated with toddler sleep.",
    )


def validated_work(work):
    return {**work, "validation": validate_publication(work).model_dump()}


def test_criterion_screening_preserves_independent_matches_and_fixed_inputs(monkeypatch):
    analysis = criterion_analysis()
    fixed_criteria = analysis.model_dump()
    parse = mock_batch(monkeypatch, criterion_item())
    work = validated_work({"publication_id": "W1", "title": "Sleep in Germany"})
    result = judge.evaluate_criterion_screening_batch(
        SLEEP_QUESTION, analysis, [work],
    )
    screened, = result.results
    assert screened.topic_matches[0].status == "Yes"
    assert screened.evidence_match.status == "Yes"
    assert [item.status for item in screened.constraint_matches] == ["Unknown", "No"]
    assert screened.screening_basis == "title_only"
    context = request_context(parse)
    assert context["research_question"] == SLEEP_QUESTION
    assert context["research_constraints"] == FIXED_CONSTRAINTS
    assert context["required_evidence"] == {"criterion_id": "E1", "description": analysis.required_evidence}
    assert [work["publication_id"] for work in context["publications"]] == ["W1"]
    assert analysis.model_dump() == fixed_criteria
    settings = parse.call_args.kwargs
    assert settings["model"] == "gpt-6-luna" and settings["temperature"] == 0
    assert settings["reasoning"] == {"effort": "none"} and settings["service_tier"] == "default"
    parse.assert_called_once()


@pytest.mark.parametrize("basis,metadata,findings", [
    ("title_only", {"title": "Toddler sleep in Germany"}, []),
    ("abstract_only", {"abstract": "Night waking was associated with later bedtime."}, ["Reported an association."]),
])
def test_screening_uses_validator_basis_and_only_sends_assigned_content(monkeypatch, basis, metadata, findings):
    work = validated_work({"publication_id": "W1", **metadata})
    for missing in ("title", "abstract"):
        work.setdefault(missing, "Content outside the assigned basis.")
    monkeypatch.setattr(judge, "determine_screening_basis", Mock(side_effect=AssertionError("Basis recomputed")))
    parse = mock_batch(monkeypatch, criterion_item(key_findings=findings))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.screening_basis == basis and result.key_findings == findings
    supplied, = request_context(parse)["publications"]
    assert supplied == {
        "publication_id": "W1", "title": metadata.get("title"), "abstract": metadata.get("abstract"),
        "screening_basis": basis,
    }


@pytest.mark.parametrize("works,error", [
    ([PAPERS[0]], "requires publication validation"),
    ([validated_work({"publication_id": "W1"})], "marked eligible"),
    ([validated_work(PAPERS[0]) | {"screening_basis": "title_and_abstract"}], "requires unscreened"),
    ([validated_work(PAPERS[0]) | {"validation": {
        "missing_fields": [], "eligible": True, "screening_basis": "full_text",
    }}], "screening_basis"),
    ([validated_work(PAPERS[0])] * 2, "Duplicate publication IDs"),
    ([validated_work(PAPERS[0]) | {"publication_id": ""}], "nonblank publication ID"),
])
def test_criterion_screening_rejects_contract_violations_before_calling_api(monkeypatch, works, error):
    parse = mock_response(monkeypatch, None)
    with pytest.raises(ValueError, match=error):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), works)
    assert judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), []).results == []
    parse.assert_not_called()


@pytest.mark.parametrize("finding,status", [
    ("The intervention increased sleep duration.", "Yes"),
    ("The intervention decreased sleep duration.", "Yes"),
    ("The intervention had no detectable effect on sleep duration.", "Yes"),
    ("The aim was to investigate sleep duration. Results are unreported.", "Unknown"),
])
def test_evidence_status_is_independent_of_finding_direction_and_partial_overlap(monkeypatch, finding, status):
    work = validated_work({
        "publication_id": "W1", "title": "Sleep intervention in the Netherlands",
        "abstract": "Participants were aged 1 to 5. " + finding,
    })
    parse = mock_batch(monkeypatch, criterion_item(
        constraint_matches=[
            {"criterion_id": "C1", "status": "Yes", "justification": "Ages 1 to 5 include the target ages 1 to 3."},
            {"criterion_id": "C2", "status": "Yes", "justification": "The study was in the Netherlands."},
        ],
        evidence_match={"criterion_id": "E1", "status": status, "justification": finding},
    ))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.topic_matches[0].status == "Yes"
    assert [match.status for match in result.constraint_matches] == ["Yes", "Yes"]
    assert result.evidence_match.status == status
    prompt = " ".join(parse.call_args.kwargs["input"][0]["content"].split())
    assert "Assess each criterion independently" in prompt
    assert "Positive, negative and null findings all qualify" in prompt
    assert "does not establish an evidence match unless the required findings are reported" in prompt
    assert "explicitly confirms full or partial alignment with the constraint" in prompt
    assert "Partial alignment does not require separately reported findings" in prompt


@pytest.mark.parametrize("metadata,findings,gaps,error", [
    ({"title": "Sleep"}, ["Finding"], [], "Title-only screening"),
    ({"title": "Sleep"}, [], ["Gap"], "Title-only screening"),
    ({"abstract": "Survey of sleep."}, ["One", "Two", "Three", "Four"], [], "Too many findings"),
    ({"abstract": "Survey of sleep."}, [], ["One", "Two", "Three"], "Too many findings or publication gaps"),
])
def test_criterion_screening_rejects_findings_or_gaps_beyond_assigned_basis_limits(
    monkeypatch, metadata, findings, gaps, error,
):
    work = validated_work({"publication_id": "W1", **metadata})
    mock_batch(monkeypatch, criterion_item(key_findings=findings, publication_gaps=gaps))
    with pytest.raises(ValidationError, match=error):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work])


def test_criterion_screening_accepts_findings_and_gaps_at_the_limits(monkeypatch):
    work = validated_work({"publication_id": "W1", "abstract": "Survey of sleep."})
    findings, gaps = ["One", "Two", "Three"], ["One", "Two"]
    mock_batch(monkeypatch, criterion_item(key_findings=findings, publication_gaps=gaps))
    result, = judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [work]).results
    assert result.key_findings == findings and result.publication_gaps == gaps


@pytest.mark.parametrize("derived", [
    {"relevance_category": "Highly relevant"}, {"relevance_score": 5}, {"is_relevant": True},
])
def test_criterion_screening_rejects_controller_derived_fields(monkeypatch, derived):
    mock_batch(monkeypatch, criterion_item(**derived))
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])


@pytest.mark.parametrize("changes,criterion", [
    ({"topic_matches": []}, "Topic"),
    ({"topic_matches": [{"criterion_id": "T2", "status": "Yes", "justification": "Wrong topic."}]}, "Topic"),
    ({"constraint_matches": []}, "Constraint"),
    ({"constraint_matches": [
        {"criterion_id": "C1", "status": "Yes", "justification": "Reported."},
        {"criterion_id": "C1", "status": "No", "justification": "Reported."},
    ]}, "Constraint"),
    ({"evidence_match": {"criterion_id": "E2", "status": "Yes", "justification": "Reported."}}, "Evidence"),
])
def test_criterion_screening_rejects_missing_duplicate_or_unexpected_ids(monkeypatch, changes, criterion):
    mock_batch(monkeypatch, criterion_item(**changes))
    with pytest.raises(ValueError, match=f"{criterion} assessments must match"):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])


@pytest.mark.parametrize("evidence,field", [
    (None, "evidence_match"),
    ({"criterion_id": "E1", "status": "Maybe", "justification": "Unclear."}, "status"),
    ({"criterion_id": "E1", "status": "Unknown", "justification": " "}, "justification"),
])
def test_criterion_screening_rejects_invalid_evidence_assessment_fields(monkeypatch, evidence, field):
    mock_batch(monkeypatch, criterion_item(evidence_match=evidence))
    with pytest.raises(ValidationError, match=field):
        judge.evaluate_criterion_screening_batch(SLEEP_QUESTION, criterion_analysis(), [validated_work(PAPERS[0])])
