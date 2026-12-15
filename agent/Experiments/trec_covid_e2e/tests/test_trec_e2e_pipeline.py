"""Offline checks of the TREC-COVID experiment pipeline around the production Controller."""

import json
from collections import Counter

import httpx
import pytest
from openai import OpenAI

from agent import openalex_retrieval, screening_judge
from agent.shared_state import ResearchQuestionAnalysis
from agent.Experiments.trec_covid_e2e import config, run_experiment as experiment
from agent.Experiments.trec_covid_e2e.offline import FakeOpenAI, OfflineCrossref

QUESTION = "Does Vitamin D impact COVID-19 prevention and treatment?"
GROUND_TRUTH_DOC_IDS = ["ug7v899j", "02tnwd4m", "ejv2xln0"]


def publication(number, title=True, abstract=True):
    return {"publication_id": f"W9{number:09d}", "title": f"Vitamin D study {number}" if title else None,
            "abstract": f"Abstract {number} reports vitamin D outcomes." if abstract else None,
            "doi": None, "publication_year": 2020, "authors": []}


def agent_input(count=8, title_only=(7,), missing=(8,)):
    publications = [publication(n, abstract=n not in title_only, title=n not in missing) if n not in missing
                    else publication(n, title=False, abstract=False) for n in range(1, count + 1)]
    return {"42": {"question_id": "42", "research_question": QUESTION, "publications": publications}}


def responder(statuses=None, fail_batches=(), fail_planner=False, failures=None):
    """statuses: pid -> (topic, constraint, evidence). Failing batches raise like an API error."""
    statuses = statuses or {}

    def respond(model, messages, text_format):
        context = json.loads(messages[-1]["content"])
        name = text_format.__name__
        if name == "ResearchQuestionAnalysisResponse":
            if fail_planner:
                raise RuntimeError("Simulated Planner failure")
            return {"topics": [{"topic_id": "T1", "label": "Vitamin D", "definition": "Vitamin D and COVID-19."}],
                    "constraints": [{"constraint_id": "C1", "type": "context", "description": "COVID-19."}],
                    "required_evidence": "Reported effects of vitamin D on COVID-19 prevention or treatment."}
        if name == "BatchScreeningResponse":
            ids = [p["publication_id"] for p in context["publications"]]
            if any(pid in fail_batches for pid in ids):
                if failures is not None:
                    failures.append(ids)
                raise RuntimeError("Simulated screening failure")
            slots = {}
            for index, item in enumerate(context["publications"], 1):
                topic, constraint, evidence = statuses.get(item["publication_id"], ("Yes", "Yes", "Yes"))
                title_only = item["screening_basis"] == "title_only"
                slots[f"publication_{index}"] = {
                    "publication_id": item["publication_id"],
                    "topic_matches": [{"criterion_id": "T1", "status": topic, "justification": "Test."}],
                    "constraint_matches": [{"criterion_id": "C1", "status": constraint, "justification": "Test."}],
                    "evidence_match": {"criterion_id": "E1", "status": evidence, "justification": "Test."},
                    "key_findings": [] if title_only else ["A finding."], "publication_gaps": [],
                    "research_methodology": None,
                }
            return {"results": slots}
        cited = [context["publications"][0]["publication_id"]]
        statement = {"text": "Assessment.", "citation_ids": cited}
        return {"topic_assessments": [dict(statement, criterion_id="T1")],
                "constraint_assessments": [dict(statement, criterion_id="C1")],
                "required_evidence_assessment": dict(statement, criterion_id="E1"),
                "treatment_type_assessment": statement, "executive_summary": statement,
                "evidence_sufficient": False, "synthesised_findings": [statement], "evidence_strengths": [],
                "evidence_limitations": [], "evidence_gaps": [], "consistency_assessment": statement,
                "future_recommendations": []}

    return respond


def run(tmp_path, fake, data=None, run_dir=None, crossref=None):
    path = experiment.execute(["42"], mode="dry_run", agent_input=data or agent_input(), runs_dir=tmp_path,
                              run_dir=run_dir, openai_factory=lambda monitor: experiment.RecordingClient(fake, monitor),
                              crossref_get=crossref or OfflineCrossref())
    question = path / "questions" / "Q42"
    summary = json.loads((question / "question_summary.json").read_text())
    state = json.loads((question / "state.json").read_text())
    return path, summary, state


def requests_by_format(fake):
    return Counter(request["format"] for request in fake.requests)


def screening_batches(fake):
    return [[p["publication_id"] for p in json.loads(r["input"][-1]["content"])["publications"]]
            for r in fake.requests if r["format"] == "BatchScreeningResponse"]


def test_full_question_uses_one_planner_call_batches_of_four_and_one_assessment(tmp_path):
    fake = FakeOpenAI(responder({"W9000000002": ("Yes", "Yes", "Unknown"), "W9000000003": ("Yes", "Yes", "No")}))
    _, summary, state = run(tmp_path, fake)
    assert requests_by_format(fake) == {"ResearchQuestionAnalysisResponse": 1, "BatchScreeningResponse": 2,
                                        "EvidenceAssessment": 1}
    batches = screening_batches(fake)
    flat = [pid for batch in batches for pid in batch]
    assert all(len(batch) <= config.SCREENING_BATCH_SIZE for batch in batches)
    assert len(flat) == len(set(flat)) == 7  # W9000000008 has no title or abstract
    assert summary["status"] == "complete" and summary["termination_reason"] == "collection_target_met"
    assert summary["openalex_attempts"] == summary["requeries_executed"] == summary["retries_detected"] == 0
    assert summary["unattributed_openai_requests"] == 0
    assert state["execution"]["iteration"] == 1 and len(state["iteration_history"]) == 1
    assert state["final_report"] and "TREC-COVID candidate collection" in state["final_report"]


def test_coverage_counts_every_assessable_publication_and_only_policy_b_reaches_assessment(tmp_path):
    statuses = {"W9000000001": ("Yes", "Yes", "No"), "W9000000002": ("No", "Yes", "Yes"),
                "W9000000003": ("Yes", "No", "Unknown"), "W9000000007": ("Yes", "Unknown", "Unknown")}
    fake = FakeOpenAI(responder(statuses))
    path, _, state = run(tmp_path, fake)
    coverage = state["iteration_history"][-1]["coverage_after"]["criteria"]
    assert {item["total_assessed_publications"] for item in coverage} == {7}
    included = sorted(p["publication_id"] for p in state["publications"] if p.get("is_relevant"))
    assert included == ["W9000000003", "W9000000004", "W9000000005", "W9000000006", "W9000000007"]
    assessment = json.loads((path / "questions" / "Q42" / "calls" / "assessment.json").read_text())
    assert sorted(assessment["publication_ids"]) == included
    sent = json.loads(fake.requests[-1]["input"][-1]["content"])["publications"]
    assert sorted(p["publication_id"] for p in sent) == included
    title_only = next(p for p in state["publications"] if p["publication_id"] == "W9000000007")
    assert title_only["screening_basis"] == "title_only" and title_only["evidence_match"]["status"] == "Unknown"
    assert title_only["relevance_score"] == 1 and title_only["key_findings"] == title_only["publication_gaps"] == []
    missing = next(p for p in state["publications"] if p["publication_id"] == "W9000000008")
    assert missing["screening_basis"] == "not_assessable" and missing.get("is_relevant") is None


def test_ground_truth_and_identifiers_never_reach_the_models(tmp_path):
    fake = FakeOpenAI(responder())
    run(tmp_path, fake)
    sent = json.dumps([request["input"] for request in fake.requests])
    for forbidden in (*GROUND_TRUTH_DOC_IDS, "narrative", "ground_truth", "relevance_class", "stratum", "TREC"):
        assert forbidden not in sent


def test_saved_agent_input_contains_no_ground_truth():
    from agent.Experiments.trec_covid_e2e.prepare_dataset import LEAKAGE_KEYS, validate

    assert validate() == []
    data = json.loads(config.AGENT_INPUT_FILE.read_text())
    truth = json.loads(config.GROUND_TRUTH_FILE.read_text())["rows"]
    text = json.dumps(data)
    assert not any(row["doc_id"] in text for row in truth)
    assert all(not LEAKAGE_KEYS & p.keys() for q in data["questions"] for p in q["publications"])


def test_unmet_coverage_records_a_would_be_requery_without_executing_one(tmp_path):
    fake = FakeOpenAI(responder({f"W9{n:09d}": ("Yes", "No", "Yes") for n in range(1, 8)}))
    _, summary, state = run(tmp_path, fake)
    assert summary["termination_reason"] == "iteration_limit_reached"
    assert summary["would_requery"] is True and summary["requery_instructions"]
    assert summary["requeries_executed"] == 0 and len(state["iteration_history"]) == 1
    assert requests_by_format(fake)["ResearchQuestionAnalysisResponse"] == 1


def test_failed_batch_is_recorded_once_and_independent_batches_continue(tmp_path):
    failures = []
    fake = FakeOpenAI(responder(fail_batches={"W9000000001"}, failures=failures))
    _, summary, state = run(tmp_path, fake)
    assert failures == [["W9000000001", "W9000000002", "W9000000003", "W9000000004"]]
    batches = screening_batches(fake)
    assert batches.count(failures[0]) == 1
    assert all(set(batch).isdisjoint(failures[0]) for batch in batches if batch != failures[0])
    assert summary["failed_publication_ids"] == failures[0]
    assert summary["status"] == "complete_with_failures"
    assert [f["status"] for f in summary["failures"]] == ["failed"]
    saved = {p["publication_id"]: p for p in state["publications"]}
    assert not set(failures[0]) & saved.keys()  # never classified as irrelevant
    assert saved["W9000000005"]["relevance_score"] == 2
    assert requests_by_format(fake)["EvidenceAssessment"] == 1


def test_failed_planner_call_prevents_dependent_calls(tmp_path):
    fake = FakeOpenAI(responder(fail_planner=True))
    _, summary, state = run(tmp_path, fake)
    assert requests_by_format(fake) == {"ResearchQuestionAnalysisResponse": 1}
    assert summary["failure_stage"] == "research_question_analysis" and summary["status"] == "complete_with_failures"
    assert state["iteration_history"] == []


def test_empty_evidence_collection_skips_the_assessment_judge(tmp_path):
    fake = FakeOpenAI(responder({f"W9{n:09d}": ("Yes", "Yes", "No") for n in range(1, 8)}))
    _, summary, _ = run(tmp_path, fake)
    assert "EvidenceAssessment" not in requests_by_format(fake)
    assert summary["assessment_status"] == "no_evidence"


def test_resume_reuses_completed_calls_and_never_repeats_attempted_ones(tmp_path):
    fake = FakeOpenAI(responder())
    path, _, first = run(tmp_path, fake)
    question = path / "questions" / "Q42"
    calls = len(fake.requests)
    (question / "question_summary.json").unlink()
    _, summary, second = run(tmp_path, fake, run_dir=path)
    assert len(fake.requests) == calls
    assert [p.get("relevance_score") for p in second["publications"]] == [p.get("relevance_score")
                                                                          for p in first["publications"]]

    # An interrupted call (attempted, never completed) is not repeated on resume.
    batch = next(question.glob("calls/screening_*.json"))
    record = json.loads(batch.read_text())
    batch.write_text(json.dumps({**record, "status": "started", "output": None}))
    (question / "calls" / "assessment.json").unlink()
    (question / "question_summary.json").unlink()
    _, summary, _ = run(tmp_path, fake, run_dir=path)
    # Only the deleted assessment is requested again; no screening batch is resubmitted.
    assert [r["format"] for r in fake.requests[calls:]] == ["EvidenceAssessment"]
    assert len([r for r in fake.requests if r["format"] == "BatchScreeningResponse"]) == 2
    assert summary["failed_publication_ids"] == record["publication_ids"]
    assert any(f["status"] == "started" for f in summary["failures"])


def test_call_and_token_limits_stop_calls_before_they_are_made(tmp_path, monkeypatch):
    monkeypatch.setitem(config.COMPONENT_CALL_LIMITS, "screening", 1)
    fake = FakeOpenAI(responder())
    _, summary, _ = run(tmp_path, fake)
    assert requests_by_format(fake)["BatchScreeningResponse"] == 1
    assert summary["termination_reason"] == "budget_exhausted"
    assert summary["usage_by_component"]["screening"]["attempted"] == 1

    monkeypatch.setitem(config.COMPONENT_CALL_LIMITS, "screening", 8)
    monkeypatch.setattr(config, "MAX_TOTAL_TOKENS", 25_000)
    fake = FakeOpenAI(responder())
    _, summary, _ = run(tmp_path, fake)
    assert "BatchScreeningResponse" not in requests_by_format(fake)
    assert summary["termination_reason"] == "budget_exhausted"


def test_run_call_limit_is_shared_across_questions(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MAX_PRODUCTION_LLM_CALLS", 2)
    fake = FakeOpenAI(responder())
    _, summary, _ = run(tmp_path, fake)
    assert len(fake.requests) == 2 and summary["termination_reason"] == "budget_exhausted"


def test_openalex_and_requery_paths_are_blocked(tmp_path):
    guard = experiment.QuestionGuard(tmp_path, tmp_path / "q", "42", experiment.UsageMonitor(), lambda *a, **k: None)
    counters = {"retrieval_injections": 0, "requery_attempts": 0, "openalex_attempts": 0}
    with experiment.experiment_boundaries(guard, [], counters, None, OfflineCrossref()):
        from agent import controller

        with pytest.raises(experiment.OpenAlexBlocked):
            openalex_retrieval.retrieve_publications(query="x")
        with pytest.raises(experiment.OpenAlexBlocked):
            import socket
            socket.getaddrinfo("api.openalex.org", 443)
        with pytest.raises(experiment.RequeryBlocked):
            controller.plan_research(None, None)
    assert counters["openalex_attempts"] == 2 and counters["requery_attempts"] == 1


def test_sdk_makes_one_request_on_server_errors_with_max_retries_zero():
    attempts = []

    def handler(request):
        attempts.append(request.url)
        return httpx.Response(500, json={"error": {"message": "server error"}})

    client = OpenAI(api_key="offline", base_url="http://offline.invalid/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    monitor = experiment.UsageMonitor()
    monitor.begin()
    analysis = ResearchQuestionAnalysis(topics=[{"topic_id": "T1", "label": "D", "definition": "Vitamin D."}],
                                        constraints=[], required_evidence="Effects.")
    work = {"publication_id": "W9000000001", "title": "Title", "abstract": None,
            "validation": {"missing_fields": [], "screening_basis": "title_only", "eligible": True}}
    original = screening_judge.client
    screening_judge.client = experiment.RecordingClient(client, monitor)
    try:
        with pytest.raises(Exception):
            screening_judge.evaluate_criterion_screening_batch(QUESTION, analysis, [work])
    finally:
        screening_judge.client = original
    assert len(attempts) == 1 and monitor.current["requests"] == 1


def test_live_client_disables_sdk_retries(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    client = experiment.live_client(experiment.UsageMonitor())
    assert client._client.max_retries == 0


def test_a_second_request_within_one_call_is_refused():
    monitor = experiment.UsageMonitor()
    monitor.begin()
    monitor.before_request({"model": "m"})
    with pytest.raises(experiment.RetryDetected):
        monitor.before_request({"model": "m"})
    with pytest.raises(experiment.ExperimentGuardError):
        experiment.UsageMonitor().before_request({"model": "m"})


def test_crossref_lookups_are_made_once_per_url_without_retries(tmp_path):
    offline = OfflineCrossref()
    recorder = experiment.CrossrefRecorder(tmp_path / "cache.json", get=offline)
    for _ in range(2):
        with pytest.raises(Exception):
            recorder("https://api.crossref.org/works/10.1/x", 3)
    resumed = experiment.CrossrefRecorder(tmp_path / "cache.json", get=offline)
    with pytest.raises(Exception):
        resumed("https://api.crossref.org/works/10.1/x", 3)
    assert len(offline.calls) == 1 and recorder.calls == 1 and resumed.calls == 0
