"""Offline tests for SPIDER query construction and its evaluation logs."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from agent.Experiments import evaluate_planner_requery as evaluator
from agent.Experiments import planner_requery, planner_spider


QUESTION = "How does remote working affect employee productivity and wellbeing?"
GAP = "Evidence on employee wellbeing during remote working."
BOOLEAN_QUERY = (
    '("remote working" OR telecommuting) '
    'AND (("employee productivity" OR "worker productivity") OR wellbeing)'
)
ANALYSIS = {
    "concepts": [
        {"id": "work", "component": "PI", "source_text": "remote working",
         "terms": ["remote working", "telecommuting"]},
        {"id": "productivity", "component": "E", "source_text": "employee productivity",
         "terms": ["employee productivity", "worker productivity"]},
        {"id": "wellbeing", "component": "E", "source_text": "wellbeing", "terms": ["wellbeing"]},
    ],
    "required_blocks": [["work"], ["productivity", "wellbeing"]],
    "justification": "Either outcome can contribute evidence about remote working.",
}


def make_request(strategy="S1", prior_query=None):
    history = [planner_spider.SearchHistoryEntry(
        iteration=1, trigger_scenario=None, search_strategy="S0", queries=[QUESTION]
    )]
    if prior_query is not None:
        history.append(planner_spider.SearchHistoryEntry(
            iteration=2, trigger_scenario="Low yield", search_strategy="S1", queries=[prior_query]
        ))
    return planner_spider.PlannerRequeryRequest(
        iteration=len(history) + 1,
        research_question=QUESTION,
        trigger_scenario="An evidence gap remains." if strategy == "S2" else "Results were limited.",
        evidence_gap=GAP if strategy == "S2" else None,
        search_strategy=strategy,
        requery_instructions=planner_spider.STRATEGY_INSTRUCTIONS[strategy],
        search_history=history,
    )


def make_draft(request, analysis):
    return {
        "iteration": request.iteration,
        "search_strategy": request.search_strategy,
        "analysis": analysis,
        "reasoning": "Considered the trigger and previous searches.",
    }


def make_response(payload, status="completed"):
    raw = {
        "status": status,
        "output_text": payload if isinstance(payload, str) else json.dumps(payload),
        "usage": {"input_tokens": 40, "output_tokens": 30},
        "created_at": 1,
        "completed_at": 2,
    }
    return SimpleNamespace(**raw, model_dump=lambda **_: raw)


def make_client(response):
    return SimpleNamespace(responses=SimpleNamespace(create=Mock(return_value=response)))


@pytest.mark.parametrize("strategy", ["S1", "S2"])
def test_spider_uses_one_structured_call_and_constructs_boolean_query(strategy):
    request = make_request(strategy)
    if strategy == "S2":
        analysis = {
            **ANALYSIS,
            "concepts": [
                ANALYSIS["concepts"][0],
                {"id": "wellbeing", "component": "E", "source_text": "employee wellbeing",
                 "terms": ["employee wellbeing"]},
            ],
            "required_blocks": [["work"], ["wellbeing"]],
            "justification": "Target the gap about employee wellbeing.",
        }
        expected = '("remote working" OR telecommuting) AND "employee wellbeing"'
    else:
        analysis = ANALYSIS
        expected = BOOLEAN_QUERY
    response = make_response(make_draft(request, analysis))
    client = make_client(response)
    responses, drafts, queries = [], [], []

    plan = planner_spider.plan_requery(
        request, client=client, record_response=responses.append,
        record_draft=drafts.append, record_query=queries.append,
    )

    assert plan.iteration == request.iteration
    assert plan.search_strategy == strategy
    assert plan.spider_analysis.model_dump() == analysis
    assert {concept.component for concept in plan.spider_analysis.concepts} == {"PI", "E"}
    assert len(plan.queries) == 1
    assert plan.queries[0].query == expected
    assert plan.queries[0].justification == analysis["justification"]
    assert responses == [response]
    assert drafts[0].analysis == plan.spider_analysis
    assert queries == [expected]
    client.responses.create.assert_called_once_with(
        model="gpt-4o-mini", temperature=0,
        input=[
            {"role": "system", "content": planner_spider.SPIDER_SYSTEM_PROMPT},
            {"role": "user", "content": request.model_dump_json()},
        ],
        text={"format": {"type": "json_schema", "name": "SpiderDraft",
                         "schema": planner_spider.SpiderDraft.model_json_schema(), "strict": True}},
    )


def test_s3_preserves_v2_semantic_prompt_and_request_format():
    request = make_request("S3")
    response = make_response({
        "iteration": request.iteration,
        "search_strategy": "S3",
        "queries": [{"query": QUESTION, "justification": "Use semantic retrieval."}],
        "reasoning": "Change the retrieval mechanism.",
    })
    client = make_client(response)
    drafts, queries = [], []
    plan = planner_spider.plan_requery(
        request, client=client, record_draft=drafts.append, record_query=queries.append,
    )
    assert plan.queries[0].query == QUESTION
    assert not drafts and not queries
    client.responses.create.assert_called_once_with(
        model="gpt-4o-mini", temperature=0,
        input=[
            {"role": "system", "content": planner_requery.PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": request.model_dump_json()},
        ],
        text={"format": {"type": "json_schema", "name": "RequeryPlan",
                         "schema": planner_requery.RequeryPlan.model_json_schema(), "strict": True}},
    )


@pytest.mark.parametrize("blocks", [
    [], [[], ["work", "productivity", "wellbeing"]], [["unknown", "productivity", "wellbeing"]],
    [["work", "productivity"]], [["work"], ["work", "productivity", "wellbeing"]],
])
def test_invalid_blocks_keep_the_draft_and_do_not_build_a_query(blocks):
    request = make_request()
    client = make_client(make_response(make_draft(request, ANALYSIS | {"required_blocks": blocks})))
    drafts, queries = [], []
    with pytest.raises(ValueError, match="exactly once in nonempty blocks"):
        planner_spider.plan_requery(
            request, client=client, record_draft=drafts.append, record_query=queries.append,
        )
    assert drafts[0].analysis.required_blocks == blocks
    assert not queries
    client.responses.create.assert_called_once()


@pytest.mark.parametrize("changes,match", [
    ({"id": "productivity"}, "unique and nonblank"),
    ({"id": " "}, "unique and nonblank"),
    ({"source_text": "wellbeing? Evidence"}, "occur in the question or gap"),
    ({"source_text": ""}, "occur in the question or gap"),
    ({"terms": []}, "one to three terms"),
    ({"terms": ["one", "two", "three", "four"]}, "one to three terms"),
    ({"terms": [" "]}, "contain no Boolean syntax"),
    ({"terms": ["remote OR working"]}, "contain no Boolean syntax"),
    ({"terms": ["remote   working", "REMOTE working"]}, "Duplicate term"),
])
def test_invalid_concepts_are_rejected(changes, match):
    request = make_request("S2")
    concepts = [ANALYSIS["concepts"][0] | changes, *ANALYSIS["concepts"][1:]]
    client = make_client(make_response(make_draft(request, ANALYSIS | {"concepts": concepts})))
    with pytest.raises(ValueError, match=match):
        planner_spider.plan_requery(request, client=client)
    client.responses.create.assert_called_once()


@pytest.mark.parametrize("status,payload,error", [
    ("incomplete", "", ValueError),
    ("completed", "", ValueError),
    ("completed", "{malformed", ValidationError),
    ("completed", "{}", ValidationError),
    ("completed", '{"iteration":2,"search_strategy":"S1","analysis":[],"reasoning":"Reason"}',
     ValidationError),
])
def test_malformed_or_incomplete_responses_are_retained(status, payload, error):
    response = make_response(payload, status)
    client = make_client(response)
    records, drafts = [], []
    with pytest.raises(error):
        planner_spider.plan_requery(
            make_request(), client=client, record_response=records.append, record_draft=drafts.append,
        )
    assert records == [response]
    assert not drafts
    client.responses.create.assert_called_once()


def test_null_analysis_returns_a_valid_empty_plan():
    request = make_request()
    client = make_client(make_response(make_draft(request, None)))
    plan = planner_spider.plan_requery(request, client=client)
    assert plan.queries == []
    assert plan.spider_analysis is None
    client.responses.create.assert_called_once()


@pytest.mark.parametrize("change", [{"iteration": 3}, {"search_strategy": "S3"}])
def test_spider_rejects_changes_to_controller_assignment(change):
    request = make_request()
    response = make_response(make_draft(request, ANALYSIS) | change)
    client = make_client(response)
    with pytest.raises(ValueError, match="iteration or assigned strategy"):
        planner_spider.plan_requery(request, client=client)
    client.responses.create.assert_called_once()


def test_spider_rejects_a_v2_request_before_calling_the_client():
    request = planner_requery.PlannerRequeryRequest.model_validate(make_request().model_dump())
    client = make_client(None)
    with pytest.raises(TypeError, match="SPIDER Planner request"):
        planner_spider.plan_requery(request, client=client)
    client.responses.create.assert_not_called()


def test_constructed_duplicate_is_retained_before_validation():
    request = make_request(prior_query=f" {BOOLEAN_QUERY.upper()} ")
    client = make_client(make_response(make_draft(request, ANALYSIS)))
    queries = []
    with pytest.raises(ValueError, match="Duplicate query"):
        planner_spider.plan_requery(request, client=client, record_query=queries.append)
    assert queries == [BOOLEAN_QUERY]
    client.responses.create.assert_called_once()


def test_s3_enforces_query_budget():
    request = make_request("S3")
    response = make_response({
        "iteration": request.iteration,
        "search_strategy": "S3",
        "queries": [
            {"query": "First query", "justification": "First reason"},
            {"query": "Second query", "justification": "Second reason"},
        ],
        "reasoning": "Change the retrieval mechanism.",
    })
    client = make_client(response)
    with pytest.raises(ValueError, match="query budget"):
        planner_spider.plan_requery(request, client=client)
    client.responses.create.assert_called_once()


@pytest.mark.parametrize("provider", ["openai", "huggingface"])
def test_spider_evaluator_logs_both_suites_and_preserves_partial_results(tmp_path, monkeypatch, provider):
    (tmp_path / "fixtures").mkdir()
    for filename in evaluator.FIXTURES.values():
        (tmp_path / "fixtures" / filename).write_bytes(
            (evaluator.DIRECTORY / "fixtures" / filename).read_bytes()
        )
    monkeypatch.setattr(evaluator, "DIRECTORY", tmp_path)
    monkeypatch.setattr(evaluator, "load_dotenv", lambda _: None)
    argv = ["evaluate_planner_requery", "--suite", "all", "--planner", "spider"]
    model = "gpt-4o-mini"
    client_options = {"max_retries": 0}
    if provider == "huggingface":
        model = "Qwen/Qwen2.5-72B-Instruct:deepinfra"
        argv.extend(("--provider", provider, "--model", model))
        monkeypatch.setenv("HF_API_KEY", "hf-offline-test")
        monkeypatch.setenv("OPENAI_API_KEY", "different-offline-test-key")
        client_options.update(api_key="hf-offline-test", base_url="https://router.huggingface.co/v1")
    monkeypatch.setattr("sys.argv", argv)
    attempts = []
    induce_failures = True

    def create(**kwargs):
        request = planner_spider.PlannerRequeryRequest.model_validate_json(kwargs["input"][1]["content"])
        attempts.append(request)
        assert kwargs["model"] == model and kwargs["temperature"] == 0
        if request.search_strategy == "S3":
            assert kwargs["input"][0]["content"] == planner_requery.PLANNER_SYSTEM_PROMPT
            return make_response({
                "iteration": request.iteration,
                "search_strategy": "S3",
                "queries": [{"query": request.research_question, "justification": "Semantic retrieval"}],
                "reasoning": "Change the retrieval mechanism.",
            })
        assert kwargs["input"][0]["content"] == planner_spider.SPIDER_SYSTEM_PROMPT
        analysis = {
            "concepts": [{"id": "concept", "component": "PI", "source_text": request.research_question,
                          "terms": [f"synthetic term {request.iteration}"]}],
            "required_blocks": [["concept"]],
            "justification": "Synthetic test data",
        }
        draft = make_draft(request, analysis)
        if induce_failures and request.trigger_scenario.startswith("The direct search returned no publications"):
            analysis["required_blocks"] = [["unknown"]]
        if induce_failures and request.trigger_scenario.startswith("The direct search returned mostly general"):
            draft["iteration"] += 1
        return make_response(draft)

    def make_evaluator_client(**kwargs):
        assert kwargs == client_options
        return client

    class Client:
        def __enter__(self):
            return SimpleNamespace(responses=SimpleNamespace(create=create))

        def __exit__(self, *exc):
            return None

    client = Client()
    monkeypatch.setattr(evaluator, "OpenAI", make_evaluator_client)
    monkeypatch.setattr(planner_requery, "plan_requery", lambda **_: pytest.fail("V2 Planner invoked"))

    assert evaluator.main() == 1
    failed_path, = (tmp_path / "results").glob("planner_spider_*.jsonl")
    induce_failures = False
    assert evaluator.main() == 0
    paths = set((tmp_path / "results").glob("planner_spider_*.jsonl"))
    assert failed_path in paths and len(paths) == 2
    for path in sorted(paths):
        header, *cases, summary = map(json.loads, path.read_text().splitlines())
        assert header["planner"] == "spider" and header["experiment_version"] == "V3"
        assert header["provider"] == provider and header["model"] == model
        assert ("_huggingface_" in path.name) == (provider == "huggingface")
        assert header["system_prompts"] == {
            "S1": planner_spider.SPIDER_SYSTEM_PROMPT,
            "S2": planner_spider.SPIDER_SYSTEM_PROMPT,
            "S3": planner_requery.PLANNER_SYSTEM_PROMPT,
        }
        assert len(cases) == 10
        assert summary["type"] == "summary"
        assert summary["elapsed_seconds"] >= 0
        assert (summary["input_tokens"], summary["output_tokens"], summary["total_tokens"]) == (400, 300, 700)
        assert summary["planner_calls_without_usage"] == 0
        assert {case["suite"] for case in cases} == {"scenarios", "sequences"}
        by_id = {case["input"]["id"]: case for case in cases}
        assert by_id["sufficient_evidence"]["log"][-1]["action"] == "stop"
        success = by_id["sleep_full_sequence"]
        assert [event["action"] for event in success["log"][1:]] == ["S1", "S2", "S3", "stop"]
        s1, s2, s3, _ = success["log"][1:]
        for event in (s1, s2, s3):
            assert event["validation"]["status"] == "passed"
            assert event["planner_response"]["usage"] == {"input_tokens": 40, "output_tokens": 30}
            assert event["planner_response"]["completed_at"] == 2
        assert s2["request"]["search_history"] == success["history"][:2]
        assert s2["spider_draft"]["analysis"] == s2["plan"]["spider_analysis"]
        assert s2["constructed_query"] == s2["plan"]["queries"][0]["query"]
        assert "spider_draft" not in s3
        if path != failed_path:
            assert all("error" not in case for case in cases)
            assert by_id["remote_budget_stop"]["end_reason"] == "budget_exhausted"
            continue
        failed_build = by_id["no_publications"]["log"][-1]
        assert failed_build["validation"]["status"] == "failed"
        assert failed_build["spider_draft"]["analysis"]["required_blocks"] == [["unknown"]]
        assert "constructed_query" not in failed_build
        failed_validation = by_id["low_relevance"]["log"][-1]
        assert failed_validation["validation"]["status"] == "failed"
        assert failed_validation["constructed_query"] == '"synthetic term 2"'
        assert failed_validation["spider_draft"]["analysis"]["justification"]
    assert len(attempts) == 20
