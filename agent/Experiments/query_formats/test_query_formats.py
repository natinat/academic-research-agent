"""Offline tests for OpenAlex comparison, annotation and analysis."""

import csv
import json
from datetime import datetime, timezone
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
import requests

from agent.Experiments import planner_query_formats
from agent.Experiments.query_formats import analyse_query_formats as analysis
from agent.Experiments.query_formats import evaluate_query_formats as evaluator


@pytest.fixture
def questions():
    return [
        {
            "id": qid,
            "question": f"How does {qid} affect a test outcome?",
            "queries": {
                "Q0": f"How does {qid} affect a test outcome?",
                "Q1": f"{qid} test outcome",
                "Q2": f'{qid} "test outcome"',
                "Q3": f'{qid} AND ("test outcome" OR measurement)',
                "Q4": f'({qid} OR "test concept") AND ("test outcome" OR measurement)',
            },
        }
        for qid in ("test-1", "test-2", "test-3")
    ]


def mock_response(payload, status=200):
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode("utf-8")
    return response


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


@pytest.mark.parametrize("strategy", ["Q1", "Q3", "Q4"])
def test_historical_planner_can_still_formulate_retired_formats(monkeypatch, strategy):
    question = evaluator.load_questions(evaluator.DIRECTORY / "query_formats.json")[0]
    query = question["queries"][strategy]

    def parse(**arguments):
        assert f"{strategy} —" in arguments["input"][0]["content"]
        assert json.loads(arguments["input"][1]["content"])["search_strategy"] == strategy
        return SimpleNamespace(output_parsed={"query": query, "justification": "Historical query format."})

    monkeypatch.setattr(planner_query_formats, "client", SimpleNamespace(responses=SimpleNamespace(parse=parse)))
    request = planner_query_formats.PlannerRequest(research_question=question["question"], search_strategy=strategy)
    assert planner_query_formats.plan_research(request).query == query


def test_sends_each_fixture_exactly_and_exports_blind_annotations(tmp_path):
    questions = evaluator.load_questions(evaluator.DIRECTORY / "query_formats.json")
    assert [item["id"] for item in questions] == ["RQ1", "RQ2", "RQ3"]
    calls = []

    def get(url, *, params, headers, timeout, allow_redirects):
        assert url == "https://api.openalex.org/works"
        assert set(params) == {"search", "page", "per_page"}
        assert params["page"] == 1 and params["per_page"] == 10
        assert headers == {"Authorization": "Bearer fake-test-key"}
        assert timeout == 30 and allow_redirects is False
        request = requests.Request("GET", url, params=params).prepare()
        calls.append(parse_qs(urlsplit(request.url).query)["search"][0])
        return mock_response({
            "meta": {"count": 876},
            "results": [
                {"id": "https://openalex.org/W42", "title": "First-ranked title", "relevance_score": 8.5,
                 "abstract_inverted_index": {"study": [2], "A": [0], "test": [1]},
                 "publication_year": 2025, "doi": "https://doi.org/10.0000/example"},
                {"id": "W3", "title": "Second-ranked title"},
            ],
        })

    directory = tmp_path / "run"
    summary = evaluator.run_experiment(questions, directory, get=get, api_key="fake-test-key")
    expected = [item["queries"][fmt] for item in questions for fmt in evaluator.FORMATS]
    assert calls == expected
    runs = read_csv(directory / "retrieval_runs.csv")
    assert [row["query"] for row in runs] == expected
    assert runs[0]["matching_publication_count"] == "876"
    assert runs[0]["retrieved_count"] == "2"
    results = read_csv(directory / "retrieval_results.csv")
    assert len(results) == 30
    assert [(row["openalex_id"], row["rank"], row["openalex_relevance_score"]) for row in results[:2]] == [
        ("W42", "1", "8.5"), ("W3", "2", ""),
    ]
    annotations = read_csv(directory / "publication_annotations.csv")
    assert len(annotations) == 6
    assert [(row["question_id"], row["openalex_id"]) for row in annotations] == [
        (item["id"], work_id) for item in questions for work_id in ("W3", "W42")
    ]
    assert set(annotations[0]) == {
        "question_id", "research_question", "openalex_id", "title", "abstract",
        "year", "doi", "relevance_score", "annotation_notes",
    }
    assert annotations[0]["abstract"] == ""
    assert annotations[1]["abstract"] == "A test study"
    assert annotations[1]["year"] == "2025"
    assert annotations[1]["doi"] == "https://doi.org/10.0000/example"
    assert all(row["relevance_score"] == row["annotation_notes"] == "" for row in annotations)
    assert (summary["research_questions"], summary["query_formats"], summary["api_requests"]) == (3, 5, 15)
    assert summary["retrieved_publication_records"] == 30
    assert summary["unique_publications"] == 2
    assert summary["question_publication_pairs"] == 6
    assert summary["llm_calls"] == summary["llm_tokens"] == 0
    assert json.loads((directory / "run_summary.json").read_text()) == summary


def test_records_failed_attempts_and_measures_retries(tmp_path, questions, monkeypatch):
    replies = iter([
        mock_response({"error": "temporarily unavailable"}, 503),
        mock_response({"meta": {"count": 100}, "results": []}),
        mock_response({"message": "invalid query fake-test-key"}, 400),
        requests.Timeout("timeout"),
        mock_response({"meta": {"count": 7}, "results": "malformed"}),
        mock_response({"results": []}),
        mock_response({"results": []}),
    ])
    calls = []
    ticks = iter(range(16))
    monkeypatch.setattr(evaluator.time, "perf_counter", lambda: next(ticks))
    clock_values = iter((
        datetime(2026, 12, 5, 14, 0, 0, tzinfo=timezone.utc),
        datetime(2026, 12, 5, 14, 0, 15, tzinfo=timezone.utc),
    ))

    class RunClock:
        @staticmethod
        def now(tz):
            assert tz == timezone.utc
            return next(clock_values)

    monkeypatch.setattr(evaluator, "datetime", RunClock)

    def get(url, *, params, **kwargs):
        calls.append(params["search"])
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    directory = tmp_path / "run"
    summary = evaluator.run_experiment(
        questions[:1], directory, get=get, api_key="fake-test-key", retry_delay=0,
    )
    assert calls == [questions[0]["queries"][fmt] for fmt in ("Q0", "Q0", "Q1", "Q2", "Q2", "Q3", "Q4")]
    rows = read_csv(directory / "retrieval_runs.csv")
    assert rows[0]["api_seconds"] == "2"
    assert rows[0]["http_status"] == "200" and rows[0]["error"] == ""
    assert json.loads(rows[0]["attempts"])[0] == {
        "http_status": 503, "api_seconds": 1, "error": "HTTP 503 temporarily unavailable",
    }
    assert rows[1]["http_status"] == "400"
    assert rows[1]["error"] == "HTTP 400 invalid query [redacted]"
    assert json.loads(rows[2]["attempts"])[0]["error"] == "Timeout"
    assert rows[2]["matching_publication_count"] == "7"
    assert "results array" in rows[2]["error"]
    assert rows[3]["matching_publication_count"] == ""
    assert summary["api_requests"] == 7
    assert summary["successful_requests"] == 3 and summary["failed_requests"] == 4
    assert summary["successful_queries"] == 3 and summary["failed_queries"] == 2
    assert summary["started_at_utc"] == "2026-12-05T14:00:00+00:00"
    assert summary["finished_at_utc"] == "2026-12-05T14:00:15+00:00"
    assert summary["total_execution_seconds"] == 15
    assert summary["total_api_seconds"] == 7 and summary["average_api_seconds"] == 1
    assert read_csv(directory / "publication_annotations.csv") == []


def test_analysis_distinguishes_unjudged_non_relevant_and_failed(tmp_path):
    directory = tmp_path / "run"
    directory.mkdir()
    results = {
        "A": {"Q0": ["W1", "W2"], "Q1": ["W2", "W3"], "Q2": ["W3"], "Q3": ["W4"], "Q4": []},
        "B": {"Q0": ["W1"], "Q1": [], "Q2": [], "Q3": [], "Q4": []},
    }
    runs = [
        {"question_id": qid, "query_format": fmt, "retrieved_count": len(works), "api_seconds": 0.5,
         "error": "HTTP 400" if (qid, fmt) == ("B", "Q4") else ""}
        for qid, formats in results.items() for fmt, works in formats.items()
    ]
    evaluator.write_csv(directory / "retrieval_runs.csv", tuple(runs[0]), runs)
    ranks = [
        {"question_id": qid, "query_format": fmt, "rank": rank, "openalex_id": work_id}
        for qid, formats in results.items() for fmt, works in formats.items()
        for rank, work_id in enumerate(works, 1)
    ]
    evaluator.write_csv(directory / "retrieval_results.csv", tuple(ranks[0]), ranks)
    annotations = [
        {"question_id": qid, "openalex_id": wid, "relevance_score": rating}
        for qid, wid, rating in (("A", "W1", 2), ("A", "W2", 0), ("A", "W3", ""), ("A", "W4", 1), ("B", "W1", 0))
    ]
    path = directory / "publication_annotations.csv"
    evaluator.write_csv(path, tuple(annotations[0]), annotations)

    report = analysis.calculate_metrics(*analysis.load_run_data(directory, path))
    rows = {(row["question_id"], row["query_format"]): row for row in report["metrics_per_question"]}
    a0 = rows["A", "Q0"]
    assert a0["precision_at_10"] == 0.1 and a0["mean_relevance_score"] == 1
    assert a0["relevant_publication_yield"] == a0["unique_relevant_publication_contribution"] == 1
    a1 = rows["A", "Q1"]
    assert a1["precision_at_10"] is None
    assert a1["missing_annotations"] == a1["non_relevant_count"] == 1
    assert rows["A", "Q4"]["precision_at_10"] == 0
    assert rows["B", "Q4"]["precision_at_10"] is None
    assert rows["B", "Q0"]["relevant_publication_yield"] == 0
    assert rows["B", "Q0"]["unique_relevant_publication_contribution"] is None
    q0 = next(row for row in report["metrics_by_format"] if row["query_format"] == "Q0")
    assert q0["precision_at_10"] == 0.05 and q0["questions_in_precision"] == 2
    assert q0["unique_relevant_publication_contribution"] == q0["questions_in_unique_contribution"] == 1
    assert q0["mean_relevance_score"] == 0.5
    assert q0["total_api_seconds"] == 1 and q0["mean_api_seconds"] == 0.5
    pairs = {(row["query_format_a"], row["query_format_b"]): row for row in report["overlap_by_format_pair"]}
    assert pairs["Q0", "Q1"]["shared_question_publication_pairs"] == 1
    assert pairs["Q0", "Q1"]["mean_jaccard"] == pytest.approx(1 / 6)
    assert pairs["Q0", "Q4"]["questions_compared"] == 1


def test_rejects_fixture_rewrites(tmp_path, questions):
    path = tmp_path / "queries.json"
    questions[0]["queries"]["Q0"] += " "
    path.write_text(json.dumps({"research_questions": questions}), encoding="utf-8")
    with pytest.raises(ValueError, match="exactly match"):
        evaluator.load_questions(path)
