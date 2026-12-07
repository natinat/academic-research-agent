"""Offline tests for agent.main; all external services are mocked.

Run: python -m pytest -q archive/legacy_tests/test_main.py
"""
from types import SimpleNamespace
import json
import sys
import types

# Support offline test environments without the OpenAI SDK.
try:
    from openai import OpenAI
except ImportError:
    fake_openai = types.ModuleType("openai")
    fake_openai.OpenAI = lambda *args, **kwargs: object()
    sys.modules["openai"] = fake_openai

import pytest

from archive import legacy_main as entry
from archive.legacy_shared_state import ResearchState


@pytest.fixture
def harness(monkeypatch, tmp_path):
    calls = {"parser": [], "controller_init": [], "controller_run": []}

    def parse(text):
        calls["parser"].append(text)
        return SimpleNamespace(
            research_question="How do research agents work?",
            min_citations=5,
            year_from=2020,
            year_to=2025,
            model_dump_json=lambda indent=2: '{"research_question": "How do research agents work?"}',
        )

    class FakeController:
        def __init__(self, **kwargs):
            calls["controller_init"].append(kwargs)

        def run(self, **kwargs):
            calls["controller_run"].append(kwargs)
            state = ResearchState.model_validate(kwargs["state"])
            state.execution.status = "coverage_met"
            state.execution.iteration = 1
            state.execution.api_calls = 3
            state.execution.tokens_used = 250
            return state.model_dump()

    monkeypatch.setattr(entry, "parse_research_input", parse)
    monkeypatch.setattr(entry, "ResearchController", FakeController)
    calls["dir"] = tmp_path
    return calls


def invoke(harness, *args):
    return entry.main(["--question", "  Investigate agents since 2020  ",
                       "--reports-dir", str(harness["dir"]), *args])


def test_parser_defaults():
    args = entry.build_parser().parse_args([])
    assert (args.max_iterations, args.max_api_calls, args.max_tokens, args.openalex_page_size) == (1, 20, 15000, 3)


def test_parser_accepts_older_openalex_page_size_flag():
    assert entry.build_parser().parse_args(["--max-results-per-query", "7"]).openalex_page_size == 7


def test_custom_limits_passed_to_controller(harness):
    assert invoke(harness, "--max-iterations", "3", "--max-api-calls", "12",
                  "--max-tokens", "8000", "--openalex-page-size", "2") == 0
    assert harness["controller_init"] == [{
        "max_iterations": 3, "max_api_calls": 12,
        "max_tokens": 8000, "openalex_page_size": 2,
    }]


@pytest.mark.parametrize("flag", ["--max-iterations", "--max-api-calls", "--max-tokens", "--openalex-page-size"])
def test_nonpositive_limits_rejected_before_any_calls(harness, flag):
    with pytest.raises(ValueError, match="must be at least 1"):
        invoke(harness, flag, "0")
    assert harness["parser"] == []
    assert harness["controller_run"] == []


def test_input_parsing_and_controller_arguments(harness):
    invoke(harness)
    assert harness["parser"] == ["Investigate agents since 2020"]
    call = harness["controller_run"][0]
    assert call["research_question"] == "How do research agents work?"
    assert (call["min_citations"], call["year_from"], call["year_to"]) == (5, 2020, 2025)
    assert call["state"]["research_question"] == "How do research agents work?"
    assert call["state"]["execution"]["status"] == "not_started"


def test_interactive_question_when_no_question_flag(harness, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda prompt: "  Interactive question  ")
    assert entry.main(["--reports-dir", str(harness["dir"])]) == 0
    assert harness["parser"] == ["Interactive question"]


def test_blank_question_rejected(harness):
    with pytest.raises(ValueError, match="Please provide a research question"):
        entry.main(["--question", "   ", "--reports-dir", str(harness["dir"])])
    assert harness["parser"] == []


def test_saves_validated_json_state(harness):
    assert invoke(harness) == 0
    paths = list(harness["dir"].glob("research_state_*.json"))
    assert len(paths) == 1
    saved = json.loads(paths[0].read_text(encoding="utf-8"))
    assert saved["research_question"] == "How do research agents work?"
    assert saved["execution"]["status"] == "coverage_met"
    assert saved["execution"]["api_calls"] == 3
    from pathlib import Path
    assert Path(saved['human_review_path']).is_file()
    assert Path(saved['human_review_path']).name.startswith('human_review_')


def test_prints_execution_summary(harness, capsys):
    invoke(harness)
    output = capsys.readouterr().out
    assert "Status: coverage_met" in output
    assert "API calls: 3/20" in output
    assert "Tokens used: 250/15000" in output
    assert "Unresolved subquestions: None" in output


def test_invalid_controller_state_saved_as_failed_snapshot(harness, monkeypatch):
    class InvalidController:
        def __init__(self, **kwargs):
            pass
        def run(self, **kwargs):
            return {"execution": {"status": "unknown_status"}}
    monkeypatch.setattr(entry, "ResearchController", InvalidController)
    with pytest.raises(Exception):
        invoke(harness)
    assert list(harness["dir"].glob("research_state_*.json")) == []
    paths = list(harness["dir"].glob("failed_research_state_*.json"))
    assert len(paths) == 1
    saved = json.loads(paths[0].read_text())
    assert saved["failure"]["stage"] == "final_state_validation"
    assert saved["state"]["execution"]["status"] == "failed"


def test_controller_exception_preserves_partial_state(harness, monkeypatch):
    class FailingController:
        def __init__(self, **kwargs):
            pass
        def run(self, **kwargs):
            kwargs['state']['publications'].append({'publication_id': 'W1', 'title': 'Saved paper'})
            raise RuntimeError("Simulated controller failure")
    monkeypatch.setattr(entry, "ResearchController", FailingController)
    with pytest.raises(RuntimeError, match="Simulated controller failure"):
        invoke(harness)
    assert list(harness["dir"].glob("research_state_*.json")) == []
    paths = list(harness["dir"].glob("failed_research_state_*.json"))
    assert len(paths) == 1
    saved = json.loads(paths[0].read_text())
    assert saved['state']['publications'][0]['publication_id'] == 'W1'
    assert saved['failure'] == {'stage': 'controller', 'type': 'RuntimeError'}
    assert paths[0].with_suffix('.txt').exists()


def test_checkpoint_failure_does_not_mask_original_error(harness, monkeypatch):
    class FailingController:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            raise RuntimeError('Original failure')

    def cannot_save(*args, **kwargs):
        raise OSError('Disk unavailable')

    monkeypatch.setattr(entry, 'ResearchController', FailingController)
    monkeypatch.setattr(entry, '_save_failed_run', cannot_save)
    with pytest.raises(RuntimeError, match='Original failure'):
        invoke(harness)


def test_structured_input_preserves_question_and_filters(harness):
    assert invoke(harness, "--structured-input", "--min-citations", "7",
                  "--year-from", "2020", "--year-to", "2025") == 0
    assert harness["parser"] == []
    call = harness["controller_run"][0]
    assert call["research_question"] == "  Investigate agents since 2020  "
    assert (call["min_citations"], call["year_from"], call["year_to"]) == (7, 2020, 2025)


def test_structured_input_preserves_verbatim_question(harness):
    question = "  How do remote teams collaborate?\n"
    assert entry.main(["--question", question, "--structured-input", "--reports-dir", str(harness["dir"])]) == 0
    call = harness["controller_run"][0]
    assert call["research_question"] == call["state"]["research_question"] == question


def test_structured_input_defaults(harness):
    invoke(harness, "--structured-input")
    assert harness["parser"] == []
    call = harness["controller_run"][0]
    assert (call["min_citations"], call["year_from"], call["year_to"]) == (0, None, None)


@pytest.mark.parametrize("flags", [
    ["--min-citations", "0"], ["--year-from", "2020"], ["--year-to", "2025"],
])
def test_explicit_filters_require_structured_input(harness, flags):
    with pytest.raises(ValueError, match="require --structured-input"):
        invoke(harness, *flags)
    assert harness["parser"] == harness["controller_init"] == []


@pytest.mark.parametrize("flags", [
    ["--min-citations", "-1"],
    ["--year-from", "2025", "--year-to", "2020"],
    ["--year-from", "1799"],
])
def test_invalid_structured_filters_do_not_start_controller(harness, flags):
    with pytest.raises(ValueError):
        invoke(harness, "--structured-input", *flags)
    assert harness["parser"] == harness["controller_init"] == []
    saved = json.loads(next(harness["dir"].glob("failed_research_state_*.json")).read_text())
    assert saved["failure"]["stage"] == "input_parser"


def test_parser_failure_saved_with_runtime(harness, monkeypatch):
    monkeypatch.setattr(entry, "perf_counter", iter([100.0, 102.5]).__next__)

    def fail(text):
        raise RuntimeError("Sensitive API response")

    monkeypatch.setattr(entry, "parse_research_input", fail)
    with pytest.raises(RuntimeError, match="Sensitive API response"):
        invoke(harness)
    assert harness["controller_init"] == []
    path = next(harness["dir"].glob("failed_research_state_*.json"))
    saved = json.loads(path.read_text())
    assert saved["failure"] == {"stage": "input_parser", "type": "RuntimeError"}
    assert saved["state"]["research_question"] == "Investigate agents since 2020"
    assert saved["state"]["execution"]["runtime_seconds"] == 2.5
    assert "Sensitive API response" not in path.read_text()
    assert path.with_suffix(".txt").exists()


def test_runtime_includes_parser_and_controller(harness, monkeypatch):
    clock = {"now": 10.0}
    monkeypatch.setattr(entry, "perf_counter", lambda: clock["now"])
    original_parse = entry.parse_research_input

    def timed_parse(text):
        clock["now"] += 2.0
        return original_parse(text)

    class TimedController:
        def __init__(self, **kwargs):
            pass

        def run(self, **kwargs):
            clock["now"] += 3.0
            kwargs["state"]["execution"].update(status="coverage_met", runtime_seconds=3.0)
            return kwargs["state"]

    monkeypatch.setattr(entry, "parse_research_input", timed_parse)
    monkeypatch.setattr(entry, "ResearchController", TimedController)
    invoke(harness)
    saved = json.loads(next(harness["dir"].glob("research_state_*.json")).read_text())
    assert saved["execution"]["runtime_seconds"] == 5.0
