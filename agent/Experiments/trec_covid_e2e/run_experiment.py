"""Run the controlled TREC-COVID end-to-end evaluation with the production pipeline.

The production Controller runs once per question with max_iterations=1. The
experiment replaces only external boundaries: the OpenAlex search returns the fixed
TREC-COVID collection, requery planning is blocked, OpenAI clients are rebuilt with
max_retries=0 and wrapped to record usage, and every LLM call passes through a
ledger that enforces call and token limits and makes runs resumable without
repeating attempted calls. Human ground truth is never loaded here.
"""

import argparse
import contextlib
import copy
import hashlib
import json
import math
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import requests

from agent import assessment_judge, bibliographic_lookup, controller, openalex_retrieval, planner, report_write
from agent import screening_judge
from agent.api_usage import BudgetExceededError
from agent.assessment_judge import EvidenceAssessment
from agent.controller_policy import requery_instructions
from agent.report_html import render_report_html
from agent.screening_judge import CriterionScreeningResult
from agent.shared_state import ResearchQuestionAnalysis, ResearchState
from agent.Experiments.trec_covid_e2e import config

REPO_ROOT = Path(__file__).resolve().parents[3]
COMPONENTS = ("planner_analysis", "screening", "assessment")
PRODUCTION_FILES = [
    "agent/relevance.py", "agent/controller.py", "agent/controller_policy.py", "agent/shared_state.py",
    "agent/planner.py", "agent/screening_judge.py", "agent/assessment_judge.py", "agent/publication_validator.py",
    "agent/report_write.py", "agent/report_verify.py", "agent/bibliographic_lookup.py", "agent/report_html.py",
]
SOURCE_NOTICE = (
    "> **Publication source:** a fixed TREC-COVID candidate collection (CORD-19 release 2020-07-16), "
    "{count} publications for this question. No OpenAlex searches, requeries or metadata enrichment were "
    "performed. Publication IDs (W9…) are local experiment identifiers, not OpenAlex works."
)


class ExperimentGuardError(RuntimeError):
    """An experiment restriction was violated; the affected call is never made."""


class OpenAlexBlocked(ExperimentGuardError):
    pass


class RequeryBlocked(ExperimentGuardError):
    pass


class PreviouslyAttempted(ExperimentGuardError):
    """A call was attempted earlier without completing; it is not repeated automatically."""


class RetryDetected(ExperimentGuardError):
    pass


class ExperimentBudgetExceeded(BudgetExceededError):
    """Raised before a call that would exceed an experiment limit; production treats it as a budget stop."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint() -> dict:
    """What must match for saved calls to be reused: configuration, prompts, models, code and data."""
    # Machine-specific paths are excluded; every other setting must match.
    settings = {name: getattr(config, name) for name in dir(config)
                if name.isupper() and name != "PRIOR_WORKBOOKS" and not isinstance(getattr(config, name), Path)}
    parts = {
        "config": json.loads(json.dumps(settings, default=str)),
        "prompts": {
            "planner_analysis": sha256_text(planner.RESEARCH_QUESTION_ANALYSIS_INSTRUCTIONS),
            "screening": sha256_text(screening_judge.CRITERION_SCREENING_INSTRUCTIONS),
            "assessment": sha256_text(assessment_judge.ADAPTIVE_ASSESSMENT_INSTRUCTIONS),
        },
        "models": {
            "planner_analysis": planner.QUESTION_ANALYSIS_MODEL, "planner_settings": planner._LUNA_REQUEST_SETTINGS,
            "screening": screening_judge.SCREENING_MODEL, "assessment": assessment_judge.ASSESSMENT_MODEL,
        },
        "production_code": {name: hashlib.sha256((REPO_ROOT / name).read_bytes()).hexdigest()
                            for name in PRODUCTION_FILES},
        "agent_input_sha256": hashlib.sha256(config.AGENT_INPUT_FILE.read_bytes()).hexdigest(),
    }
    parts["digest"] = sha256_text(json.dumps(parts, sort_keys=True))
    return parts


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


class Ledger:
    """One JSON record per call key. A record exists from the moment a call is attempted."""

    def __init__(self, directory: Path):
        self.directory = directory
        directory.mkdir(parents=True, exist_ok=True)

    def path(self, key):
        return self.directory / f"{key}.json"

    def get(self, key):
        path = self.path(key)
        return read_json(path) if path.exists() else None

    def write(self, key, record):
        write_json(self.path(key), record)

    def records(self):
        return [read_json(path) for path in sorted(self.directory.glob("*.json"))]


def run_usage(run_dir: Path) -> dict:
    """Totals over every question ledger in the run, including failed and interrupted attempts."""
    totals = {"attempted": 0, "completed": 0, "failed": 0, "interrupted": 0, "input_tokens": 0, "output_tokens": 0,
              "total_tokens": 0, "by_component": {c: {"attempted": 0, "total_tokens": 0} for c in COMPONENTS}}
    for path in sorted(run_dir.glob("questions/*/calls/*.json")):
        record = read_json(path)
        totals["attempted"] += 1
        status = record["status"]
        totals["completed" if status == "completed" else "failed" if status == "failed" else "interrupted"] += 1
        usage = record.get("usage") or {}
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            totals[field] += usage.get(field) or 0
        component = totals["by_component"][record["component"]]
        component["attempted"] += 1
        component["total_tokens"] += usage.get("total_tokens") or 0
    return totals


class UsageMonitor:
    """Attributes each OpenAI request to the guarded call in progress; blocks unattributed or repeated requests."""

    def __init__(self):
        self.current = None
        self.unattributed = 0

    def begin(self):
        self.current = {"requests": 0, "input_tokens": None, "output_tokens": None, "total_tokens": None,
                        "model": None, "request_input": None, "request_options": None}

    def before_request(self, kwargs):
        if self.current is None:
            self.unattributed += 1
            raise ExperimentGuardError("OpenAI request outside a guarded production call")
        if self.current["requests"] >= 1:
            raise RetryDetected("A second OpenAI request within one production call")
        self.current["requests"] += 1
        self.current["model"] = kwargs.get("model")
        self.current["request_input"] = kwargs.get("input")
        self.current["request_options"] = {key: value for key, value in kwargs.items()
                                           if key not in ("input", "text_format", "model")}

    def after_response(self, response):
        usage = getattr(response, "usage", None)
        for field in ("input_tokens", "output_tokens", "total_tokens"):
            self.current[field] = getattr(usage, field, None) if usage is not None else None
        self.current["model"] = getattr(response, "model", None) or self.current["model"]

    def end(self):
        current, self.current = self.current, None
        return current


class RecordingClient:
    """Pass-through wrapper over an OpenAI client's responses.parse."""

    def __init__(self, client, monitor: UsageMonitor):
        self._client = client
        self._monitor = monitor
        self.responses = SimpleNamespace(parse=self._parse)

    def _parse(self, **kwargs):
        self._monitor.before_request(kwargs)
        response = self._client.responses.parse(**kwargs)
        self._monitor.after_response(response)
        return response


def _tokens(chars: int) -> int:
    return math.ceil(chars / config.CHARS_PER_TOKEN_ESTIMATE)


def estimate_tokens(component, *args) -> int:
    """Conservative input estimate from the instructions and serialised arguments, plus the output reserve."""
    instructions = {"planner_analysis": planner.RESEARCH_QUESTION_ANALYSIS_INSTRUCTIONS,
                    "screening": screening_judge.CRITERION_SCREENING_INSTRUCTIONS,
                    "assessment": assessment_judge.ADAPTIVE_ASSESSMENT_INSTRUCTIONS}[component]
    payload = json.dumps([a.model_dump(mode="json") if hasattr(a, "model_dump") else a for a in args],
                         ensure_ascii=False, default=str)
    return _tokens(len(instructions) + len(payload)) + config.OUTPUT_TOKEN_RESERVE[component]


def assessment_reserve(publications) -> int:
    """Upper bound for the Assessment Judge, assuming every fixed publication is selected."""
    per_publication = sum(len(p.get("title") or "") + len(p.get("abstract") or "") + 1_500 for p in publications)
    return (_tokens(len(assessment_judge.ADAPTIVE_ASSESSMENT_INSTRUCTIONS) + per_publication + 4_000)
            + config.OUTPUT_TOKEN_RESERVE["assessment"])


def serialise(result):
    return result.model_dump(mode="json") if hasattr(result, "model_dump") else result


def deserialise(component, output):
    if output is None:
        return None
    model = {"planner_analysis": ResearchQuestionAnalysis, "screening": CriterionScreeningResult,
             "assessment": EvidenceAssessment}[component]
    return model.model_validate(output)


class QuestionGuard:
    """Ledger, limits and logging for one question's production calls."""

    def __init__(self, run_dir: Path, question_dir: Path, question_id: str, monitor: UsageMonitor, log):
        self.run_dir = run_dir
        self.question_id = question_id
        self.ledger = Ledger(question_dir / "calls")
        self.monitor = monitor
        self.log = log
        self.reserve = 0
        self.round_failed = False
        self.screened_ids = {}

    def attempts(self, component=None):
        return [r for r in self.ledger.records() if component is None or r["component"] == component]

    def check_limits(self, component, estimate):
        if len(self.attempts(component)) >= config.COMPONENT_CALL_LIMITS[component]:
            raise ExperimentBudgetExceeded(f"{component} call limit for Q{self.question_id} reached")
        if len(self.attempts()) >= config.MAX_LLM_CALLS_PER_QUESTION:
            raise ExperimentBudgetExceeded(f"Per-question call limit for Q{self.question_id} reached")
        usage = run_usage(self.run_dir)
        if usage["attempted"] >= config.MAX_PRODUCTION_LLM_CALLS:
            raise ExperimentBudgetExceeded("Run call limit reached")
        reserve = 0 if component == "assessment" else self.reserve
        if usage["total_tokens"] + estimate + reserve > config.MAX_TOTAL_TOKENS:
            raise ExperimentBudgetExceeded(
                f"{component} estimate {estimate} plus assessment reserve {reserve} exceeds the remaining "
                f"{config.MAX_TOTAL_TOKENS - usage['total_tokens']} tokens")

    def call(self, component, key, function, args, tracker, *, publication_ids=()):
        record = self.ledger.get(key)
        if record is not None and record["status"] == "completed":
            # Reuse without a new request; keep the production tracker's accounting consistent.
            tracker.record_openai_response(SimpleNamespace(usage=SimpleNamespace(
                total_tokens=(record.get("usage") or {}).get("total_tokens") or 0)))
            self.log("call_reused", component=component, key=key)
            return deserialise(component, record["output"])
        if record is not None:
            self.log("call_not_repeated", component=component, key=key, previous_status=record["status"])
            if component == "screening":
                self.round_failed = True
            raise PreviouslyAttempted(f"{key} was attempted earlier with status {record['status']}")
        estimate = estimate_tokens(component, *args)
        try:
            self.check_limits(component, estimate)
        except ExperimentBudgetExceeded as error:
            self.log("call_skipped_budget", component=component, key=key, estimate=estimate, reason=str(error))
            raise
        base = {"component": component, "key": key, "question_id": self.question_id,
                "publication_ids": list(publication_ids), "estimated_tokens": estimate, "started_at": utc_now()}
        self.ledger.write(key, {**base, "status": "started"})
        self.log("call_started", component=component, key=key, estimate=estimate)
        self.monitor.begin()
        started = time.perf_counter()
        try:
            result = function(*args, tracker=tracker)
        except BaseException as error:
            usage = self.monitor.end()
            self.ledger.write(key, {**base, "status": "failed", "finished_at": utc_now(),
                                    "elapsed_seconds": time.perf_counter() - started, "usage": usage,
                                    "error_type": type(error).__name__, "error_message": str(error)[:1000]})
            self.log("call_failed", component=component, key=key, error_type=type(error).__name__)
            if component == "screening":
                self.round_failed = True
            raise
        usage = self.monitor.end()
        self.ledger.write(key, {**base, "status": "completed", "finished_at": utc_now(),
                                "elapsed_seconds": time.perf_counter() - started, "usage": usage,
                                "output": serialise(result)})
        self.log("call_completed", component=component, key=key, total_tokens=(usage or {}).get("total_tokens"))
        return result

    def failed_screening_ids(self):
        return {pid for record in self.attempts("screening") if record["status"] != "completed"
                for pid in record["publication_ids"]}


class CrossrefRecorder:
    """Crossref access without retries; each URL is requested at most once per question, also across resumes."""

    def __init__(self, cache_path: Path, get=None):
        self.cache_path = cache_path
        self.cache = read_json(cache_path) if cache_path.exists() else {}
        session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(max_retries=0)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        self._get = get or session.get
        self.calls = 0

    def __call__(self, url, timeout):
        if url in self.cache:
            return self._replay(self.cache[url])
        self.calls += 1
        started = time.perf_counter()
        try:
            response = self._get(url, timeout=timeout)
            entry = {"status_code": response.status_code, "elapsed_seconds": time.perf_counter() - started}
            try:
                entry["json"] = response.json()
            except ValueError:
                entry["json"] = None
        except requests.Timeout:
            entry = {"exception": "Timeout", "elapsed_seconds": time.perf_counter() - started}
        except requests.RequestException as error:
            entry = {"exception": "RequestException", "detail": type(error).__name__,
                     "elapsed_seconds": time.perf_counter() - started}
        self.cache[url] = entry
        write_json(self.cache_path, self.cache)
        return self._replay(entry)

    @staticmethod
    def _replay(entry):
        if entry.get("exception") == "Timeout":
            raise requests.Timeout("Recorded Crossref timeout")
        if entry.get("exception"):
            raise requests.RequestException("Recorded Crossref request failure")

        class Replayed:
            status_code = entry["status_code"]

            def json(self):
                if entry["json"] is None:
                    raise ValueError("No JSON body")
                return entry["json"]

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise requests.HTTPError(f"HTTP {self.status_code}")

        return Replayed()


def load_agent_input(path: Path = config.AGENT_INPUT_FILE) -> dict:
    data = read_json(path)
    return {question["question_id"]: question for question in data["questions"]}


@contextlib.contextmanager
def experiment_boundaries(guard: QuestionGuard, publications: list[dict], counters: dict, openai_client,
                          crossref_get):
    """Patch only the external boundaries of the production pipeline for one Controller run."""
    analyse = planner.analyse_research_question
    screen = screening_judge.evaluate_criterion_screening_batch
    assess = assessment_judge.evaluate_assessment
    check_bibliography = bibliographic_lookup.check_bibliography
    write_report = report_write.write_report
    write_final_report = report_write.write_final_report
    real_getaddrinfo = socket.getaddrinfo

    def analyse_once(question, tracker):
        return guard.call("planner_analysis", "planner_analysis", analyse, (question,), tracker)

    def screen_batch(question, analysis, batch, tracker):
        ids = [publication["publication_id"] for publication in batch]
        if len(ids) > config.SCREENING_BATCH_SIZE:
            raise ExperimentGuardError(f"Screening batch of {len(ids)} exceeds {config.SCREENING_BATCH_SIZE}")
        return guard.call("screening", "screening_" + "_".join(ids), screen, (question, analysis, batch), tracker,
                          publication_ids=ids)

    def assess_once(question, analysis, selected, coverage, tracker):
        return guard.call("assessment", "assessment", assess, (question, analysis, selected, coverage), tracker,
                          publication_ids=[p["publication_id"] for p in selected])

    def fixed_collection(query, tracker, **options):
        counters["retrieval_injections"] += 1
        if counters["retrieval_injections"] > 1:
            raise RequeryBlocked("The fixed collection is supplied once per Controller run")
        # Production requires a completed search to record one request; this local injection is that request.
        tracker.record_openalex_call()
        return copy.deepcopy(publications)

    def blocked_requery(*args, **kwargs):
        counters["requery_attempts"] += 1
        raise RequeryBlocked("Requery planning is disabled in this experiment")

    def blocked_openalex(*args, **kwargs):
        counters["openalex_attempts"] += 1
        raise OpenAlexBlocked("OpenAlex access is disabled in this experiment")

    def guarded_getaddrinfo(host, *args, **kwargs):
        if "openalex" in str(host).lower():
            counters["openalex_attempts"] += 1
            raise OpenAlexBlocked(f"OpenAlex host {host} blocked")
        return real_getaddrinfo(host, *args, **kwargs)

    def bibliography(state, **kwargs):
        return check_bibliography(state, get=crossref_get)

    def draft(state, *args, **kwargs):
        # A round ending in a screening failure is repeated without the failed batch; report only the final round.
        return None if guard.round_failed else write_report(state, *args, **kwargs)

    def final(state, **kwargs):
        markdown = write_final_report(state, **kwargs)
        notice = SOURCE_NOTICE.format(count=len(publications))
        return markdown.replace(report_write._FINAL_NOTICE, report_write._FINAL_NOTICE + "\n\n" + notice, 1)

    with contextlib.ExitStack() as stack:
        for target, name, value in [
            (controller, "analyse_research_question", analyse_once),
            (controller, "evaluate_criterion_screening_batch", screen_batch),
            (controller, "evaluate_assessment", assess_once),
            (controller, "retrieve_publications", fixed_collection),
            (controller, "plan_research", blocked_requery),
            (controller, "check_bibliography", bibliography),
            (controller, "write_report", draft),
            (controller, "write_final_report", final),
            (openalex_retrieval, "retrieve_publications", blocked_openalex),
            (openalex_retrieval, "retrieve_baseline_publications", blocked_openalex),
            (planner, "client", openai_client),
            (screening_judge, "client", openai_client),
            (assessment_judge, "client", openai_client),
            (socket, "getaddrinfo", guarded_getaddrinfo),
        ]:
            if hasattr(target, name):
                stack.enter_context(mock.patch.object(target, name, value))
        yield


def run_question(run_dir: Path, question: dict, *, openai_client, monitor, crossref_get=None) -> dict:
    qid = question["question_id"]
    question_dir = run_dir / "questions" / f"Q{qid}"
    summary_path = question_dir / "question_summary.json"
    if summary_path.exists() and read_json(summary_path).get("status") in ("complete", "complete_with_failures"):
        return read_json(summary_path)
    question_dir.mkdir(parents=True, exist_ok=True)
    log_path = question_dir / "execution_log.jsonl"

    def log(event, **details):
        with log_path.open("a", encoding="utf-8") as file:
            file.write(json.dumps({"time": utc_now(), "question_id": qid, "event": event, **details}, default=str) + "\n")

    guard = QuestionGuard(run_dir, question_dir, qid, monitor, log)
    guard.reserve = assessment_reserve(question["publications"])
    crossref = CrossrefRecorder(question_dir / "crossref_cache.json", get=crossref_get)
    counters = {"retrieval_injections": 0, "requery_attempts": 0, "openalex_attempts": 0}
    started = time.perf_counter()
    rounds = []
    max_rounds = math.ceil(len(question["publications"]) / config.SCREENING_BATCH_SIZE) + 1
    log("question_started", publications=len(question["publications"]))
    state = None
    for number in range(1, max_rounds + 1):
        excluded = guard.failed_screening_ids()
        supplied = [p for p in question["publications"] if p["publication_id"] not in excluded]
        guard.round_failed = False
        counters["retrieval_injections"] = 0
        controller_ = controller.ResearchController(
            # The production tracker also counts the single local collection injection.
            max_iterations=1, max_api_calls=config.MAX_LLM_CALLS_PER_QUESTION + 1,
            max_tokens=config.MAX_TOTAL_TOKENS, openalex_page_size=config.MAX_PUBLICATIONS_PER_QUESTION,
            min_relevance_score=config.MIN_RELEVANCE_SCORE,
        )
        with experiment_boundaries(guard, supplied, counters, openai_client, crossref):
            state = controller_.run(question["research_question"], state_filename="state.json")
        newly_failed = guard.failed_screening_ids() - excluded
        rounds.append({"round": number, "supplied": len(supplied), "excluded_before_round": sorted(excluded),
                       "termination_reason": state.execution.termination_reason,
                       "failure_stage": state.execution.failure_stage, "newly_failed_ids": sorted(newly_failed)})
        log("round_finished", **rounds[-1])
        if state.execution.failure_stage == "screening" and newly_failed:
            continue
        break

    failed_ids = guard.failed_screening_ids()
    records = guard.ledger.records()
    coverage = state.iteration_history[-1].coverage_after if state.iteration_history else None
    instructions = requery_instructions(coverage) if coverage is not None else []
    unscreened = [p.publication_id for p in state.publications if p.validation and p.validation.eligible
                  and p.screening_basis is None]
    usage_by_component = {}
    for component in COMPONENTS:
        rows = [r for r in records if r["component"] == component]
        usage_by_component[component] = {
            "attempted": len(rows), "completed": sum(r["status"] == "completed" for r in rows),
            "failed": sum(r["status"] == "failed" for r in rows),
            "interrupted": sum(r["status"] == "started" for r in rows),
            **{field: sum((r.get("usage") or {}).get(field) or 0 for r in rows)
               for field in ("input_tokens", "output_tokens", "total_tokens")},
            "elapsed_seconds": sum(r.get("elapsed_seconds") or 0 for r in rows),
            "models": sorted({(r.get("usage") or {}).get("model") for r in rows} - {None}),
            "requests": sum((r.get("usage") or {}).get("requests") or 0 for r in rows),
        }
    failures = [{"component": r["component"], "key": r["key"], "status": r["status"], "error_type": r.get("error_type"),
                 "publication_ids": r["publication_ids"]} for r in records if r["status"] != "completed"]
    complete = state.execution.status == "completed" and not failures and state.final_report is not None
    summary = {
        "question_id": qid, "research_question": question["research_question"],
        "status": "complete" if complete else "complete_with_failures",
        "rounds": rounds, "execution_status": state.execution.status,
        "termination_reason": state.execution.termination_reason, "failure_stage": state.execution.failure_stage,
        "error_type": state.execution.error_type, "assessment_status": state.assessment_results.status,
        "would_requery": bool(instructions), "requery_instructions": instructions,
        "requeries_executed": counters["requery_attempts"], "openalex_attempts": counters["openalex_attempts"],
        "retries_detected": sum(max(0, ((r.get("usage") or {}).get("requests") or 0) - 1) for r in records),
        "unattributed_openai_requests": monitor.unattributed,
        "crossref_requests": crossref.calls, "crossref_cached_urls": len(crossref.cache),
        "failed_publication_ids": sorted(failed_ids), "unscreened_publication_ids": unscreened,
        "failures": failures, "usage_by_component": usage_by_component,
        "elapsed_seconds": time.perf_counter() - started, "finished_at": utc_now(),
    }
    save_outputs(question_dir, state, guard, coverage)
    write_json(summary_path, summary)
    log("question_finished", status=summary["status"])
    return summary


def save_outputs(question_dir: Path, state: ResearchState, guard: QuestionGuard, coverage) -> None:
    records = {r["component"]: r for r in guard.ledger.records() if r["component"] != "screening"}
    (question_dir / "state.json").write_text(state.model_dump_json(indent=2), encoding="utf-8")
    write_json(question_dir / "planner_output.json", records.get("planner_analysis"))
    write_json(question_dir / "screening_outputs.json", guard.attempts("screening"))
    write_json(question_dir / "coverage_snapshot.json", coverage.model_dump(mode="json") if coverage else None)
    write_json(question_dir / "assessment_output.json", records.get("assessment") or {
        "status": state.assessment_results.status, "note": "No Assessment Judge call was made."})
    write_json(question_dir / "verification_results.json", state.verification_results)
    if state.draft_report is not None:
        (question_dir / "draft_report.md").write_text(state.draft_report, encoding="utf-8")
    if state.final_report is not None:
        (question_dir / "final_report.md").write_text(state.final_report, encoding="utf-8")
        (question_dir / "final_report.html").write_text(render_report_html(state.final_report), encoding="utf-8")


def new_run_dir(label: str, runs_dir: Path | None = None) -> Path:
    runs_dir = runs_dir or config.RUNS_DIR
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path = runs_dir / f"{stamp}_{label}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def reuse_questions(source: Path, target: Path, question_ids, current: dict) -> list[str]:
    """Copy completed question outputs from an earlier run with an identical fingerprint."""
    manifest = read_json(source / "run_manifest.json")
    if manifest["fingerprint"]["digest"] != current["digest"] or manifest["mode"] != "live":
        raise SystemExit(f"Cannot reuse {source}: configuration, prompts, code or data differ, or it was not live")
    reused = []
    for qid in question_ids:
        folder = source / "questions" / f"Q{qid}"
        if (folder / "question_summary.json").exists():
            shutil.copytree(folder, target / "questions" / f"Q{qid}")
            reused.append(qid)
    return reused


def live_client(monitor):
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(REPO_ROOT / ".env")
    return RecordingClient(OpenAI(max_retries=config.MAX_RETRIES, timeout=config.OPENAI_TIMEOUT_SECONDS), monitor)


def execute(question_ids, *, mode, run_dir=None, reuse_from=None, openai_factory=None, crossref_get=None,
            agent_input=None, runs_dir=None) -> Path:
    if len(question_ids) > config.MAX_QUESTIONS:
        raise SystemExit(f"At most {config.MAX_QUESTIONS} questions")
    questions = agent_input or load_agent_input()
    unknown = set(question_ids) - questions.keys()
    if unknown:
        raise SystemExit(f"Unknown question IDs: {sorted(unknown)}")
    current = fingerprint()
    if run_dir is None:
        run_dir = new_run_dir("live" if mode == "live" else "dry_run", runs_dir)
        manifest = {"mode": mode, "created_at": utc_now(), "git_commit": git_commit(), "fingerprint": current,
                    "question_ids": list(question_ids), "reused_questions": [],
                    "experiment_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        if reuse_from is not None:
            manifest["reused_questions"] = reuse_questions(Path(reuse_from), run_dir, question_ids, current)
            manifest["reused_from"] = str(reuse_from)
        write_json(run_dir / "run_manifest.json", manifest)
    else:
        manifest = read_json(run_dir / "run_manifest.json")
        if manifest["fingerprint"]["digest"] != current["digest"]:
            raise SystemExit("Cannot resume: configuration, prompts, code or data changed since the run started")
        if manifest["mode"] != mode:
            raise SystemExit(f"Cannot resume a {manifest['mode']} run in {mode} mode")
        manifest["question_ids"] = list(dict.fromkeys([*manifest["question_ids"], *question_ids]))
        manifest.setdefault("resumed_at", []).append(utc_now())
        write_json(run_dir / "run_manifest.json", manifest)
    monitor = UsageMonitor()
    client = openai_factory(monitor) if openai_factory else live_client(monitor)
    summaries = {}
    for qid in question_ids:
        summaries[qid] = run_question(run_dir, questions[qid], openai_client=client, monitor=monitor,
                                      crossref_get=crossref_get)
        print(f"Q{qid}: {summaries[qid]['status']} · {summaries[qid]['termination_reason']} · "
              f"assessment {summaries[qid]['assessment_status']}")
    usage = run_usage(run_dir)
    write_json(run_dir / "run_usage.json", usage)
    manifest = read_json(run_dir / "run_manifest.json")
    manifest["finished_at"] = utc_now()
    write_json(run_dir / "run_manifest.json", manifest)
    print(f"Run directory: {run_dir}")
    print(f"LLM calls attempted {usage['attempted']}/{config.MAX_PRODUCTION_LLM_CALLS}, "
          f"tokens {usage['total_tokens']}/{config.MAX_TOTAL_TOKENS}")
    return run_dir


def dry_run(question_ids) -> Path:
    """Run the full pipeline offline with synthetic model outputs and report expected calls and tokens."""
    from agent.Experiments.trec_covid_e2e.offline import FakeOpenAI, OfflineCrossref

    fake = FakeOpenAI()
    run_dir = execute(question_ids, mode="dry_run", openai_factory=lambda monitor: RecordingClient(fake, monitor),
                      crossref_get=OfflineCrossref())
    questions = load_agent_input()
    report = {"note": ("Synthetic model outputs; token figures are pre-call estimates using the real prompts and "
                       "payloads, not measured usage."), "questions": {}, "limits": {
        "max_production_llm_calls": config.MAX_PRODUCTION_LLM_CALLS, "max_total_tokens": config.MAX_TOTAL_TOKENS,
        "component_call_limits": config.COMPONENT_CALL_LIMITS}}
    total_calls = total_estimate = 0
    for qid in question_ids:
        records = Ledger(run_dir / "questions" / f"Q{qid}" / "calls").records()
        summary = read_json(run_dir / "questions" / f"Q{qid}" / "question_summary.json")
        publications = questions[qid]["publications"]
        assessable = sum(bool(p["title"] or p["abstract"]) for p in publications)
        calls = {c: sum(r["component"] == c for r in records) for c in COMPONENTS}
        estimates = {c: sum(r["estimated_tokens"] for r in records if r["component"] == c) for c in COMPONENTS}
        worst_assessment = assessment_reserve(publications)
        report["questions"][qid] = {
            "publications": len(publications), "assessable": assessable,
            "screening_batches": math.ceil(assessable / config.SCREENING_BATCH_SIZE), "calls": calls,
            "estimated_tokens": estimates, "worst_case_assessment_estimate": worst_assessment,
            "other_llm_requests": summary["unattributed_openai_requests"],
            "report_generated": (run_dir / "questions" / f"Q{qid}" / "final_report.html").exists(),
        }
        total_calls += sum(calls.values())
        total_estimate += estimates["planner_analysis"] + estimates["screening"] + worst_assessment
    report["total_calls"] = total_calls
    report["total_estimated_tokens_worst_case"] = total_estimate
    report["fake_client_requests"] = len(fake.requests)
    report["within_limits"] = (total_calls <= config.MAX_PRODUCTION_LLM_CALLS
                               and total_estimate <= config.MAX_TOTAL_TOKENS)
    write_json(run_dir / "dry_run_report.json", report)
    print(json.dumps(report, indent=2))
    return run_dir


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", nargs="+", default=config.QUESTION_IDS, help="TREC-COVID topic IDs")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="Offline pipeline with synthetic model outputs")
    mode.add_argument("--live", action="store_true", help="Paid OpenAI calls; Crossref lookups")
    parser.add_argument("--resume", type=Path, help="Continue an interrupted run directory")
    parser.add_argument("--reuse-from", type=Path, help="Copy completed questions from an earlier identical live run")
    args = parser.parse_args(argv)
    question_ids = [q.removeprefix("Q") for q in args.questions]
    if args.dry_run:
        if args.resume or args.reuse_from:
            parser.error("--resume and --reuse-from apply to live runs")
        dry_run(question_ids)
        return 0
    run_dir = execute(question_ids, mode="live", run_dir=args.resume, reuse_from=args.reuse_from)
    statuses = [read_json(run_dir / "questions" / f"Q{q}" / "question_summary.json")["status"] for q in question_ids]
    return 0 if all(status == "complete" for status in statuses) else 1


if __name__ == "__main__":
    sys.exit(main())
