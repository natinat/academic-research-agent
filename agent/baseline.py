"""Run the fixed-search baseline: python -m agent.baseline --help."""
import argparse
import hashlib
import json
import time
import subprocess
from pathlib import Path

from openai import OpenAI
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, model_validator

from agent.api_usage import BASELINE_MAX_TOKENS, BASELINE_OPENALEX_PAGE_SIZE, APIUsageTracker, BudgetExceededError, UsageLimits
from agent.baseline_report import SYNTHESIS_INSTRUCTIONS, save_outputs, synthesis_response_format
from agent.fixed_search import prepare_queries, select_publications
from agent.openalex_retrieval import ALLOWED_WORK_TYPES, MAX_ABSTRACT_WORDS, retrieve_baseline_publications

ADAPTIVE_BASE_COMMIT = "32fb556e30d59e2a6e995e23b5c464494af7658d"
RETRIEVAL_POLICY = {"work_types": ALLOWED_WORK_TYPES, "has_abstract": True,
                    "max_abstract_words": MAX_ABSTRACT_WORDS,
                    "selection": "first eligible in query order, then provider rank"}


def implementation_version():
    """Fingerprint executable sources, including uncommitted work; never read env."""
    root = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    sources = sorted((root / "agent").glob("*.py"))
    sources.extend([root / "archive" / "legacy_planner.py", root / "requirements.txt"])
    for path in sources:
        digest.update(str(path.relative_to(root)).encode() + b"\0" + path.read_bytes())
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
    return {"git_head": revision.stdout.strip() if revision.returncode == 0 else None,
            "source_sha256": digest.hexdigest(),
            "scope": "agent/*.py, archive/legacy_planner.py, and requirements.txt"}


class BaselineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: str = "gpt-4o-mini"
    max_queries: int = Field(default=4, ge=1, le=20)
    openalex_page_size: int = Field(
        default=BASELINE_OPENALEX_PAGE_SIZE, ge=1, le=100,
        validation_alias=AliasChoices("openalex_page_size", "max_results_per_query"),
    )
    max_selected: int = Field(default=8, ge=1, le=8)
    max_api_calls: int = Field(default=UsageLimits.max_api_calls, ge=2)
    max_tokens: int = Field(default=BASELINE_MAX_TOKENS, ge=1)
    max_output_tokens: int = Field(default=2000, ge=16)
    min_citations: int = Field(default=0, ge=0)
    year_from: int | None = Field(default=None, ge=1, le=9999)
    year_to: int | None = Field(default=None, ge=1, le=9999)
    input_usd_per_million: float | None = Field(default=None, ge=0)
    output_usd_per_million: float | None = Field(default=None, ge=0)
    retrieval_usd_per_call: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def validate_settings(self):
        if self.year_from is not None and self.year_to is not None and self.year_from > self.year_to:
            raise ValueError("year_from cannot exceed year_to")
        if not self.model.strip():
            raise ValueError("model cannot be empty")
        return self


def estimate_cost(execution, config):
    """Estimate from explicitly supplied rates; unknown is never reported as zero."""
    llm = None
    if execution["api_calls"] == execution["retrieval_calls"]:
        llm = 0.0
    elif execution["usage_complete"] and config.input_usd_per_million is not None and config.output_usd_per_million is not None:
        llm = (execution["input_tokens"] * config.input_usd_per_million +
               execution["output_tokens"] * config.output_usd_per_million) / 1_000_000
    retrieval = (execution["retrieval_calls"] * config.retrieval_usd_per_call
                 if config.retrieval_usd_per_call is not None else None)
    return {"currency": "USD", "kind": "estimate_from_user_supplied_rates",
            "llm": llm, "retrieval": retrieval,
            "total": llm + retrieval if llm is not None and retrieval is not None else None}


def synthesize_state(state, destination, config, client_factory=None):
    """The exact same final LLM request for either retrieval workflow."""
    client_factory = client_factory or OpenAI
    execution = state["execution"]
    if not state["selected_publications"]:
        execution["status"] = "no_evidence"
        return
    response_format = synthesis_response_format(state["selected_publications"])
    context = {"research_question": state["research_question"],
               "publications": [{k: p.get(k) for k in ("publication_id", "title", "authors", "publication_year", "doi", "url", "abstract")}
                                for p in state["selected_publications"]]}
    request_input = [{"role": "system", "content": SYNTHESIS_INSTRUCTIONS},
                     {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]
    if execution["api_calls"] >= config.max_api_calls:
        execution["status"] = "request_limit_reached"
        return
    # Conservative preflight estimate, NOT a provider/account spending cap.
    estimate = len(json.dumps(request_input, ensure_ascii=False).encode()) + len(json.dumps(response_format.model_json_schema()).encode()) + 1024
    execution["estimated_input_tokens_upper"] = estimate
    output_limit = min(config.max_output_tokens, config.max_tokens - execution["tokens_used"] - estimate)
    if output_limit < 16:
        execution["status"] = "token_preflight_limit_reached"
        return
    (destination / "synthesis_request.json").write_text(json.dumps({
        "model": config.model, "input": request_input, "max_output_tokens": output_limit,
        "temperature": 0, "schema": response_format.model_json_schema(),
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with client_factory(max_retries=0, timeout=60) as client:
        execution["synthesis_calls"] = 1
        execution["api_calls"] += 1  # Failed requests still count.
        previous_usage_complete = execution.get("usage_complete", True)
        execution["usage_complete"] = False
        response = client.responses.parse(model=config.model, input=request_input,
                                          text_format=response_format, temperature=0,
                                          max_output_tokens=output_limit)
    usage = response.usage
    if usage is not None:
        execution.update(input_tokens=execution.get("input_tokens", 0) + usage.input_tokens,
                         output_tokens=execution.get("output_tokens", 0) + usage.output_tokens,
                         tokens_used=execution["tokens_used"] + usage.total_tokens,
                         usage_complete=previous_usage_complete)
    if response.output_parsed is None:
        raise ValueError("Synthesis returned no parsed result")
    state["synthesis"] = response.output_parsed.model_dump()
    if execution["tokens_used"] > config.max_tokens:
        execution["status"] = "token_limit_exceeded"
    elif execution["status"] == "running":
        execution["status"] = "completed"


def run_baseline(question, output_dir, *, queries=None, config=None):
    config = config or BaselineConfig()
    fixed_queries = prepare_queries(question, queries, config.max_queries)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)  # Never overwrite another run.
    started = time.perf_counter()
    execution = {"status": "running", "api_calls": 0, "tokens_used": 0,
                 "retrieval_calls": 0, "synthesis_calls": 0, "input_tokens": 0,
                 "output_tokens": 0, "usage_complete": True}
    state = {"schema_version": 2, "system": "fixed_search_baseline",
             "implementation_version": implementation_version(),
             "research_question": question.strip(), "queries": fixed_queries,
             "configuration": config.model_dump(), "adaptive_base_commit": ADAPTIVE_BASE_COMMIT,
             "retrieval_policy": RETRIEVAL_POLICY,
             "prompt_sha256": hashlib.sha256(SYNTHESIS_INSTRUCTIONS.encode()).hexdigest(),
             "search_history": [], "publications": [], "selected_publications": [],
             "excluded": [], "synthesis": None, "execution": execution}
    # Retrieval gets at most N-1 attempts, reserving one request for synthesis.
    tracker = APIUsageTracker(execution, UsageLimits(max_api_calls=config.max_api_calls - 1,
                                                    max_tokens=config.max_tokens))
    batches = []
    stage = "retrieval"
    try:
        for query in fixed_queries:
            if tracker.remaining_api_calls() == 0:
                execution["status"] = "retrieval_limit_reached"
                break
            record = {"query": query, "status": "started", "results_count": 0}
            state["search_history"].append(record)
            attempts_before = execution["api_calls"]
            try:
                publications = retrieve_baseline_publications(
                    query, max_results=config.openalex_page_size,
                    min_citations=config.min_citations, year_from=config.year_from, year_to=config.year_to,
                    tracker=tracker, retain_missing_abstracts=True)
                batches.append((query, publications))
                record.update(status="completed", results_count=len(publications))
            except BudgetExceededError:
                record["status"] = "request_limit_reached"
                execution["status"] = "retrieval_limit_reached"
                break
            except Exception:
                record["status"] = "failed"
                raise
            finally:
                record["attempts"] = execution["api_calls"] - attempts_before
                execution["retrieval_calls"] = execution["api_calls"]
                state["publications"], state["selected_publications"], state["excluded"] = select_publications(batches, config.max_selected)
                save_outputs(state, destination)

        if not state["selected_publications"]:
            if execution["status"] == "running":
                execution["status"] = "no_evidence"
            return state

        stage = "synthesis"
        synthesize_state(state, destination, config, client_factory=OpenAI)
    except Exception as exc:
        execution["status"] = "failed"
        state["failure"] = {"stage": stage, "type": type(exc).__name__}
    except KeyboardInterrupt:
        execution["status"] = "interrupted"
        raise
    finally:
        execution["runtime_seconds"] = round(time.perf_counter() - started, 6)
        execution["estimated_cost"] = estimate_cost(execution, config)
        save_outputs(state, destination)
    return state


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--query", action="append", help="Repeat for an ordered, predefined query set; default: question")
    parser.add_argument("--output-dir", required=True, help="New directory for this run")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--openalex-page-size", "--max-results-per-query", type=int,
                        default=BaselineConfig.model_fields["openalex_page_size"].default)
    for name in ("max_queries", "max_selected", "max_api_calls", "max_tokens", "max_output_tokens", "min_citations", "year_from", "year_to"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=BaselineConfig.model_fields[name].default)
    for name in ("input_usd_per_million", "output_usd_per_million", "retrieval_usd_per_call"):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    args = vars(parser.parse_args(argv))
    question, queries, destination = args.pop("question"), args.pop("query"), args.pop("output_dir")
    try:
        config = BaselineConfig(**args)
        state = run_baseline(question, destination, queries=queries, config=config)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    status = state["execution"]["status"]
    print(f"Baseline status: {status}. Outputs: {destination}. Human review required.")
    if state.get("failure"):
        print(f"Failure: {state['failure']['stage']} / {state['failure']['type']}")
    if not state["verification"]["mechanical_checks_passed"]:
        return 1
    return 0 if status in ("completed", "no_evidence") else 1


if __name__ == "__main__":
    raise SystemExit(main())
