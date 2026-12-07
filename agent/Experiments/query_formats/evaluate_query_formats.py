"""Compare predefined query formats using the standard OpenAlex works search.

The runner prints the timestamped results directory and writes UTC start and
finish timestamps and elapsed seconds to run_summary.json. Elapsed time
includes retry delays and CSV output. API time measures HTTP attempts.
"""

import argparse
import csv
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from agent.openalex_retrieval import OPENALEX_URL, RETRYABLE_STATUS_CODES, reconstruct_abstract

DIRECTORY = Path(__file__).resolve().parent
FORMATS = ("Q0", "Q1", "Q2", "Q3", "Q4")
LIMIT = 10
WORK_ID = re.compile(r"(?:https?://openalex\.org/)?(W[1-9][0-9]*)")
RUN_FIELDS = (
    "question_id", "query_format", "query", "matching_publication_count", "retrieved_count",
    "api_seconds", "http_status", "error", "attempts",
)
RESULT_FIELDS = ("question_id", "query_format", "openalex_id", "rank", "openalex_relevance_score")
ANNOTATION_FIELDS = (
    "question_id", "research_question", "openalex_id", "title", "abstract", "year", "doi",
    "relevance_score", "annotation_notes",
)


def load_questions(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    questions = data.get("research_questions") if isinstance(data, dict) else None
    if questions == []:
        raise ValueError(f"{path.name} is awaiting the three research questions and their exact Q0–Q4 queries.")
    if not isinstance(questions, list) or len(questions) != 3:
        raise ValueError("The fixture must contain exactly three research questions.")
    seen = set()
    for item in questions:
        if not isinstance(item, dict):
            raise ValueError("Each research question must be a JSON object.")
        qid, question, queries = (item.get(key) for key in ("id", "question", "queries"))
        if not isinstance(qid, str) or not qid.strip() or qid in seen:
            raise ValueError("Research question IDs must be unique and nonblank.")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"{qid} has no research question.")
        if not isinstance(queries, dict) or set(queries) != set(FORMATS):
            raise ValueError(f"{qid} must define Q0 through Q4.")
        if any(not isinstance(query, str) or not query.strip() for query in queries.values()):
            raise ValueError(f"{qid} contains a missing or blank query.")
        if queries["Q0"] != question:
            raise ValueError(f"{qid} Q0 must exactly match the research question.")
        seen.add(qid)
    return questions


def parse_response(payload: dict) -> tuple[int | None, list[dict]]:
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError("OpenAlex response lacks a results array.")
    if len(payload["results"]) > LIMIT:
        raise ValueError("OpenAlex returned more than ten works.")
    meta = payload.get("meta")
    count = meta.get("count") if isinstance(meta, dict) else None
    publications = []
    for work in payload["results"]:
        raw_id = work.get("id") if isinstance(work, dict) else None
        match = WORK_ID.fullmatch(raw_id) if isinstance(raw_id, str) else None
        if match is None:
            raise ValueError("OpenAlex returned a work without a valid ID.")
        try:
            abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        except (AttributeError, TypeError):
            raise ValueError("OpenAlex returned a malformed abstract index.") from None
        publications.append({
            "openalex_id": match[1],
            "title": work.get("title"),
            "abstract": abstract or None,
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "openalex_relevance_score": work.get("relevance_score"),
        })
    return count, publications


def http_error(response, api_key: str | None) -> str:
    try:
        data = response.json()
    except ValueError:
        data = {}
    details = (
        [data[key] for key in ("error", "message") if isinstance(data.get(key), str)]
        if isinstance(data, dict) else []
    )
    message = " ".join(details)
    if api_key:
        message = message.replace(api_key, "[redacted]")
    return f"HTTP {response.status_code}" + (f" {message}" if message else "")


def search_openalex(
    query: str, *, get, api_key: str | None, max_retries: int, retry_delay: float,
) -> tuple[int | None, list[dict], list[dict]]:
    params = {"search": query, "per_page": LIMIT, "page": 1}
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    attempts = []
    for index in range(max_retries + 1):
        started = time.perf_counter()
        response = None
        failure = None
        try:
            response = get(OPENALEX_URL, params=params, headers=headers, timeout=30, allow_redirects=False)
        except requests.RequestException as error:
            failure = error
        elapsed = time.perf_counter() - started
        status = response.status_code if response is not None else None
        attempt = {"http_status": status, "api_seconds": elapsed, "error": None}
        attempts.append(attempt)
        if failure is not None:
            attempt["error"] = type(failure).__name__
            retryable = isinstance(failure, (requests.Timeout, requests.ConnectionError))
        elif not 200 <= status < 300:
            attempt["error"] = http_error(response, api_key)
            retryable = status in RETRYABLE_STATUS_CODES
        else:
            try:
                payload = response.json()
            except ValueError:
                attempt["error"] = "OpenAlex response is not valid JSON."
                return None, [], attempts
            try:
                count, works = parse_response(payload)
            except ValueError as error:
                attempt["error"] = str(error)
                meta = payload.get("meta") if isinstance(payload, dict) else None
                return meta.get("count") if isinstance(meta, dict) else None, [], attempts
            return count, works, attempts
        if not retryable or index == max_retries:
            break
        wait_seconds = retry_delay * (2 ** index)
        retry_after = response.headers.get("Retry-After", "") if response is not None else ""
        if retry_after.isascii() and retry_after.isdecimal():
            wait_seconds = max(wait_seconds, int(retry_after))
        if wait_seconds:
            time.sleep(wait_seconds)
    return None, [], attempts


def write_csv(path: Path, fields: tuple[str, ...], rows) -> None:
    with path.open("x", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(
    questions: list[dict], output: Path, *, get=None, api_key=None, max_retries=2, retry_delay=1.0,
) -> dict:
    if get is None:
        get = requests.get
    started_at = datetime.now(timezone.utc)
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    runs, results, attempts = [], [], []
    annotations = {}
    for item in questions:
        for query_format in FORMATS:
            query = item["queries"][query_format]
            count, works, query_attempts = search_openalex(
                query, get=get, api_key=api_key, max_retries=max_retries, retry_delay=retry_delay,
            )
            attempts.extend(query_attempts)
            last = query_attempts[-1]
            key = {"question_id": item["id"], "query_format": query_format}
            runs.append({
                **key, "query": query, "matching_publication_count": count,
                "retrieved_count": len(works), "api_seconds": sum(a["api_seconds"] for a in query_attempts),
                "http_status": last["http_status"], "error": last["error"],
                "attempts": json.dumps(query_attempts, ensure_ascii=False),
            })
            for rank, work in enumerate(works, 1):
                result = {"openalex_id": work["openalex_id"],
                          "openalex_relevance_score": work["openalex_relevance_score"]}
                results.append({**key, **result, "rank": rank})
                annotation_key = (item["id"], work["openalex_id"])
                annotation = annotations.setdefault(annotation_key, {
                    "question_id": item["id"], "research_question": item["question"],
                    "openalex_id": work["openalex_id"], "relevance_score": "", "annotation_notes": "",
                })
                for field in ("title", "abstract", "year", "doi"):
                    if not annotation.get(field):
                        annotation[field] = work[field]

    write_csv(output / "retrieval_runs.csv", RUN_FIELDS, runs)
    write_csv(output / "retrieval_results.csv", RESULT_FIELDS, results)
    write_csv(output / "publication_annotations.csv", ANNOTATION_FIELDS,
              (annotations[key] for key in sorted(annotations)))
    api_seconds = sum(attempt["api_seconds"] for attempt in attempts)
    failed_requests = sum(attempt["error"] is not None for attempt in attempts)
    failed_queries = sum(run["error"] is not None for run in runs)
    elapsed = time.perf_counter() - started
    summary = {
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "research_questions": len(questions),
        "query_formats": len(FORMATS),
        "api_requests": len(attempts),
        "successful_requests": len(attempts) - failed_requests,
        "failed_requests": failed_requests,
        "successful_queries": len(runs) - failed_queries,
        "failed_queries": failed_queries,
        "retrieved_publication_records": len(results),
        "unique_publications": len({result["openalex_id"] for result in results}),
        "question_publication_pairs": len(annotations),
        "total_execution_seconds": elapsed,
        "total_api_seconds": api_seconds,
        "average_api_seconds": api_seconds / len(attempts) if attempts else None,
        "llm_calls": 0,
        "llm_tokens": 0,
    }
    with (output / "run_summary.json").open("x", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", type=Path, default=DIRECTORY / "query_formats.json")
    parser.add_argument("--results-dir", type=Path, default=DIRECTORY / "results")
    args = parser.parse_args()
    try:
        questions = load_questions(args.fixtures)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.results_dir / timestamp
    summary = run_experiment(questions, output, api_key=os.getenv("OPENALEX_API_KEY"))
    print(f"Saved retrieval results to {output}")
    print(json.dumps(summary, indent=2))
    return int(summary["failed_queries"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
