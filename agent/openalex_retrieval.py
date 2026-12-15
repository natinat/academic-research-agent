"""Retrieve publication metadata and abstracts from OpenAlex."""

import csv
import os
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import requests
from dotenv import load_dotenv

if __package__:
    from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE
else:
    from api_usage import DEFAULT_OPENALEX_PAGE_SIZE

load_dotenv()

OPENALEX_URL = "https://api.openalex.org/works"
ALLOWED_WORK_TYPES = [
    "article", "book-chapter", "conference-paper", "dissertation",
    "peer-review", "preprint", "report", "review", "software-paper",
]
EXCLUDED_WORK_TYPES = ("editorial", "letter", "erratum", "other", "paratext", "retraction")
MAX_ABSTRACT_WORDS = 300
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class OpenAlexResponseError(ValueError):
    """An HTTP-success response contained invalid publication data."""


def _validated_results(response, max_results, *, include_unidentified=False):
    """Validate consumed fields without copying API payloads into errors.

    Reject the entire batch on malformed data, rather than silently treating it
    as no evidence or passing a partial batch to the judges. Optional metadata
    may be absent/null and unknown API fields are ignored.
    """
    try:
        payload = response.json()
    except ValueError:
        raise OpenAlexResponseError('OpenAlex response is not valid JSON.') from None
    if not isinstance(payload, dict) or not isinstance(payload.get('results'), list):
        raise OpenAlexResponseError('OpenAlex response must contain a results array.')
    results = payload['results']
    if len(results) > max_results:
        raise OpenAlexResponseError('OpenAlex returned more results than requested.')
    for index, work in enumerate(results):
        def invalid(field):
            raise OpenAlexResponseError(f'OpenAlex result {index}: invalid {field}.')

        if not isinstance(work, dict):
            invalid('publication record')
        pid = work.get('id')
        if not include_unidentified and (
            not isinstance(pid, str) or not re.fullmatch(r'(?:https?://openalex\.org/)?W[1-9][0-9]*', pid)
        ):
            invalid('id')
        for field in ('title', 'doi', 'type'):
            value = work.get(field)
            if value is not None and not isinstance(value, str):
                invalid(field)
        for field, minimum in (('publication_year', 1), ('cited_by_count', 0)):
            value = work.get(field)
            if value is not None and (type(value) is not int or value < minimum):
                invalid(field)
        authorships = work.get('authorships')
        if authorships is not None:
            if not isinstance(authorships, list):
                invalid('authorships')
            for item in authorships:
                if not isinstance(item, dict):
                    invalid('authorships')
                author = item.get('author')
                if author is not None and (
                    not isinstance(author, dict) or
                    (author.get('display_name') is not None and not isinstance(author['display_name'], str))
                ):
                    invalid('author')
        abstract = work.get('abstract_inverted_index')
        if abstract is not None:
            if not isinstance(abstract, dict):
                invalid('abstract_inverted_index')
            seen = set()
            for word, positions in abstract.items():
                if not isinstance(word, str) or not word.strip() or not isinstance(positions, list):
                    invalid('abstract_inverted_index')
                for position in positions:
                    if type(position) is not int or position < 0 or position in seen:
                        invalid('abstract positions')
                    seen.add(position)
    return results


def reconstruct_abstract(inverted_index):
    """Convert OpenAlex's abstract inverted index to readable text."""
    if not inverted_index:
        return ""
    # A repeated word has several positions. Keeping every occurrence
    # preserves the original wording for evidence extraction.
    positions = [
        (position, word)
        for word, indexes in inverted_index.items()
        for position in indexes
    ]
    return " ".join(word for position, word in sorted(positions))


def truncate_abstract(abstract, max_words=MAX_ABSTRACT_WORDS):
    words = abstract.split()
    return abstract if len(words) <= max_words else " ".join(words[:max_words]) + " [Truncated]"


def retrieve_publications(
    query,
    max_results=DEFAULT_OPENALEX_PAGE_SIZE,
    min_citations=0,
    year_from=None,
    year_to=None,
    *,
    tracker=None,
    max_retries=2,
    retry_delay=1.0,
    retain_missing_abstracts=True,
    work_types: Sequence[str] | None = None,
    excluded_work_types: Sequence[str] = (),
    language: Literal["en"] | None = None,
    include_unidentified=False,
    _additional_filters: tuple[str, ...] = (),
):
    """Retrieve publications; each HTTP attempt is budget-checked and counted if tracker is supplied.

    The Controller should pass its APIUsageTracker and must NOT separately count
    the retrieval request. When called standalone, tracker may be omitted.
    Incomplete works are retained by default. An explicit work-type filter
    applies to the returned page so works with no reported type remain eligible.
    Pass language="en" to restrict retrieval to English as classified by OpenAlex.
    """
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    if type(max_results) is not int or not 1 <= max_results <= 100:
        raise ValueError("max_results must be an integer between 1 and 100")
    if type(min_citations) is not int or min_citations < 0:
        raise ValueError("min_citations must be a non-negative integer")
    if year_from is not None and type(year_from) is not int:
        raise ValueError("year_from must be an integer or None")
    if year_to is not None and type(year_to) is not int:
        raise ValueError("year_to must be an integer or None")
    if year_from is not None and year_to is not None and year_from > year_to:
        raise ValueError("year_from cannot exceed year_to")
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    if retry_delay < 0:
        raise ValueError("retry_delay must be non-negative")
    if work_types is not None and (
        isinstance(work_types, (str, bytes)) or not isinstance(work_types, Sequence)
        or any(not isinstance(value, str) or not value.strip() for value in work_types)
    ):
        raise ValueError("work_types must be a sequence of nonblank publication types")
    allowed_types = {value.strip().casefold() for value in work_types or ()}
    if (
        isinstance(excluded_work_types, (str, bytes)) or not isinstance(excluded_work_types, Sequence)
        or any(not isinstance(value, str) or not re.fullmatch(r"[a-z]+(?:-[a-z]+)*", value)
               for value in excluded_work_types)
    ):
        raise ValueError("excluded_work_types must be a sequence of OpenAlex type codes")
    excluded_types = dict.fromkeys(excluded_work_types)
    if language not in (None, "en"):
        raise ValueError('language must be "en" or None')

    filters = list(_additional_filters)
    if language is not None:
        filters.append(f"language:{language}")
    filters.extend(f"type:!{work_type}" for work_type in excluded_types)
    if not retain_missing_abstracts and "has_abstract:true" not in filters:
        filters.append("has_abstract:true")
    if min_citations > 0:
        filters.append(f"cited_by_count:>{min_citations - 1}")
    if year_from is not None:
        filters.append(f"from_publication_date:{year_from}-01-01")
    if year_to is not None:
        filters.append(f"to_publication_date:{year_to}-12-31")
    params = {"search": query, "per_page": max_results, "page": 1}
    if filters:
        params["filter"] = ",".join(filters)
    api_key = os.getenv("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key

    for attempt in range(max_retries + 1):
        if tracker is not None:
            tracker.check_budget()
            tracker.record_openalex_call()  # Count attempted requests, including failures.
        try:
            response = requests.get(OPENALEX_URL, params=params, timeout=30)
        except (requests.Timeout, requests.ConnectionError):
            if attempt >= max_retries:
                raise
        else:
            if response.status_code not in RETRYABLE_STATUS_CODES:
                response.raise_for_status()
                break
            if attempt >= max_retries:
                response.raise_for_status()
        if retry_delay:
            time.sleep(retry_delay * (2 ** attempt))

    publications = []
    for work in _validated_results(response, max_results, include_unidentified=include_unidentified):
        if language is not None and work.get("language") != language:
            continue
        work_type = _available_text(work.get("type"))
        type_code = work_type.strip().casefold() if work_type else None
        if type_code in excluded_types or (allowed_types and type_code and type_code not in allowed_types):
            continue
        abstract = truncate_abstract(reconstruct_abstract(work.get("abstract_inverted_index")))
        if not abstract.strip() and not retain_missing_abstracts:
            continue
        authors = [
            name for item in (work.get("authorships") or [])
            if (name := (item.get("author") or {}).get("display_name")) and name.strip()
        ]
        publications.append({
            "publication_id": work.get("id"),
            "title": _available_text(work.get("title")),
            "abstract": abstract or None,
            "authors": "; ".join(authors),
            "publication_year": work.get("publication_year"),
            "doi": _available_text(work.get("doi")),
            "work_type": work_type,
            "cited_by_count": work.get("cited_by_count"),
        })
    return publications


def _available_text(value: str | None) -> str | None:
    return value if value and value.strip() else None


def retrieve_baseline_publications(query, **options):
    """Keep the original provider filters for fixed-search baseline reruns."""
    return retrieve_publications(
        query, **options, _additional_filters=("has_abstract:true", f"type:{'|'.join(ALLOWED_WORK_TYPES)}"),
    )


def save_to_csv(publications, filename):
    """Export retrieval metadata; human annotation belongs in a separate workflow."""
    if not publications:
        return
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=publications[0].keys())
        writer.writeheader()
        writer.writerows(publications)


if __name__ == "__main__":
    publications = retrieve_publications("LLM agents literature review automation", max_results=4)
    save_to_csv(publications, Path(__file__).resolve().parents[1] / "evaluation" / "data" / "openalex_publications.csv")
    for publication in publications[:5]:
        print("-", publication["title"])
