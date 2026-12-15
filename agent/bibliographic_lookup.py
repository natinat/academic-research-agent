"""Compare cited and other relevant publications with Crossref after drafting."""

import html
import re
import unicodedata
from math import isfinite
from time import monotonic
from urllib.parse import quote

import requests

from agent.assessment_judge import EvidenceAssessment
from agent.fixed_search import normal_doi
from agent.shared_state import ResearchState


def _normalized(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


# Inline formatting markup that Crossref and publishers put in titles, with an
# optional namespace prefix (for example <jats:italic> or <mml:msub>). Only these
# tags are removed, so text such as "p<0.05" or "IL-6<IL-10" is left as it is.
_TITLE_FORMATTING_TAG = re.compile(
    r"</?(?:[a-z][a-z0-9]*:)?"
    r"(?:i|b|em|strong|u|s|sup|sub|sc|small|span|tt|font|br|italic|bold|underline"
    r"|scp|monospace|overline|strike|inline-formula|tex-math|math|mi|mn|mo|ms|mtext"
    r"|mrow|msub|msup|msubsup|mfrac|msqrt|mroot|mstyle|mspace)"
    r"(?:\s[^<>]*)?/?>",
    re.IGNORECASE,
)


def normalise_title(value: str) -> str:
    """Return the form of a title used to compare it with Crossref.

    Decodes HTML entities, removes inline formatting tags, applies NFKC Unicode
    normalisation, collapses all whitespace (including non-breaking spaces) to
    single spaces, trims the ends, drops one trailing full stop and casefolds.
    Digits, internal punctuation, hyphens, Greek letters and symbols are kept.
    """
    text = _TITLE_FORMATTING_TAG.sub("", html.unescape(value))
    text = " ".join(unicodedata.normalize("NFKC", text).split())
    if text.endswith(".") and not text.endswith(".."):
        text = text[:-1].rstrip()
    return text.casefold()


def _initial_compatible(left: str, right: str) -> bool:
    left, right = left.rstrip("."), right.rstrip(".")
    return left == right or (
        left.isalpha() and right.isalpha()
        and min(len(left), len(right)) == 1 and left[0] == right[0]
    )


def _author_match_rules(saved: str, external: str) -> list[str] | None:
    saved, external = _normalized(saved), _normalized(external)
    if saved == external:
        return []
    # Apply relaxed matching only to plain given-name-first personal names.
    if not all(re.fullmatch(r"[^,]+", name) for name in (saved, external)):
        return None
    left, right = saved.split(), external.split()
    if min(len(left), len(right)) < 2 or left[-1] != right[-1]:
        return None
    if not _initial_compatible(left[0], right[0]):
        return None
    left_middle, right_middle = left[1:-1], right[1:-1]
    if left_middle and right_middle and (
        len(left_middle) != len(right_middle)
        or not all(_initial_compatible(a, b) for a, b in zip(left_middle, right_middle))
    ):
        return None
    rules = []
    if left[0] != right[0]:
        rules.append("given_name_initial")
    if left_middle != right_middle:
        rules.append("middle_name_initial" if left_middle and right_middle else "middle_name_omission")
    return rules


def _lookup(doi, get, timeout):
    try:
        response = get(f"https://api.crossref.org/works/{quote(doi, safe='/')}", timeout=timeout)
        if response.status_code == 404:
            return None, "doi_not_found"
        if response.status_code == 429:
            return None, "rate_limited"
        response.raise_for_status()
        message = response.json().get("message")
        if isinstance(message, dict):
            return message, None
    except requests.Timeout:
        return None, "timeout"
    except requests.RequestException:
        return None, "request_failed"
    except (AttributeError, ValueError):
        pass
    return None, "invalid_response"


def _compare(publication, doi, record):
    title = next((title for title in record.get("title") or [] if isinstance(title, str) and title.strip()), None)
    authors = []
    for author in record.get("author") or []:
        if isinstance(author, dict):
            name = author.get("name") or " ".join(filter(None, (author.get("given"), author.get("family"))))
            if name.strip():
                authors.append(name)
    years = set()
    for field in ("published", "published-online", "published-print", "issued"):
        dates = record.get(field)
        if isinstance(dates, dict):
            for parts in dates.get("date-parts") or []:
                if isinstance(parts, list) and parts and type(parts[0]) is int:
                    years.add(parts[0])
    pairs = {
        "doi": (doi, normal_doi(record.get("DOI"))),
        "title": (publication.title, title),
        "authors": (publication.authors, authors),
        "publication_year": (publication.publication_year, sorted(years)),
    }
    author_rules = [_author_match_rules(a, b) for a, b in zip(publication.authors, authors)]
    matches = {
        "doi": pairs["doi"][0] == pairs["doi"][1],
        "title": normalise_title(publication.title or "") == normalise_title(title or ""),
        "authors": len(publication.authors) == len(authors) and all(rules is not None for rules in author_rules),
        "publication_year": publication.publication_year in years,
    }
    comparisons = {
        field: {
            "saved": saved, "crossref": external,
            "status": ("unavailable" if not saved or not external else
                       "matched" if matches[field] else "conflict"),
        }
        for field, (saved, external) in pairs.items()
    }
    comparisons["authors"]["name_variants"] = [
        {"position": position, "rules": rules}
        for position, rules in enumerate(author_rules, start=1) if rules
    ]
    return comparisons


def check_bibliography(
    state: ResearchState, *, timeout: float = 3.0, time_budget: float = 15.0, get=None,
) -> dict:
    """Check key findings, other report citations, then uncited relevant works with one DOI cache."""
    if not isfinite(timeout) or timeout <= 0 or not isfinite(time_budget) or time_budget <= 0:
        raise ValueError("timeout and time_budget must be finite and positive")
    started = monotonic()
    deadline = started + time_budget
    get = requests.get if get is None else get
    synthesis = state.assessment_results.synthesis
    citations = {}
    if state.draft_report is not None and isinstance(synthesis, EvidenceAssessment):
        statements = [
            *synthesis.synthesised_findings, synthesis.executive_summary,
            *synthesis.evidence_strengths, *synthesis.evidence_limitations,
            *synthesis.evidence_gaps, synthesis.consistency_assessment,
            *synthesis.future_recommendations,
        ]
        citations = dict.fromkeys(pid for statement in statements for pid in statement.citation_ids)
    uncited = []
    if state.draft_report is not None:
        uncited = [p.publication_id for p in state.relevant_publications() if p.publication_id not in citations]
    publications = {publication.publication_id: publication for publication in state.publications}
    lookups = {}
    references = []
    uncited_results = []
    stop_reason = None
    for pid in [*citations, *uncited]:
        publication = publications.get(pid)
        doi = normal_doi(publication.doi) if publication else ""
        row = {"publication_id": pid, "doi": doi or None, "status": "could_not_verify", "fields": {}}
        if pid in citations:
            references.append(row)
        else:
            uncited_results.append(row)
        if publication is None or not doi:
            row["reason"] = "publication_missing" if publication is None else "doi_missing"
            continue
        if not re.fullmatch(r"10\.\d{4,}/\S+", doi):
            row["reason"] = "invalid_doi"
            continue
        if doi not in lookups:
            remaining = deadline - monotonic()
            if stop_reason is None and remaining <= 0:
                stop_reason = "time_budget_exhausted"
            if stop_reason is not None:
                row["reason"] = stop_reason
                continue
            lookups[doi] = _lookup(doi, get, min(timeout, 3.0, remaining))
            if lookups[doi][1] == "rate_limited":
                stop_reason = "rate_limited"
        record, reason = lookups[doi]
        if reason is not None:
            row["reason"] = reason
            continue
        try:
            row["fields"] = _compare(publication, doi, record)
        except (AttributeError, TypeError):
            row["reason"] = "invalid_response"
            continue
        statuses = {field["status"] for field in row["fields"].values()}
        if "conflict" in statuses:
            row["status"] = "conflict_found"
        elif statuses == {"matched"}:
            row["status"] = "verified"
        else:
            row["reason"] = "incomplete_metadata"
    return {
        "source": "Crossref",
        "run_id": str(state.run_id) if state.run_id is not None else None,
        "report_id": str(state.draft_report_metadata.report_id) if state.draft_report_metadata else None,
        "api_calls": len(lookups),
        "time_budget_seconds": time_budget,
        "elapsed_seconds": monotonic() - started,
        "references": references,
        "uncited_relevant": uncited_results,
    }
