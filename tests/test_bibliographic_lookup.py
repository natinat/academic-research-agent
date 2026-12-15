"""Offline checks for Crossref metadata comparison and request limits."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from agent import bibliographic_lookup
from agent.bibliographic_lookup import check_bibliography, normalise_title
from agent.shared_state import ResearchState


@pytest.fixture
def state():
    path = Path(__file__).parent / "fixtures" / "report_verification_state.json"
    return ResearchState.model_validate_json(path.read_bytes())


@pytest.mark.parametrize(("case", "status", "reason"), [
    ("match", "verified", None),
    ("conflict", "conflict_found", None),
    ("missing_field", "could_not_verify", "incomplete_metadata"),
    ("not_found", "could_not_verify", "doi_not_found"),
    ("timeout", "could_not_verify", "timeout"),
    ("rate_limited", "could_not_verify", "rate_limited"),
    ("missing_doi", "could_not_verify", "doi_missing"),
])
def test_crossref_outcomes(state, case, status, reason):
    pid = state.assessment_results.synthesis.executive_summary.citation_ids[0]
    publication = next(p for p in state.publications if p.publication_id == pid)
    expected_doi = "10.1234/example"
    publication.doi = None if case == "missing_doi" else f"https://doi.org/{expected_doi}"
    record = {
        "DOI": expected_doi,
        "title": ["Different title" if case == "conflict" else publication.title],
        "author": [{"name": name} for name in publication.authors],
        "published-online": {"date-parts": [[publication.publication_year]]},
        "published-print": {"date-parts": [[publication.publication_year + 1]]},
    }
    if case == "missing_field":
        del record["author"]
    response = Mock(status_code={"not_found": 404, "rate_limited": 429}.get(case, 200))
    response.json.return_value = {"message": record}
    get = Mock(return_value=response)
    if case == "timeout":
        get.side_effect = requests.Timeout
    result = check_bibliography(state, get=get, timeout=1.5)
    row = next(r for r in result["references"] if r["publication_id"] == pid)
    assert row["status"] == status
    assert row.get("reason") == reason
    matching_calls = [call for call in get.call_args_list if call.args[0].endswith(expected_doi)]
    assert len(matching_calls) == (0 if case == "missing_doi" else 1)
    if matching_calls:
        assert matching_calls[0].kwargs["timeout"] == 1.5


def test_uncited_relevant_works_share_lookup_cache_and_follow_citations(state):
    cited = state.assessment_results.synthesis.synthesised_findings[0].citation_ids[0]
    template = next(p for p in state.publications if p.publication_id == cited)
    template.doi = "10.1234/first"
    state.publications.extend([
        template.model_copy(update={"publication_id": "W101", "doi": "https://doi.org/10.1234/FIRST"}),
        template.model_copy(update={"publication_id": "W102", "doi": "10.1234/last"}),
    ])
    state.assessment_results.synthesis.treatment_type_assessment.citation_ids = ["W102"]
    before = state.model_dump_json()
    get = Mock(return_value=Mock(status_code=404))
    audit = check_bibliography(state, get=get)
    urls = [call.args[0] for call in get.call_args_list]
    assert urls[0].endswith("/10.1234/first") and urls[-1].endswith("/10.1234/last")
    assert len(set(urls)) == len(urls) == audit["api_calls"]
    assert [row["publication_id"] for row in audit["uncited_relevant"]] == ["W101", "W102"]
    assert all(row["reason"] == "doi_not_found" for row in audit["uncited_relevant"])
    assert {row["publication_id"] for row in audit["references"]} == {
        p.publication_id for p in state.relevant_publications()
    } - {"W101", "W102"}
    assert state.model_dump_json() == before


def test_repeated_doi_is_looked_up_once(state):
    for publication in state.publications:
        publication.doi = "10.1234/shared"
    get = Mock(return_value=Mock(status_code=404))
    before = state.model_dump_json()
    result = check_bibliography(state, get=get)
    assert len(result["references"]) > 1
    assert result["api_calls"] == get.call_count == 1
    assert {row["reason"] for row in result["references"]} == {"doi_not_found"}
    assert state.model_dump_json() == before


@pytest.mark.parametrize(("author_names", "expected"), [
    (["Caitlyn Fuller", "Eric Lehman", "Steven Hicks", "Marsha B. Novick"], "verified"),
    (["Caitlyn Fuller", "Andrew Lehman", "Steven Hicks", "Marsha B. Novick"], "conflict_found"),
    (["Caitlyn Fuller", "Eric Lehman", "Steven J. Hicks", "Marsha B. Novick"], "conflict_found"),
    (["Eric Lehman", "Caitlyn Fuller", "Steven Hicks", "Marsha B. Novick"], "conflict_found"),
    (["Caitlyn Fuller", "Eric Lehman", "Steven Hicks"], "conflict_found"),
    (["Caitlyn Fuller", "Eric Lehman", "Steven Hill", "Marsha B. Novick"], "conflict_found"),
])
def test_crossref_author_variants(state, author_names, expected):
    pid = state.assessment_results.synthesis.executive_summary.citation_ids[0]
    publication = next(p for p in state.publications if p.publication_id == pid)
    publication.doi = "10.1234/author-example"
    publication.authors = ["Caitlyn Fuller", "E. Lehman", "Steven D. Hicks", "Marsha B. Novick"]
    get = Mock(return_value=Mock(status_code=200))
    get.return_value.json.return_value = {"message": {
        "DOI": publication.doi,
        "title": [publication.title],
        "author": [{"name": name} for name in author_names],
        "published": {"date-parts": [[publication.publication_year]]},
    }}
    result = check_bibliography(state, get=get)
    row = next(r for r in result["references"] if r["publication_id"] == pid)
    assert row["status"] == expected
    if expected == "verified":
        assert row["fields"]["authors"]["name_variants"] == [
            {"position": 2, "rules": ["given_name_initial"]},
            {"position": 3, "rules": ["middle_name_omission"]},
        ]


def test_full_given_names_with_same_initial_still_conflict():
    from agent.bibliographic_lookup import _author_match_rules

    assert _author_match_rules("Edward Lehman", "Eric Lehman") is None


@pytest.mark.parametrize("reason", ["rate_limited", "time_budget_exhausted"])
def test_stops_starting_lookups_after_service_or_time_limit(state, monkeypatch, reason):
    state.publications.append(state.relevant_publications()[0].model_copy(
        update={"publication_id": "W101", "doi": "10.1234/uncited"}
    ))
    now = [0.0]
    monkeypatch.setattr(bibliographic_lookup, "monotonic", lambda: now[0])

    def respond(url, timeout):
        assert timeout == 2.0
        if reason == "time_budget_exhausted":
            now[0] += 2.0
        return Mock(status_code=429 if reason == "rate_limited" else 404)

    get = Mock(side_effect=respond)
    result = check_bibliography(state, get=get, time_budget=2.0)
    assert result["api_calls"] == get.call_count == 1
    assert any(row.get("reason") == reason for row in result["references"][1:])
    assert result["uncited_relevant"][0]["reason"] == reason


def test_more_than_twenty_cited_dois_can_be_checked(state):
    template = state.publications[0]
    state.publications = [
        template.model_copy(update={"publication_id": f"W{number}", "doi": f"10.1234/work-{number}"})
        for number in range(1, 24)
    ]
    synthesis = state.assessment_results.synthesis
    synthesis.synthesised_findings[0].citation_ids = ["W23"]
    synthesis.executive_summary.citation_ids = [
        publication.publication_id for publication in state.publications
    ]
    get = Mock(return_value=Mock(status_code=404))
    result = check_bibliography(state, get=get)
    assert result["api_calls"] == get.call_count == 23
    urls = [call.args[0] for call in get.call_args_list]
    assert len(set(urls)) == 23
    assert urls[0].endswith("/10.1234/work-23")
    assert result["time_budget_seconds"] == 15.0
    assert all(call.kwargs["timeout"] == 3.0 for call in get.call_args_list)


@pytest.mark.parametrize(("saved", "crossref"), [
    ("Masks & COVID-19", "Masks &amp; COVID-19"),
    ("An in silico study of SARS-CoV-2", "An <i>in silico</i> study of SARS-CoV-2"),
    ("An in silico study", "An <jats:italic>in silico</jats:italic> study"),
    ("CO2 levels", "CO<sub>2</sub> levels"),
    ("Café outbreaks", "Cafe\u0301 outbreaks"),
    ("Long   COVID\tin\nchildren", "Long\u00a0COVID in children"),
    ("  Vitamin D and COVID-19  ", "Vitamin D and COVID-19"),
    ("Vitamin D and COVID-19.", "Vitamin D and COVID-19"),
    ("Vitamin D and COVID-19", "VITAMIN D AND covid-19"),
])
def test_title_normalisation_matches_formatting_variants(saved, crossref):
    assert normalise_title(saved) == normalise_title(crossref)


@pytest.mark.parametrize(("saved", "crossref"), [
    ("Mortality in 2019", "Mortality in 2020"),
    ("Viral load of 1e5 copies", "Viral load of 1e6 copies"),
    ("Effect of IL-6, not IL-10", "Effect of IL-6 not IL-10"),
    ("Non-invasive ventilation", "Noninvasive ventilation"),
    ("Masks reduce transmission", "Masks do not reduce transmission"),
    ("TNF-α response", "TNF-β response"),
    ("p<0.05 in cohort A", "p>0.05 in cohort A"),
    ("Outcomes...", "Outcomes"),
])
def test_title_normalisation_keeps_meaningful_differences(saved, crossref):
    assert normalise_title(saved) != normalise_title(crossref)


def test_title_normalisation_keeps_comparison_text_without_tags():
    assert normalise_title("p<0.05 and IL-6<IL-10") == "p<0.05 and il-6<il-10"


def test_formatted_crossref_title_matches_and_original_titles_are_kept(state):
    pid = state.assessment_results.synthesis.executive_summary.citation_ids[0]
    publication = next(p for p in state.publications if p.publication_id == pid)
    publication.doi = "https://doi.org/10.1234/example"
    publication.title = "An in silico study of COVID-19 & ACE2"
    crossref_title = "An <i>in silico</i> study of COVID-19 &amp; ACE2."
    response = Mock(status_code=200)
    response.json.return_value = {"message": {
        "DOI": "10.1234/example",
        "title": [crossref_title],
        "author": [{"name": name} for name in publication.authors],
        "published-online": {"date-parts": [[publication.publication_year]]},
    }}
    result = check_bibliography(state, get=Mock(return_value=response), timeout=1.5)
    row = next(r for r in result["references"] if r["publication_id"] == pid)
    title = row["fields"]["title"]
    assert title == {"saved": publication.title, "crossref": crossref_title, "status": "matched"}
    assert row["status"] == "verified"
