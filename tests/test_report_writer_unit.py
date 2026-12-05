"""Offline unit tests for the deterministic report writer.

Run: python -m pytest -q tests/test_report_writer_unit.py
"""
from copy import deepcopy
from pathlib import Path

from agent.report_write import write_report


def sample_state():
    return {
        "research_question": "How do research agents support literature exploration?",
        "plan": {"subquestions": [
            {"id": "subq1", "question": "How are papers retrieved?"},
            {"id": "subq2", "question": "How is evidence assessed?"},
        ]},
        "publications": [
            {"publication_id": "W1", "title": "Paper one", "authors": ["A. Smith"],
             "publication_year": 2024, "doi": "10.1000/example", "relevance_score": 4,
             "retrieved_for_subquestion_ids": ["subq1", "subq2"]},
            {"publication_id": "W2", "title": "Paper two", "relevance_score": 3,
             "retrieved_for_subquestion_ids": ["subq1"]},
            {"publication_id": "W3", "title": "Irrelevant paper", "relevance_score": 2,
             "retrieved_for_subquestion_ids": ["subq2"]},
            {"publication_id": "W4", "title": "Unscreened paper", "relevance_score": None,
             "retrieved_for_subquestion_ids": ["subq2"]},
        ],
        "assessment_results": {
            "synthesised_findings_gaps": "Cross-paper synthesis text.",
            "evidence_strengths": ["Convergent findings"],
            "evidence_limitations": ["Abstract-only evidence"],
            "contradictions": ["Conflicting definitions"],
            "future_research_directions": ["Evaluate on full text"],
            "justification": "Assessment based on available abstracts.",
            "evidence_sufficient": False,
        },
        "execution": {"status": "operational_limit_reached", "api_calls": 7, "tokens_used": 350},
    }


def test_coverage_counts_only_distinct_screened_relevant_retrieved_papers():
    state = sample_state()
    state["publications"][0]["retrieved_for_subquestion_ids"] += ["subq1", "subq1"]
    report = write_report(state)
    assert "**subq1:** 2 publication(s) — Meets minimum" in report
    assert "**subq2:** 1 publication(s) — Below minimum" in report
    assert "**Unresolved subquestions:** subq2" in report


def test_coverage_not_equated_with_evidence_sufficiency():
    state = sample_state()
    state["publications"][1]["retrieved_for_subquestion_ids"].append("subq2")
    state["execution"]["status"] = "coverage_met"
    report = write_report(state)
    assert "Meeting the threshold is not proof of scientific evidence sufficiency" in report
    assert "operational coverage threshold was reached" in report
    assert "**Unresolved subquestions:**" not in report


def test_new_assessment_fields_are_rendered():
    report = write_report(sample_state())
    for expected in (
        "Cross-paper synthesis text.", "Convergent findings", "Abstract-only evidence",
        "Conflicting definitions", "Evaluate on full text",
        "Assessment based on available abstracts.",
        "Insufficient for preliminary research",
    ):
        assert expected in report
    assert "suggested_search_queries" not in report


def test_missing_assessment_is_explicit_not_fabricated():
    state = sample_state()
    state["assessment_results"] = {}
    report = write_report(state)
    assert "Post-loop semantic assessment was not available" in report
    assert "Cross-paper synthesis text." not in report


def test_operational_limit_and_no_new_queries_have_distinct_caveats():
    state = sample_state()
    report = write_report(state)
    assert "An operational limit stopped retrieval" in report
    state["execution"]["status"] = "no_new_queries"
    report = write_report(state)
    assert "without additional distinct queries" in report
    assert "An operational limit stopped retrieval" not in report


def test_failed_execution_caveat():
    state = sample_state()
    state["execution"]["status"] = "failed"
    assert "Execution failed; the report may be incomplete" in write_report(state)


def test_references_use_only_saved_metadata_and_exclude_irrelevant():
    report = write_report(sample_state())
    assert "Paper one" in report and "A. Smith" in report
    assert "10.1000/example" in report
    assert "Paper two" in report
    assert "Irrelevant paper" not in report
    assert "Unscreened paper" not in report


def test_empty_state_produces_readable_report():
    report = write_report({})
    assert "No research question recorded." in report
    assert "No research plan recorded." in report
    assert "No screened-relevant publications recorded." in report


def test_optional_output_path_writes_exact_report(tmp_path):
    state = sample_state()
    path = tmp_path / "nested" / "report.md"
    report = write_report(state, output_path=path)
    assert path.read_text(encoding="utf-8") == report


def test_writer_does_not_mutate_state():
    state = sample_state()
    before = deepcopy(state)
    write_report(state)
    assert state == before


def test_positive_sufficiency_is_rendered_independently_of_coverage():
    state = sample_state()
    state["assessment_results"]["evidence_sufficient"] = True
    report = write_report(state)
    assert "Sufficient for preliminary research" in report
    assert "**Unresolved subquestions:** subq2" in report


def test_legacy_mappings_do_not_affect_coverage():
    state = sample_state()
    state["publication_mappings"] = {"subq1": [], "subq2": ["W1", "W2", "W3"]}
    report = write_report(state)
    assert "**subq1:** 2 publication(s) — Meets minimum" in report
    assert "**subq2:** 1 publication(s) — Below minimum" in report


def structured_state():
    state = sample_state()
    claim = {'text': 'Structured finding', 'citation_ids': ['W1', 'W2']}
    state['assessment_results'] = {
        'assessment_format_version': 2, 'assessment_status': 'completed',
        'claims': [claim], 'evidence_gaps': [], 'limitations': [dict(claim, text='Abstract only')],
        'contradictions': [], 'recommendations': [dict(claim, text='Study more contexts')],
        'assessment': dict(claim, text='Qualified overall assessment'), 'evidence_sufficient': False,
    }
    return state


def test_structured_assessment_renders_claims_citations_and_verdict():
    report = write_report(structured_state())
    for text in ('Structured finding [W1, W2]', 'Abstract only', 'Study more contexts',
                 'Qualified overall assessment', 'Insufficient evidence for a qualified answer',
                 'model self-check', 'None identified in the supplied evidence.'):
        assert text in report


def test_unavailable_structured_assessment_does_not_imply_empty_findings():
    for status in ('pending', 'skipped_budget', 'failed', 'no_evidence'):
        state = structured_state()
        state['assessment_results'].update(assessment_status=status, justification='Saved explanation')
        report = write_report(state)
        assert status in report and 'Saved explanation' in report
        assert 'Post-loop semantic assessment was not available' in report
        assert 'None identified' not in report
        assert 'Structured finding' not in report


def test_versioned_legacy_assessment_remains_readable():
    state = sample_state()
    state['assessment_results']['assessment_format_version'] = 1
    report = write_report(state)
    assert 'Cross-paper synthesis text.' in report
    assert 'Conflicting definitions' in report


def test_unknown_assessment_version_is_explicit():
    state = structured_state()
    state['assessment_results']['assessment_format_version'] = 999
    assert 'Assessment format is unsupported' in write_report(state)
