"""Offline tests for the deterministic Markdown report contract."""

from copy import deepcopy

import pytest

from agent.report_write import write_final_report, write_report


def cited(text, *citation_ids):
    return {"text": text, "citation_ids": list(citation_ids)}


def test_final_coverage_counts_unique_joint_matches_and_preserves_verdict(state):
    p, q = state["publications"][:2]
    p.update(topic_matches=[{"criterion_id": "T1", "status": "Yes"}],
             evidence_match={"criterion_id": "E1", "status": "Unknown"})
    q.update(topic_matches=[{"criterion_id": "T1", "status": "No"}],
             evidence_match={"criterion_id": "E1", "status": "Yes"})
    draft = write_report(state)
    state.update(draft_report=draft, verification_results={})
    final = write_final_report(state)
    assert "1 of 2 individual coverage targets met. No publication matched both criteria." in final
    assert "Unmet targets: E1." in final
    assert "Operational coverage targets" not in final and "Coverage thresholds met" not in final
    assert "**Evidence sufficiency:** Insufficient." in final and state["draft_report"] == draft
    p["evidence_match"]["status"] = "Yes"
    state["publications"].append(deepcopy(p))
    assert "1 publication matched both criteria." in write_final_report(state)


def test_final_doi_links_and_section_denominators(state):
    state.update(draft_report=write_report(state), verification_results={"bibliography": {
        "references": [{"publication_id": "W1", "status": "verified", "doi": "10.1234/abc(5)"}],
        "uncited_relevant": [
            {"publication_id": "W2", "doi": "10.9999/test", "status": "verified"},
            {"publication_id": "W3", "doi": "bad doi", "status": "could_not_verify", "reason": "invalid_doi"},
        ],
    }})
    final = write_final_report(state)
    assert "[10.1234/abc(5)](https://doi.org/10.1234/abc%285%29)" in final
    assert "[10.9999/test](https://doi.org/10.9999/test)" in final
    assert "DOI bad doi · 🟠 Crossref unresolved (invalid doi)" in final
    assert final.count("https://doi.org/") == 2
    assert "**References** 1/1 matched" in final and "**Bibliography** 1/2 matched" in final


@pytest.fixture
def state():
    return {
        "research_question": "How do research agents support literature exploration?",
        "iteration_history": [
            {"coverage_after": {"criteria": [
                {"criterion_id": "T1", "description": "Earlier coverage",
                 "coverage_rate": 0.1, "threshold": 0.3, "threshold_met": False},
            ]}},
            {"coverage_after": {"criteria": [
                {"criterion_id": "T1", "description": "Search | screening\nmethods",
                 "coverage_rate": 0.75, "threshold": 0.3, "threshold_met": True},
                {"criterion_id": "E1", "description": "Comparative evidence",
                 "coverage_rate": 0.25, "threshold": 0.6, "threshold_met": False},
            ]}},
        ],
        "publications": [
            {"publication_id": "W1", "screening_basis": "title_and_abstract", "is_relevant": True},
            {"publication_id": "W2", "screening_basis": "title_only", "is_relevant": False},
            {"publication_id": "W3", "screening_basis": "not_assessable", "is_relevant": None},
            {"publication_id": "W4", "screening_basis": None, "is_relevant": None},
        ],
        "assessment_results": {"status": "completed", "synthesis": {
            "executive_summary": "Cross-paper synthesis text.",
            "evidence_sufficient": False,
            "synthesised_findings": [cited("Comparable retrieval results", "W1", "W2")],
            "evidence_strengths": [cited("Uses a common benchmark", "W1")],
            "evidence_limitations": [cited("Abstract-only evidence", "W1")],
            "evidence_gaps": [cited("No validation on other topics")],
            "consistency_assessment": cited("Findings converge", "W1", "W2"),
            "future_recommendations": [cited("Evaluate on full text", "W2")],
        }},
        "execution": {
            "iteration": 2, "termination_reason": "iteration_limit_reached",
            "screening_model": "screening-model", "api_calls": 7, "tokens_used": 350,
            "runtime_seconds": 2.756,
        },
    }


def test_completed_report_renders_ordered_sections_and_cited_synthesis(state):
    report = write_report(state)
    assert [line for line in report.splitlines() if line.startswith("## ")] == [
        "## 1. Executive summary",
        "## 2. Evidence coverage",
        "## 3. Key findings",
        "## 4. Evidence strengths, limitations and gaps",
        "## 5. Execution transparency",
        "## 6. Recommendations for future exploration",
    ]
    for expected in (
        "Cross-paper synthesis text.",
        "**Evidence sufficiency:** Insufficient.",
        "- Comparable retrieval results [W1, W2]",
        "- Uses a common benchmark [W1]",
        "- Abstract-only evidence [W1]",
        "- No validation on other topics\n",
        "**Consistency:** Findings converge [W1, W2]",
        "- Evaluate on full text [W2]",
    ):
        assert expected in report


def test_summary_and_consistency_support_both_item_and_plain_text_shapes(state):
    synthesis = state["assessment_results"]["synthesis"]
    synthesis["executive_summary"] = cited("Summary with source", "W1")
    synthesis["consistency_assessment"] = "Consistency remains uncertain."

    report = write_report(state)

    assert "Summary with source [W1]" in report
    assert "**Consistency:** Consistency remains uncertain." in report


def test_coverage_uses_latest_iteration_and_escapes_table_labels(state):
    report = write_report(state)
    assert "Earlier coverage" not in report
    assert "**Coverage thresholds met:** 1/2" in report
    assert f"| T1 — Search \\| screening methods | `{'█' * 15}{'░' * 5}` 75% | 30% |" in report
    assert f"| E1 — Comparative evidence | `{'█' * 5}{'░' * 15}` 25% | 60% |" in report
    assert "**Operational coverage targets unmet:** E1 — Comparative evidence." in report


def test_assessment_sufficiency_is_independent_of_coverage(state):
    criteria = state["iteration_history"][-1]["coverage_after"]["criteria"]
    criteria[-1].update(coverage_rate=0.6, threshold_met=True)
    report = write_report(state)
    assert "**Operational coverage targets met.**" in report
    assert "**Evidence sufficiency:** Insufficient." in report

    criteria[-1].update(coverage_rate=0.25, threshold_met=False)
    state["assessment_results"]["synthesis"]["evidence_sufficient"] = True
    report = write_report(state)
    assert "**Operational coverage targets unmet:** E1 — Comparative evidence." in report
    assert "**Evidence sufficiency:** Sufficient." in report


@pytest.mark.parametrize(("status", "summary", "verdict"), [
    ("pending", "Qualitative assessment unavailable (pending).", "Not assessed"),
    ("skipped_budget", "Qualitative assessment unavailable (skipped_budget).", "Not assessed"),
    ("failed", "Qualitative assessment unavailable (failed).", "Not assessed"),
    ("no_evidence", "No screened-relevant evidence available.", "Insufficient"),
])
def test_unavailable_assessment_uses_status_and_suppresses_synthesis(state, status, summary, verdict):
    state["assessment_results"]["status"] = status

    report = write_report(state)

    assert summary in report
    assert f"**Evidence sufficiency:** {verdict}." in report
    assert "Cross-paper synthesis text." not in report
    assert "Comparable retrieval results" not in report
    assert "No synthesised findings available." in report
    assert "No recommendations available." in report


@pytest.mark.parametrize(("reason", "label"), [
    ("iteration_limit_reached", "iteration limit reached"),
    ("no_new_queries", "no new queries"),
    ("execution_failure", "execution failed"),
    ("collection_target_met", "coverage conditions met"),
])
def test_execution_transparency_counts_and_formats_saved_metrics(state, reason, label):
    state["execution"]["termination_reason"] = reason

    report = write_report(state)

    for metric, value in (
        ("Number of iterations", f"2 ({label})"),
        ("Publications screened", "2"),
        ("Relevant publications", "1"),
        ("Screening model", "screening-model"),
        ("API calls (retrieval loop)", "7"),
        ("Tokens (retrieval loop)", "350"),
        ("Execution time (retrieval loop)", "2.76 seconds"),
    ):
        assert f"| {metric} | {value} |" in report


def test_empty_state_produces_readable_report():
    report = write_report({})
    assert "No research question recorded." in report
    assert "Coverage not available." in report
    assert "| Publications screened | Not available |" in report
    assert "Supporting publication data: file link not supplied." in report


def test_optional_output_path_writes_exact_report_with_relative_data_link(state, tmp_path):
    path = tmp_path / "nested" / "report.md"
    data_path = tmp_path / "data" / "supporting works (screened).csv"

    report = write_report(state, output_path=path, publication_data_path=data_path)

    assert path.read_text(encoding="utf-8") == report
    assert "[Supporting publication data](../data/supporting%20works%20%28screened%29.csv)" in report
    assert not data_path.exists()


def test_link_without_output_path_uses_supplied_path(state):
    report = write_report(state, publication_data_path="data/supporting works.csv")
    assert "[Supporting publication data](data/supporting%20works.csv)" in report


def test_writer_does_not_mutate_state(state):
    before = deepcopy(state)
    write_report(state)
    assert state == before


def test_count_based_coverage_displays_fixed_targets_and_diagnostic_rates(state):
    criteria = state["iteration_history"][-1]["coverage_after"]["criteria"]
    criteria[0].update(confirmed_match_count=3, total_assessed_publications=4,
                       match_target=2, threshold=None, coverage_rate=0.75, threshold_met=True)
    criteria[1].update(confirmed_match_count=1, total_assessed_publications=4,
                       match_target=2, threshold=None, coverage_rate=0.25, threshold_met=False)
    report = write_report(state)
    assert "**Coverage thresholds met:** 1/2" in report
    assert r"| T1 — Search \| screening methods | 3/4 (75%) | 2 matches |" in report
    assert "| E1 — Comparative evidence | 1/4 (25%) | 2 matches |" in report
    assert "**Operational coverage targets unmet:** E1 — Comparative evidence." in report

    # A low diagnostic rate does not invalidate a satisfied count target.
    criteria[0].update(total_assessed_publications=20, coverage_rate=0.15)
    criteria[1].update(confirmed_match_count=2, total_assessed_publications=20,
                       coverage_rate=0.1, threshold_met=True)
    report = write_report(state)
    assert "**Coverage thresholds met:** 2/2" in report
    assert "| E1 — Comparative evidence | 2/20 (10%) | 2 matches |" in report
    assert "**Operational coverage targets met.**" in report
    assert "**Evidence sufficiency:** Insufficient." in report
