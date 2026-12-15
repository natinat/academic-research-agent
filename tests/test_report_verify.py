"""Exercise draft and citation checks using a saved completed run."""

from hashlib import sha256
from pathlib import Path

import pytest

from agent.report_verify import verify_draft
from agent.report_write import correct_draft, write_final_report
from agent.shared_state import ResearchState


@pytest.fixture
def saved_state():
    path = Path(__file__).parent / "fixtures" / "report_verification_state.json"
    return ResearchState.model_validate_json(path.read_text(encoding="utf-8"))


def test_saved_draft_without_metadata(saved_state):
    before = saved_state.model_dump_json()
    result = verify_draft(saved_state)
    assert result["draft_integrity"]["status"] == "not_checked"
    assert result["citation_integrity"]["status"] == "passed"
    assert result["report_consistency"]["status"] == "passed"
    assert saved_state.model_dump_json() == before


@pytest.mark.parametrize("change", ["none", "text", "unknown", "valid_swap", "missing"])
def test_verify_tracked_draft(saved_state, change):
    state = saved_state
    state.start_tracking()
    state.record_draft_report(state.draft_report)
    finding = state.assessment_results.synthesis.synthesised_findings[0]
    citation = finding.citation_ids[0]
    snippet = f"{finding.text.strip()} [{citation}]"
    alternate = next(p.publication_id for p in state.publications if p.publication_id != citation)
    if change == "text":
        state.draft_report += "\nEdited footer.\n"
    if change in {"unknown", "valid_swap", "missing"}:
        suffix = {"unknown": " [W999999999]", "valid_swap": f" [{alternate}]", "missing": ""}[change]
        state.draft_report = state.draft_report.replace(snippet, finding.text.strip() + suffix, 1)
    result = verify_draft(state)
    assert result["run_id"] == str(state.run_id)
    assert result["report_id"] == str(state.draft_report_metadata.report_id)
    assert result["draft_integrity"]["status"] == ("passed" if change == "none" else "failed")
    citations = result["citation_integrity"]
    assert citations["status"] == ("passed" if change in {"none", "text"} else "failed")
    if change == "unknown":
        assert citations["findings"][0]["unknown_publication_ids"] == ["W999999999"]
    if change == "valid_swap":
        assert citations["findings"][0]["reasons"] == ["citation_ids_mismatch"]


def test_no_draft_is_not_checked():
    result = verify_draft(ResearchState(research_question="What evidence exists?"))
    assert result["draft_integrity"]["status"] == "not_checked"
    assert result["citation_integrity"]["status"] == "not_checked"


@pytest.mark.parametrize(("field", "original", "replacement"), [
    ("operational_coverage", "**Coverage thresholds met:** ", "**Coverage thresholds met:** 99"),
    ("operational_coverage", " | 30% |", " | 99% |"),
    ("operational_coverage", " 100% | 30% |", " 90% | 30% |"),
    ("evidence_sufficiency", "**Evidence sufficiency:** Insufficient.", "**Evidence sufficiency:** Sufficient."),
    ("retrieval_stopping_reason", "(iteration limit reached)", "(budget exhausted)"),
    ("retrieval_stopping_reason", "| Number of iterations | 2 ", "| Number of iterations | 3 "),
])
def test_consistency_detects_wrong_values_even_with_matching_digest(saved_state, field, original, replacement):
    draft = saved_state.draft_report
    assert original in draft
    saved_state.start_tracking()
    saved_state.record_draft_report(draft.replace(original, replacement, 1))

    result = verify_draft(saved_state)
    assert result["draft_integrity"]["status"] == "passed"
    assert result["citation_integrity"]["status"] == "passed"
    consistency = result["report_consistency"]
    assert consistency["status"] == "failed"
    assert {name for name, check in consistency["fields"].items() if check["status"] == "failed"} == {field}
    assert consistency["fields"][field]["expected"] != consistency["fields"][field]["observed"]
    saved_state.verification_results = result
    corrected, edits = correct_draft(saved_state.model_dump(mode="json"))
    edit, = edits
    assert edit["field"] == field
    assert edit["before"] in saved_state.draft_report.splitlines()
    assert edit["after"] in draft.splitlines()
    assert corrected.count("🔵") == 1


def test_consistency_handles_partial_report():
    from agent.report_write import write_report

    state = ResearchState(research_question="What evidence exists?")
    assert verify_draft(state)["report_consistency"]["status"] == "not_checked"
    state.draft_report = write_report(state.model_dump(mode="json"))
    assert verify_draft(state)["report_consistency"]["status"] == "passed"


@pytest.mark.parametrize("change_sufficiency", [False, True])
def test_final_report_corrects_only_mismatches(saved_state, change_sufficiency):
    state = saved_state
    state.start_tracking()
    finding = state.assessment_results.synthesis.synthesised_findings[0]
    citation = finding.citation_ids[0]
    another = next(p.publication_id for p in state.publications if p.publication_id != citation)
    original = state.draft_report
    draft = original.replace(" | 30% |", " | 99% |", 1)
    draft = draft.replace("(iteration limit reached)", "(budget exhausted)", 1)
    draft = draft.replace(f"{finding.text.strip()} [{citation}]", f"{finding.text.strip()} [{another}]", 1)
    if change_sufficiency:
        draft = draft.replace("**Evidence sufficiency:** Insufficient.", "**Evidence sufficiency:** Sufficient.", 1)
    state.record_draft_report(draft)
    state.verification_results = {
        **verify_draft(state),
        "bibliography": {"references": [{
            "publication_id": citation,
            "doi": None,
            "status": "conflict_found",
            "fields": {"publication_year": {"status": "conflict"}},
        }, {"publication_id": another, "status": "could_not_verify", "reason": "timeout"}]},
    }
    corrected, corrections = correct_draft(state.model_dump(mode="json"))
    state.verification_results["corrections"] = corrections
    final = write_final_report(state.model_dump(mode="json"), corrected_draft=corrected)
    state.record_final_report(final)
    assert state.draft_report == draft
    assert state.draft_report_metadata.report_sha256 == sha256(draft.encode("utf-8")).hexdigest()
    assert state.verification_results["report_id"] == str(state.draft_report_metadata.report_id)
    assert len(corrections) == (4 if change_sufficiency else 3)
    assert f"**Corrections applied from saved state** {len(corrections)}." in final
    for edit in corrections:
        assert edit["before"] != edit["after"]
        assert edit["before"] in draft and edit["after"] in original
    assert " | 99% |" not in final
    assert "iteration limit reached) 🔵" in final
    assert f"{finding.text.strip()} [{citation}] 🔵" in final
    assert ("**Evidence sufficiency:** Insufficient. 🔵" in final) == change_sufficiency
    if not change_sufficiency:
        assert "**Evidence sufficiency:** Insufficient." in final.splitlines()
    assert "🟠 Crossref conflict (publication year)" in final
    assert "🟠 Crossref unresolved (timeout)" in final


@pytest.mark.parametrize("problem", ["duplicate_text", "unknown_expected_id", "failed_digest"])
def test_unsafe_citation_repair_is_skipped(saved_state, problem):
    state = saved_state
    state.start_tracking()
    first, second = state.assessment_results.synthesis.synthesised_findings
    draft = state.draft_report.replace(f"{first.text} [{first.citation_ids[0]}]", first.text, 1)
    if problem == "duplicate_text":
        draft = draft.replace(second.text, first.text)
        second.text = first.text
    elif problem == "unknown_expected_id":
        first.citation_ids = ["W999999999"]
    state.record_draft_report(draft)
    if problem == "failed_digest":
        state.draft_report += "\nEdited footer."
    state.verification_results = verify_draft(state)
    assert state.verification_results["citation_integrity"]["status"] == "failed"
    assert correct_draft(state.model_dump(mode="json")) == (state.draft_report, [])


def test_untracked_draft_is_left_intact(saved_state):
    saved_state.verification_results = verify_draft(saved_state)
    assert correct_draft(saved_state.model_dump(mode="json")) == (saved_state.draft_report, [])
