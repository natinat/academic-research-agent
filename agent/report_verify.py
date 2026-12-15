"""Verify the stored draft against saved research state."""

import re
from hashlib import sha256
from typing import Any

from agent.assessment_judge import EvidenceAssessment
from agent.report_write import _STOP_LABELS
from agent.shared_state import ResearchState


def verify_draft(state: ResearchState) -> dict[str, Any]:
    """Return JSON-serializable verification results without changing the state."""
    draft = state.draft_report
    metadata = state.draft_report_metadata
    if draft is None:
        digest_check = {"status": "not_checked", "reason": "draft_missing"}
        citation_check = {"status": "not_checked", "reason": "draft_missing"}
    else:
        if metadata is None:
            digest_check = {"status": "not_checked", "reason": "draft_metadata_missing"}
        else:
            actual = sha256(draft.encode("utf-8")).hexdigest()
            digest_check = {
                "status": "passed" if actual == metadata.report_sha256 else "failed",
                "expected_sha256": metadata.report_sha256,
                "actual_sha256": actual,
            }
        citation_check = _verify_key_findings(state, draft)

    return {
        "run_id": str(state.run_id) if state.run_id is not None else None,
        "report_id": str(metadata.report_id) if metadata is not None else None,
        "draft_integrity": digest_check,
        "citation_integrity": citation_check,
        "report_consistency": _verify_report_consistency(state, draft),
    }


def _verify_key_findings(state: ResearchState, draft: str) -> dict[str, Any]:
    synthesis = state.assessment_results.synthesis
    if not isinstance(synthesis, EvidenceAssessment) or not synthesis.synthesised_findings:
        return {"status": "not_checked", "reason": "no_structured_key_findings"}

    sections = re.findall(r"^## 3\. Key findings[ \t]*\r?\n(.*?)(?=^## |\Z)", draft, re.M | re.S)
    if len(sections) != 1:
        return {"status": "failed", "reason": "missing_or_duplicate_key_findings_section"}

    entries = re.split(r"(?m)^- ", sections[0].strip("\r\n"))
    unexpected_content = bool(entries.pop(0))
    findings = synthesis.synthesised_findings
    publication_ids = {publication.publication_id for publication in state.publications}
    issues = []
    if unexpected_content or len(entries) != len(findings):
        issues.append("unexpected_key_findings_content")
    results = []
    for index, finding in enumerate(findings):
        expected = finding.citation_ids
        observed = None
        reasons = []
        if index >= len(entries):
            reasons.append("finding_missing")
        else:
            # Anchor to the expected statement so brackets in its text cannot be
            # mistaken for the citation suffix emitted by the report writer.
            text = finding.text.strip()
            entry = entries[index].rstrip("\r\n")
            if entry == text:
                observed = []
            elif entry.startswith(text + " [") and entry.endswith("]"):
                observed = [value.strip() for value in entry[len(text) + 2:-1].split(",")]
            if observed is None:
                reasons.append("finding_text_or_citation_format_mismatch")
            elif observed != expected:
                reasons.append("citation_ids_mismatch")
        unknown = sorted(set(expected) | set(observed or ()))
        unknown = [value for value in unknown if value not in publication_ids]
        if unknown:
            reasons.append("unknown_publication_ids")
        if not expected or observed == []:
            reasons.append("citation_missing")
        results.append({
            "finding_number": index + 1,
            "status": "failed" if reasons else "passed",
            "expected_citation_ids": expected.copy(),
            "observed_citation_ids": observed,
            "unknown_publication_ids": unknown,
            "reasons": reasons,
        })

    return {
        "status": "failed" if issues or any(row["reasons"] for row in results) else "passed",
        "scope": "key_findings",
        "issues": issues,
        "findings": results,
    }


def _section(draft: str, heading: str) -> str:
    sections = re.findall(rf"^{re.escape(heading)}[ \t]*\r?\n(.*?)(?=^## |\Z)", draft, re.M | re.S)
    return sections[0] if len(sections) == 1 else ""


def _check_value(expected: Any, observed: Any) -> dict[str, Any]:
    return {
        "status": "passed" if expected == observed else "failed",
        "expected": expected,
        "observed": observed,
    }


def _coverage_values(state: ResearchState, section: str) -> tuple[dict, dict]:
    snapshot = state.iteration_history[-1].coverage_after if state.iteration_history else None
    criteria = snapshot.model_dump(mode="json").get("criteria", []) if snapshot is not None else []
    if not criteria:
        return {"available": False}, {
            "available": False if section.strip() == "Coverage not available." else None,
        }

    met = sum(criterion["threshold_met"] is True for criterion in criteria)
    expected_rows = []
    for criterion in criteria:
        rate, threshold = criterion.get("coverage_rate"), criterion.get("threshold")
        target = criterion.get("match_target")
        label = f"{criterion['criterion_id']} — {criterion['description']}".strip().replace("\n", " ")
        if target is not None:
            value = f"{criterion['confirmed_match_count']}/{criterion['total_assessed_publications']} ({rate:.0%})"
            target_label = "1 match" if target == 1 else f"{target} matches"
        elif rate is not None and threshold is not None:
            value, target_label = f"{rate:.0%}", f"{threshold:.0%}"
        else:
            value = target_label = "Not available"
        expected_rows.append([label, value, target_label])

    observed_rows = []
    for line in section.splitlines():
        if not line.startswith("|") or not line.endswith("|"):
            continue
        cells = [part.strip().replace(r"\|", "|") for part in re.split(r"(?<!\\)\|", line[1:-1])]
        if cells[0] == "Criterion" or all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            continue
        if len(cells) == 3:
            cells[1] = re.sub(r"^`[█░]+` ", "", cells[1])
        observed_rows.append(cells)
    counts = re.findall(r"^\*\*Coverage thresholds met:\*\* ([^\r\n]+)", section, re.M)
    return (
        {"thresholds_met": [f"{met}/{len(criteria)}"], "criteria": expected_rows},
        {"thresholds_met": counts, "criteria": observed_rows},
    )


def _verify_report_consistency(state: ResearchState, draft: str | None) -> dict[str, Any]:
    if draft is None:
        return {"status": "not_checked", "reason": "draft_missing"}

    summary = _section(draft, "## 1. Executive summary")
    coverage = _section(draft, "## 2. Evidence coverage")
    execution = _section(draft, "## 5. Execution transparency")
    assessment = state.assessment_results
    if assessment.synthesis is not None:
        verdict = "Sufficient" if assessment.synthesis.evidence_sufficient else "Insufficient"
    else:
        verdict = "Insufficient" if assessment.status == "no_evidence" else "Not assessed"
    observed_verdicts = re.findall(r"^\*\*Evidence sufficiency:\*\* ([^\r\n]+)", summary, re.M)
    reason = state.execution.termination_reason
    iterations = str(state.execution.iteration)
    if reason is not None:
        iterations += f" ({_STOP_LABELS.get(reason, reason)})"
    observed_iterations = re.findall(r"^\| Number of iterations \| ([^|\r\n]+?) \|[ \t]*\r?$", execution, re.M)

    fields = {
        "operational_coverage": _check_value(*_coverage_values(state, coverage)),
        "evidence_sufficiency": _check_value([f"{verdict}."], observed_verdicts),
        "retrieval_stopping_reason": _check_value([iterations], observed_iterations),
    }
    return {
        "status": "passed" if all(field["status"] == "passed" for field in fields.values()) else "failed",
        "fields": fields,
    }
