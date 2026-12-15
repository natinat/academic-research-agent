"""Render draft and final literature reports without LLM or API calls.

Renders the Assessment Judge synthesis and the Controller's saved coverage,
publication counts and retrieval usage.
"""
from collections import Counter
from pathlib import Path
import re
from typing import Any
from urllib.parse import quote
import os


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value: Any, fallback: str = "Not available") -> str:
    return str(value).strip() if value is not None and str(value).strip() else fallback


def _item(value: Any) -> str:
    if isinstance(value, str):
        return _text(value)
    item = _as_dict(value)
    ids = item.get("citation_ids") or []
    return _text(item.get("text")) + (f" [{', '.join(map(str, ids))}]" if ids else "")


def _items(lines: list[str], items: Any, fallback: str = "None reported.") -> None:
    if isinstance(items, list) and items:
        lines.extend(f"- {_item(item)}" for item in items)
    else:
        lines.append(fallback)


def _heading(lines: list[str], title: str) -> None:
    lines.extend(["", f"## {title}", ""])


def _cell(value: Any) -> str:
    return _text(value).replace("|", "\\|").replace("\n", " ")


def _render_executive_summary(lines: list[str], assessment: dict, status: str, explanation: str | None) -> None:
    _heading(lines, "1. Executive summary")
    if status != "completed":
        lines.append("No screened-relevant evidence available." if status == "no_evidence"
                     else f"Qualitative assessment unavailable ({status}).")
        if explanation:
            lines.append(explanation)
    else:
        lines.append(_item(assessment.get("executive_summary")))
    verdict = assessment.get("evidence_sufficient") if status == "completed" else None
    label = "Sufficient" if verdict is True else "Insufficient" if verdict is False or status == "no_evidence" else "Not assessed"
    lines.extend(["", f"**Evidence sufficiency:** {label}."])


def _render_coverage(lines: list[str], state: dict) -> None:
    _heading(lines, "2. Evidence coverage")
    history = state.get("iteration_history") or []
    criteria = _as_dict(_as_dict(history[-1]).get("coverage_after")).get("criteria", []) if history else []
    if not criteria:
        lines.append("Coverage not available.")
        return
    met = sum(c.get("threshold_met") is True for c in criteria)
    lines.extend([f"**Coverage thresholds met:** {met}/{len(criteria)}", "",
                  "| Criterion | Confirmed matches / assessed (rate) | Target |", "|---|---|---:|"])
    for c in criteria:
        rate, threshold = c.get("coverage_rate"), c.get("threshold")
        label = f"{c.get('criterion_id', '')} — {c.get('description', '')}"
        if c.get("match_target") is not None:
            display = f"{c.get('confirmed_match_count', 0)}/{c.get('total_assessed_publications', 0)} ({rate:.0%})"
            target = "1 match" if c["match_target"] == 1 else f"{c['match_target']} matches"
        elif isinstance(rate, (int, float)) and isinstance(threshold, (int, float)):
            # Text bars render in ordinary Markdown without external dependencies.
            n = round(rate * 20)
            bar = "█" * n + "░" * (20 - n)
            display = f"`{bar}` {rate:.0%}"
            target = f"{threshold:.0%}"
        else:
            display = target = "Not available"
        lines.append(f"| {_cell(label)} | {display} | {target} |")
    unmet = [str(c.get("criterion_id", "?")) + " — " + str(c.get("description", ""))
             for c in criteria if c.get("threshold_met") is False]
    lines.append("")
    if met == len(criteria):
        lines.append("**Operational coverage targets met.**")
    elif unmet:
        lines.append("**Operational coverage targets unmet:** " + "; ".join(unmet) + ".")
    else:
        lines.append("**Coverage status:** Not available.")


def _render_findings(lines: list[str], assessment: dict) -> None:
    _heading(lines, "3. Key findings")
    _items(lines, assessment.get("synthesised_findings"), "No synthesised findings available.")


def _render_strengths_limitations_gaps(lines: list[str], assessment: dict) -> None:
    _heading(lines, "4. Evidence strengths, limitations and gaps")
    for title, field in (("Strengths", "evidence_strengths"), ("Limitations and gaps", None)):
        lines.extend([f"**{title}**", ""])
        items = assessment.get(field) if field else (assessment.get("evidence_limitations") or []) + (assessment.get("evidence_gaps") or [])
        _items(lines, items, "Not reported.")
        lines.append("")
    lines.append(f"**Consistency:** {_item(assessment.get('consistency_assessment'))}")


_STOP_LABELS = {
    "collection_target_met": "coverage conditions met", "early_success": "stop conditions met",
    "max_iterations": "iteration limit reached", "iteration_limit_reached": "iteration limit reached",
    "api_call_limit": "API call limit reached", "token_limit": "token limit reached",
    "budget_exhausted": "budget exhausted", "no_viable_query": "no viable query",
    "no_new_queries": "no new queries", "query_strategies_exhausted": "query strategies exhausted",
    "diminishing_returns": "diminishing returns", "execution_failure": "execution failed", "failed": "execution failed",
}


def _render_execution_transparency(lines: list[str], state: dict, publication_data_path: str | Path | None, output_path: str | Path | None) -> None:
    _heading(lines, "5. Execution transparency")
    execution = _as_dict(state.get("execution"))
    publications = state.get("publications")
    screened = relevant = None
    if isinstance(publications, list):
        screened = sum(p.get("screening_basis") not in (None, "not_assessable") for p in publications)
        relevant = sum(p.get("is_relevant") is True for p in publications)
    reason = execution.get("termination_reason")
    iterations = _text(execution.get("iteration"))
    if reason:
        iterations += f" ({_STOP_LABELS.get(reason, reason)})"
    usage = _as_dict(execution.get("retrieval_usage"))
    runtime = usage.get("elapsed_seconds", execution.get("runtime_seconds"))
    rows = [("Number of iterations", iterations), ("Publications screened", screened),
            ("Relevant publications", relevant), ("Screening model", execution.get("screening_model")),
            ("API calls (retrieval loop)", usage.get("api_calls", execution.get("api_calls"))),
            ("Tokens (retrieval loop)", usage.get("tokens_used", execution.get("tokens_used"))),
            ("Execution time (retrieval loop)", f"{runtime:.2f} seconds" if isinstance(runtime, (int, float)) else None)]
    lines.extend(["| Metric | Result |", "|---|---|"])
    lines.extend(f"| {name} | {_cell(value)} |" for name, value in rows)
    lines.append("")
    if publication_data_path is not None:
        path = Path(publication_data_path)
        if output_path is not None:
            path = Path(os.path.relpath(path.resolve(), Path(output_path).resolve().parent))
        lines.append(f"[Supporting publication data]({quote(path.as_posix(), safe='/:')})")
    else:
        lines.append("Supporting publication data: file link not supplied.")


def _render_recommendations(lines: list[str], assessment: dict) -> None:
    _heading(lines, "6. Recommendations for future exploration")
    _items(lines, assessment.get("future_recommendations"), "No recommendations available.")


_DRAFT_NOTICE = "> Unverified draft based on retrieved metadata and abstracts; not a systematic literature review."
_FINAL_NOTICE = "> Preliminary report based on retrieved metadata and abstracts; not a systematic literature review."


def write_report(state: dict[str, Any], output_path: str | Path | None = None, *,
                 publication_data_path: str | Path | None = None) -> str:
    """Return Markdown and optionally save it; supporting data is linked, not created."""
    result = _as_dict(state.get("assessment_results"))
    status = result.get("status", "pending")
    assessment = _as_dict(result.get("synthesis")) if status == "completed" else {}
    lines = ["# Preliminary Literature Exploration Report", "",
             _text(state.get("research_question"), "No research question recorded."), "",
             _DRAFT_NOTICE]
    _render_executive_summary(lines, assessment, status, result.get("explanation"))
    _render_coverage(lines, state)
    _render_findings(lines, assessment)
    _render_strengths_limitations_gaps(lines, assessment)
    _render_execution_transparency(lines, state, publication_data_path, output_path)
    _render_recommendations(lines, assessment)
    report = "\n".join(lines) + "\n"
    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
    return report


def _plain_markdown(value: Any) -> str:
    """Keep bibliographic data on one line and escape Markdown delimiters."""
    return re.sub(r"([\\`*_{}<>\[\]])", r"\\\1", " ".join(str(value).split()))


def correct_draft(state: dict[str, Any]) -> tuple[str, list[dict]]:
    """Apply only unambiguous draft corrections supported by the saved audit."""
    draft = state["draft_report"]
    audit = state["verification_results"]
    if audit.get("draft_integrity", {}).get("status") != "passed":
        return draft, []

    lines = draft.split("\n")
    corrections = []
    fields = audit.get("report_consistency", {}).get("fields", {})

    def section(heading):
        positions = [i for i, line in enumerate(lines) if line == heading]
        if len(positions) != 1:
            return range(0)
        start = positions[0] + 1
        end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
        return range(start, end)

    def replace_line(indices, before, after, field, note, *, table=False):
        positions = [i for i in indices if lines[i] == before]
        if len(positions) == 1 and before != after:
            marker = f" 🔵 *{note}*"
            lines[positions[0]] = after[:-2] + marker + " |" if table else after + marker
            corrections.append({"field": field, "before": before, "after": after})

    for field, heading, prefix, suffix in (
        ("evidence_sufficiency", "## 1. Executive summary", "**Evidence sufficiency:** ", ""),
        ("retrieval_stopping_reason", "## 5. Execution transparency", "| Number of iterations | ", " |"),
    ):
        check = fields.get(field, {})
        observed, expected = check.get("observed", []), check.get("expected", [])
        if check.get("status") == "failed" and len(observed) == len(expected) == 1:
            before, after = observed[0], expected[0]
            note = f"corrected from {_plain_markdown(before)}"
            replace_line(section(heading), prefix + before + suffix, prefix + after + suffix,
                         field, note, table=bool(suffix))

    coverage = fields.get("operational_coverage", {})
    if coverage.get("status") == "failed":
        indices = section("## 2. Evidence coverage")
        expected, observed = coverage["expected"], coverage["observed"]
        totals, displayed_totals = expected.get("thresholds_met", []), observed.get("thresholds_met", [])
        if len(totals) == len(displayed_totals) == 1:
            label = "**Coverage thresholds met:** "
            replace_line(indices, label + displayed_totals[0], label + totals[0],
                         "operational_coverage", f"corrected from {_plain_markdown(displayed_totals[0])}")
        # Reuse the writer's exact count or percentage display, including legacy bars.
        saved_lines = []
        _render_coverage(saved_lines, state)
        expected_rows = {row[0]: row for row in expected.get("criteria", [])}
        for label, value, target in (row for row in observed.get("criteria", []) if len(row) == 3):
            correct = expected_rows.get(label)
            if correct is None or correct[1:] == [value, target]:
                continue
            prefix = f"| {_cell(label)} | "
            original = [lines[i] for i in indices if lines[i].startswith(prefix)]
            restored = [line for line in saved_lines if line.startswith(prefix)]
            if len(original) == len(restored) == 1:
                note = f"corrected from {_plain_markdown(f'{value}, target {target}')}"
                replace_line(indices, original[0], restored[0], "operational_coverage", note, table=True)

    citations = audit.get("citation_integrity", {})
    if citations.get("status") == "failed" and not citations.get("issues"):
        synthesis = _as_dict(_as_dict(state.get("assessment_results")).get("synthesis"))
        findings = synthesis.get("synthesised_findings", [])
        texts = [_text(finding["text"]) for finding in findings]
        indices = section("## 3. Key findings")
        ids = {publication["publication_id"] for publication in state["publications"]}
        for check in citations.get("findings", []):
            expected, observed = check["expected_citation_ids"], check["observed_citation_ids"]
            if check["status"] != "failed" or observed is None or not expected or not set(expected) <= ids:
                continue
            number = check["finding_number"]
            text = texts[number - 1]
            if texts.count(text) != 1 or findings[number - 1]["citation_ids"] != expected:
                continue
            if sum(lines[i] == f"- {text}" or lines[i].startswith(f"- {text} [") for i in indices) != 1:
                continue
            suffix = f" [{', '.join(observed)}]" if observed else ""
            note = f"restored from {_plain_markdown(suffix.strip() or 'no citation')}"
            replace_line(indices, f"- {text}{suffix}",
                         f"- {text} [{', '.join(expected)}]", f"finding_{number}_citation", note)
    return "\n".join(lines), corrections


def _final_coverage(draft: str, state: dict) -> str:
    """Condense the audited totals without replacing the checked table or its annotations."""
    history = state.get("iteration_history") or []
    criteria = _as_dict(history[-1].get("coverage_after")).get("criteria", []) if history else []
    if not criteria or draft.count("## 2. Evidence coverage\n") != 1:
        return draft
    required = {c["criterion_id"] for c in criteria}
    joint = set()
    for publication in state.get("publications", []):
        matches = [*publication.get("topic_matches", []), *publication.get("constraint_matches", []),
                   _as_dict(publication.get("evidence_match"))]
        confirmed = {item["criterion_id"] for item in matches if item.get("status") == "Yes"}
        if required <= confirmed:
            joint.add(publication["publication_id"])

    total = len(criteria)
    met = sum(c["threshold_met"] is True for c in criteria)
    words = "zero one two three four five six seven eight nine ten".split()
    scope = {1: "the criterion", 2: "both criteria"}.get(
        total, f"all {words[total] if total < len(words) else total} criteria"
    )
    count = "No publication" if not joint else "1 publication" if len(joint) == 1 else f"{len(joint)} publications"
    summary = f"{met} of {total} individual coverage targets met. {count} matched {scope}."
    unmet = [c["criterion_id"] for c in criteria if c["threshold_met"] is False]
    if unmet:
        summary += f" Unmet targets: {', '.join(unmet)}."

    head, heading, rest = draft.partition("## 2. Evidence coverage\n")
    section, next_heading, tail = rest.partition("\n## ")
    # Only reformat a confirmed or corrected total. Leave ambiguous discrepancies visible.
    original = f"**Coverage thresholds met:** {met}/{total}"
    if section.count("**Coverage thresholds met:**") != 1 or original not in section:
        return draft
    section = section.replace(original, summary, 1)
    section = re.sub(r"(?m)^\*\*Operational coverage targets (?:met\.\*\*|unmet:\*\* .*)\n?", "", section)
    return head + heading + section.rstrip("\n") + "\n" + next_heading + tail


def write_final_report(state: dict[str, Any], *, corrected_draft: str | None = None,
                       state_filename: str | None = None) -> str:
    """Append a concise audit and bibliography to the checked draft."""
    draft = state["draft_report"] if corrected_draft is None else corrected_draft
    audit = state["verification_results"]
    corrections = audit.get("corrections", [])
    labels = {
        "draft_integrity": "Draft integrity",
        "citation_integrity": "Key-finding citations",
        "report_consistency": "Report consistency",
    }
    groups = {"passed": [], "failed": [], "not_checked": []}
    for key, label in labels.items():
        check = audit.get(key, {})
        status = check.get("status", "not_checked")
        if key == "report_consistency" and status == "failed":
            fields = [
                name.replace("_", " ") for name, result in check.get("fields", {}).items()
                if result.get("status") == "failed"
            ]
            if fields:
                label += f" ({', '.join(fields)})"
        if key == "citation_integrity" and status == "failed":
            numbers = [str(row["finding_number"]) for row in check.get("findings", [])
                       if row.get("status") == "failed"]
            if numbers:
                label += f" (findings {', '.join(numbers)})"
        groups[status].append(label)
    failed_label = "Draft discrepancies" if corrections else "Failed (review needed)"
    local = ". ".join(
        f"**{label}** {', '.join(groups[key])}"
        for key, label in [("passed", "Passed"), ("failed", failed_label), ("not_checked", "Skipped")]
        if groups[key]
    ) + "."

    if corrections:
        local += f" 🔵 **Corrections applied from saved state** {len(corrections)}."

    checks = audit.get("bibliography", {})
    sections = [
        ("References", checks.get("references", []), "No works cited."),
        ("Bibliography", checks.get("uncited_relevant"), "No other relevant publications."),
    ]
    rendered = _final_coverage(draft, state).replace(_DRAFT_NOTICE, _FINAL_NOTICE, 1)
    if state_filename:
        rendered = rendered.replace(
            "Supporting publication data: file link not supplied.",
            f"[Supporting publication data (state JSON)]({quote(state_filename, safe='')})", 1,
        )
    lines = [
        rendered.rstrip("\n"), "", "## Verification summary", "", local, "", "**Crossref**", "",
    ]
    for label, entries, empty in sections:
        if entries is None:
            lines.append(f"- **{label}** Uncited works were not checked in this audit.")
        elif not entries:
            lines.append(f"- **{label}** {empty}")
        else:
            counts = Counter(entry["status"] for entry in entries)
            lines.append(
                f"- **{label}** {counts['verified']}/{len(entries)} matched all four fields, "
                f"{counts['conflict_found']} with conflicts, {counts['could_not_verify']} unresolved."
            )
    lines.extend([
        "",
        "These checks cover report integrity and metadata. Claim support and synthesis require separate review.",
    ])
    publications = {item["publication_id"]: item for item in state.get("publications", [])}
    for label, entries, empty in sections:
        if entries is None:
            continue
        _heading(lines, label)
        if not entries:
            lines.append(empty)
            continue
        if label == "Bibliography":
            lines.extend(["These publications met the relevance threshold but were not cited in the report.", ""])
        _render_publications(lines, entries, publications)
    return "\n".join(lines) + "\n"


def _render_publications(lines: list[str], references: list[dict], publications: dict[str, dict]) -> None:
    for reference in references:
        pid = reference["publication_id"]
        publication = publications.get(pid, {})
        authors = "; ".join(publication.get("authors") or []) or "Authors unavailable"
        year = publication.get("publication_year") or "n.d."
        title = publication.get("title") or "Title unavailable"
        details = f"{authors} ({year}). {title}. [{pid}]"
        details = _plain_markdown(details)
        doi = reference.get("doi")
        if doi:
            label = _plain_markdown(doi)
            if re.fullmatch(r"10\.\d{4,9}/\S+", doi):
                details += f" DOI [{label}](https://doi.org/{quote(doi, safe='/')})"
            else:
                details += f" DOI {label}"
        if reference["status"] == "conflict_found":
            fields = [field.replace("_", " ") for field, check in reference["fields"].items()
                      if check["status"] == "conflict"]
            details += f" · 🟠 Crossref conflict ({', '.join(fields)})"
        elif reference["status"] == "could_not_verify":
            details += f" · 🟠 Crossref unresolved ({reference.get('reason', 'unknown').replace('_', ' ')})"
        lines.append("- " + details)
