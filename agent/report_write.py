"""Deterministic preliminary literature report writer; no LLM/API calls.

Renders the Assessment Judge synthesis and the Controller's saved coverage,
publication counts and retrieval usage.
"""
from pathlib import Path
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
            target = f"{c['match_target']} matches"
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


def write_report(state: dict[str, Any], output_path: str | Path | None = None, *,
                 publication_data_path: str | Path | None = None) -> str:
    """Return Markdown and optionally save it; supporting data is linked, not created."""
    result = _as_dict(state.get("assessment_results"))
    status = result.get("status", "pending")
    assessment = _as_dict(result.get("synthesis")) if status == "completed" else {}
    lines = ["# Preliminary Literature Exploration Report", "",
             _text(state.get("research_question"), "No research question recorded."), "",
             "> Unverified draft based on retrieved metadata and abstracts; not a systematic literature review."]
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
