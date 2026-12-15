"""Compare saved agent predictions with TREC-COVID human judgements, without LLM calls.

Ground truth is loaded only after every question in the run has saved its outputs.
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from agent.relevance import criterion_alignment
from agent.Experiments.trec_covid_e2e import config

LABELS = (0, 1, 2)
UNDEFINED = None


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else UNDEFINED


def f_beta(tp, fp, fn, beta):
    weight = 1 + beta ** 2
    return _ratio(weight * tp, weight * tp + beta ** 2 * fn + fp)


def binary_metrics(truth, predicted) -> dict:
    """truth and predicted are equal-length lists of booleans (True = include)."""
    pairs = list(zip(truth, predicted))
    tp = sum(t and p for t, p in pairs)
    tn = sum(not t and not p for t, p in pairs)
    fp = sum(not t and p for t, p in pairs)
    fn = sum(t and not p for t, p in pairs)
    recall, specificity = _ratio(tp, tp + fn), _ratio(tn, tn + fp)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    metrics = {
        "n": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": _ratio(tp, tp + fp), "recall": recall, "specificity": specificity,
        "f1": f_beta(tp, fp, fn, 1), "f2": f_beta(tp, fp, fn, 2),
        "balanced_accuracy": (recall + specificity) / 2 if recall is not None and specificity is not None else UNDEFINED,
        "mcc": (tp * tn - fp * fn) / denominator if denominator else UNDEFINED,
        "confusion_matrix": {"rows": "ground truth [exclude, include]", "columns": "predicted [exclude, include]",
                             "values": [[tn, fp], [fn, tp]]},
    }
    metrics["undefined"] = sorted(key for key, value in metrics.items() if value is UNDEFINED)
    return metrics


def linear_weighted_kappa(truth, predicted, labels=LABELS):
    k = len(labels)
    n = len(truth)
    if not n:
        return UNDEFINED
    index = {label: i for i, label in enumerate(labels)}
    observed = [[0] * k for _ in range(k)]
    for t, p in zip(truth, predicted):
        observed[index[t]][index[p]] += 1
    rows = [sum(row) for row in observed]
    columns = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    weight = lambda i, j: abs(i - j) / (k - 1)
    disagreement = sum(weight(i, j) * observed[i][j] for i in range(k) for j in range(k))
    expected = sum(weight(i, j) * rows[i] * columns[j] / n for i in range(k) for j in range(k))
    return 1 - disagreement / expected if expected else UNDEFINED


def graded_metrics(truth, predicted) -> dict:
    pairs = list(zip(truth, predicted))
    matrix = [[sum(t == i and p == j for t, p in pairs) for j in LABELS] for i in LABELS]
    per_class = {}
    for label in LABELS:
        tp = sum(t == label and p == label for t, p in pairs)
        fp = sum(t != label and p == label for t, p in pairs)
        fn = sum(t == label and p != label for t, p in pairs)
        per_class[str(label)] = {"support": tp + fn, "predicted": tp + fp, "precision": _ratio(tp, tp + fp),
                                 "recall": _ratio(tp, tp + fn), "f1": f_beta(tp, fp, fn, 1)}
    defined = [values["f1"] for values in per_class.values() if values["f1"] is not None]
    metrics = {
        "n": len(pairs), "exact_accuracy": _ratio(sum(t == p for t, p in pairs), len(pairs)),
        # Macro F1 averages the classes whose F1 is defined (a class absent from truth and predictions is skipped).
        "macro_f1": sum(defined) / len(defined) if defined else UNDEFINED, "macro_f1_classes": len(defined),
        "per_class": per_class, "linear_weighted_kappa": linear_weighted_kappa([t for t, _ in pairs],
                                                                            [p for _, p in pairs]),
        "confusion_matrix": {"rows": "ground truth 0,1,2", "columns": "predicted 0,1,2", "values": matrix},
    }
    metrics["undefined"] = sorted(key for key, value in metrics.items() if value is UNDEFINED)
    return metrics


def policy_include(policy: str, record: dict) -> bool:
    """Inclusion from saved criterion matches. All policies need at least one confirmed topic match."""
    topics = [m["status"] for m in record["topic_matches"]]
    evidence = record["evidence_match"]["status"]
    if "Yes" not in topics or evidence == "No":
        return False
    if evidence == "Yes":
        return True
    if policy == "A":
        return False
    if policy == "B":
        return True
    constraints = criterion_alignment(m["status"] for m in record["constraint_matches"])
    return all(status == "Yes" for status in topics) and constraints in ("All", None)


def collect_records(run_dir: Path, question_ids) -> list[dict]:
    """One record per supplied (question, publication) pair, with the agent's saved outcome."""
    from agent.Experiments.trec_covid_e2e.run_experiment import load_agent_input

    agent_input = load_agent_input()
    records = []
    for qid in question_ids:
        question_dir = run_dir / "questions" / f"Q{qid}"
        summary = json.loads((question_dir / "question_summary.json").read_text(encoding="utf-8"))
        state = json.loads((question_dir / "state.json").read_text(encoding="utf-8"))
        saved = {p["publication_id"]: p for p in state["publications"]}
        failed = set(summary["failed_publication_ids"])
        for rank, publication in enumerate(agent_input[qid]["publications"], 1):
            pid = publication["publication_id"]
            item = saved.get(pid)
            basis = "title_only" if publication["title"] and not publication["abstract"] else (
                "title_and_abstract" if publication["title"] and publication["abstract"] else
                "abstract_only" if publication["abstract"] else "not_assessable")
            outcome = ("screening_failed" if pid in failed else
                       "not_assessable" if item and item.get("screening_basis") == "not_assessable" else
                       "predicted" if item and item.get("relevance_score") is not None else
                       "not_screened")
            records.append({
                "question_id": qid, "publication_id": pid, "presentation_rank": rank, "content_basis": basis,
                "title": publication["title"], "outcome": outcome,
                "predicted_score": item.get("relevance_score") if item else None,
                "predicted_category": item.get("relevance_category") if item else None,
                "predicted_include": item.get("is_relevant") if item else None,
                "topic_matches": item.get("topic_matches", []) if item else [],
                "constraint_matches": item.get("constraint_matches", []) if item else [],
                "evidence_match": item.get("evidence_match") if item else None,
                "key_findings": item.get("key_findings", []) if item else [],
                "publication_gaps": item.get("publication_gaps", []) if item else [],
                "research_methodology": item.get("research_methodology") if item else None,
            })
    return records


def attach_ground_truth(records, ground_truth_file: Path = config.GROUND_TRUTH_FILE):
    rows = json.loads(ground_truth_file.read_text(encoding="utf-8"))["rows"]
    truth = {(row["question_id"], row["publication_id"]): row for row in rows}
    for record in records:
        row = truth[(record["question_id"], record["publication_id"])]
        record["doc_id"] = row["doc_id"]
        record["ground_truth_score"] = row["relevance"]
        record["ground_truth_include"] = row["relevance"] >= 1
    return records


def evaluate_group(records) -> dict:
    predicted = [r for r in records if r["outcome"] == "predicted"]
    outcomes = Counter(r["outcome"] for r in records)
    group = {
        "pairs": len(records), "predicted": len(predicted),
        "prediction_coverage": _ratio(len(predicted), len(records)),
        "screening_failed": outcomes["screening_failed"], "not_assessable": outcomes["not_assessable"],
        "not_screened": outcomes["not_screened"],
        "binary": binary_metrics([r["ground_truth_include"] for r in predicted],
                                 [r["predicted_score"] >= config.MIN_RELEVANCE_SCORE for r in predicted]),
        "graded": graded_metrics([r["ground_truth_score"] for r in predicted], [r["predicted_score"] for r in predicted]),
        "policies": {policy: binary_metrics([r["ground_truth_include"] for r in predicted],
                                            [policy_include(policy, r) for r in predicted]) for policy in "ABC"},
    }
    return group


def macro_average(groups: dict) -> dict:
    """Unweighted mean over questions of each defined scalar metric, with the number of questions used."""
    def average(path):
        values = []
        for group in groups.values():
            value = group
            for key in path:
                value = value[key]
            if value is not None:
                values.append(value)
        return {"mean": sum(values) / len(values) if values else UNDEFINED, "questions": len(values)}

    binary_keys = ("precision", "recall", "specificity", "f1", "f2", "balanced_accuracy", "mcc")
    return {
        "binary": {key: average(("binary", key)) for key in binary_keys},
        "graded": {key: average(("graded", key)) for key in ("exact_accuracy", "macro_f1", "linear_weighted_kappa")},
        "policies": {policy: {key: average(("policies", policy, key)) for key in binary_keys} for policy in "ABC"},
    }


def assessment_summary(run_dir: Path, qid: str) -> dict:
    question_dir = run_dir / "questions" / f"Q{qid}"
    state = json.loads((question_dir / "state.json").read_text(encoding="utf-8"))
    publications = {p["publication_id"]: p for p in state["publications"]}
    screened = [p for p in publications.values() if p.get("relevance_score") is not None]
    included = [p for p in screened if p.get("is_relevant")]
    unknown = {p["publication_id"] for p in screened if (p.get("evidence_match") or {}).get("status") == "Unknown"}
    title_only = {p["publication_id"] for p in screened if p.get("screening_basis") == "title_only"}
    synthesis = (state.get("assessment_results") or {}).get("synthesis") or {}
    statements = []
    for key in ("synthesised_findings", "evidence_strengths", "evidence_limitations", "evidence_gaps",
                "future_recommendations"):
        statements.extend(synthesis.get(key) or [])
    for key in ("executive_summary", "consistency_assessment"):
        if synthesis.get(key):
            statements.append(synthesis[key])
    cited = {pid for statement in statements for pid in statement.get("citation_ids", [])}
    finding_citations = {pid for s in synthesis.get("synthesised_findings") or [] for pid in s.get("citation_ids", [])}
    verification = state.get("verification_results") or {}
    bibliography = verification.get("bibliography") or {}
    references = bibliography.get("references") or []
    return {
        "question_id": qid, "assessment_status": (state.get("assessment_results") or {}).get("status"),
        "screened": len(screened), "included": len(included),
        "unknown_evidence": len(unknown), "unknown_evidence_included": len(unknown & {p["publication_id"] for p in included}),
        "title_only_included": sum(p["publication_id"] in title_only for p in included),
        "distinct_cited": len(cited), "unknown_evidence_cited": len(cited & unknown),
        "title_only_cited_in_findings": len(finding_citations & title_only),
        "uncited_ids_not_selected": sorted(cited - {p["publication_id"] for p in included}),
        "evidence_sufficient": synthesis.get("evidence_sufficient"),
        "executive_summary": (synthesis.get("executive_summary") or {}).get("text"),
        "evidence_strengths": [s["text"] for s in synthesis.get("evidence_strengths") or []],
        "evidence_limitations": [s["text"] for s in synthesis.get("evidence_limitations") or []],
        "evidence_gaps": [s["text"] for s in synthesis.get("evidence_gaps") or []],
        "citation_integrity": (verification.get("citation_integrity") or {}).get("status"),
        "draft_integrity": (verification.get("draft_integrity") or {}).get("status"),
        "report_consistency": (verification.get("report_consistency") or {}).get("status"),
        "corrections_applied": len(verification.get("corrections") or []),
        "bibliography_api_calls": bibliography.get("api_calls"),
        "bibliography_reference_statuses": dict(Counter(r["status"] for r in references)),
        "bibliography_reference_reasons": dict(Counter(r.get("reason") for r in references if r.get("reason"))),
        "final_report": (question_dir / "final_report.html").exists(),
    }


def evaluate(run_dir: Path, ground_truth_file: Path = config.GROUND_TRUTH_FILE) -> dict:
    manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    question_ids = manifest["question_ids"]
    missing = [q for q in question_ids if not (run_dir / "questions" / f"Q{q}" / "question_summary.json").exists()]
    if missing:
        raise SystemExit(f"Predictions are not saved for questions {missing}; ground truth stays unloaded")
    records = attach_ground_truth(collect_records(run_dir, question_ids), ground_truth_file)
    per_question = {q: evaluate_group([r for r in records if r["question_id"] == q]) for q in question_ids}
    policy_b_consistent = all(
        policy_include("B", r) == bool(r["predicted_include"]) for r in records if r["outcome"] == "predicted")
    results = {
        "run_dir": str(run_dir), "mode": manifest["mode"], "question_ids": question_ids,
        "inclusion_rule": f"include when score >= {config.MIN_RELEVANCE_SCORE}; ground truth include when relevance >= 1",
        "denominators": "Metrics use predicted pairs only; failed, unscreened and non-assessable pairs are counted "
                        "separately and never treated as exclusions.",
        "policy_b_matches_production": policy_b_consistent,
        "per_question": per_question,
        "macro_average": macro_average(per_question),
        "pooled": evaluate_group(records),
        "by_content_basis": {basis: evaluate_group([r for r in records if r["content_basis"] == basis])
                             for basis in sorted({r["content_basis"] for r in records})},
        "assessment": {q: assessment_summary(run_dir, q) for q in question_ids},
    }
    output = run_dir / "results"
    output.mkdir(exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (output / "records.json").write_text(json.dumps(records, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def _fmt(value):
    return "undefined" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    results = evaluate(args.run_dir)
    for name, group in [*((f"Q{q}", g) for q, g in results["per_question"].items()), ("Pooled", results["pooled"])]:
        b, g = group["binary"], group["graded"]
        print(f"{name}: n={b['n']}/{group['pairs']} P={_fmt(b['precision'])} R={_fmt(b['recall'])} "
              f"F1={_fmt(b['f1'])} F2={_fmt(b['f2'])} BA={_fmt(b['balanced_accuracy'])} MCC={_fmt(b['mcc'])} | "
              f"acc={_fmt(g['exact_accuracy'])} macroF1={_fmt(g['macro_f1'])} kappa={_fmt(g['linear_weighted_kappa'])}")
    print(f"Saved {args.run_dir / 'results' / 'metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
