"""Export the run's results to Excel and prepare the separate offline review and LLM-judge inputs.

No LLM calls are made. Run evaluate_screening.py first (or pass --evaluate).
"""

import argparse
import importlib.util
import json
import math
import sys
from pathlib import Path

import pandas as pd

from agent.Experiments.trec_covid_e2e import config
from agent.Experiments.trec_covid_e2e.evaluate_screening import evaluate, policy_include

REPO_ROOT = Path(__file__).resolve().parents[3]
REVIEW_DIR = REPO_ROOT / "evaluation" / "offline report verification"
JUDGE_OUTPUT_TOKENS = 350


def _load_review_tools():
    sys.path.insert(0, str(REVIEW_DIR))
    try:
        spec = importlib.util.spec_from_file_location("export_batch", REVIEW_DIR / "export_batch.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        import review_workbook
        return module, review_workbook
    finally:
        sys.path.remove(str(REVIEW_DIR))


def _read(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _status_text(matches):
    return "; ".join(f"{m['criterion_id']}={m['status']}" for m in matches or [])


def _justifications(matches):
    return "\n".join(f"{m['criterion_id']}: {m['justification']}" for m in matches or [])


def metric_rows(metrics, kind):
    groups = [*((f"Q{q}", g) for q, g in metrics["per_question"].items()), ("Pooled", metrics["pooled"]),
              *((f"Pooled · {basis}", g) for basis, g in metrics["by_content_basis"].items())]
    rows = []
    for name, group in groups:
        values = group[kind]
        row = {"group": name, "pairs": group["pairs"], "predicted": group["predicted"],
               "prediction_coverage": group["prediction_coverage"], "screening_failed": group["screening_failed"],
               "not_assessable": group["not_assessable"], "not_screened": group["not_screened"]}
        if kind == "binary":
            row.update({k: values[k] for k in ("n", "tp", "tn", "fp", "fn", "precision", "recall", "specificity",
                                               "f1", "f2", "balanced_accuracy", "mcc")})
            row["confusion_matrix [[TN, FP], [FN, TP]]"] = json.dumps(values["confusion_matrix"]["values"])
        else:
            row.update({k: values[k] for k in ("n", "exact_accuracy", "macro_f1", "macro_f1_classes",
                                               "linear_weighted_kappa")})
            for label, scores in values["per_class"].items():
                for key in ("support", "precision", "recall", "f1"):
                    row[f"class_{label}_{key}"] = scores[key]
            row["confusion_matrix (rows truth 0-2, cols predicted 0-2)"] = json.dumps(values["confusion_matrix"]["values"])
        row["undefined_metrics"] = ", ".join(values["undefined"]) or None
        rows.append(row)
    macro = metrics["macro_average"][kind]
    rows.append({"group": "Macro-average over questions",
                 **{key: value["mean"] for key, value in macro.items()},
                 "undefined_metrics": ", ".join(f"{k} ({v['questions']} questions)" for k, v in macro.items()
                                                if v["questions"] < len(metrics["per_question"])) or None})
    return rows


def build_workbook(run_dir: Path, metrics: dict, output: Path) -> Path:
    manifest = _read(run_dir / "run_manifest.json")
    records = _read(run_dir / "results" / "records.json")
    questions = manifest["question_ids"]
    summaries = {q: _read(run_dir / "questions" / f"Q{q}" / "question_summary.json") for q in questions}
    states = {q: _read(run_dir / "questions" / f"Q{q}" / "state.json") for q in questions}
    statistics = _read(config.DATASET_STATISTICS_FILE)
    sampling = _read(config.SAMPLING_METADATA_FILE)
    usage = _read(run_dir / "run_usage.json")

    summary = []
    for name, group in [*((f"Q{q}", metrics["per_question"][q]) for q in questions), ("Pooled", metrics["pooled"])]:
        q = name[1:] if name != "Pooled" else None
        b, g = group["binary"], group["graded"]
        row = {"group": name, "research_question": summaries[q]["research_question"] if q else None,
               "pairs": group["pairs"], "predicted": group["predicted"],
               "prediction_coverage": group["prediction_coverage"],
               "precision": b["precision"], "recall": b["recall"], "f1": b["f1"], "f2": b["f2"],
               "balanced_accuracy": b["balanced_accuracy"], "mcc": b["mcc"], "exact_accuracy": g["exact_accuracy"],
               "macro_f1": g["macro_f1"], "linear_weighted_kappa": g["linear_weighted_kappa"]}
        if q:
            assessment = metrics["assessment"][q]
            row.update(termination_reason=summaries[q]["termination_reason"],
                       would_requery=summaries[q]["would_requery"], status=summaries[q]["status"],
                       assessment_status=assessment["assessment_status"], included=assessment["included"],
                       evidence_sufficient=assessment["evidence_sufficient"])
        summary.append(row)
    summary.append({"group": "Macro-average over questions",
                    **{k: v["mean"] for k, v in metrics["macro_average"]["binary"].items()},
                    **{k: v["mean"] for k, v in metrics["macro_average"]["graded"].items()}})

    dataset = []
    for q in questions:
        meta = sampling["questions"][q]
        workbook = meta.get("workbook", {})
        dataset.append({"question_id": q, "research_question": meta["description"], "source": meta["source"],
                        **{k: v for k, v in statistics[q].items() if k != "by_relevance"},
                        **{f"human_score_{k}": v for k, v in sorted(statistics[q]["by_relevance"].items())},
                        "qrels_class_sizes": json.dumps(meta["class_sizes"]),
                        "workbook_problems": json.dumps(workbook.get("problems")),
                        "regenerated_sample_matches_workbook": workbook.get("regenerated_sample_matches"),
                        "workbook_score_conflicts": len(workbook.get("score_conflicts") or []),
                        "metadata_differences_from_workbook": len(meta["metadata_differences_from_workbook"]),
                        "shared_dois_within_question": json.dumps(meta["shared_dois"]),
                        "shuffle_seed": meta["shuffle_seed"]})
    for duplicate in sampling["duplicate_document_records"]:
        dataset.append({"question_id": "corpus", "research_question": f"Duplicate CORD-19 record {duplicate['doc_id']}",
                        "source": f"{duplicate['records']} records; differing {duplicate['differing_fields']}; "
                                  f"{duplicate['rule']}"})

    planner_rows = []
    for q in questions:
        state = states[q]
        planner_rows.append({"question_id": q, "research_question": state["research_question"],
                             "topics": "\n".join(f"{t['topic_id']} {t['label']}: {t['definition']}"
                                                 for t in state.get("research_topics") or []),
                             "constraints": "\n".join(f"{c['constraint_id']} [{c['type']}]: {c['description']}"
                                                      for c in state.get("research_constraints") or []) or "None",
                             "E1": state.get("required_evidence"),
                             "planner_tokens": summaries[q]["usage_by_component"]["planner_analysis"]["total_tokens"]})

    screening = []
    for r in records:
        screening.append({
            "question_id": r["question_id"], "publication_id": r["publication_id"], "doc_id": r["doc_id"],
            "presentation_rank": r["presentation_rank"], "content_basis": r["content_basis"], "title": r["title"],
            "outcome": r["outcome"], "topic_statuses": _status_text(r["topic_matches"]),
            "constraint_statuses": _status_text(r["constraint_matches"]),
            "evidence_status": (r["evidence_match"] or {}).get("status"),
            "topic_justifications": _justifications(r["topic_matches"]),
            "constraint_justifications": _justifications(r["constraint_matches"]),
            "evidence_justification": (r["evidence_match"] or {}).get("justification"),
            "key_findings": "\n".join(r["key_findings"]), "publication_gaps": "\n".join(r["publication_gaps"]),
            "research_methodology": r["research_methodology"],
            "predicted_category": r["predicted_category"], "predicted_score": r["predicted_score"],
            "predicted_include": r["predicted_include"], "ground_truth_score": r["ground_truth_score"],
            "ground_truth_include": r["ground_truth_include"],
            **({f"policy_{p}_include": policy_include(p, r) for p in "ABC"} if r["outcome"] == "predicted" else {}),
        })

    policies = []
    groups = [*((f"Q{q}", metrics["per_question"][q]) for q in questions), ("Pooled", metrics["pooled"]),
              *((f"Pooled · {b}", g) for b, g in metrics["by_content_basis"].items())]
    for name, group in groups:
        for policy, values in group["policies"].items():
            policies.append({"group": name, "policy": policy, **{k: values[k] for k in (
                "n", "tp", "tn", "fp", "fn", "precision", "recall", "f1", "f2", "balanced_accuracy", "mcc")},
                "undefined_metrics": ", ".join(values["undefined"]) or None})
    for policy, values in metrics["macro_average"]["policies"].items():
        policies.append({"group": "Macro-average over questions", "policy": policy,
                         **{k: v["mean"] for k, v in values.items()}})

    errors = [dict(row, error=("false positive" if row["predicted_include"] else "false negative")
                   if row["predicted_include"] != row["ground_truth_include"] else "graded mismatch")
              for row in screening if row["outcome"] == "predicted"
              and (row["predicted_include"] != row["ground_truth_include"]
                   or row["predicted_score"] != row["ground_truth_score"])]

    assessment = [{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in metrics["assessment"][q].items()}
                  for q in questions]
    verification = []
    for q in questions:
        results = states[q].get("verification_results") or {}
        bibliography = results.get("bibliography") or {}
        verification.append({
            "question_id": q, "draft_integrity": (results.get("draft_integrity") or {}).get("status"),
            "citation_integrity": (results.get("citation_integrity") or {}).get("status"),
            "report_consistency": (results.get("report_consistency") or {}).get("status"),
            "report_consistency_failed_fields": ", ".join(
                name for name, field in ((results.get("report_consistency") or {}).get("fields") or {}).items()
                if field.get("status") == "failed") or None,
            "corrections_applied": len(results.get("corrections") or []),
            "bibliography_source": bibliography.get("source"), "crossref_api_calls": bibliography.get("api_calls"),
            "references": json.dumps(metrics["assessment"][q]["bibliography_reference_statuses"]),
            "reference_reasons": json.dumps(metrics["assessment"][q]["bibliography_reference_reasons"]),
            "uncited_relevant_statuses": json.dumps(
                pd.Series([r["status"] for r in bibliography.get("uncited_relevant") or []]).value_counts().to_dict()),
            "datacite_fallback": "Not available: production bibliographic lookup uses Crossref only",
            "final_html_report": metrics["assessment"][q]["final_report"],
        })

    resources = []
    for q in questions:
        s = summaries[q]
        for component, values in s["usage_by_component"].items():
            resources.append({"question_id": q, "component": component, **{
                k: (", ".join(v) if isinstance(v, list) else v) for k, v in values.items()}})
        resources.append({"question_id": q, "component": "Crossref (external, not LLM)",
                          "attempted": s["crossref_requests"], "completed": s["crossref_cached_urls"]})
        resources.append({"question_id": q, "component": "Guards",
                          "models": f"openalex_attempts={s['openalex_attempts']}; "
                                    f"requeries={s['requeries_executed']}; retries={s['retries_detected']}; "
                                    f"unattributed_openai={s['unattributed_openai_requests']}; "
                                    f"elapsed_seconds={s['elapsed_seconds']:.1f}"})
    resources.append({"question_id": "Run", "component": "All production LLM calls", "attempted": usage["attempted"],
                      "completed": usage["completed"], "failed": usage["failed"], "interrupted": usage["interrupted"],
                      "input_tokens": usage["input_tokens"], "output_tokens": usage["output_tokens"],
                      "total_tokens": usage["total_tokens"],
                      "models": f"limits: {config.MAX_PRODUCTION_LLM_CALLS} calls, {config.MAX_TOTAL_TOKENS} tokens"})
    dry = sorted(config.RUNS_DIR.glob("*_dry_run/dry_run_report.json"))
    if dry:
        estimate = _read(dry[-1])
        resources.append({"question_id": "Run", "component": "Dry-run worst-case estimate",
                          "total_tokens": estimate["total_estimated_tokens_worst_case"],
                          "attempted": estimate["total_calls"], "models": str(dry[-1].parent.name)})

    fp = manifest["fingerprint"]
    configuration = [{"setting": f"model.{k}", "value": json.dumps(v) if isinstance(v, dict) else v}
                     for k, v in fp["models"].items()]
    configuration += [{"setting": f"prompt_sha256.{k}", "value": v} for k, v in fp["prompts"].items()]
    configuration += [{"setting": f"config.{k}", "value": json.dumps(v) if isinstance(v, (dict, list)) else v}
                      for k, v in fp["config"].items()]
    configuration += [{"setting": k, "value": v} for k, v in (
        ("run_mode", manifest["mode"]), ("git_commit", manifest.get("git_commit")),
        ("fingerprint_digest", fp["digest"]), ("agent_input_sha256", fp["agent_input_sha256"]),
        ("reused_questions", json.dumps(manifest.get("reused_questions"))),
        ("dataset", sampling["dataset"]), ("corpus_release", sampling["corpus_release"]),
        ("ir_datasets_version", sampling["ir_datasets_version"]), ("policy", "B (production Policy B)"),
        ("openai_max_retries", config.MAX_RETRIES), ("max_requeries", config.MAX_REQUERIES))]

    output.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        for name, rows in [("Summary", summary), ("Dataset_statistics", dataset), ("Planner_outputs", planner_rows),
                           ("Screening_results", screening), ("Binary_metrics", metric_rows(metrics, "binary")),
                           ("Graded_metrics", metric_rows(metrics, "graded")), ("Policy_comparison", policies),
                           ("Error_analysis", errors), ("Assessment_results", assessment),
                           ("Report_verification", verification), ("Resource_usage", resources),
                           ("Configuration", configuration)]:
            pd.DataFrame(rows).to_excel(writer, sheet_name=name, index=False)
            sheet = writer.sheets[name]
            sheet.freeze_panes = "B2"
            for column in sheet.columns:
                width = max(len(str(cell.value or "")) for cell in column[:50])
                sheet.column_dimensions[column[0].column_letter].width = min(max(10, width + 2), 60)
    return output


def prepare_offline_review(run_dir: Path, output_dir: Path) -> dict:
    """Existing review workbook (human and LLM columns) plus LLM-judge inputs; the judge is not run."""
    export_batch, review_workbook = _load_review_tools()
    states = [run_dir / "questions" / f"Q{q}" / "state.json" for q in _read(run_dir / "run_manifest.json")["question_ids"]]
    usable = [path for path in states if (_read(path).get("final_report_metadata") or {}).get("report_stage") == "final"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not usable:
        return {"status": "skipped", "reason": "no final reports"}
    export_batch.export(usable, output_dir / "offline_review.xlsx", seed=config.RANDOM_SEED)
    rubric = {kind: [{"label": label, "definition": definition} for check, label, definition, _ in review_workbook.RUBRIC
                     if check == kind] for kind in (review_workbook.GROUNDEDNESS, review_workbook.ATTRIBUTION)}
    items = []
    for path in usable:
        rows, _ = export_batch.read_run(path, config.RANDOM_SEED, None, None)
        for row in rows:
            if row["check_type"] in rubric:
                items.append({key: row.get(key) for key in ("item_id", "check_type", "publication_id", "run_id",
                                                            "report_id", "research_question", "statement",
                                                            "citation_ids", "evidence")})
    rubric_chars = {kind: len(json.dumps(labels)) for kind, labels in rubric.items()}
    input_tokens = sum(math.ceil((len(json.dumps(item)) + rubric_chars[item["check_type"]] + 1_200) / 4)
                       for item in items)
    estimate = {"items": len(items), "llm_calls": len(items), "estimated_input_tokens": input_tokens,
                "estimated_output_tokens": len(items) * JUDGE_OUTPUT_TOKENS,
                "estimated_total_tokens": input_tokens + len(items) * JUDGE_OUTPUT_TOKENS,
                "note": "Not executed. Synthesis-accuracy rows remain human-only, as in the existing workbook."}
    (output_dir / "llm_judge_inputs.json").write_text(json.dumps({"rubric": rubric, "items": items}, indent=2,
                                                                 ensure_ascii=False) + "\n", encoding="utf-8")
    (output_dir / "llm_judge_estimate.json").write_text(json.dumps(estimate, indent=2) + "\n", encoding="utf-8")
    return estimate


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--evaluate", action="store_true", help="Recalculate metrics first (no LLM calls)")
    args = parser.parse_args(argv)
    metrics_file = args.run_dir / "results" / "metrics.json"
    metrics = evaluate(args.run_dir) if args.evaluate or not metrics_file.exists() else _read(metrics_file)
    workbook = build_workbook(args.run_dir, metrics, args.run_dir / "results" / "trec_covid_e2e_summary.xlsx")
    review = prepare_offline_review(args.run_dir, args.run_dir / "results" / "offline_evaluation")
    print(f"Summary workbook: {workbook}")
    print(f"Offline review: {json.dumps(review)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
