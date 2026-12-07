"""Reference cases and offline comparison for criterion-based screening."""

import json
from pathlib import Path
from typing import get_args

from pydantic import TypeAdapter

from agent.publication_validator import validate_publication
from agent.screening_judge import CriterionScreeningItem
from agent.shared_state import (
    EVIDENCE_CRITERION_ID, MatchStatus, NonBlank, ResearchQuestionAnalysis, WorkId, validate_retrieval_criteria,
)

DEFAULT_INPUT = Path(__file__).with_name("criterion_screening_scenarios.json")


def load_benchmark(path: Path):
    data = json.loads(path.read_text(encoding="utf-8"))
    question = TypeAdapter(NonBlank).validate_python(data["research_question"])
    analysis = ResearchQuestionAnalysis.model_validate({
        key: data[key] for key in ("topics", "constraints", "required_evidence")
    })
    validate_retrieval_criteria(analysis.topics, analysis.constraints, analysis.required_evidence)
    criteria = {topic.topic_id for topic in analysis.topics}
    criteria.update(item.constraint_id for item in analysis.constraints)
    criteria.add(EVIDENCE_CRITERION_ID)
    works, reference = [], {}
    work_id = TypeAdapter(WorkId)
    for row in data["publications"]:
        pid = work_id.validate_python(row["publication_id"])
        if pid in reference:
            raise ValueError(f"{pid}: duplicate benchmark publication ID")
        work = {"publication_id": pid, "title": row["title"], "abstract": row["abstract"]}
        validation = validate_publication(work)
        expected = row["expected_matches"]
        if not isinstance(expected, dict) or set(expected) != (criteria if validation.eligible else set()):
            raise ValueError(f"{pid}: reference statuses must cover exactly the assessable fixed criteria")
        if any(status not in get_args(MatchStatus) for status in expected.values()):
            raise ValueError(f"{pid}: invalid reference match status")
        works.append({**work, "validation": validation.model_dump()})
        reference[pid] = {"screening_basis": validation.screening_basis, "expected_matches": expected,
                          "review_focus": row.get("review_focus", "")}
    if not works:
        raise ValueError("The benchmark requires at least one publication")
    return question, analysis, works, reference


def compare_results(question, analysis, reference, results) -> dict:
    if results["research_question"] != question or ResearchQuestionAnalysis.model_validate({
        key: results[key] for key in ("topics", "constraints", "required_evidence")
    }) != analysis:
        raise ValueError("Screening results must use the benchmark's exact question and criteria")

    observations = {}
    for raw in results["publications"]:
        pid = raw["publication_id"]
        if pid in observations or pid not in reference:
            raise ValueError(f"{pid}: duplicate or unexpected result publication ID")
        observations[pid] = raw
    topic_ids = {topic.topic_id for topic in analysis.topics}
    constraint_ids = {item.constraint_id for item in analysis.constraints}
    summary = {kind: {"correct": 0, "evaluated": 0} for kind in ("topic", "constraint", "evidence")}
    outcomes = []
    for pid, expected in reference.items():
        outcome = {"publication_id": pid, **expected, "checks": []}
        outcomes.append(outcome)
        if pid not in observations:
            outcome["status"] = "missing"
            continue
        try:
            item = CriterionScreeningItem.model_validate(observations[pid])
            if item.screening_basis != expected["screening_basis"]:
                raise ValueError("Result has a different screening basis from the benchmark")
            if item.screening_basis != "not_assessable":
                item.validate_criterion_ids(topic_ids, constraint_ids)
            for kind, matches in (
                ("topic", item.topic_matches), ("constraint", item.constraint_matches),
                ("evidence", [item.evidence_match] if item.evidence_match is not None else []),
            ):
                for match in matches:
                    expected_status = expected["expected_matches"][match.criterion_id]
                    correct = match.status == expected_status
                    outcome["checks"].append({
                        "criterion_id": match.criterion_id, "criterion_type": kind,
                        "expected": expected_status, "actual": match.status, "correct": correct,
                    })
                    summary[kind]["evaluated"] += 1
                    summary[kind]["correct"] += correct
        except ValueError as error:
            outcome.update(status="invalid", error_type=type(error).__name__)
            continue
        outcome["status"] = "matched" if all(check["correct"] for check in outcome["checks"]) else "mismatch"
    for counts in summary.values():
        counts["agreement"] = counts["correct"] / counts["evaluated"] if counts["evaluated"] else None
    return {"by_criterion_type": summary, "outcomes": outcomes}
