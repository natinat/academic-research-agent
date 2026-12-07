"""Evaluate sufficiency on criterion-based scenarios or replay a saved Controller state."""

import argparse
import json
from pathlib import Path

from agent.assessment_judge import evaluate_assessment
from agent.shared_state import ResearchState
from evaluation.criterion_assessment import evaluate_case, inputs_from_state, prepare_inputs

DEFAULT_INPUT = Path(__file__).with_name("evidence_scenarios_v3.json")


def load_cases(path):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Assessment input must be a JSON object")
    cases = payload["cases"] if "cases" in payload else [dict(payload, name=payload.get("name", path.stem))]
    if not isinstance(cases, list) or not cases or any(not isinstance(case, dict) for case in cases):
        raise ValueError("Assessment input must supply at least one scenario object")
    prepared = {}
    for case in cases:
        name = case["name"]
        if not isinstance(name, str) or not name.strip() or name in prepared:
            raise ValueError("Scenarios need unique nonempty names")
        hypothesis = case.get("expected_evidence_sufficient")
        if hypothesis is not None and type(hypothesis) is not bool:
            raise ValueError(f"{name}: sufficiency hypothesis must be boolean")
        inputs = prepare_inputs(**{key: case[key] for key in ("research_question", "analysis", "publications", "coverage")})
        prepared[name] = (inputs, hypothesis)
    return prepared


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path, help="Criterion scenario JSON; defaults to evidence_scenarios_v3.json.")
    source.add_argument("--state", type=Path, help="Replay selected publications and final coverage from saved state.")
    parser.add_argument("--output", type=Path, help="New JSON results file (required with --live).")
    parser.add_argument("--case", nargs="+", help="Select named scenarios.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--validate", action="store_true")
    mode.add_argument("--live", action="store_true", help="Make one paid call per case with relevant evidence.")
    args = parser.parse_args(argv)
    if args.state:
        state = ResearchState.model_validate_json(args.state.read_text(encoding="utf-8"))
        prepared = {args.state.stem: (inputs_from_state(state), None)}
    else:
        prepared = load_cases(args.input or DEFAULT_INPUT)
    if args.case:
        if set(args.case) - prepared.keys():
            parser.error(f"Unknown cases: {sorted(set(args.case) - prepared.keys())}")
        prepared = {name: prepared[name] for name in dict.fromkeys(args.case)}

    if not args.live:
        for name, (inputs, hypothesis) in prepared.items():
            print(f"{name}: {len(inputs['publications'])} relevant publications, hypothesis={hypothesis}")
        return 0
    if args.output is None or args.output.exists():
        parser.error("--live requires a new --output file")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    outcomes = []
    with args.output.open("x", encoding="utf-8") as file:
        for name, (inputs, hypothesis) in prepared.items():
            outcome = evaluate_case(inputs, evaluate_assessment)
            sufficient = outcome["evidence_sufficient"]
            outcomes.append({
                "case": name, "input": inputs, **outcome, "expected_evidence_sufficient": hypothesis,
                "sufficiency_matches_hypothesis": sufficient == hypothesis if sufficient is not None and hypothesis is not None else None,
            })
            print(f"{name}: {outcome['assessment_status']}, evidence_sufficient={sufficient}")
            file.seek(0)
            json.dump(outcomes, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.truncate()
            file.flush()
    print("Synthetic hypothesis agreement requires manual review of synthesis and attribution.")
    return int(any(outcome["assessment_status"] == "failed" for outcome in outcomes))


if __name__ == "__main__":
    raise SystemExit(main())
