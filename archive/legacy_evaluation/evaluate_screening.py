"""Controlled synthetic evaluation of the historical Screening Judge (one API call per scenario).

Run: python -m archive.legacy_evaluation.evaluate_screening --list
     python -m archive.legacy_evaluation.evaluate_screening --scenario 1
     python -m archive.legacy_evaluation.evaluate_screening --scenario 1 3
     python -m archive.legacy_evaluation.evaluate_screening  # all four; four API calls

All publications and abstracts below are synthetic, not real references.
Checks cover 1–4 relevance, findings and per-subquestion gap structure.
Expected relevance/findings labels are synthetic hypotheses. Gap semantics require
human review; this evaluator does not measure mappings or separate limitations.
"""

import argparse
import json
from pathlib import Path

from archive.legacy_screening_judge import evaluate_screening_batch
from archive.legacy_evaluation.screening_schema import validate_inputs, validate_result

RESEARCH_QUESTION = "How can intelligent agents improve academic literature exploration?"
SUBQUESTIONS = [
    {"id": "subq1", "question": "How can agents improve scholarly retrieval?"},
    {"id": "subq2", "question": "How can agents improve literature screening?"},
]


def publication(pid, title, abstract):
    associations = {'R1': ['subq1'], 'S1': ['subq2'], 'W1': ['subq1'],
                    'W2': ['subq1'], 'M1': ['subq1', 'subq2'], 'U1': []}
    return {'publication_id': pid, 'title': title, 'abstract': abstract,
            'retrieved_for_subquestion_ids': associations[pid]}


SCENARIOS = [
    {
        "name": "Direct relevance for retrieval and screening",
        "publications": [
            publication("R1", "Agent-guided scholarly retrieval",
                        "An intelligent agent reformulated academic search queries on a benchmark "
                        "of 300 queries, improving recall@20 from 0.60 to 0.74 versus keyword search."),
            publication("S1", "Agent-assisted abstract screening",
                        "In a controlled evaluation of 900 scholarly abstracts, an agent "
                        "increased screening recall from 0.81 to 0.90 compared with rule-based screening."),
        ],
        "expected": {
            "R1": {"score": 4, "findings": True},
            "S1": {"score": 4, "findings": True},
        },
    },
    {
        "name": "Transferable cross-domain evidence versus weak relevance",
        "publications": [
            publication("W1", "LLM query reformulation for web search",
                        "A benchmark of general web search reports that LLM-based query "
                        "reformulation improves precision across three search datasets. "
                        "The work does not evaluate academic search or autonomous agents."),
            publication("W2", "University students' preferred reading locations",
                        "A survey of 500 students describes where they prefer to read "
                        "course materials. It does not examine literature search, screening, "
                        "or intelligent agents."),
        ],
        "expected": {
            "W1": {"score": 3, "findings": True},
            "W2": {"score_range": [1, 2], "findings": False},
        },
    },
    {
        "name": "Multiple retrieval associations and study scope",
        "publications": [
            publication("M1", "Agent-based scholarly search and screening",
                        "An academic research agent retrieves publications through iterative "
                        "query planning and then screens abstracts for relevance. In a pilot "
                        "study of 40 search tasks, it reduced time to relevant papers and "
                        "manual screening effort. The pilot was limited to biomedical papers."),
        ],
        "expected": {
            "M1": {"score": 4,
                   "findings": True},
        },
    },
    {
        "name": "Relevant synthesis publication without retrieval associations",
        "publications": [
            publication("U1", "Agents for cross-paper research synthesis",
                        "A study evaluates an intelligent agent that compares findings "
                        "and methodological differences across already selected academic "
                        "papers. Researchers identified conflicting results faster with "
                        "agent-assisted synthesis. The system performs neither retrieval "
                        "nor initial literature screening."),
        ],
        "expected": {
            "U1": {
                "score": 4, 
                "findings": True,
                },
        },
    },
]


def check_result(item, expected, publication):
    score_ok = (item.relevance_score == expected['score'] if 'score' in expected
                else item.relevance_score in expected['score_range'])
    return {
        'score': score_ok,
        'findings present': bool(item.key_findings) == expected['findings'],
        'gap IDs match retrieval': set(item.gaps_by_subquestion) == set(publication['retrieved_for_subquestion_ids']),
        'gap structure': all(len(gaps) <= 2 and all(gap.strip() for gap in gaps)
                             for gaps in item.gaps_by_subquestion.values()),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", action="store_true", help="List scenarios; no API calls")
    parser.add_argument("--scenario", type=int, nargs="+", metavar="N",
                        help="Run selected scenario numbers (1–4)")
    parser.add_argument("--validate", action="store_true", help="Validate scenarios without API calls")
    parser.add_argument('--output', type=Path, help='Optional new JSON results file; existing files are not overwritten')
    args = parser.parse_args(argv)
    if args.output and args.output.exists() and not (args.list or args.validate):
        parser.error('Output already exists; choose a new file')
    if args.list:
        for i, scenario in enumerate(SCENARIOS, 1):
            print(f"{i}. {scenario['name']}")
        return 0

    chosen = args.scenario if args.scenario is not None else list(range(1, len(SCENARIOS) + 1))
    if any(i < 1 or i > len(SCENARIOS) for i in chosen):
        parser.error(f"Scenario numbers must be between 1 and {len(SCENARIOS)}")
    chosen = list(dict.fromkeys(chosen))
    for i in chosen:
        scenario = SCENARIOS[i - 1]
        validate_inputs(RESEARCH_QUESTION, SUBQUESTIONS, scenario['publications'])
        if set(scenario['expected']) != {p['publication_id'] for p in scenario['publications']}:
            raise ValueError('Fixture expectations do not match publication IDs')
    outcomes = []
    passed = True
    print(f"Validating {len(chosen)} scenario(s); no API calls" if args.validate else
          f"Running {len(chosen)} scenario(s); expected screening API calls: {len(chosen)}")
    for i in chosen:
        scenario = SCENARIOS[i - 1]
        print(f"\n[{i}/{len(SCENARIOS)}] {scenario['name']}")
        if args.validate:
            continue
        result = evaluate_screening_batch(RESEARCH_QUESTION, SUBQUESTIONS, scenario["publications"])
        result = validate_result(result, scenario['publications'])
        checks_by_id = {}
        for item in result.results:
            expected = scenario["expected"][item.publication_id]
            publication = next(p for p in scenario['publications'] if p['publication_id'] == item.publication_id)
            checks = check_result(item, expected, publication)
            checks_by_id[item.publication_id] = checks
            passed = passed and all(checks.values())
            print(f'  {item.publication_id}: score={item.relevance_score}; checks={checks}')
            print(f'    Relevance: {item.relevance_justification}')
            print(f'    Findings: {item.key_findings}')
            print(f'    Gaps by subquestion: {item.gaps_by_subquestion}')
        outcomes.append({'scenario': scenario['name'], 'results': result.model_dump()['results'],
                         'checks': checks_by_id})
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(outcomes, indent=2, ensure_ascii=False), encoding='utf-8')
        print('Note: extraction quality and justifications still require human review.')
    return int(not passed)


if __name__ == "__main__":
    raise SystemExit(main())
