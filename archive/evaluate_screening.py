"""Controlled synthetic evaluation of screening_judge.py (one API call per scenario).

Run: python -m evaluation.evaluate_screening --list
     python -m evaluation.evaluate_screening --scenario 1
     python -m evaluation.evaluate_screening --scenario 1 3
     python -m evaluation.evaluate_screening  # all four; four API calls

All publications and abstracts below are synthetic, not real references.
Historical mapping/limitation expectations are retained as fixture metadata only;
current checks cover relevance, findings and per-retrieval-subquestion gap structure.
"""

import argparse

from agent.screening_judge import evaluate_screening_batch

RESEARCH_QUESTION = "How can intelligent agents improve academic literature exploration?"
SUBQUESTIONS = [
    {"id": "SQ1", "question": "How can agents improve scholarly retrieval?"},
    {"id": "SQ2", "question": "How can agents improve literature screening?"},
]


def publication(pid, title, abstract):
    associations = {'R1': ['SQ1'], 'S1': ['SQ2'], 'W1': ['SQ1'],
                    'W2': ['SQ1'], 'M1': ['SQ1', 'SQ2'], 'U1': []}
    return {'publication_id': pid, 'title': title, 'abstract': abstract,
            'retrieved_for_subquestion_ids': associations[pid]}


SCENARIOS = [
    {
        "name": "Direct relevance and one-to-one mapping",
        "publications": [
            publication("R1", "Agent-guided scholarly retrieval",
                        "An intelligent agent reformulated academic search queries on a benchmark "
                        "of 300 queries, improving recall@20 from 0.60 to 0.74 versus keyword search."),
            publication("S1", "Agent-assisted abstract screening",
                        "In a controlled evaluation of 900 scholarly abstracts, an agent "
                        "increased screening recall from 0.81 to 0.90 compared with rule-based screening."),
        ],
        "expected": {
            "R1": {"score": 4, "mapping": ["SQ1"], "findings": True},
            "S1": {"score": 4, "mapping": ["SQ2"], "findings": True},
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
            "W1": {"score": 3, "mapping": ["SQ1"], "findings": True},
            "W2": {"score_range": [1, 2], "mapping": [], "findings": False},
        },
    },
    {
        "name": "Multiple mappings with explicit limitations",
        "publications": [
            publication("M1", "Agent-based scholarly search and screening",
                        "An academic research agent retrieves publications through iterative "
                        "query planning and then screens abstracts for relevance. In a pilot "
                        "study of 40 search tasks, it reduced time to relevant papers and "
                        "manual screening effort. The pilot was limited to biomedical papers."),
        ],
        "expected": {
            "M1": {"score": 4, "mapping": ["SQ1", "SQ2"],
                   "findings": True, "limitations": True},
        },
    },
    {
        "name": "Relevant but unmapped emerging direction",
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
                "mapping": [], 
                "findings": True,
                "limitations": False,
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
    args = parser.parse_args(argv)
    if args.list:
        for i, scenario in enumerate(SCENARIOS, 1):
            print(f"{i}. {scenario['name']}")
        return

    chosen = args.scenario if args.scenario is not None else list(range(1, len(SCENARIOS) + 1))
    if any(i < 1 or i > len(SCENARIOS) for i in chosen):
        parser.error(f"Scenario numbers must be between 1 and {len(SCENARIOS)}")
    print(f"Validating {len(chosen)} scenario(s); no API calls" if args.validate else
          f"Running {len(chosen)} scenario(s); expected screening API calls: {len(chosen)}")
    for i in chosen:
        scenario = SCENARIOS[i - 1]
        print(f"\n[{i}/{len(SCENARIOS)}] {scenario['name']}")
        if args.validate:
            valid_ids = {sq['id'] for sq in SUBQUESTIONS}
            for publication in scenario['publications']:
                if set(publication['retrieved_for_subquestion_ids']) - valid_ids:
                    raise ValueError('Unknown fixture subquestion IDs')
            continue
        result = evaluate_screening_batch(RESEARCH_QUESTION, SUBQUESTIONS, scenario["publications"])
        for item in result.results:
            expected = scenario["expected"][item.publication_id]
            publication = next(p for p in scenario['publications'] if p['publication_id'] == item.publication_id)
            checks = check_result(item, expected, publication)
            print(f'  {item.publication_id}: score={item.relevance_score}; checks={checks}')
            print(f'    Relevance: {item.relevance_justification}')
            print(f'    Findings: {item.key_findings}')
            print(f'    Gaps by subquestion: {item.gaps_by_subquestion}')
        print("Note: extraction quality and justifications still require human review.")


if __name__ == "__main__":
    main()
