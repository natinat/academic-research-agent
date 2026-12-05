"""LEGACY action-based sufficiency benchmark; not the active Assessment Judge.

Smoke-test evidence-driven plan revision in the sufficiency judge.

Run from the repository root:
    python -m evaluation.evaluate_sufficiency_revise_plan

All publication records below are SYNTHETIC TEST FIXTURES, not bibliographic
claims or verbatim abstracts from the relevance-testing spreadsheet.
"""

from archive.sufficiency_judge import evaluate_sufficiency

RESEARCH_QUESTION = "How can intelligent agents improve academic literature exploration?"

SCENARIOS = [
    {
        "name": "Emergent research direction — expect revise_plan",
        "subquestion": "How can intelligent agents improve academic literature retrieval?",
        "coverage_percentage": 100,
        "retrieval_history": (
            "Initial search focused on retrieval and query reformulation. "
            "Subsequent results repeatedly surfaced a distinct post-retrieval task: "
            "helping researchers compare, organise and interpret retrieved studies. "
            "The existing plan contains only this retrieval-focused subquestion; "
            "it does not cover post-retrieval sensemaking."
        ),
        "publications": [
            {
                "publication_id": "TEST-R01",
                "title": "Agent-guided query reformulation for scholarly search",
                "abstract": (
                    "A scholarly-search agent iteratively reformulates queries and "
                    "reranks results. An evaluation reports improved retrieval "
                    "recall over a keyword-search baseline, but does not assess "
                    "how researchers interpret the retrieved articles."
                ),
                "publication_year": 2025,
                "cited_by_count": 9,
                "work_type": "article",
                "relevance_score": 5,
            },
            {
                "publication_id": "TEST-S01",
                "title": "Agent-assisted sensemaking across collections of research papers",
                "abstract": (
                    "A research assistant groups retrieved papers by methodological "
                    "approach, highlights conflicting findings and supports comparison "
                    "of evidence across papers. Its primary contribution concerns "
                    "post-retrieval sensemaking rather than finding documents."
                ),
                "publication_year": 2025,
                "cited_by_count": 4,
                "work_type": "article",
                "relevance_score": 5,
            },
            {
                "publication_id": "TEST-S02",
                "title": "Interactive agent support for organising scholarly evidence",
                "abstract": (
                    "This study evaluates an agent that helps researchers cluster "
                    "retrieved studies, compare their methods and identify disagreements. "
                    "Participants found this post-retrieval analysis useful, "
                    "suggesting a research direction distinct from search optimisation."
                ),
                "publication_year": 2024,
                "cited_by_count": 15,
                "work_type": "article",
                "relevance_score": 4,
            },
        ],
        "expected_action": "revise_plan",
        "expected_reason": (
            "The findings reveal post-retrieval sensemaking as a substantial "
            "research direction not represented by the current retrieval-only plan."
        ),
    },
    {
        "name": "Retrieval evidence gap — expect refine_search",
        "subquestion": "How can intelligent agents improve academic literature retrieval?",
        "coverage_percentage": 100,
        "retrieval_history": (
            "Initial retrieval only. The existing plan includes this retrieval "
            "subquestion; no distinct new research direction has emerged."
        ),
        "publications": [
            {
                "publication_id": "TEST-R02",
                "title": "Planning search queries with language-model agents",
                "abstract": (
                    "The paper proposes an agent that decomposes a scholarly search "
                    "request into queries and iteratively retrieves papers. It "
                    "describes the architecture but reports no empirical comparison "
                    "against conventional scholarly search."
                ),
                "publication_year": 2025,
                "cited_by_count": 3,
                "work_type": "article",
                "relevance_score": 5,
            },
            {
                "publication_id": "TEST-R03",
                "title": "A conceptual framework for iterative academic search agents",
                "abstract": (
                    "This conceptual paper outlines relevance feedback and query "
                    "expansion in scholarly search agents. It does not report "
                    "precision, recall or user-study outcomes."
                ),
                "publication_year": 2024,
                "cited_by_count": 8,
                "work_type": "article",
                "relevance_score": 4,
            },
        ],
        "expected_action": "refine_search",
        "expected_reason": (
            "The subquestion remains appropriate; more empirical retrieval "
            "evaluation is needed, rather than changing the plan."
        ),
    },
]


def main():
    print("LEGACY benchmark: action labels are not outputs of the current Assessment Judge.")
    for scenario in SCENARIOS:
        print(f"\n{'=' * 72}")
        print(scenario["name"])
        print(f"Expected action: {scenario['expected_action']}")
        print(f"Reason: {scenario['expected_reason']}")
        print(f"{'=' * 72}")

        result = evaluate_sufficiency(
            research_question=RESEARCH_QUESTION,
            subquestion=scenario["subquestion"],
            coverage_percentage=scenario["coverage_percentage"],
            publications=scenario["publications"],
            retrieval_history=scenario["retrieval_history"],
        )
        print(result.model_dump_json(indent=2))
        print(
            "ACTION MATCH:",
            result.recommended_action == scenario["expected_action"],
        )
        if result.recommended_action == "revise_plan":
            print("SUGGESTED REVISION:", result.suggested_subquestion_revision)


if __name__ == "__main__":
    main()