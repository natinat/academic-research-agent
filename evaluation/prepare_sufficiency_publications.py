"""Collect OpenAlex candidates for criterion-based screening and assessment."""

import argparse
import csv
import json
from pathlib import Path

from agent.api_usage import DEFAULT_OPENALEX_PAGE_SIZE
from agent.baseline_report import spreadsheet_text
from agent.openalex_retrieval import EXCLUDED_WORK_TYPES, retrieve_publications
from agent.publication_validator import METADATA_FIELDS, canonical_publication, validate_publication
from agent.shared_state import ResearchState

COLUMNS = ("research_question", "retrieval_queries", *METADATA_FIELDS, "screening_basis", "eligible")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True, help="Original question, used verbatim for the first search.")
    parser.add_argument("--query", action="append", default=[], help="Additional reviewed search query. Repeat as needed.")
    parser.add_argument("--openalex-page-size", "--max-results-per-query", type=int, default=DEFAULT_OPENALEX_PAGE_SIZE)
    parser.add_argument("--output", type=Path, required=True, help="New candidate CSV.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Choose a new --output to preserve existing candidate records")
    if not 1 <= args.openalex_page_size <= 100:
        parser.error("--openalex-page-size must be between 1 and 100")
    queries = list(dict.fromkeys([args.question, *args.query]))
    if any(not query.strip() for query in queries):
        parser.error("Research question and queries must be nonempty")

    state = ResearchState(research_question=args.question)
    sources = {}
    for query in queries:
        publications = retrieve_publications(
            query, max_results=args.openalex_page_size, language="en", excluded_work_types=EXCLUDED_WORK_TYPES,
        )
        for pid in state.merge_publications(canonical_publication(work) for work in publications):
            sources.setdefault(pid, {})[query] = None

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for publication in state.publications:
            metadata = publication.model_dump(include=set(METADATA_FIELDS))
            metadata["authors"] = json.dumps(publication.authors, ensure_ascii=False)
            validation = validate_publication(publication)
            row = {
                "research_question": args.question,
                "retrieval_queries": json.dumps(list(sources[publication.publication_id]), ensure_ascii=False),
                **metadata, "screening_basis": validation.screening_basis, "eligible": validation.eligible,
            }
            writer.writerow({key: spreadsheet_text(value) for key, value in row.items()})
    print(f"Saved {len(state.publications)} candidate publications to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
