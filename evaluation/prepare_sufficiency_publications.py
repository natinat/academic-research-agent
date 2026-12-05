# Quick retrieval of candidate publications for sufficiency annotation.
"""Collect candidate evidence for offline sufficiency-judge annotation.

Run: python -m evaluation.prepare_sufficiency_publications. No OpenAI calls are made.
"""
import csv
from pathlib import Path
from agent.openalex_retrieval import retrieve_publications

RESEARCH_QUESTION = 'How does remote working affect employee productivity and wellbeing?'
SEARCHES = {
    'subq1': ('What impact does remote working have on employee productivity?', [
        'remote work employee productivity performance',
        'remote work productivity empirical study',
    ]),
    'subq2': ('How does remote working affect employee mental health and wellbeing?', [
        'remote working employee mental health wellbeing',
        'telework employee burnout psychological wellbeing',
    ]),
    'subq3': ('What organisational and individual factors influence the effectiveness of remote working?', [
        'remote work effectiveness organisational factors autonomy management',
        'remote work managerial support autonomy organisational culture',
    ]),
    'subq4': ('How do hybrid working arrangements compare with fully remote working in terms of productivity and wellbeing?', [
        'hybrid work versus fully remote work productivity wellbeing',
        'hybrid work remote work comparative study employee outcomes',
    ]),
}


def main(max_results_per_query=10):
    rows = []
    seen = set()
    for sq_id, (subquestion, queries) in SEARCHES.items():
        for query in queries:
            papers = retrieve_publications(query, max_results=max_results_per_query)
            print(f'{sq_id}: {query!r} -> {len(papers)} publications')
            for paper in papers:
                # Deduplicate within each subquestion, preserving cross-subquestion evidence.
                identity = paper.get('publication_id') or paper.get('doi') or paper.get('title')
                key = (sq_id, identity)
                if key in seen:
                    continue
                seen.add(key)
                rows.append({
                    'research_question': RESEARCH_QUESTION,
                    'subquestion_id': sq_id,
                    'subquestion': subquestion,
                    'search_query': query,
                    **{k: v for k, v in paper.items() if k != 'research_question'},
                })
    output = Path(__file__).resolve().parent / 'data' / 'sufficiency_candidate_publications.csv'
    if rows:
        with output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'Saved {len(rows)} candidate publication rows to {output}')


if __name__ == '__main__':
    main()
