"""Non-LLM query preparation and stable, fixed-search evidence selection."""
import re


def work_id(value):
    match = re.fullmatch(r"(?:https?://openalex\.org/)?(W\d+)", str(value).strip(), re.I)
    return match.group(1).upper() if match else None


def normal_doi(value):
    return re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi:\s*)", "",
                  str(value or "").strip(), flags=re.I).casefold()


def prepare_queries(question, queries, max_queries):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Research question must be non-empty text")
    prepared = []
    for query in queries if queries is not None else [question]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Fixed queries must be non-empty text")
        query = " ".join(query.split())
        if query not in prepared:
            prepared.append(query)
    if not 1 <= len(prepared) <= max_queries:
        raise ValueError("Fixed query count exceeds configured limits or is empty")
    return prepared


def select_publications(batches, max_selected):
    """Keep first occurrence, query order and provider rank; never assign scores."""
    if type(max_selected) is not int or not 1 <= max_selected <= 8:
        raise ValueError("Select between one and eight publications")
    records, excluded = [], []
    by_id, by_doi = {}, {}
    for query, publications in batches:
        for rank, original in enumerate(publications, 1):
            pid = work_id(original.get("publication_id"))
            if pid is None:
                excluded.append({"query": query, "rank": rank, "reason": "invalid_publication_id"})
                continue
            doi = normal_doi(original.get("doi"))
            existing = by_id.get(pid) or (by_doi.get(doi) if doi else None)
            if existing is not None:
                if query not in existing["retrieved_by_queries"]:
                    existing["retrieved_by_queries"].append(query)
                by_id[pid] = existing
                if doi:
                    by_doi[doi] = existing
                excluded.append({"publication_id": pid, "query": query, "rank": rank,
                                 "reason": "duplicate", "retained_id": existing["publication_id"]})
                continue
            publication = dict(original)
            authors = publication.get("authors", [])
            if isinstance(authors, str):
                authors = [a.strip() for a in authors.split(";") if a.strip()]
            publication.update(publication_id=pid, doi=doi or None, authors=authors,
                               url=f"https://openalex.org/{pid}", provider_rank=rank,
                               retrieved_by_queries=[query],
                               missing_abstract=not bool(str(publication.get("abstract") or "").strip()))
            records.append(publication)
            by_id[pid] = publication
            if doi:
                by_doi[doi] = publication
    selected = []
    for publication in records:
        reason = ("missing_abstract" if publication["missing_abstract"] else
                  "selection_limit" if len(selected) >= max_selected else None)
        if reason:
            excluded.append({"publication_id": publication["publication_id"], "reason": reason})
        else:
            selected.append(publication)
    return records, selected, excluded
