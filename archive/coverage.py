# Coverage calculation
MIN_MAPPED_PUBLICATIONS = 2

def calculate_coverage(
    subquestions: list[str],
    publication_mappings: dict[str, list[str]],
) -> float:
    if not subquestions:
        return 0.0

    covered = sum(
        1
        for sq in subquestions
        if len(set(publication_mappings.get(sq, []))) >= MIN_MAPPED_PUBLICATIONS
    )

    return round(covered / len(subquestions) * 100, 2)