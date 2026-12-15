"""Deterministic publication metadata and screening eligibility checks."""

from collections.abc import Mapping

from agent.fixed_search import work_id
from agent.shared_state import Publication, PublicationValidation, determine_screening_basis

METADATA_FIELDS = (
    "publication_id", "title", "abstract", "authors", "publication_year", "doi", "work_type", "cited_by_count",
)


def canonical_work_id(value: object) -> str | None:
    normalized = work_id(value)
    return normalized if normalized and normalized[1] != "0" else None


def _missing(value: object) -> bool:
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, tuple, set, dict)):
        return all(_missing(item) for item in value)
    return value is None


def validate_publication(publication: Publication | Mapping) -> PublicationValidation:
    """Return missing fields, content basis, and eligibility for a work."""
    metadata = publication.model_dump() if isinstance(publication, Publication) else publication
    missing_fields = [field for field in METADATA_FIELDS if _missing(metadata.get(field))]
    basis = determine_screening_basis(metadata.get("title"), metadata.get("abstract"))
    # A missing DOI limits bibliographic verification but still leaves the
    # title or abstract usable for screening if the work has a stable ID.
    if canonical_work_id(metadata.get("publication_id")) is None:
        reason = "missing_publication_id"
    elif basis == "not_assessable":
        reason = "missing_title_and_abstract"
    else:
        reason = None
    return PublicationValidation(
        missing_fields=missing_fields, screening_basis=basis, eligible=reason is None, exclusion_reason=reason,
    )


def canonical_publication(metadata: Mapping) -> Publication:
    """Shape OpenAlex retrieval metadata for canonical storage."""
    data = {field: metadata.get(field) for field in METADATA_FIELDS}
    authors = data["authors"]
    if isinstance(authors, str):
        authors = authors.split(";")
    data["authors"] = [name.strip() for name in (authors or []) if name.strip()]
    return Publication.model_validate(data)
