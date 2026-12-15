"""Relevance rules shared by retrieval policy and saved-state validation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, Literal

if TYPE_CHECKING:
    from agent.shared_state import CriterionMatches, MatchStatus, RelevanceCategory

Alignment = Literal["All", "Partial", "Unknown", "None"]


def criterion_alignment(statuses: Iterable[MatchStatus]) -> Alignment | None:
    """
    Summarise a group of criterion statuses, such as a publication's constraint matches.

    | Alignment | Definition |
    | --- | --- |
    | All | All criteria return Yes. |
    | Partial | At least one criterion returns Yes, with remaining criteria returning No or Unknown. |
    | Unknown | No criterion returns Yes and at least one returns Unknown. |
    | None | All criteria return No. |

    Returns None for an empty group, where no criterion applies.
    """
    statuses = set(statuses)
    if not statuses:
        return None
    if statuses == {"Yes"}:
        return "All"
    if "Yes" in statuses:
        return "Partial"
    if "Unknown" in statuses:
        return "Unknown"
    return "None"


def classify_criterion_matches(assessment: CriterionMatches) -> RelevanceCategory:
    """
    Derive relevance classification from independent criterion assessments.
    The corresponding numerical score is assigned separately.

    Each question has one or more topics, zero or more constraints and exactly
    one required evidence criterion (E1). Constraint matches are summarised with
    criterion_alignment(); the E1 status is used directly.

    | Topic matches | Constraint alignment | Evidence match | Classification | Score |
    | --- | --- | --- | --- | --- |
    | At least one | All / No constraints | Yes | Fully relevant | 2 |
    | At least one | Partial / None / Unknown | Yes | Partially relevant | 1 |
    | At least one | Any | Unknown | Partially relevant | 1 |
    | At least one | Any | No | Not relevant | 0 |
    | None | Any | Any | Not relevant | 0 |

    Publications scoring 1 or higher are included. An Unknown evidence status is
    a completed assessment; a missing evidence assessment cannot be classified
    and raises a ValueError.
    """
    # Distinguish incomplete screening from uncertainty to prevent
    # unassessed publications from being included under Policy B.
    if assessment.evidence_match is None:
        raise ValueError("Relevance classification requires an evidence assessment")
    evidence = assessment.evidence_match.status
    if not assessment.confirmed_topic_ids or evidence == "No":
        return "Not relevant"
    # Policy B prioritises recall because titles and abstracts may
    # omit relevant findings. The Assessment Judge subsequently
    # evaluates whether the evidence supports the research question.
    constraints = criterion_alignment(match.status for match in assessment.constraint_matches)
    if evidence == "Yes" and constraints in ("All", None):
        return "Fully relevant"
    return "Partially relevant"
