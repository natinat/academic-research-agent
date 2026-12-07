"""Relevance rules shared by retrieval policy and saved-state validation."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.shared_state import CriterionMatches, RelevanceCategory


def classify_criterion_matches(assessment: CriterionMatches) -> RelevanceCategory:
    """
    Derive relevance classification from independent criterion assessments.
    The corresponding numerical score is assigned separately.

    | At least one topic returns Yes | Any constraint returns No | Required evidence status | Classification | Score |
    | --- | --- | --- | --- | --- |
    | Yes | No | Yes / Unknown | Directly relevant | 5 |
    | Yes | Yes | Yes / Unknown | Partially relevant | 4 |
    | Yes | No | No | Contextually relevant | 3 |
    | Yes | Yes | No | Marginally relevant | 2 |
    | No | Any | Any | Not relevant | 1 |

    """
    if assessment.evidence_match is None:
        raise ValueError("Relevance classification requires an evidence assessment")
    if not assessment.confirmed_topic_ids:
        return "Not relevant"
    statuses = {match.status for match in assessment.constraint_matches}
    constraints = "No" if "No" in statuses else "Unknown" if "Unknown" in statuses else "Yes"
    return {
        (False, False): "Directly relevant",
        (True, False): "Partially relevant",
        (False, True): "Contextually relevant",
        (True, True): "Marginally relevant",
    }[constraints == "No", assessment.evidence_match.status == "No"]

