"""Offline smoke test for rendering a current retrieval-state snapshot."""

from agent.report_write import write_report
from agent.shared_state import ResearchState


def test_report_generation_from_retrieval_state_without_api():
    question = "How does remote work affect wellbeing?"
    state = ResearchState(research_question=question).model_dump(mode="json")

    report = write_report(state)

    assert report.startswith(f"# Preliminary Literature Exploration Report\n\n{question}\n")
    assert "Qualitative assessment unavailable (pending)." in report
    assert "| Publications screened | 0 |" in report
    assert "| Relevant publications | 0 |" in report
