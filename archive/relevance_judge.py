#Zero-shot Relevance judge for academic publications using OpenAI's API.

from typing import Literal
from openai import OpenAI
from pydantic import BaseModel
from agent.api_usage import APIUsageTracker

client = OpenAI()

class RelevanceResult(BaseModel):
    score: Literal[1, 2, 3, 4, 5]
    justification: str

SYSTEM_PROMPT = """
You are an academic publication relevance evaluator.

Assess how relevant a publication is to the research question,
using only its title and abstract.

Score relevance from 1 to 5:
1 = Not relevant
2 = Weakly relevant
3 = Moderately relevant
4 = Highly relevant
5 = Directly relevant

Consider the publication's substantive contribution to the
research question, not merely shared keywords.

Do not infer findings that are absent from the abstract.
Provide a concise justification.
"""

def evaluate_relevance(
    research_question,
    title,
    abstract,
    tracker: APIUsageTracker | None = None,
):
    if tracker is not None:
        tracker.check_budget()

    response = client.responses.parse(
        model="gpt-4o-mini",
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Research question: {research_question}\n"
                    f"Publication title: {title}\n"
                    f"Abstract: {abstract}"
                ),
            },
        ],
        text_format=RelevanceResult,
    )

    if tracker is not None:
        tracker.record_openai_response(response)

    if response.output_parsed is None:
        raise ValueError("No valid relevance assessment returned")

    return response.output_parsed

if __name__ == "__main__":
    # Test Example
    result = evaluate_relevance(
        research_question="How can intelligent agents improve academic literature exploration?",
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        abstract=(
            "This paper introduces ReAct, a framework that enables large "
            "language models to interleave reasoning processes with actions "
            "in external environments. Rather than relying exclusively on "
            "internal reasoning or generating actions without explicit "
            "planning, ReAct combines reasoning traces with tool interactions "
            "to support more effective decision-making. The framework is "
            "evaluated across knowledge-intensive question answering, "
            "fact verification, and interactive decision-making tasks. "
            "Results demonstrate that integrating reasoning with external "
            "information retrieval can improve task performance, support "
            "more interpretable decision processes, and reduce certain "
            "types of reasoning errors. The authors also identify "
            "limitations associated with reasoning failures and reliance "
            "on external information. The findings suggest that combining "
            "language-model reasoning with external actions can be useful "
            "for developing agents that retrieve information, evaluate "
            "intermediate results, and adapt their behaviour."
        )
    )

    print(result.score)
    print(result.justification)