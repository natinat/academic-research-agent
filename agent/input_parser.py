
#interpret user research requests into structured input for the research agent.
import os
from datetime import date
from typing import Optional

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from agent.api_usage import APIUsageTracker


class ResearchInput(BaseModel):
    research_question: str = Field(
        description="The user's research question, without publication filters."
    )
    min_citations: int = Field(
        default=0,
        ge=0,
        description="Minimum citation count. Defaults to 0."
    )
    year_from: Optional[int] = Field(
        default=None,
        description="Earliest publication year, inclusive."
    )
    year_to: Optional[int] = Field(
        default=None,
        description="Latest publication year, inclusive."
    )

    @model_validator(mode="after")
    def validate_years(self):
        current_year = date.today().year

        for year in (self.year_from, self.year_to):
            if year is not None and not 1800 <= year <= current_year:
                raise ValueError("Publication year is outside the supported range.")

        if (
            self.year_from is not None
            and self.year_to is not None
            and self.year_from > self.year_to
        ):
            raise ValueError("year_from cannot exceed year_to.")

        if not self.research_question.strip():
            raise ValueError("A research question is required.")

        return self


SYSTEM_PROMPT = """
You interpret user requests for an academic literature research agent.

Extract:
1. The research question.
2. Minimum citation count, if explicitly specified.
3. Publication year range, if explicitly specified.

Rules:
- Preserve the meaning of the research question.
- Remove publication-filter instructions from the research question.
- Do not invent filters.
- If no minimum citation count is specified, use 0.
- If no publication year restriction is specified, use null.
- "Since 2020" means year_from=2020, year_to=null.
- "Before 2020" means year_from=null, year_to=2019.
- "Between 2020 and 2025" means year_from=2020, year_to=2025.
- If the user requests the last N years, interpret the range
  relative to the current year supplied in the user message.
- Citation counts refer to citations received by publications,
  not the number of references in a paper.
- Do not add any restrictions based on your own judgement.
"""


def parse_research_input(
    user_request: str,
    model: str = "gpt-4o-mini",
    *,
    tracker: APIUsageTracker | None = None,
) -> ResearchInput:
    """Convert a natural-language research request into structured input."""

    if not user_request.strip():
        raise ValueError("Please provide a research question.")

    if tracker is not None:
        tracker.check_budget()
    options = {"max_retries": 0} if tracker is not None else {}
    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"), **options)

    response = client.beta.chat.completions.parse(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current year: {date.today().year}\n"
                    f"Research request:\n{user_request}"
                ),
            },
        ],
        response_format=ResearchInput,
        temperature=0,
    )

    if tracker is not None:
        tracker.record_openai_response(response)
    message = response.choices[0].message

    if message.refusal:
        raise ValueError(f"Request could not be interpreted: {message.refusal}")

    if message.parsed is None:
        raise ValueError("No structured research input was returned.")

    return message.parsed
