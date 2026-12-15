
# Centralised API usage tracking for the research agent

from dataclasses import dataclass


DEFAULT_OPENALEX_PAGE_SIZE = 10

# Preserve the standalone baseline's historical allowances.
BASELINE_OPENALEX_PAGE_SIZE = 20
BASELINE_MAX_TOKENS = 60_000


class BudgetExceededError(Exception):
    """Raised when the agent cannot make another API call."""
    pass


@dataclass
class UsageLimits:
    max_iterations: int = 3
    max_api_calls: int = 20
    max_tokens: int = 100_000


class APIUsageTracker:
    """Track API requests and actual OpenAI token consumption."""

    def __init__(self, execution_state: dict, limits: UsageLimits):
        self.execution = execution_state
        self.limits = limits

    def check_budget(self):
        """Check whether another API request is permitted."""

        if self.execution["api_calls"] >= self.limits.max_api_calls:
            raise BudgetExceededError("API call limit reached.")

        if self.execution["tokens_used"] >= self.limits.max_tokens:
            raise BudgetExceededError("Token limit reached.")

    def record_openalex_call(self):
        """Record one OpenAlex API request."""

        self.execution["api_calls"] += 1

    def record_openai_response(self, response):
        """Record one OpenAI request and its reported token usage."""

        self.execution["api_calls"] += 1

        # A failed request can consume a call without returning token usage.
        # Keep the call count independent of whether usage was reported.
        usage = getattr(response, "usage", None)

        if usage is not None:
            self.execution["tokens_used"] += (
                getattr(usage, "total_tokens", 0) or 0
            )

    def remaining_api_calls(self):
        return max(
            0,
            self.limits.max_api_calls - self.execution["api_calls"]
        )

    def remaining_tokens(self):
        return max(
            0,
            self.limits.max_tokens - self.execution["tokens_used"]
        )
