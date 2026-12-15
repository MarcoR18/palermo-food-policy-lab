"""Hard spending cap for the optional API backends.

Before every request the guard adds the worst case of that request (all prompt tokens plus
the maximum number of output tokens the request may produce, thinking included) to what has
already been spent; if the sum would pass the cap, the request is not sent and
`BudgetExceeded` is raised. After the request the real cost from the reported token usage is
added. So the total can never pass the cap, whatever the model writes; the price is that a
run may stop before the last question (the report says so).

Prices are USD per million tokens, from https://platform.claude.com/docs/en/about-claude/pricing
(checked 2026-12-15). A model that is not in the table is priced at the most expensive
model in it, so an unexpected fallback model cannot break the cap.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# (input, output) USD per million tokens, standard API rates, prompts under 100k tokens
ANTHROPIC_PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5": (5.0, 25.0),
    "claude-opus-4-8": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
}
PRICES_CHECKED = "2026-12-15"


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class CostGuard:
    max_usd: float
    prices: dict[str, tuple[float, float]] = field(default_factory=dict)
    spent_usd: float = 0.0
    requests: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def price(self, model: str) -> tuple[float, float]:
        if model in self.prices:
            return self.prices[model]
        if not self.prices:
            raise BudgetExceeded(f"no price known for {model}: set prices in config/rag.yaml")
        return max(self.prices.values(), key=lambda p: p[1])  # unknown model: dearest

    def cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        pin, pout = self.price(model)
        return (input_tokens * pin + output_tokens * pout) / 1e6

    def check(self, model: str, input_tokens: int, max_output_tokens: int) -> None:
        worst = self.cost(model, input_tokens, max_output_tokens)
        if self.spent_usd + worst > self.max_usd:
            raise BudgetExceeded(
                f"next request could cost up to ${worst:.3f}; spent ${self.spent_usd:.3f} of "
                f"the ${self.max_usd:.2f} cap: stopped before sending it"
            )

    def add(self, model: str, input_tokens: int, output_tokens: int) -> float:
        c = self.cost(model, input_tokens, output_tokens)
        self.spent_usd += c
        self.requests += 1
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        return c

    def summary(self) -> dict:
        return {
            "cap_usd": self.max_usd,
            "spent_usd_estimated": round(self.spent_usd, 4),
            "requests": self.requests,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "prices_checked": PRICES_CHECKED,
        }
