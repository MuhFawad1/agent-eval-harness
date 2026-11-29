"""Token cost from a price table (USD per million tokens)."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from agent_eval.models import Usage


class Price(BaseModel):
    model_config = ConfigDict(extra="forbid")

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None


class PriceTable:
    def __init__(self, prices: dict[str, Price]) -> None:
        self._prices = prices

    @classmethod
    def load(cls, path: Path | None = None) -> PriceTable:
        text = (
            path.read_text()
            if path is not None
            else resources.files("agent_eval").joinpath("pricing.yaml").read_text()
        )
        raw = yaml.safe_load(text) or {}
        return cls({model: Price.model_validate(price) for model, price in raw.items()})

    def lookup(self, model: str) -> Price | None:
        """Exact id first, then without platform decoration: a Bedrock prefix
        ("anthropic." / "us.anthropic.") or a Vertex "@" version suffix."""
        if model in self._prices:
            return self._prices[model]
        bare = model.split("@", 1)[0].split("anthropic.", 1)[-1]
        return self._prices.get(bare)

    def cost(self, model: str, usage: Usage) -> float | None:
        price = self.lookup(model)
        if price is None:
            return None
        cache_read = price.cache_read if price.cache_read is not None else price.input
        cache_write = price.cache_write if price.cache_write is not None else price.input
        return (
            usage.input_tokens * price.input
            + usage.output_tokens * price.output
            + usage.cache_read_input_tokens * cache_read
            + usage.cache_creation_input_tokens * cache_write
        ) / 1_000_000
