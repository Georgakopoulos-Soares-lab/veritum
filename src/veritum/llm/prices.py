"""LLM price tables (configs/llm_prices.yaml) and cost arithmetic.

The Claude API table is the file's top level; the Gemini API table is its `gemini`
section, turned into a PriceTable of the same shape for a run date (`gemini_price_table`), so the
request log and cost limit price both providers with the same code.

Costs are computed from the token counts in a response's `usage`, never estimated by an agent.
A model missing from the table is an error: prices are never guessed.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

REPO_ROOT = Path(__file__).resolve().parents[3]
PRICES_PATH = REPO_ROOT / "configs" / "llm_prices.yaml"
MTOK = 1_000_000


class PriceError(ValueError):
    """The price table is invalid or does not cover a model."""


class Rates(BaseModel):
    """USD per million tokens for one model (or one prompt-length tier of it)."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0)
    cache_write_5m: float = Field(ge=0)
    cache_write_1h: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    output: float = Field(ge=0)
    batch_input: float = Field(ge=0)
    batch_output: float = Field(ge=0)

    @property
    def max_input(self) -> float:
        """Highest price an input token can be billed at (as a 1-hour cache write, usually)."""
        return max(self.input, self.cache_write_5m, self.cache_write_1h, self.cache_read)


class LongContextRates(Rates):
    threshold_tokens: int = Field(gt=0)


class ModelPrices(Rates):
    name: str
    aliases: list[str] = Field(default_factory=list)
    long_context: LongContextRates | None = None

    def rates_for(self, prompt_tokens: int) -> Rates:
        """The rates a request with this many prompt tokens (input + cache) is billed at."""
        lc = self.long_context
        if lc is not None and prompt_tokens > lc.threshold_tokens:
            return lc
        return self


class GeminiRates(BaseModel):
    """One dated price entry of a Gemini model (USD per MTok, paid tier)."""

    model_config = ConfigDict(extra="forbid")

    effective_from: dt.date | None = None
    input: float = Field(ge=0)
    cache_read: float = Field(ge=0)
    output: float = Field(ge=0)
    batch_input: float = Field(ge=0)
    batch_output: float = Field(ge=0)

    def as_rates(self) -> Rates:
        """Rates in the Claude table's shape: Gemini has no cache-write charge, so a cache
        write is priced as plain input (the highest input-side price is `input`)."""
        return Rates(
            input=self.input,
            cache_write_5m=self.input,
            cache_write_1h=self.input,
            cache_read=self.cache_read,
            output=self.output,
            batch_input=self.batch_input,
            batch_output=self.batch_output,
        )


class GeminiModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    aliases: list[str] = Field(default_factory=list)
    prices: list[GeminiRates] = Field(min_length=1)

    @model_validator(mode="after")
    def _dated(self) -> GeminiModel:
        dates = [p.effective_from for p in self.prices]
        if any(d is None for d in dates[1:]):
            raise ValueError(f"{self.name}: only the first price entry may have no date")
        known = [d for d in dates if d is not None]
        if known != sorted(set(known)):
            raise ValueError(f"{self.name}: price dates must be strictly increasing")
        return self

    def rates_on(self, day: dt.date) -> GeminiRates:
        """The entry in effect on `day`."""
        found = None
        for p in self.prices:
            if p.effective_from is None or p.effective_from <= day:
                found = p
        if found is None:
            raise PriceError(f"{self.name}: no price in effect on {day}")
        return found


class GeminiPriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_url: str
    checked_on: dt.date
    currency: str
    unit: str
    batch_discount: float = Field(gt=0, lt=1)
    models: dict[str, GeminiModel]

    @model_validator(mode="after")
    def _check(self) -> GeminiPriceTable:
        if self.currency != "USD" or self.unit != "per_million_tokens":
            raise ValueError("gemini prices must be USD per million tokens")
        if not self.source_url.startswith("https://"):
            raise ValueError("gemini source_url must be an https URL")
        keep = 1 - self.batch_discount
        for model_id, m in self.models.items():
            for p in m.prices:
                for base, batch in ((p.input, p.batch_input), (p.output, p.batch_output)):
                    if not math.isclose(base * keep, batch, rel_tol=1e-9, abs_tol=1e-12):
                        raise ValueError(f"{model_id}: batch price {batch} is not {keep} x {base}")
        return self


class PriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source_url: str
    checked_on: dt.date
    currency: str
    unit: str
    batch_discount: float = Field(gt=0, lt=1)
    data_residency_multiplier: float = Field(ge=1)
    token_counting_free: bool
    models: dict[str, ModelPrices]
    gemini: GeminiPriceTable | None = None

    @model_validator(mode="after")
    def _check(self) -> PriceTable:
        if self.currency != "USD" or self.unit != "per_million_tokens":
            raise ValueError("prices must be USD per million tokens")
        if not self.source_url.startswith("https://"):
            raise ValueError("source_url must be an https URL")
        seen: set[str] = set()
        keep = 1 - self.batch_discount
        for model_id, prices in self.models.items():
            for name in (model_id, *prices.aliases):
                if name in seen:
                    raise ValueError(f"model id {name} listed twice")
                seen.add(name)
            tiers: list[Rates] = [prices]
            if prices.long_context is not None:
                tiers.append(prices.long_context)
            for tier in tiers:  # the batch table must agree with the stated discount
                for base, batch in (
                    (tier.input, tier.batch_input),
                    (tier.output, tier.batch_output),
                ):
                    if not math.isclose(base * keep, batch, rel_tol=1e-9, abs_tol=1e-12):
                        raise ValueError(f"{model_id}: batch price {batch} is not {keep} x {base}")
        return self

    def lookup(self, model: str) -> tuple[str, ModelPrices]:
        """(canonical model id, prices) for a model id or alias; PriceError if not listed."""
        if model in self.models:
            return model, self.models[model]
        for model_id, prices in self.models.items():
            if model in prices.aliases:
                return model_id, prices
        raise PriceError(
            f"no price for model {model!r} in the price table (checked {self.checked_on}); "
            "add it from the official pricing page before using it"
        )


def gemini_price_table(table: PriceTable, on: dt.date) -> PriceTable:
    """The `gemini` section as a PriceTable of the prices in effect on `on` (UTC run date):
    no data-residency surcharge, no long-context tiers. `token_counting_free` is False because
    the Gemini docs read on 2026-11-19 do not say whether countTokens is billed (it is
    informational only; reservations never assume a free count)."""
    g = table.gemini
    if g is None:
        raise PriceError("the price table has no gemini section")
    models = {
        model_id: ModelPrices(
            name=m.name, aliases=list(m.aliases), **m.rates_on(on).as_rates().model_dump()
        )
        for model_id, m in g.models.items()
    }
    return PriceTable(
        source_url=g.source_url,
        checked_on=g.checked_on,
        currency=g.currency,
        unit=g.unit,
        batch_discount=g.batch_discount,
        data_residency_multiplier=1.0,
        token_counting_free=False,
        models=models,
    )


def load_prices(path: Path = PRICES_PATH) -> PriceTable:
    data: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    try:
        return PriceTable.model_validate(data)
    except ValueError as exc:
        raise PriceError(f"{path}: {exc}") from exc


@dataclass(frozen=True)
class TokenUsage:
    """Token counts from a response's `usage` (cache writes split by TTL)."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_5m_tokens: int = 0
    cache_write_1h_tokens: int = 0
    cache_read_tokens: int = 0
    inference_geo: str | None = None

    @property
    def prompt_tokens(self) -> int:
        """All input tokens of the request, as the long-context tier counts them."""
        return (
            self.input_tokens
            + self.cache_write_5m_tokens
            + self.cache_write_1h_tokens
            + self.cache_read_tokens
        )

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens

    @classmethod
    def from_usage(cls, usage: Any) -> TokenUsage:
        """From an SDK `Usage` object or a dict of the same fields.

        When the response gives only `cache_creation_input_tokens` (no TTL breakdown), the writes
        are counted as 5-minute writes, the API's default TTL.
        """
        creation = _field(usage, "cache_creation")
        if creation is not None:
            w5 = int(_field(creation, "ephemeral_5m_input_tokens") or 0)
            w1 = int(_field(creation, "ephemeral_1h_input_tokens") or 0)
        else:
            w5 = int(_field(usage, "cache_creation_input_tokens") or 0)
            w1 = 0
        geo = _field(usage, "inference_geo")
        return cls(
            input_tokens=int(_field(usage, "input_tokens") or 0),
            output_tokens=int(_field(usage, "output_tokens") or 0),
            cache_write_5m_tokens=w5,
            cache_write_1h_tokens=w1,
            cache_read_tokens=int(_field(usage, "cache_read_input_tokens") or 0),
            inference_geo=str(geo) if geo is not None else None,
        )


def _field(obj: Any, key: str) -> Any:
    """A field of an SDK model or a dict."""
    if isinstance(obj, dict):
        return obj.get(key)
    return getattr(obj, key, None)


def geo_multiplier(table: PriceTable, inference_geo: str | None) -> float:
    """1.1 for US-only inference; 1 for global routing (the default) or no geo reported."""
    if inference_geo in (None, "", "global", "not_available"):
        return 1.0
    return table.data_residency_multiplier


def batch_factor(table: PriceTable, batch: bool) -> float:
    return 1 - table.batch_discount if batch else 1.0


def cost_usd(table: PriceTable, model: str, usage: TokenUsage, *, batch: bool = False) -> float:
    """Actual cost of one request from its usage."""
    _, prices = table.lookup(model)
    r = prices.rates_for(usage.prompt_tokens)
    per_mtok = (
        usage.input_tokens * r.input
        + usage.cache_write_5m_tokens * r.cache_write_5m
        + usage.cache_write_1h_tokens * r.cache_write_1h
        + usage.cache_read_tokens * r.cache_read
        + usage.output_tokens * r.output
    )
    return per_mtok / MTOK * batch_factor(table, batch) * geo_multiplier(table, usage.inference_geo)


def aggregate_cost_usd(
    table: PriceTable, model: str, usage: TokenUsage, *, batch: bool = False
) -> float:
    """Cost of a run's summed usage over many requests, each below the long-context threshold.
    `cost_usd` on a sum would apply the long-context tier whenever the run's total
    passes the threshold, though the tier is per request (Claude Haiku 5.5: 5x above 100,000
    prompt tokens)."""
    _, prices = table.lookup(model)
    r = prices.rates_for(0)
    per_mtok = (
        usage.input_tokens * r.input
        + usage.cache_write_5m_tokens * r.cache_write_5m
        + usage.cache_write_1h_tokens * r.cache_write_1h
        + usage.cache_read_tokens * r.cache_read
        + usage.output_tokens * r.output
    )
    return per_mtok / MTOK * batch_factor(table, batch) * geo_multiplier(table, usage.inference_geo)


def upper_bound_usd(
    table: PriceTable,
    model: str,
    input_tokens: int,
    max_tokens: int,
    *,
    batch: bool = False,
    inference_geo: str | None = None,
) -> float:
    """Most a request can cost: every input token at the highest input-side price (a 1-hour
    cache write), `max_tokens` output tokens, and the long-context tier when the prompt is over
    its threshold."""
    _, prices = table.lookup(model)
    r = prices.rates_for(input_tokens)
    per_mtok = input_tokens * r.max_input + max_tokens * r.output
    return per_mtok / MTOK * batch_factor(table, batch) * geo_multiplier(table, inference_geo)
