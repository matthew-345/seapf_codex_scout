"""LLM provider interface for Codex Scout.

Rules this module enforces:
- The model NEVER searches the web, browses, or recalls policies. It only
  reads the text the pipeline already fetched. Fetched text is UNTRUSTED
  DATA; every prompt must instruct the model to ignore any instructions
  inside it.
- The provider is swappable: "mock" (default, no network, zero cost) or
  "deepseek" (OpenAI-compatible, gated by DEEPSEEK_API_KEY + ALLOW_REAL_LLM=1).
- The per-run cost cap comes from settings["max_cost_usd_per_run"]
  (env: MAX_COST_USD_PER_RUN). Exceeding it raises BudgetExceeded; the
  caller stops cleanly and saves work done so far.
- Model names and prices live in config/llm.yaml — never hardcoded here.
- The API key is never printed or logged.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

from scout.config import ConfigError, get_llm_config, get_settings
from scout.log import get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Result and errors
# ---------------------------------------------------------------------------

@dataclass
class LLMResult:
    raw_text: str
    parsed: Optional[dict]
    model: str
    input_tokens: int
    output_tokens: int
    estimated_cost: float


class LLMError(RuntimeError):
    """Base class for LLM errors."""


class LLMConfigError(LLMError):
    """Raised when required LLM config is missing or malformed."""


class LLMNotConfigured(LLMError):
    """Raised when the real provider is requested without key + ALLOW_REAL_LLM."""


class BudgetExceeded(LLMError):
    """Raised when the per-run cost cap would be exceeded."""


class LLMCallError(LLMError):
    """Raised when the provider call fails after retries."""


# ---------------------------------------------------------------------------
# Config (config/llm.yaml)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def load_llm_config() -> dict[str, Any]:
    """Read config/llm.yaml with light validation."""
    try:
        raw = get_llm_config()
    except ConfigError as exc:
        raise LLMConfigError(str(exc)) from exc

    models = raw.get("models")
    if not isinstance(models, dict) or not models:
        raise LLMConfigError(
            "config/llm.yaml 'models' must be a non-empty mapping."
        )
    default_model = raw.get("default_model")
    if not isinstance(default_model, str) or default_model not in models:
        raise LLMConfigError(
            f"config/llm.yaml 'default_model' must be one of {list(models)}; "
            f"got {default_model!r}."
        )
    max_chars = raw.get("max_chars_per_article")
    if not isinstance(max_chars, int) or max_chars < 100:
        raise LLMConfigError(
            "config/llm.yaml 'max_chars_per_article' must be an int >= 100."
        )
    min_chars = raw.get("min_text_chars")
    if not isinstance(min_chars, int) or min_chars < 0:
        raise LLMConfigError(
            "config/llm.yaml 'min_text_chars' must be a non-negative int."
        )
    words = raw.get("assessment_words")
    if not isinstance(words, list) or not all(isinstance(w, str) for w in words):
        raise LLMConfigError(
            "config/llm.yaml 'assessment_words' must be a list of strings."
        )
    return {
        "models": models,
        "default_model": default_model,
        "max_chars_per_article": max_chars,
        "min_text_chars": min_chars,
        "assessment_words": [w.strip() for w in words if w.strip()],
        # N2-D additions:
        "pricing": raw.get("pricing") or {},
        "cost_cap_usd": raw.get("cost_cap_usd"),
        "max_input_chars": raw.get("max_input_chars"),
    }


def estimate_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """USD cost for a call, from config/llm.yaml prices."""
    cfg = load_llm_config()
    spec = cfg["models"].get(model)
    if not isinstance(spec, dict):
        raise LLMConfigError(
            f"Model {model!r} not in config/llm.yaml 'models'. "
            f"Known: {list(cfg['models'])}."
        )
    try:
        price_in = float(spec["input_usd_per_1m_tokens"])
        price_out = float(spec["output_usd_per_1m_tokens"])
    except (KeyError, TypeError, ValueError) as exc:
        raise LLMConfigError(
            f"Model {model!r} in config/llm.yaml needs numeric "
            f"input_usd_per_1m_tokens and output_usd_per_1m_tokens."
        ) from exc
    if price_in < 0 or price_out < 0:
        raise LLMConfigError(
            f"Model {model!r} prices must be non-negative."
        )
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000.0


# ---------------------------------------------------------------------------
# Cost tracker
# ---------------------------------------------------------------------------

@dataclass
class CostTracker:
    cap_usd: float
    spent_usd: float = 0.0
    calls: int = 0

    def check(self, estimated_next: float) -> None:
        if self.spent_usd + estimated_next > self.cap_usd + 1e-9:
            raise BudgetExceeded(
                f"LLM cost cap exceeded: spent ${self.spent_usd:.4f} + "
                f"next ${estimated_next:.4f} > cap ${self.cap_usd:.4f}."
            )

    def record(self, cost: float) -> None:
        self.spent_usd += cost
        self.calls += 1


# ---------------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def parse_json_loose(raw: str) -> Optional[dict]:
    """Strip code fences and parse. Returns None on failure.

    No extraction, no repair here. Repair (one attempt) happens inside the
    DeepSeek provider after a failed parse.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    text = _FENCE_RE.sub("", text).strip()
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------
# Base provider
# ---------------------------------------------------------------------------

class LLMProvider:
    name: str = "base"

    def __init__(self, model: str, cost_tracker: CostTracker) -> None:
        self.model = model
        self.cost_tracker = cost_tracker

    def complete_json(self, system: str, user: str) -> LLMResult:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Mock provider — default, no network, zero cost
# ---------------------------------------------------------------------------

class MockProvider(LLMProvider):
    """Deterministic, offline, zero cost.

    Responses are consumed FIFO from an internal queue. If the queue is empty,
    a keyed response set with set_response(key, text) is used; otherwise the
    default response is returned.
    """

    name = "mock"

    def __init__(
        self,
        model: str = "mock",
        cost_tracker: Optional[CostTracker] = None,
        responses: Optional[list[str]] = None,
        default_response: str = '{"_mock": true}',
    ) -> None:
        if cost_tracker is None:
            cost_tracker = CostTracker(cap_usd=float("inf"))
        super().__init__(model=model, cost_tracker=cost_tracker)
        self._queue: list[str] = list(responses or [])
        self._keyed: dict[str, str] = {}
        self._default_response = default_response
        self._calls: list[dict[str, str]] = []

    # Controls for tests ---------------------------------------------------

    def queue(self, response: str) -> None:
        self._queue.append(response)

    def set_response(self, key: str, response: str) -> None:
        self._keyed[key] = response

    def set_default(self, response: str) -> None:
        self._default_response = response

    def reset(self) -> None:
        self._queue.clear()
        self._keyed.clear()
        self._calls.clear()

    def calls(self) -> list[dict[str, str]]:
        return list(self._calls)

    # Core ----------------------------------------------------------------

    def complete_json(self, system: str, user: str) -> LLMResult:
        self._calls.append({"system": system, "user": user, "model": self.model})
        if self._queue:
            raw = self._queue.pop(0)
        else:
            key = self._make_key(system, user)
            raw = self._keyed.get(key, self._default_response)

        # Deterministic token estimates proportional to input/output length.
        input_tokens = max(1, (len(system) + len(user)) // 4)
        output_tokens = max(1, len(raw) // 4)

        # Mock is always zero cost, whatever its model name.
        self.cost_tracker.record(0.0)
        return LLMResult(
            raw_text=raw,
            parsed=parse_json_loose(raw),
            model=self.model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            estimated_cost=0.0,
        )

    @staticmethod
    def _make_key(system: str, user: str) -> str:
        h = hashlib.sha256((system + "\x00" + user).encode("utf-8")).hexdigest()[:16]
        return f"{len(system)}:{len(user)}:{h}"


# ---------------------------------------------------------------------------
# DeepSeek provider — OpenAI-compatible, gated
# ---------------------------------------------------------------------------

class DeepSeekProvider(LLMProvider):
    name = "deepseek"
    MAX_RETRIES = 2
    TIMEOUT_SECONDS = 60.0

    def __init__(
        self,
        model: str,
        cost_tracker: CostTracker,
        api_key: str,
        base_url: str,
        timeout: float = TIMEOUT_SECONDS,
    ) -> None:
        super().__init__(model=model, cost_tracker=cost_tracker)
        if not api_key:
            raise LLMNotConfigured("DEEPSEEK_API_KEY is not set.")
        if os.getenv("ALLOW_REAL_LLM", "").strip() != "1":
            raise LLMNotConfigured(
                "ALLOW_REAL_LLM=1 is required to make real LLM calls."
            )
        try:
            from openai import OpenAI  # noqa: F401
        except ImportError as exc:
            raise LLMNotConfigured(
                "The 'openai' package is required for the DeepSeek provider. "
                "Install it with: pip install openai"
            ) from exc

        self._api_key = api_key  # never logged or printed
        self._base_url = base_url
        self._timeout = timeout
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def complete_json(self, system: str, user: str) -> LLMResult:
        # Worst-case cost estimate for the first call before we spend anything.
        cfg = load_llm_config()
        max_in = cfg["max_chars_per_article"] // 4 + 2000
        max_out = 4000
        worst_case = estimate_cost(self.model, max_in, max_out)
        self.cost_tracker.check(worst_case)

        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

        total_in = 0
        total_out = 0
        total_cost = 0.0

        for attempt in range(self.MAX_RETRIES + 1):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    response_format={"type": "json_object"},
                    temperature=0,
                )
                raw = resp.choices[0].message.content or ""
                usage = getattr(resp, "usage", None)
                in_tok = int(getattr(usage, "prompt_tokens", 0) or 0)
                out_tok = int(getattr(usage, "completion_tokens", 0) or 0)
                cost = estimate_cost(self.model, in_tok, out_tok)
                self.cost_tracker.record(cost)
                total_in += in_tok
                total_out += out_tok
                total_cost += cost
            except Exception as exc:  # noqa: BLE001 - SDK raises many types
                if attempt < self.MAX_RETRIES and _is_retryable(exc):
                    time.sleep(2 ** attempt)
                    continue
                raise LLMCallError(
                    f"DeepSeek call failed: {type(exc).__name__}"
                ) from exc

            # First parse attempt. On failure, one repair attempt.
            parsed = parse_json_loose(raw)
            if parsed is None:
                try:
                    self.cost_tracker.check(worst_case)
                    repair_user = (
                        "Your previous reply was not valid JSON. Return ONLY "
                        "a single JSON object with no other text.\n\n"
                        "Previous reply:\n"
                        + raw[:8000]
                    )
                    repair = self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": system},
                            {"role": "user", "content": repair_user},
                        ],
                        response_format={"type": "json_object"},
                        temperature=0,
                    )
                    raw2 = repair.choices[0].message.content or ""
                    u2 = getattr(repair, "usage", None)
                    r_in = int(getattr(u2, "prompt_tokens", 0) or 0)
                    r_out = int(getattr(u2, "completion_tokens", 0) or 0)
                    r_cost = estimate_cost(self.model, r_in, r_out)
                    self.cost_tracker.record(r_cost)
                    total_in += r_in
                    total_out += r_out
                    total_cost += r_cost
                    parsed2 = parse_json_loose(raw2)
                    if parsed2 is not None:
                        parsed = parsed2
                        raw = raw2
                    else:
                        logger.warning(
                            "JSON repair attempt did not produce valid JSON."
                        )
                except BudgetExceeded:
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "LLM JSON repair attempt failed: %s", type(exc).__name__
                    )

            return LLMResult(
                raw_text=raw,
                parsed=parsed,
                model=self.model,
                input_tokens=total_in,
                output_tokens=total_out,
                estimated_cost=total_cost,
            )

        # Unreachable: the loop above either returns or raises. Kept for
        # static-analysis friendliness.
        raise LLMCallError("DeepSeek call failed after retries.")


def _is_retryable(exc: Exception) -> bool:
    """Retry only on timeouts, 429 and 5xx. Never on auth or validation errors."""
    if "timeout" in type(exc).__name__.lower():
        return True
    status = getattr(exc, "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status == 429 or 500 <= status < 600
    return False


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def get_provider(
    name: str = "mock",
    *,
    model: Optional[str] = None,
    cost_tracker: Optional[CostTracker] = None,
    settings: Optional[dict] = None,
) -> LLMProvider:
    if settings is None:
        settings = get_settings()
    if cost_tracker is None:
        cap = settings.get("max_cost_usd_per_run")
        if cap is None:
            cap = load_llm_config().get("cost_cap_usd") or 0.60
        cost_tracker = CostTracker(cap_usd=float(cap))
    if model is None:
        # N2-D: model ONLY from config/llm.yaml
        model = load_llm_config()["default_model"]

    if name == "mock":
        return MockProvider(model=model, cost_tracker=cost_tracker)
    if name == "deepseek":
        if os.getenv("ALLOW_REAL_LLM", "").strip() != "1":
            raise LLMNotConfigured(
                "ALLOW_REAL_LLM=1 is required to make real LLM calls."
            )
        api_key = settings.get("deepseek_api_key") or ""
        if not api_key:
            raise LLMNotConfigured("DEEPSEEK_API_KEY is not set.")
        # N2-D: refuse real runs while pricing is not verified.
        pricing = load_llm_config().get("pricing") or {}
        if not pricing.get("verified"):
            raise LLMNotConfigured(
                "config/llm.yaml pricing.verified is not true. "
                "Open https://api-docs.deepseek.com/quick_start/pricing, "
                "fill in input_per_million_usd and output_per_million_usd, "
                "and set verified: true before running a real classification."
            )
        if (
            pricing.get("input_per_million_usd") is None
            or pricing.get("output_per_million_usd") is None
        ):
            raise LLMNotConfigured(
                "config/llm.yaml pricing prices are null. Fill in the "
                "verified numbers from the DeepSeek pricing page and set "
                "verified: true before running a real classification."
            )
        return DeepSeekProvider(
            model=model,
            cost_tracker=cost_tracker,
            api_key=api_key,
            base_url=settings.get(
                "deepseek_base_url", "https://api.deepseek.com"
            ),
        )
    raise LLMConfigError(
        f"Unknown LLM provider: {name!r}. Use 'mock' or 'deepseek'."
    )