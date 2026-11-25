"""Loads .env and YAML configuration files for Codex Scout.

The brief requires that vocabularies, rubrics, validation rules, prefilter
words and column lists live in YAML files in config/ and are read at runtime.
Nothing here hardcodes vocabulary values.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "config"

REQUIRED_COLUMNS: list[str] = [
    "Event ID",
    "Date Added",
    "Policy Title",
    "Short Title",
    "Country",
    "Region",
    "Organization",
    "Editorial Pillar",
    "Domain",
    "Instrument Type",
    "Affected Sectors",
    "Adoption Date",
    "Implementation Date",
    "Executive Summary",
    "Keywords",
    "Official Source URL",
]

REQUIRED_VOCAB_KEYS: tuple[str, ...] = (
    "countries",
    "regions",
    "pillars",
    "domains",
    "instrument_types",
    "affected_sectors",
)

KNOWN_PROMPTS: frozenset[str] = frozenset({"pass1_v1", "pass2_v1","pass1_v2", "pass2_v2", "pass1_v3"})

class ConfigError(RuntimeError):
    """Raised when a config file is missing, unreadable, or malformed."""


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(
            f"Missing config file: {path}. "
            f"Please create it before running Codex Scout."
        )
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigError(f"Could not parse {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path} must contain a YAML mapping at the top level, "
            f"but got {type(data).__name__}."
        )
    return data


@lru_cache(maxsize=1)
def _ensure_env_loaded() -> bool:
    env_path = REPO_ROOT / ".env"
    if env_path.exists():
        load_dotenv(env_path)
    return True


def _validate_schema(schema: dict[str, Any]) -> None:
    columns = schema.get("columns")
    if not isinstance(columns, list):
        raise ConfigError(
            "config/schema.yaml must have a 'columns' list with the 16 export "
            "columns in the order specified by the brief."
        )
    if columns != REQUIRED_COLUMNS:
        raise ConfigError(
            "config/schema.yaml columns do not match the required 16-column "
            f"order. Found: {columns}"
        )
    vocab = schema.get("vocabularies")
    if not isinstance(vocab, dict):
        raise ConfigError("config/schema.yaml must have a 'vocabularies' mapping.")
    for key in REQUIRED_VOCAB_KEYS:
        if key not in vocab:
            raise ConfigError(
                f"config/schema.yaml vocabularies is missing the key '{key}'."
            )
        if not isinstance(vocab[key], list):
            raise ConfigError(
                f"config/schema.yaml vocabularies['{key}'] must be a list."
            )
    if "criteria" not in schema:
        raise ConfigError("config/schema.yaml is missing the 'criteria' list.")
    if not isinstance(schema["criteria"], list):
        raise ConfigError("config/schema.yaml 'criteria' must be a list.")
    if "temporal_scope" not in schema:
        raise ConfigError("config/schema.yaml is missing 'temporal_scope'.")
    if not isinstance(schema["temporal_scope"], str):
        raise ConfigError("config/schema.yaml 'temporal_scope' must be a string.")


def get_schema() -> dict[str, Any]:
    """Return parsed config/schema.yaml with light validation."""
    schema = _load_yaml(CONFIG_DIR / "schema.yaml")
    _validate_schema(schema)
    return schema


def get_rubrics() -> dict[str, Any]:
    """Return parsed config/rubrics.yaml."""
    return _load_yaml(CONFIG_DIR / "rubrics.yaml")


def get_validation() -> dict[str, Any]:
    """Return parsed config/validation.yaml."""
    return _load_yaml(CONFIG_DIR / "validation.yaml")


def get_policy_words() -> dict[str, Any]:
    """Return parsed config/policy_words.yaml."""
    return _load_yaml(CONFIG_DIR / "policy_words.yaml")


def get_llm_config() -> dict[str, Any]:
    """Return parsed config/llm.yaml."""
    return _load_yaml(CONFIG_DIR / "llm.yaml")


def get_prompts(name: str) -> dict[str, Any]:
    """Return parsed config/prompts/<name>.yaml with light validation.

    Supported names: see KNOWN_PROMPTS. Each file must have 'version',
    'system' and 'user' as strings. Placeholders are substituted later by
    the caller (classify.py / extract.py); they are NOT expanded here.
    """
    if name not in KNOWN_PROMPTS:
        raise ConfigError(
            f"Unknown prompt name {name!r}. Known: {sorted(KNOWN_PROMPTS)}."
        )
    path = CONFIG_DIR / "prompts" / f"{name}.yaml"
    data = _load_yaml(path)
    for key in ("version", "system", "user"):
        if key not in data:
            raise ConfigError(
                f"config/prompts/{name}.yaml is missing the key '{key}'."
            )
        if not isinstance(data[key], str):
            raise ConfigError(
                f"config/prompts/{name}.yaml key '{key}' must be a string, "
                f"but got {type(data[key]).__name__}."
            )
    return data


def _require_mapping(
    container: dict[str, Any], key: str, source: str
) -> dict[str, Any]:
    """Return container[key] as a mapping, raising ConfigError otherwise."""
    value = container.get(key)
    if value is None:
        raise ConfigError(f"{source} is missing the key '{key}'.")
    if not isinstance(value, dict):
        raise ConfigError(
            f"{source} key '{key}' must be a mapping, "
            f"but got {type(value).__name__}."
        )
    return value


def _require_int(container: dict[str, Any], key: str, source: str) -> int:
    """Return container[key] as an int, raising ConfigError otherwise."""
    if key not in container:
        raise ConfigError(f"{source} is missing the key '{key}'.")
    value = container[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(
            f"{source} key '{key}' must be an integer, "
            f"but got {type(value).__name__}."
        )
    return value


def _require_bool(container: dict[str, Any], key: str, source: str) -> bool:
    """Return container[key] as a bool, raising ConfigError otherwise."""
    if key not in container:
        raise ConfigError(f"{source} is missing the key '{key}'.")
    value = container[key]
    if not isinstance(value, bool):
        raise ConfigError(
            f"{source} key '{key}' must be a boolean, "
            f"but got {type(value).__name__}."
        )
    return value


def _require_string_list(
    container: dict[str, Any], key: str, source: str
) -> list[str]:
    """Return container[key] as a list of non-empty strings."""
    if key not in container:
        raise ConfigError(f"{source} is missing the key '{key}'.")
    value = container[key]
    if not isinstance(value, list):
        raise ConfigError(
            f"{source} key '{key}' must be a list, "
            f"but got {type(value).__name__}."
        )
    cleaned: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ConfigError(
                f"{source} key '{key}' must contain only strings; "
                f"got {type(item).__name__}."
            )
        stripped = item.strip()
        if stripped:
            cleaned.append(stripped)
    return cleaned


def get_prefilter_config() -> dict[str, Any]:
    """Return parsed config/prefilter.yaml with light validation.

    The returned dict has these keys, all validated:

        {
            "untrustworthy_date": {
                "min_candidates": int,
                "same_date_pct": int,
            },
            "gazette_type_keywords": [str, ...],
            "per_source_cap": int,
            "url_skip_patterns": [str, ...],
            "page_change_first_run_baseline_only": bool,
        }

    Anything missing, of the wrong type, or malformed raises ConfigError.
    """
    source = "config/prefilter.yaml"
    raw = _load_yaml(CONFIG_DIR / "prefilter.yaml")

    untrustworthy = _require_mapping(raw, "untrustworthy_date", source)
    min_candidates = _require_int(untrustworthy, "min_candidates", source)
    same_date_pct = _require_int(untrustworthy, "same_date_pct", source)
    if same_date_pct < 0 or same_date_pct > 100:
        raise ConfigError(
            f"{source} untrustworthy_date.same_date_pct must be between 0 "
            f"and 100, got {same_date_pct}."
        )
    if min_candidates < 1:
        raise ConfigError(
            f"{source} untrustworthy_date.min_candidates must be >= 1, "
            f"got {min_candidates}."
        )

    gazette_keywords = _require_string_list(
        raw, "gazette_type_keywords", source
    )
    if not gazette_keywords:
        raise ConfigError(
            f"{source} gazette_type_keywords must be a non-empty list. "
            f"An empty list would drop every undated candidate."
        )

    per_source_cap = _require_int(raw, "per_source_cap", source)
    if per_source_cap < 1:
        raise ConfigError(
            f"{source} per_source_cap must be >= 1, got {per_source_cap}."
        )

    url_skip_patterns = _require_string_list(
        raw, "url_skip_patterns", source
    )

    baseline_only = _require_bool(
        raw, "page_change_first_run_baseline_only", source
    )

    return {
        "untrustworthy_date": {
            "min_candidates": min_candidates,
            "same_date_pct": same_date_pct,
        },
        "gazette_type_keywords": gazette_keywords,
        "per_source_cap": per_source_cap,
        "url_skip_patterns": url_skip_patterns,
        "page_change_first_run_baseline_only": baseline_only,
    }


def _read_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(
            f"Environment variable {name} must be an integer. Found: {raw!r}."
        ) from exc


def _read_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if raw == "":
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(
            f"Environment variable {name} must be a number. Found: {raw!r}."
        ) from exc


def _read_positive_float(name: str, default: float) -> float:
    """Like _read_float, but reject zero and negative values."""
    value = _read_float(name, default)
    if value <= 0:
        raw = os.getenv(name, "").strip()
        raise ConfigError(
            f"Environment variable {name} must be a positive number "
            f"(greater than 0). Found: {raw!r}."
        )
    return value


def get_settings() -> dict[str, Any]:
    """Read .env (if present) and environment into a settings dict.

    N2-D: model_name is None. The model name is read ONLY from
    config/llm.yaml. env MODEL_NAME is not consulted.
    """
    _ensure_env_loaded()
    return {
        # LLM provider
        "deepseek_api_key": os.getenv("DEEPSEEK_API_KEY", ""),
        "deepseek_base_url": os.getenv(
            "DEEPSEEK_BASE_URL", "https://api.deepseek.com"
        ),
        # N2-D: model name is read ONLY from config/llm.yaml. Do not read
        # MODEL_NAME from the environment. get_provider() ignores this key.
        "model_name": None,
        "allow_real_llm": os.getenv("ALLOW_REAL_LLM", "").strip() == "1",
        # Per-run caps
        "max_requests_per_run": _read_int("MAX_REQUESTS_PER_RUN", 500),
        "min_units_per_country": int(os.getenv("MIN_UNITS_PER_COUNTRY", "3")),
        "max_cost_usd_per_run": _read_float("MAX_COST_USD_PER_RUN", 5.0),
        "lookback_days": _read_int("LOOKBACK_DAYS", 14),
        # N1
        "undated_tier1_cap_per_source": _read_int(
            "UNDATED_TIER1_CAP_PER_SOURCE", 40
        ),
        # Fetch settings
        "fetch_connect_timeout": _read_positive_float(
            "FETCH_CONNECT_TIMEOUT", 10.0
        ),
        "fetch_read_timeout": _read_positive_float(
            "FETCH_READ_TIMEOUT", 30.0
        ),
        "fetch_max_retries": _read_int("FETCH_MAX_RETRIES", 3),
        "fetch_max_seconds_per_url": _read_positive_float(
            "FETCH_MAX_SECONDS_PER_URL", 120.0
        ),
    }