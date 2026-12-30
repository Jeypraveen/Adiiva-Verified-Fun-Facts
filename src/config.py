"""Configuration, published model pricing, and secret-safe environment loading.

Design choice:
- API keys are loaded strictly from environment / .env and wrapped in Pydantic
  SecretStr (or private attributes) so accidental print/log/repr never leaks keys.
- Published paid per-1M-token rates are stored in one table so cost calculations
  stay auditable even when running on free tiers that report $0 billed.
- Gemini 2.5 models are explicitly blocked per project model policy.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from dotenv import load_dotenv

# Load .env from project root without overriding explicit process env vars
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

# Default pipeline models (Groq primary)
DEFAULT_GENERATOR_MODEL = "openai/gpt-oss-20b"
DEFAULT_VERIFIER_MODEL = "openai/gpt-oss-120b"

# Secondary benchmark models & strictly isolated evaluation judge
BENCHMARK_MODELS = [
    "openai/gpt-oss-20b",
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "gemini-3.5-flash-lite",
]
EVAL_JUDGE_MODEL = "gemini-3.8-flash"

# Published paid on-demand prices in USD per 1,000,000 tokens (verified Dec 29, 2026).
# Output price applies to ALL completion tokens, including reasoning / thinking tokens.
MODEL_PRICING_PER_1M_USD: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-20b": (0.17, 0.36),
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-safeguard-20b": (0.17, 0.36),
    "qwen/qwen3.8-27b": (0.80, 4.00),
    "gemini-3.5-flash-lite": (0.30, 2.50),
    # Note: gemini-3.8-flash is $0.75/$3.75 through Dec 31, 2026 and $1.50/$7.50 from Jan 1, 2027.
    # It is strictly the external evaluation judge and never runs inside the pipeline.
    "gemini-3.8-flash": (0.75, 3.75),
}


def validate_allowed_model(model_id: str, *, allow_eval_judge: bool = False) -> None:
    """Enforce model policy: block Gemini 2.5 models and keep eval judge out of pipeline."""
    low = model_id.lower().strip()
    if "gemini-2.5" in low or "gemini-25" in low:
        raise ValueError(f"Model '{model_id}' is forbidden by policy (no Gemini 2.5 models).")
    if low.endswith(EVAL_JUDGE_MODEL) and not allow_eval_judge:
        raise ValueError(
            f"Model '{model_id}' is reserved strictly as the external evaluation judge "
            "and must never be used inside the generation/verification pipeline."
        )


def compute_call_cost_usd(model_id: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Compute published paid USD cost for a single call (completion_tokens includes reasoning)."""
    clean_id = model_id.removeprefix("models/")
    if clean_id not in MODEL_PRICING_PER_1M_USD:
        raise KeyError(f"No published pricing configured for model '{model_id}'.")
    in_rate, out_rate = MODEL_PRICING_PER_1M_USD[clean_id]
    return round((prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0, 8)


@dataclass(frozen=True)
class Settings:
    """Runtime settings with secret fields excluded from repr()."""

    groq_api_key: str = field(repr=False, default="")
    gemini_api_key: str = field(repr=False, default="")
    turso_database_url: str = field(repr=False, default="")
    turso_auth_token: str = field(repr=False, default="")
    admin_api_key: str = field(repr=False, default="")
    reviewer_api_key: str = field(repr=False, default="")
    reviewer_max_generates_per_hour: int = 3
    reviewer_max_generates_per_day: int = 10
    sqlite_db_path: Path = PROJECT_ROOT / "data" / "catalogue.db"
    cache_dir: Path = PROJECT_ROOT / ".cache"

    @classmethod
    def from_env(cls) -> "Settings":
        db_rel = os.environ.get("SQLITE_DB_PATH", "data/catalogue.db").strip()
        cache_rel = os.environ.get("CACHE_DIR", ".cache").strip()
        db_path = Path(db_rel) if Path(db_rel).is_absolute() else PROJECT_ROOT / db_rel
        cache_path = Path(cache_rel) if Path(cache_rel).is_absolute() else PROJECT_ROOT / cache_rel
        per_hour = max(1, int(os.environ.get("REVIEWER_MAX_GENERATES_PER_HOUR", "3").strip() or "3"))
        per_day = max(1, int(os.environ.get("REVIEWER_MAX_GENERATES_PER_DAY", "10").strip() or "10"))
        return cls(
            groq_api_key=os.environ.get("GROQ_API_KEY", "").strip(),
            gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
            turso_database_url=os.environ.get("TURSO_DATABASE_URL", "").strip(),
            turso_auth_token=os.environ.get("TURSO_AUTH_TOKEN", "").strip(),
            admin_api_key=os.environ.get("ADMIN_API_KEY", "").strip(),
            reviewer_api_key=os.environ.get("REVIEWER_API_KEY", "").strip(),
            reviewer_max_generates_per_hour=per_hour,
            reviewer_max_generates_per_day=per_day,
            sqlite_db_path=db_path,
            cache_dir=cache_path,
        )
