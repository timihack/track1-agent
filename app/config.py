"""Environment-based configuration for the Track 1 batch agent.

Per the Participant Guide, the evaluation harness injects `FIREWORKS_API_KEY`,
`FIREWORKS_BASE_URL`, and `ALLOWED_MODELS` at runtime. The submitted container
must read these purely from the environment -- never hardcode a key, base URL,
or model id. A `.env` file is only for local development convenience
(pydantic-settings gives real environment variables precedence over it, so
harness-injected values always win).
"""

from functools import lru_cache

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings, populated from environment variables / .env file."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Harness-injected (required at evaluation time) ---
    fireworks_api_key: str = Field(..., description="Injected by the harness -- do not use your own key")
    fireworks_base_url: str = Field(
        ..., description="Injected by the harness -- ALL Fireworks calls must go through this URL"
    )
    allowed_models: str = Field(
        ..., description="Comma-separated Fireworks model ids permitted for this run, injected by the harness"
    )

    # --- I/O paths (fixed by the harness contract, overridable for local testing) ---
    input_path: str = Field(default="/input/tasks.json", description="Path to the input tasks file")
    output_path: str = Field(default="/output/results.json", description="Path to write results to")

    # --- Timing budgets (see "General rules (all tracks)" in the Participant Guide) ---
    per_task_timeout_seconds: float = Field(default=28.0, description="Hard cap per task; guide allows 30s")
    total_runtime_budget_seconds: float = Field(
        default=560.0, description="Stop starting new tasks past this; guide allows 600s (10 min) total"
    )

    # --- Generation ---
    # NOTE: this is only a fallback for any category not covered by
    # app/prompt_shaping.py's CATEGORY_MAX_TOKENS (all 8 are covered today).
    # Track 1 ranks ascending by total token count, not dollar cost, so
    # per-category budgets in prompt_shaping.py are the primary lever --
    # this default intentionally stays low rather than defaulting to a
    # generous "just in case" value.
    max_tokens: int = Field(default=200, description="Fallback output-token cap if a category has no specific budget")
    temperature: float = Field(default=0.2, description="Lower temperature for more consistent, judged answers")
    remote_max_retries: int = Field(default=2, description="Retries for transient Fireworks failures")
    remote_retry_backoff_seconds: float = Field(default=0.5, description="Base backoff, doubles each attempt")

    # --- Concurrency ---
    max_concurrency: int = Field(
        default=5, description="Max tasks processed in parallel (bounds Fireworks call concurrency)"
    )

    # --- Caching (single-run only; see README for why this doesn't violate the anti-caching rule) ---
    cache_enabled: bool = Field(default=True, description="Dedupe identical prompts within a single run only")

    # --- Misc ---
    log_level: str = Field(default="INFO", description="Python logging level")

    @field_validator("allowed_models")
    @classmethod
    def must_have_at_least_one_model(cls, value: str) -> str:
        if not [m.strip() for m in value.split(",") if m.strip()]:
            raise ValueError("ALLOWED_MODELS must contain at least one model id")
        return value

    def allowed_models_list(self) -> list[str]:
        """Parsed, order-preserving list of allowed model ids."""
        return [m.strip() for m in self.allowed_models.split(",") if m.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return a cached singleton `Settings` instance."""
    return Settings()