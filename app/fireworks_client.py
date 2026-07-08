"""Thin async client for the Fireworks OpenAI-compatible chat completions API.

Per the Participant Guide, ALL calls must go through `FIREWORKS_BASE_URL`
(injected by the harness) using only model ids from `ALLOWED_MODELS` --
calls that bypass this URL are not recorded and score zero tokens. This
client never falls back to any other endpoint.
"""

import asyncio
import time
from dataclasses import dataclass

import httpx


class FireworksError(RuntimeError):
    """Raised when a Fireworks call fails (after retries) or returns an
    unexpected response shape."""


@dataclass(frozen=True)
class GenerationResult:
    """Normalized output of a single Fireworks generation call."""

    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float

    @property
    def tokens_used(self) -> int:
        return self.input_tokens + self.output_tokens


class FireworksClient:
    """Wraps `{base_url}/chat/completions`, retrying transient failures with backoff."""

    def __init__(
        self,
        client: httpx.AsyncClient,
        api_key: str,
        base_url: str,
        timeout_seconds: float,
        max_retries: int = 2,
        retry_backoff_seconds: float = 0.5,
        max_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> None:
        self._client = client
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._timeout_seconds = timeout_seconds
        self._max_retries = max_retries
        self._retry_backoff_seconds = retry_backoff_seconds
        self._max_tokens = max_tokens
        self._temperature = temperature

    async def _post_with_retries(self, url: str, payload: dict, headers: dict) -> httpx.Response:
        last_error: Exception | None = None

        for attempt in range(self._max_retries + 1):
            try:
                resp = await self._client.post(url, json=payload, headers=headers, timeout=self._timeout_seconds)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_error = exc
            else:
                if resp.status_code < 500:
                    if resp.status_code >= 400:
                        raise FireworksError(f"Fireworks returned {resp.status_code}: {resp.text[:300]}")
                    return resp
                last_error = FireworksError(f"Fireworks server error {resp.status_code}: {resp.text[:300]}")

            if attempt < self._max_retries:
                await asyncio.sleep(self._retry_backoff_seconds * (2**attempt))

        raise FireworksError(
            f"Fireworks call failed after {self._max_retries + 1} attempt(s): {last_error}"
        ) from last_error

    async def generate(self, model: str, prompt: str, max_tokens: int | None = None) -> GenerationResult:
        """Generate a response to `prompt` using `model`.

        Args:
            model: A Fireworks model id -- must be one of `ALLOWED_MODELS`.
            prompt: The task prompt.
            max_tokens: Per-call output-token cap; falls back to the
                instance default if not given. Callers should pass a
                category-specific budget (see `app/prompt_shaping.py`) since
                output length is the main lever for the token-count leaderboard.

        Raises:
            FireworksError: if the call fails after retries, or the response
                shape is unexpected.
        """
        start = time.perf_counter()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens if max_tokens is not None else self._max_tokens,
            "temperature": self._temperature,
        }

        resp = await self._post_with_retries(f"{self._base_url}/chat/completions", payload, headers)
        latency_ms = (time.perf_counter() - start) * 1000.0

        try:
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise FireworksError(f"unexpected Fireworks response shape: {exc}") from exc

        usage = data.get("usage", {})
        input_tokens = usage.get("prompt_tokens", 0)
        output_tokens = usage.get("completion_tokens", 0)

        return GenerationResult(
            text=text.strip(),
            input_tokens=int(input_tokens),
            output_tokens=int(output_tokens),
            latency_ms=latency_ms,
        )