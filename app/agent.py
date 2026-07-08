"""Ties together classification, model-tier resolution, and the Fireworks
client to process a single task -- with a single-run cache and a one-shot
fallback to the largest tier if the initially chosen model fails."""

import asyncio
import logging
from dataclasses import dataclass

from app.cache import CacheEntry, RunScopedCache
from app.classifier import ClassificationResult, classify_task
from app.fireworks_client import FireworksClient, FireworksError
from app.model_selector import ModelCatalog
from app.prompt_shaping import max_tokens_for, shape_prompt
from app.schemas import Category, ModelTier, Task, TaskResult

logger = logging.getLogger("track1_agent")


@dataclass(frozen=True)
class ProcessOutcome:
    """Full outcome of processing one task, for logging/summary purposes."""

    result: TaskResult
    tokens_used: int
    category: Category
    tier: ModelTier
    model_id: str | None
    from_cache: bool
    error: str | None


class TaskProcessor:
    """Processes one `Task` into a `TaskResult`, handling classification,
    model selection, caching, and fallback on failure."""

    def __init__(
        self,
        fireworks: FireworksClient,
        catalog: ModelCatalog,
        cache: RunScopedCache | None,
        per_task_timeout_seconds: float,
    ) -> None:
        self._fireworks = fireworks
        self._catalog = catalog
        self._cache = cache
        self._per_task_timeout_seconds = per_task_timeout_seconds

    async def process(self, task: Task) -> ProcessOutcome:
        """Process `task`, returning a `ProcessOutcome` -- never raises: any
        failure is captured as a best-effort (possibly empty) answer so every
        task_id always gets a results.json entry."""
        if self._cache is not None:
            cached = self._cache.get(task.prompt)
            if cached is not None:
                return ProcessOutcome(
                    result=TaskResult(task_id=task.task_id, answer=cached.text),
                    tokens_used=0,
                    category=Category.FACTUAL_KNOWLEDGE,  # not re-classified on cache hit; informational only
                    tier=ModelTier.SMALL,
                    model_id=None,
                    from_cache=True,
                    error=None,
                )

        classification: ClassificationResult = classify_task(task.prompt)
        model_id = self._catalog.resolve(classification.tier)
        shaped_prompt = shape_prompt(classification.category, task.prompt)
        token_budget = max_tokens_for(classification.category)

        try:
            outcome = await self._generate_with_fallback(
                shaped_prompt, model_id, classification.tier, token_budget
            )
        except FireworksError as exc:
            logger.error("task %s failed on all attempts: %s", task.task_id, exc)
            return ProcessOutcome(
                result=TaskResult(task_id=task.task_id, answer=""),
                tokens_used=0,
                category=classification.category,
                tier=classification.tier,
                model_id=model_id,
                from_cache=False,
                error=str(exc),
            )

        generation, used_model_id = outcome

        if self._cache is not None:
            self._cache.set(
                task.prompt,
                CacheEntry(text=generation.text, input_tokens=generation.input_tokens, output_tokens=generation.output_tokens),
            )

        return ProcessOutcome(
            result=TaskResult(task_id=task.task_id, answer=generation.text),
            tokens_used=generation.tokens_used,
            category=classification.category,
            tier=classification.tier,
            model_id=used_model_id,
            from_cache=False,
            error=None,
        )

    async def _generate_with_fallback(self, prompt: str, model_id: str, tier: ModelTier, max_tokens: int):
        """Try the classified tier's model; on failure, make one fallback
        attempt on the largest tier (in case that specific model/tier is
        having an issue) before giving up. `prompt` is the already-shaped
        prompt (see `app/prompt_shaping.py`)."""
        try:
            result = await asyncio.wait_for(
                self._fireworks.generate(model_id, prompt, max_tokens=max_tokens),
                timeout=self._per_task_timeout_seconds,
            )
            return result, model_id
        except (FireworksError, TimeoutError) as exc:
            fallback_model_id = self._catalog.resolve(ModelTier.LARGE)
            if fallback_model_id == model_id:
                raise FireworksError(str(exc)) from exc

            logger.warning("model %s failed (%s); falling back to %s", model_id, exc, fallback_model_id)
            result = await asyncio.wait_for(
                self._fireworks.generate(fallback_model_id, prompt, max_tokens=max_tokens),
                timeout=self._per_task_timeout_seconds,
            )
            return result, fallback_model_id