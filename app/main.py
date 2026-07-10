"""Batch entrypoint for the Track 1 submission container.

Contract (Participant Guide):
    1. Read tasks from /input/tasks.json on startup
    2. Write results to /output/results.json before exiting
    3. Exit code 0 on success, non-zero on failure
    4. Max runtime 10 minutes; response time per task under 30 seconds
    5. ALL Fireworks calls must go through FIREWORKS_BASE_URL using only
       ALLOWED_MODELS ids, both injected by the harness
"""

import asyncio
import json
import logging
import os
import sys
import time
from collections import Counter

import httpx
from pydantic import TypeAdapter, ValidationError

from app.agent import ProcessOutcome, TaskProcessor
from app.cache import RunScopedCache
from app.config import Settings, get_settings
from app.fireworks_client import FireworksClient
from app.model_selector import build_catalog
from app.schemas import Category, ModelTier, Task, TaskResult

logger = logging.getLogger("track1_agent")

_TASK_LIST_ADAPTER: TypeAdapter[list[Task]] = TypeAdapter(list[Task])


def _configure_logging(level: str) -> None:
    # Log to stderr only -- stdout is reserved in case any tooling parses it,
    # and it keeps the container's "output" surface limited to results.json.
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)s %(name)s: %(message)s", stream=sys.stderr
    )


def _write_json_atomic(path: str, data: object) -> None:
    """Write `data` as JSON to `path`, atomically (write to a temp file then
    rename) so a crash mid-write never leaves a malformed results.json."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, path)


def _load_tasks(path: str) -> list[Task]:
    """Read and validate tasks.json. Raises on any structural problem --
    intentionally strict, since a well-formed harness should never produce
    an invalid file; failing loudly here is safer than guessing."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return _TASK_LIST_ADAPTER.validate_python(raw)


async def _process_with_budget(
    task: Task,
    processor: TaskProcessor,
    start_time: float,
    budget_seconds: float,
) -> ProcessOutcome:
    """Process `task`, but skip the real call and return an empty fallback
    answer if the total runtime budget is already exhausted -- guarantees
    every task_id still gets a results.json entry within the time limit."""
    elapsed = time.monotonic() - start_time
    if elapsed >= budget_seconds:
        logger.warning("time budget exhausted before starting task %s; writing empty fallback answer", task.task_id)
        return ProcessOutcome(
            result=TaskResult(task_id=task.task_id, answer=""),
            tokens_used=0,
            category=Category.FACTUAL_KNOWLEDGE,
            tier=ModelTier.SMALL,
            model_id=None,
            from_cache=False,
            error="time budget exhausted",
        )
    return await processor.process(task)


async def run(settings: Settings, tasks: list[Task]) -> list[ProcessOutcome]:
    """Process every task in `tasks` and return outcomes in the same order."""
    logger.info("processing %d task(s)", len(tasks))

    catalog = build_catalog(settings.allowed_models_list())
    logger.info(
        "model catalog ranked (size-inference used=%s): %s", catalog.size_inference_used, catalog.ranked_models
    )

    cache = RunScopedCache() if settings.cache_enabled else None

    async with httpx.AsyncClient() as client:
        fireworks = FireworksClient(
            client=client,
            api_key=settings.fireworks_api_key,
            base_url=settings.fireworks_base_url,
            timeout_seconds=settings.per_task_timeout_seconds,
            max_retries=settings.remote_max_retries,
            retry_backoff_seconds=settings.remote_retry_backoff_seconds,
            max_tokens=settings.max_tokens,
            temperature=settings.temperature,
        )
        processor = TaskProcessor(
            fireworks=fireworks,
            catalog=catalog,
            cache=cache,
            per_task_timeout_seconds=settings.per_task_timeout_seconds,
        )

        start_time = time.monotonic()
        semaphore = asyncio.Semaphore(settings.max_concurrency)

        async def _bounded(task: Task) -> ProcessOutcome:
            async with semaphore:
                return await _process_with_budget(task, processor, start_time, settings.total_runtime_budget_seconds)

        outcomes = await asyncio.gather(*[_bounded(t) for t in tasks])

    return list(outcomes)


def _log_summary(outcomes: list[ProcessOutcome], elapsed_seconds: float) -> None:
    total_tokens = sum(o.tokens_used for o in outcomes)
    cached = sum(1 for o in outcomes if o.from_cache)
    failed = sum(1 for o in outcomes if o.error is not None)
    by_category = Counter(o.category.value for o in outcomes)
    by_tier = Counter(o.tier.value for o in outcomes)

    logger.info(
        "done: %d task(s), %d tokens, %d cached, %d failed, elapsed=%.1fs",
        len(outcomes),
        total_tokens,
        cached,
        failed,
        elapsed_seconds,
    )
    logger.info("by category: %s", dict(by_category))
    logger.info("by tier: %s", dict(by_tier))


def main() -> int:
    """Entrypoint. Returns a process exit code (0 = success)."""
    try:
        settings = get_settings()
    except ValidationError as exc:
        # No logging config yet at this point (settings weren't loaded), so
        # use a bare print to stderr for this one fatal case.
        print(f"FATAL: invalid/missing configuration: {exc}", file=sys.stderr)
        return 1

    _configure_logging(settings.log_level)

    try:
        tasks = _load_tasks(settings.input_path)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error("could not read/parse %s: %s", settings.input_path, exc)
        try:
            _write_json_atomic(settings.output_path, [])
        except OSError as write_exc:
            logger.error("could not even write an empty %s: %s", settings.output_path, write_exc)
        return 1

    logger.info("loaded %d task(s) from %s", len(tasks), settings.input_path)

    start = time.monotonic()
    try:
        outcomes = asyncio.run(run(settings, tasks))
    except Exception:
        logger.exception("unhandled error while processing tasks")
        # Best-effort: still write empty-answer entries for every task so the
        # output file is valid JSON covering every task_id, even though this
        # run failed. An exit code of 1 signals the failure to the harness.
        fallback_results = [{"task_id": t.task_id, "answer": ""} for t in tasks]
        try:
            _write_json_atomic(settings.output_path, fallback_results)
        except OSError as write_exc:
            logger.error("could not write fallback %s: %s", settings.output_path, write_exc)
        return 1
    elapsed = time.monotonic() - start

    results = [o.result.model_dump() for o in outcomes]
    try:
        _write_json_atomic(settings.output_path, results)
    except OSError as exc:
        logger.error("could not write %s: %s", settings.output_path, exc)
        return 1

    _log_summary(outcomes, elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())