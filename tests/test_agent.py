"""Unit tests for TaskProcessor, using a fake FireworksClient (no real HTTP)."""

from app.agent import TaskProcessor
from app.cache import RunScopedCache
from app.fireworks_client import FireworksError, GenerationResult
from app.model_selector import build_catalog
from app.schemas import Task


class FakeFireworks:
    """Scriptable fake FireworksClient: maps model_id -> outcome (result or exception)."""

    def __init__(self, responses: dict[str, object]) -> None:
        self._responses = responses
        self.calls: list[tuple[str, str, int | None]] = []

    async def generate(self, model: str, prompt: str, max_tokens: int | None = None) -> GenerationResult:
        self.calls.append((model, prompt, max_tokens))
        outcome = self._responses.get(model)
        if outcome is None:
            raise FireworksError(f"no fake response configured for model {model}")
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def make_catalog():
    return build_catalog(["model-2b", "model-27b", "model-70b"])


async def test_process_calls_classified_tier_model_on_success() -> None:
    fireworks = FakeFireworks(
        {
            "model-2b": GenerationResult(text="Paris", input_tokens=5, output_tokens=2, latency_ms=10.0),
        }
    )
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    outcome = await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))

    assert outcome.result.answer == "Paris"
    assert outcome.tokens_used == 7
    assert outcome.error is None
    assert outcome.from_cache is False
    assert len(fireworks.calls) == 1


async def test_process_falls_back_to_large_tier_on_failure() -> None:
    fireworks = FakeFireworks(
        {
            "model-2b": FireworksError("transient failure"),
            "model-70b": GenerationResult(text="fallback answer", input_tokens=5, output_tokens=3, latency_ms=10.0),
        }
    )
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    outcome = await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))

    assert outcome.result.answer == "fallback answer"
    assert outcome.model_id == "model-70b"
    assert outcome.error is None
    assert len(fireworks.calls) == 2


async def test_process_returns_empty_answer_when_all_attempts_fail() -> None:
    fireworks = FakeFireworks(
        {
            "model-2b": FireworksError("down"),
            "model-70b": FireworksError("also down"),
        }
    )
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    outcome = await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))

    assert outcome.result.task_id == "t1"
    assert outcome.result.answer == ""
    assert outcome.error is not None
    assert outcome.tokens_used == 0


async def test_process_does_not_double_call_when_classified_tier_is_already_large() -> None:
    fireworks = FakeFireworks({"model-70b": FireworksError("down")})
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    # Logical reasoning baselines straight to LARGE, so the fallback model
    # equals the primary model -- no second call should be attempted.
    outcome = await processor.process(
        Task(
            task_id="t1",
            prompt="Exactly one of Alice, Bob, and Carol is telling the truth. Who is telling the truth?",
        )
    )

    assert outcome.result.answer == ""
    assert len(fireworks.calls) == 1


async def test_cache_hit_skips_fireworks_entirely() -> None:
    fireworks = FakeFireworks({"model-2b": GenerationResult(text="Paris", input_tokens=5, output_tokens=2, latency_ms=10.0)})
    cache = RunScopedCache()
    processor = TaskProcessor(fireworks, make_catalog(), cache=cache, per_task_timeout_seconds=5.0)

    first = await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))
    second = await processor.process(Task(task_id="t2", prompt="What is the capital of France?"))

    assert first.from_cache is False
    assert second.from_cache is True
    assert second.result.answer == "Paris"
    assert second.tokens_used == 0
    assert len(fireworks.calls) == 1  # only the first call actually hit Fireworks


async def test_prompt_sent_to_fireworks_includes_category_instruction() -> None:
    fireworks = FakeFireworks({"model-2b": GenerationResult(text="Paris", input_tokens=5, output_tokens=2, latency_ms=10.0)})
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))

    sent_model, sent_prompt, _ = fireworks.calls[0]
    assert "What is the capital of France?" in sent_prompt
    assert "concisely" in sent_prompt.lower()  # factual_knowledge instruction


async def test_category_token_budget_is_passed_to_fireworks_call() -> None:
    fireworks = FakeFireworks(
        {"model-27b": GenerationResult(text="60", input_tokens=5, output_tokens=2, latency_ms=10.0)}
    )
    processor = TaskProcessor(fireworks, make_catalog(), cache=None, per_task_timeout_seconds=5.0)

    # Math reasoning baselines to MEDIUM (model-27b) and has a 200-token budget.
    await processor.process(Task(task_id="t1", prompt="Calculate 15% of 400."))

    _, _, sent_max_tokens = fireworks.calls[0]
    assert sent_max_tokens == 200


async def test_cache_key_uses_raw_prompt_not_shaped_prompt() -> None:
    fireworks = FakeFireworks({"model-2b": GenerationResult(text="Paris", input_tokens=5, output_tokens=2, latency_ms=10.0)})
    cache = RunScopedCache()
    processor = TaskProcessor(fireworks, make_catalog(), cache=cache, per_task_timeout_seconds=5.0)

    await processor.process(Task(task_id="t1", prompt="What is the capital of France?"))

    # Cache should be keyed on the original prompt, not the instruction-augmented one.
    assert cache.get("What is the capital of France?") is not None