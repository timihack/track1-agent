"""Tests for app/main.py: file I/O helpers, the run() pipeline, and the
time-budget safety net. HTTP calls are mocked with respx."""

import json

import httpx
import pytest
import respx

from app.config import Settings, get_settings
from app.main import _load_tasks, _write_json_atomic, run
from app.schemas import Task


def make_settings(tmp_path, **overrides) -> Settings:
    get_settings.cache_clear()
    defaults = dict(
        fireworks_api_key="test-key",
        fireworks_base_url="https://fake-fireworks/inference/v1",
        allowed_models="model-2b,model-27b,model-70b",
        input_path=str(tmp_path / "tasks.json"),
        output_path=str(tmp_path / "results.json"),
        per_task_timeout_seconds=5.0,
        total_runtime_budget_seconds=560.0,
        remote_max_retries=1,
        remote_retry_backoff_seconds=0.01,
        max_concurrency=3,
    )
    defaults.update(overrides)
    return Settings(**defaults)


def _mock_success(text: str = "an answer"):
    return respx.post("https://fake-fireworks/inference/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": text}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            },
        )
    )


def test_write_json_atomic_creates_parent_dirs_and_valid_json(tmp_path) -> None:
    out_path = tmp_path / "nested" / "results.json"
    _write_json_atomic(str(out_path), [{"task_id": "t1", "answer": "hi"}])

    assert out_path.exists()
    data = json.loads(out_path.read_text())
    assert data == [{"task_id": "t1", "answer": "hi"}]


def test_load_tasks_parses_valid_file(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([{"task_id": "t1", "prompt": "hello"}]))

    tasks = _load_tasks(str(path))
    assert tasks == [Task(task_id="t1", prompt="hello")]


def test_load_tasks_raises_on_malformed_json(tmp_path) -> None:
    path = tmp_path / "tasks.json"
    path.write_text("not valid json {{{")

    with pytest.raises(json.JSONDecodeError):
        _load_tasks(str(path))


@respx.mock
async def test_run_processes_all_tasks_in_order(tmp_path) -> None:
    _mock_success("an answer")
    settings = make_settings(tmp_path)
    tasks = [Task(task_id=f"t{i}", prompt=f"What is {i} + {i}?") for i in range(5)]

    outcomes = await run(settings, tasks)

    assert [o.result.task_id for o in outcomes] == [f"t{i}" for i in range(5)]
    assert all(o.result.answer == "an answer" for o in outcomes)


@respx.mock
async def test_run_respects_exhausted_time_budget(tmp_path) -> None:
    route = _mock_success("an answer")
    # Budget already exhausted before any task starts -> every task should
    # get the empty fallback answer without calling Fireworks at all.
    settings = make_settings(tmp_path, total_runtime_budget_seconds=0.0)
    tasks = [Task(task_id="t1", prompt="hello"), Task(task_id="t2", prompt="world")]

    outcomes = await run(settings, tasks)

    assert all(o.result.answer == "" for o in outcomes)
    assert all(o.error == "time budget exhausted" for o in outcomes)
    assert route.call_count == 0