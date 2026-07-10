"""Tests for FireworksClient. HTTP calls are mocked with respx -- no network."""

import httpx
import respx

from app.fireworks_client import FireworksClient, FireworksError


@respx.mock
async def test_generate_parses_response_and_usage() -> None:
    respx.post("https://fake-fireworks/inference/v1/chat/completions").mock(
        return_value=httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "  Paris is the capital of France.  "}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 8},
            },
        )
    )
    async with httpx.AsyncClient() as client:
        fw = FireworksClient(
            client=client,
            api_key="test-key",
            base_url="https://fake-fireworks/inference/v1",
            timeout_seconds=5.0,
        )
        result = await fw.generate("some-model-id", "What is the capital of France?")

    assert result.text == "Paris is the capital of France."  # stripped
    assert result.input_tokens == 10
    assert result.output_tokens == 8


@respx.mock
async def test_retries_transient_server_error_then_succeeds() -> None:
    route = respx.post("https://fake-fireworks/inference/v1/chat/completions").mock(
        side_effect=[
            httpx.Response(503),
            httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "recovered"}}],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                },
            ),
        ]
    )
    async with httpx.AsyncClient() as client:
        fw = FireworksClient(
            client=client,
            api_key="test-key",
            base_url="https://fake-fireworks/inference/v1",
            timeout_seconds=5.0,
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        result = await fw.generate("some-model-id", "hello")

    assert result.text == "recovered"
    assert route.call_count == 2


@respx.mock
async def test_does_not_retry_client_errors() -> None:
    route = respx.post("https://fake-fireworks/inference/v1/chat/completions").mock(
        return_value=httpx.Response(401, text="invalid api key")
    )
    async with httpx.AsyncClient() as client:
        fw = FireworksClient(
            client=client,
            api_key="bad-key",
            base_url="https://fake-fireworks/inference/v1",
            timeout_seconds=5.0,
            max_retries=2,
            retry_backoff_seconds=0.01,
        )
        raised = False
        try:
            await fw.generate("some-model-id", "hello")
        except FireworksError:
            raised = True

    assert raised is True
    assert route.call_count == 1


@respx.mock
async def test_raises_after_exhausting_retries() -> None:
    respx.post("https://fake-fireworks/inference/v1/chat/completions").mock(return_value=httpx.Response(500))
    async with httpx.AsyncClient() as client:
        fw = FireworksClient(
            client=client,
            api_key="test-key",
            base_url="https://fake-fireworks/inference/v1",
            timeout_seconds=5.0,
            max_retries=1,
            retry_backoff_seconds=0.01,
        )
        raised = False
        try:
            await fw.generate("some-model-id", "hello")
        except FireworksError:
            raised = True

    assert raised is True