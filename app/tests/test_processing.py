import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import pytest

from app.domain import InMemoryRequestRepository, RequestStatus
from app.main import app
from app.services import (
    ExtractedNotification,
    ExtractionError,
    LLMExtractor,
    NotificationProcessor,
    ProviderClient,
    ProviderError,
)


@pytest.mark.asyncio
async def test_provider_retries_transient_errors_and_uses_contract() -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        assert request.url.path == "/v1/notify"
        assert request.headers["X-API-Key"] == "test-key"
        assert json.loads(request.content) == {
            "to": "ana@example.com",
            "message": "Hola",
            "type": "email",
        }
        if attempts == 1:
            raise httpx.ConnectError("unavailable", request=request)
        if attempts == 2:
            return httpx.Response(429)
        return httpx.Response(200, json={"status": "delivered", "provider_id": "p-1"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = ProviderClient(
            base_url="https://provider.test", api_key="test-key", client=client
        )
        provider_id = await provider.send(
            recipient="ana@example.com", message="Hola", channel="email"
        )
    assert provider_id == "p-1"
    assert attempts == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(401), "401"),
        (httpx.Response(200, json={"status": "failed", "provider_id": "p-1"}), "invalid"),
        (httpx.Response(200, text="not json"), "invalid"),
    ],
)
async def test_provider_rejects_non_retryable_and_invalid_responses(
    response: httpx.Response, message: str
) -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return response

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = ProviderClient(
            base_url="https://provider.test", api_key="test-key", client=client
        )
        with pytest.raises(ProviderError, match=message):
            await provider.send(recipient="123456789", message="Hola", channel="sms")
    assert attempts == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["500", "timeout"])
async def test_provider_raises_after_retries_are_exhausted(failure: str) -> None:
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        return httpx.Response(500)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        provider = ProviderClient(
            base_url="https://provider.test", api_key="test-key", client=client
        )
        with pytest.raises(ProviderError):
            await provider.send(recipient="123456789", message="Hola", channel="sms")
    assert attempts == 3


@pytest.mark.asyncio
async def test_endpoint_runs_real_extraction_and_provider_clients() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/chat/completions":
            return httpx.Response(
                200,
                json={
                    "choices": [{
                        "message": {
                            "content": (
                                '{"channel":"email","recipient":"ana@example.com",'
                                '"body":"Hola","subject":null}'
                            )
                        }
                    }]
                },
            )
        assert request.url.path == "/v1/notify"
        assert json.loads(request.content) == {
            "to": "ana@example.com",
            "message": "Hola",
            "type": "email",
        }
        return httpx.Response(200, json={"status": "delivered", "provider_id": "p-2"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        async with app.router.lifespan_context(app):
            repository: InMemoryRequestRepository = app.state.repository
            app.state.processor = NotificationProcessor(
                repository,
                LLMExtractor(llm_base_url="https://llm.test", client=client),
                ProviderClient(
                    base_url="https://provider.test", api_key="test-key", client=client
                ),
                1,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as api:
                created = await api.post(
                    "/v1/requests",
                    json={"user_input": "Enviar email a ana@example.com: Hola"},
                )
                request_id = created.json()["id"]
                started = await api.post(f"/v1/requests/{request_id}/process")
                assert started.status_code == 202
                await asyncio.gather(*app.state.processing_tasks)
                response = await api.get(f"/v1/requests/{request_id}")
                assert response.json()["status"] == "sent"
                stored = await repository.get(request_id)
                assert stored is not None and stored.provider_id == "p-2"


@pytest.mark.asyncio
async def test_process_endpoint_is_idempotent_and_marks_sent() -> None:
    gate = asyncio.Event()
    extractor = LLMExtractor()
    extractor.extract = AsyncMock(
        return_value=ExtractedNotification(
            channel="email", recipient="ana@example.com", body="Hola"
        )
    )
    provider = ProviderClient(base_url="https://provider.test", api_key="test-key")

    async def send_notification(**_kwargs: str) -> str:
        await gate.wait()
        return "p-1"

    provider.send = AsyncMock(side_effect=send_notification)

    async with app.router.lifespan_context(app):
        repository: InMemoryRequestRepository = app.state.repository
        app.state.processor = NotificationProcessor(repository, extractor, provider, 2)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            assert (await client.post("/v1/requests/unknown/process")).status_code == 404
            created = await client.post("/v1/requests", json={"user_input": "Hola"})
            request_id = created.json()["id"]
            results = await asyncio.gather(
                *[
                    client.post(f"/v1/requests/{request_id}/process")
                    for _ in range(5)
                ]
            )
            assert all(result.status_code == 202 for result in results)
            assert all(result.json()["status"] == "processing" for result in results)
            await asyncio.sleep(0)
            assert provider.send.await_count == 1
            gate.set()
            await asyncio.gather(*app.state.processing_tasks)
            stored = await repository.get(request_id)
            assert stored is not None
            assert stored.status == RequestStatus.SENT
            assert stored.provider_id == "p-1"
            assert stored.extracted_data is not None
            assert stored.extracted_data["body"] == "Hola"
            response = await client.post(f"/v1/requests/{request_id}/process")
            assert response.status_code == 202
            assert response.json()["status"] == "sent"
            assert provider.send.await_count == 1
            await asyncio.sleep(0)
            assert not app.state.processing_tasks


@pytest.mark.asyncio
async def test_processor_marks_invalid_and_provider_errors_failed_and_can_retry() -> None:
    repository = InMemoryRequestRepository()
    created = await repository.create("request")
    extractor = LLMExtractor()
    extractor.extract = AsyncMock(
        side_effect=[
            ExtractedNotification(channel="email", body="Hola"),
            ExtractedNotification(
                channel="email", recipient="ana@example.com", body="Hola"
            ),
            ExtractionError("invalid extraction"),
        ]
    )
    provider = ProviderClient(base_url="https://provider.test", api_key="test-key")
    provider.send = AsyncMock(side_effect=ProviderError("Provider unavailable"))
    processor = NotificationProcessor(repository, extractor, provider, 1)

    for expected in ("missing fields: recipient", "Provider unavailable", "invalid extraction"):
        acquired, success = await repository.try_acquire_for_processing(created.id)
        assert success and acquired is not None
        await processor.process(acquired)
        failed = await repository.get(created.id)
        assert failed is not None
        assert failed.status == RequestStatus.FAILED
        assert failed.error_detail is not None and expected in failed.error_detail
    assert provider.send.await_count == 1


@pytest.mark.asyncio
async def test_cancelled_processing_is_marked_failed() -> None:
    repository = InMemoryRequestRepository()
    created = await repository.create("request")
    acquired, success = await repository.try_acquire_for_processing(created.id)
    assert success and acquired is not None
    started = asyncio.Event()

    async def extract(_user_input: str) -> ExtractedNotification:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    extractor = LLMExtractor()
    extractor.extract = AsyncMock(side_effect=extract)
    processor = NotificationProcessor(
        repository,
        extractor,
        ProviderClient(base_url="https://provider.test", api_key="test-key"),
        1,
    )
    task = asyncio.create_task(processor.process(acquired))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    failed = await repository.get(created.id)
    assert failed is not None
    assert failed.status == RequestStatus.FAILED
    assert failed.error_detail == "Processing was cancelled"
