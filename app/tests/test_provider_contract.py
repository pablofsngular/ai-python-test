import asyncio
import importlib.util
import json
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from app.domain import InMemoryRequestRepository, RequestStatus
from app.main import app
from app.services import (
    ExtractionError,
    LLMExtractor,
    NotificationProcessor,
    ProviderClient,
)


@pytest.fixture(scope="module")
def provider_service() -> Iterator[types.ModuleType]:
    provider_directory = Path(__file__).resolve().parents[2] / "provider"
    module_names = ("responses", "influxdb", "_provider_contract_app")
    missing = object()
    previous_modules = {
        name: sys.modules.get(name, missing) for name in module_names
    }

    def load_module(name: str, path: Path) -> types.ModuleType:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    try:
        load_module("responses", provider_directory / "responses.py")

        influxdb_stub = types.ModuleType("influxdb")

        class InfluxDBClientStub:
            def __init__(self, **_kwargs: Any) -> None:
                pass

            def write_points(self, *_args: Any, **_kwargs: Any) -> bool:
                return True

        influxdb_stub.InfluxDBClient = InfluxDBClientStub
        sys.modules["influxdb"] = influxdb_stub
        yield load_module("_provider_contract_app", provider_directory / "app.py")
    finally:
        for name, previous_module in previous_modules.items():
            if previous_module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous_module


@pytest.mark.asyncio
async def test_real_provider_extraction_and_processing_reaches_sent(
    provider_service: types.ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_wait(_delay: float) -> None:
        pass

    monkeypatch.setattr(
        provider_service,
        "asyncio",
        types.SimpleNamespace(sleep=no_wait),
    )
    monkeypatch.setattr(
        provider_service,
        "generate_ai_response",
        lambda target, message, notification_type: (
            f'{{"to":"{target}","message":"{message}",'
            f'"type":"{notification_type}"}}'
        ),
    )

    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider_service.app),
            base_url="http://provider.test",
        ) as extraction_client,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=provider_service.app),
            base_url="http://provider.test",
        ) as notification_client,
        app.router.lifespan_context(app),
    ):
        repository: InMemoryRequestRepository = app.state.repository
        app.state.processor = NotificationProcessor(
            repository,
            LLMExtractor(
                llm_base_url="http://provider.test",
                client=extraction_client,
                max_ai_retries=0,
            ),
            ProviderClient(
                base_url="http://provider.test",
                api_key=provider_service.API_KEY,
                client=notification_client,
            ),
            max_concurrent_tasks=1,
        )

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://app.test"
        ) as api:
            created = await api.post(
                "/v1/requests",
                json={"user_input": "Enviar email a ana@example.com: Hola"},
            )
            assert created.status_code == 201
            request_id = created.json()["id"]

            accepted = await api.post(f"/v1/requests/{request_id}/process")
            assert accepted.status_code == 202
            await asyncio.gather(*tuple(app.state.processing_tasks))

            response = await api.get(f"/v1/requests/{request_id}")
            assert response.status_code == 200
            assert response.json()["status"] == RequestStatus.SENT.value

        stored = await repository.get(request_id)
        assert stored is not None
        assert stored.status == RequestStatus.SENT
        assert stored.provider_id is not None
        assert stored.extracted_data is not None
        assert stored.extracted_data["recipient"] == "ana@example.com"
        assert stored.extracted_data["body"] == "hola"


@pytest.mark.parametrize(
    ("dice", "sub_dice", "expected_error"),
    [
        (0.25, None, None),
        (0.55, 0.1, None),
        (0.55, 0.5, None),
        (0.55, 0.8, None),
        (0.65, 0.1, None),
        (0.65, 0.5, "missing fields: channel"),
        (0.65, 0.8, "missing fields: recipient"),
        (0.75, 0.1, None),
        (0.75, 0.5, None),
        (0.75, 0.8, None),
        (0.85, 0.1, None),
        (0.85, 0.5, None),
        (0.85, 0.8, None),
        (0.95, 0.1, "not a JSON object"),
        (0.95, 0.5, "not a JSON object"),
        (0.95, 0.8, "not a JSON object"),
    ],
)
def test_provider_response_variants_are_parsed_deterministically(
    provider_service: types.ModuleType,
    monkeypatch: pytest.MonkeyPatch,
    dice: float,
    sub_dice: float | None,
    expected_error: str | None,
) -> None:
    values = iter([dice] if sub_dice is None else [dice, sub_dice])
    monkeypatch.setitem(
        provider_service.generate_ai_response.__globals__,
        "random",
        types.SimpleNamespace(random=lambda: next(values)),
    )

    content = provider_service.generate_ai_response(
        "ana@example.com", "Hola", "email"
    )
    response = httpx.Response(
        200,
        json={"choices": [{"message": {"content": content}}]},
    )

    if expected_error is not None:
        with pytest.raises(ExtractionError, match=expected_error):
            LLMExtractor._parse_response(response)
        return

    extracted = LLMExtractor._parse_response(response)
    assert extracted.channel == "email"
    assert extracted.recipient == "ana@example.com"
    assert extracted.body == "Hola"
    assert extracted.is_valid


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user_input", "should_be_grounded"),
    [
        ("Enviar email a ana@example.com.: Hola", True),
        ("Enviar email a maria@example.com: Hola", False),
        ("Enviar email a xana@example.com: Hola", False),
    ],
)
async def test_email_recipient_must_be_grounded_in_user_input(
    user_input: str, should_be_grounded: bool
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "channel": "email",
                                    "recipient": "ana@example.com",
                                    "body": "Hola",
                                }
                            )
                        }
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        extractor = LLMExtractor(
            llm_base_url="https://llm.test",
            client=client,
            max_ai_retries=0,
        )
        if should_be_grounded:
            extracted = await extractor.extract(user_input)
            assert extracted.recipient == "ana@example.com"
        else:
            with pytest.raises(
                ExtractionError, match="recipient was not present in the user input"
            ):
                await extractor.extract(user_input)
