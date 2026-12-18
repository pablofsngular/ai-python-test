from collections import deque
from typing import Any, Literal

import pytest

from app.domain import NotificationRequest, RequestStatus
from app.services import (
    ExtractedNotification,
    ExtractionError,
    NotificationProcessor,
    ProviderError,
)


class FakeRequestRepository:
    def __init__(self) -> None:
        self.requests: dict[str, NotificationRequest] = {}
        self.mark_sent_calls = 0
        self.mark_failed_calls = 0

    async def create(self, user_input: str) -> NotificationRequest:
        request = NotificationRequest(user_input=user_input)
        self.requests[request.id] = request
        return request.model_copy(deep=True)

    async def get(self, request_id: str) -> NotificationRequest | None:
        request = self.requests.get(request_id)
        return request.model_copy(deep=True) if request is not None else None

    async def try_acquire_for_processing(
        self, request_id: str
    ) -> tuple[NotificationRequest | None, bool]:
        request = self.requests.get(request_id)
        if request is None:
            return None, False
        if request.status not in (RequestStatus.QUEUED, RequestStatus.FAILED):
            return request.model_copy(deep=True), False

        acquired = request.model_copy(
            deep=True,
            update={
                "status": RequestStatus.PROCESSING,
                "error_detail": None,
            },
        )
        self.requests[request_id] = acquired
        return acquired.model_copy(deep=True), True

    async def mark_sent(
        self,
        request_id: str,
        extracted_data: dict[str, Any],
        provider_id: str | None = None,
    ) -> NotificationRequest:
        request = self._processing_request(request_id)
        updated = request.model_copy(
            deep=True,
            update={
                "status": RequestStatus.SENT,
                "extracted_data": extracted_data,
                "provider_id": provider_id,
                "error_detail": None,
            },
        )
        self.requests[request_id] = updated
        self.mark_sent_calls += 1
        return updated.model_copy(deep=True)

    async def mark_failed(
        self, request_id: str, error_detail: str
    ) -> NotificationRequest:
        request = self._processing_request(request_id)
        updated = request.model_copy(
            deep=True,
            update={
                "status": RequestStatus.FAILED,
                "error_detail": error_detail,
            },
        )
        self.requests[request_id] = updated
        self.mark_failed_calls += 1
        return updated.model_copy(deep=True)

    def _processing_request(self, request_id: str) -> NotificationRequest:
        request = self.requests.get(request_id)
        if request is None:
            raise KeyError(f"Request {request_id!r} does not exist")
        if request.status is not RequestStatus.PROCESSING:
            raise ValueError(f"Request {request_id!r} is not processing")
        return request


class FakeExtractor:
    def __init__(self, *outcomes: ExtractedNotification | Exception) -> None:
        self._outcomes = deque(outcomes)
        self.calls: list[str] = []

    async def extract(self, user_input: str) -> ExtractedNotification:
        self.calls.append(user_input)
        outcome = self._outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


class FakeSender:
    def __init__(self, *outcomes: str | Exception) -> None:
        self._outcomes = deque(outcomes)
        self.calls: list[tuple[str, str, Literal["email", "sms"]]] = []

    async def send(
        self, *, recipient: str, message: str, channel: Literal["email", "sms"]
    ) -> str:
        self.calls.append((recipient, message, channel))
        outcome = self._outcomes.popleft()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def valid_extraction() -> ExtractedNotification:
    return ExtractedNotification(
        channel="email",
        recipient="ana@example.com",
        body="Hola",
    )


@pytest.mark.asyncio
async def test_processor_sends_valid_request_and_marks_it_sent() -> None:
    repository = FakeRequestRepository()
    created = await repository.create("Enviar email a ana@example.com: Hola")
    extractor = FakeExtractor(valid_extraction())
    sender = FakeSender("provider-1")
    processor = NotificationProcessor(repository, extractor, sender, 1)

    request, acquired = await repository.try_acquire_for_processing(created.id)
    assert acquired and request is not None
    assert request.status is RequestStatus.PROCESSING

    await processor.process(request)

    stored = await repository.get(created.id)
    assert stored is not None
    assert stored.status is RequestStatus.SENT
    assert stored.provider_id == "provider-1"
    assert stored.extracted_data == valid_extraction().model_dump()
    assert extractor.calls == ["Enviar email a ana@example.com: Hola"]
    assert sender.calls == [("ana@example.com", "Hola", "email")]
    assert repository.mark_sent_calls == 1
    assert repository.mark_failed_calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_point", ["extraction", "sending"])
async def test_processor_marks_controlled_failures_without_duplicate_calls(
    failure_point: str,
) -> None:
    repository = FakeRequestRepository()
    created = await repository.create("Enviar email a ana@example.com: Hola")

    if failure_point == "extraction":
        extractor = FakeExtractor(ExtractionError("Extraction unavailable"))
        sender = FakeSender()
        expected_error = "Extraction unavailable"
        expected_sender_calls = 0
    else:
        extractor = FakeExtractor(valid_extraction())
        sender = FakeSender(ProviderError("Provider unavailable"))
        expected_error = "Provider unavailable"
        expected_sender_calls = 1

    processor = NotificationProcessor(repository, extractor, sender, 1)
    request, acquired = await repository.try_acquire_for_processing(created.id)
    assert acquired and request is not None

    await processor.process(request)

    stored = await repository.get(created.id)
    assert stored is not None
    assert stored.status is RequestStatus.FAILED
    assert stored.error_detail == expected_error
    assert len(extractor.calls) == 1
    assert len(sender.calls) == expected_sender_calls
    assert repository.mark_failed_calls == 1
    assert repository.mark_sent_calls == 0


@pytest.mark.asyncio
async def test_processor_can_retry_failed_request_but_not_processing_or_sent_request() -> None:
    repository = FakeRequestRepository()
    created = await repository.create("Enviar email a ana@example.com: Hola")
    extractor = FakeExtractor(ExtractionError("Temporary extraction error"), valid_extraction())
    sender = FakeSender("provider-2")
    processor = NotificationProcessor(repository, extractor, sender, 1)

    first_attempt, acquired = await repository.try_acquire_for_processing(created.id)
    assert acquired and first_attempt is not None
    duplicate, acquired = await repository.try_acquire_for_processing(created.id)
    assert not acquired and duplicate is not None
    assert duplicate.status is RequestStatus.PROCESSING

    await processor.process(first_attempt)
    failed = await repository.get(created.id)
    assert failed is not None
    assert failed.status is RequestStatus.FAILED

    retry, acquired = await repository.try_acquire_for_processing(created.id)
    assert acquired and retry is not None
    await processor.process(retry)

    sent = await repository.get(created.id)
    assert sent is not None
    assert sent.status is RequestStatus.SENT

    already_sent, acquired = await repository.try_acquire_for_processing(created.id)
    assert not acquired and already_sent is not None
    assert already_sent.status is RequestStatus.SENT
    assert len(extractor.calls) == 2
    assert sender.calls == [("ana@example.com", "Hola", "email")]
    assert repository.mark_failed_calls == 1
    assert repository.mark_sent_calls == 1
