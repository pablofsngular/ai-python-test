import asyncio
import logging

if __package__ and __package__.startswith("app."):
    from ..domain import NotificationRequest, RequestRepository
    from ..ports import NotificationExtractorPort, NotificationSenderPort
else:
    from domain import NotificationRequest, RequestRepository
    from ports import NotificationExtractorPort, NotificationSenderPort

from .errors import ExtractionError, ProviderError

logger = logging.getLogger(__name__)


class NotificationProcessor:
    def __init__(
        self,
        repository: RequestRepository,
        extractor: NotificationExtractorPort,
        provider: NotificationSenderPort,
        max_concurrent_tasks: int,
    ) -> None:
        if max_concurrent_tasks <= 0:
            raise ValueError("max_concurrent_tasks must be greater than zero")
        self._repository = repository
        self._extractor = extractor
        self._provider = provider
        self._semaphore = asyncio.Semaphore(max_concurrent_tasks)

    async def process(self, request: NotificationRequest) -> None:
        try:
            async with self._semaphore:
                extracted = await self._extractor.extract(request.user_input)
                if (
                    not extracted.is_valid
                    or extracted.channel is None
                    or extracted.recipient is None
                    or extracted.body is None
                ):
                    raise ExtractionError(
                        "Extraction is incomplete; missing fields: "
                        + ", ".join(extracted.missing_fields)
                    )

                provider_id = await self._provider.send(
                    recipient=extracted.recipient,
                    message=extracted.body,
                    channel=extracted.channel,
                )
                await self._repository.mark_sent(
                    request.id, extracted.model_dump(), provider_id
                )
        except asyncio.CancelledError:
            await self._repository.mark_failed(request.id, "Processing was cancelled")
            raise
        except (ExtractionError, ProviderError) as exc:
            logger.warning("Processing request %s failed: %s", request.id, exc)
            await self._repository.mark_failed(request.id, str(exc))
        except Exception:
            logger.exception("Unexpected error processing request %s", request.id)
            await self._repository.mark_failed(request.id, "Unexpected processing error")
