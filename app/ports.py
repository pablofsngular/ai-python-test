from __future__ import annotations

from typing import TYPE_CHECKING, Literal, Protocol

if TYPE_CHECKING:
    from .services.schemas import ExtractedNotification


class NotificationExtractorPort(Protocol):
    async def extract(self, user_input: str) -> ExtractedNotification: ...


class NotificationSenderPort(Protocol):
    async def send(
        self, *, recipient: str, message: str, channel: Literal["email", "sms"]
    ) -> str: ...
