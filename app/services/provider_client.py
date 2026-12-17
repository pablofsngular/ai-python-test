from typing import Literal

import httpx
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from tenacity import (
    AsyncRetrying,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

if __package__ and __package__.startswith("app."):
    from ..core.config import settings
else:
    from core.config import settings

from .errors import ProviderError
from .retry import is_retryable_http_error


class _ProviderResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    status: Literal["delivered"]
    provider_id: str

    @field_validator("provider_id")
    @classmethod
    def validate_provider_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("provider_id must not be empty")
        return value


class ProviderClient:
    def __init__(
        self,
        *,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (
            base_url if base_url is not None else settings.provider_base_url
        ).rstrip("/")
        self.api_key = api_key if api_key is not None else settings.provider_api_key
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else settings.http_timeout_seconds
        )
        self._client = client
        if not self.base_url or not self.api_key:
            raise ValueError("Provider base URL and API key must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("Provider timeout must be greater than zero")

    async def send(
        self, *, recipient: str, message: str, channel: Literal["email", "sms"]
    ) -> str:
        payload = {"to": recipient, "message": message, "type": channel}
        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(is_retryable_http_error),
                stop=stop_after_attempt(3),
                wait=wait_exponential(multiplier=0.25, max=2),
                reraise=True,
            ):
                with attempt:
                    response = await self._post(payload)
                    response.raise_for_status()
                    try:
                        result = _ProviderResponse.model_validate(response.json())
                    except (ValueError, ValidationError) as exc:
                        raise ProviderError("Provider returned an invalid response") from exc
                    return result.provider_id
        except httpx.TimeoutException as exc:
            raise ProviderError("Provider request timed out") from exc
        except httpx.TransportError as exc:
            raise ProviderError("Provider transport request failed") from exc
        except httpx.HTTPStatusError as exc:
            raise ProviderError(
                f"Provider returned an unsuccessful HTTP status: {exc.response.status_code}"
            ) from exc

        raise ProviderError("Provider did not produce a response")

    async def _post(self, payload: dict[str, str]) -> httpx.Response:
        endpoint = f"{self.base_url}/v1/notify"
        headers = {"X-API-Key": self.api_key}
        if self._client is not None:
            return await self._client.post(
                endpoint, json=payload, headers=headers, timeout=self.timeout_seconds
            )
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await client.post(endpoint, json=payload, headers=headers)
