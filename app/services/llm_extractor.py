import re
from typing import Any

import httpx
from json_repair import loads as repair_json
from pydantic import ValidationError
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
from .errors import ExtractionError
from .prompts import build_extraction_messages
from .retry import is_retryable_http_error
from .schemas import ExtractedNotification

_PHONE_CANDIDATE_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])\+?[0-9](?:[0-9 ().-]*[0-9])?(?![A-Za-z0-9])"
)
_RESPONSE_FIELDS = {
    "channel": "channel",
    "type": "channel",
    "method": "channel",
    "recipient": "recipient",
    "to": "recipient",
    "destination": "recipient",
    "body": "body",
    "message": "body",
    "text": "body",
    "subject": "subject",
    "missing_fields": "missing_fields",
    "is_valid": "is_valid",
}


class LLMExtractor:
    def __init__(
        self,
        *,
        llm_base_url: str | None = None,
        llm_api_key: str | None = None,
        llm_model: str | None = None,
        llm_timeout_seconds: float | None = None,
        max_ai_retries: int | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = (
            llm_base_url if llm_base_url is not None else settings.llm_base_url
        ).rstrip("/")
        self.api_key = llm_api_key if llm_api_key is not None else settings.llm_api_key
        self.model = llm_model if llm_model is not None else settings.llm_model
        self.timeout_seconds = (
            llm_timeout_seconds
            if llm_timeout_seconds is not None
            else settings.llm_timeout_seconds
            if settings.llm_timeout_seconds is not None
            else settings.http_timeout_seconds
        )
        self.max_retries = (
            max_ai_retries if max_ai_retries is not None else settings.max_ai_retries
        )
        self._client = client

        if not self.base_url:
            raise ValueError("LLM base URL must not be empty")
        if not self.model:
            raise ValueError("LLM model must not be empty")
        if self.timeout_seconds <= 0:
            raise ValueError("LLM timeout must be greater than zero")
        if self.max_retries < 0:
            raise ValueError("LLM max_ai_retries cannot be negative")

    async def extract(self, user_input: str) -> ExtractedNotification:
        request_payload: dict[str, Any] = {
            "model": self.model,
            "messages": build_extraction_messages(user_input),
        }
        headers = {"X-API-Key": self.api_key}

        try:
            async for attempt in AsyncRetrying(
                retry=retry_if_exception(is_retryable_http_error),
                stop=stop_after_attempt(self.max_retries + 1),
                wait=wait_exponential(multiplier=0.25, max=2),
                reraise=True,
            ):
                with attempt:
                    response = await self._post(request_payload, headers)
                    response.raise_for_status()
                    extracted = self._parse_response(response)
                    self._validate_recipient_grounding(extracted, user_input)
                    return extracted
        except httpx.TimeoutException as exc:
            raise ExtractionError("LLM request timed out") from exc
        except httpx.TransportError as exc:
            raise ExtractionError("LLM transport request failed") from exc
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            raise ExtractionError(
                f"LLM returned an unsuccessful HTTP status: {status_code}"
            ) from exc

        raise ExtractionError("LLM extraction did not produce a response")

    async def _post(
        self, payload: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        endpoint = f"{self.base_url}/v1/ai/extract"
        if self._client is not None:
            return await self._client.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=self.timeout_seconds,
            )

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            return await client.post(endpoint, json=payload, headers=headers)

    @staticmethod
    def _parse_response(response: httpx.Response) -> ExtractedNotification:
        try:
            response_data = response.json()
        except ValueError as exc:
            raise ExtractionError("LLM response was not valid JSON") from exc

        try:
            content = response_data["choices"][0]["message"]["content"]
        except (IndexError, KeyError, TypeError) as exc:
            raise ExtractionError(
                "LLM response did not contain choices[0].message.content"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise ExtractionError("LLM response content was empty or not text")

        try:
            extracted_data = repair_json(content)
        except (TypeError, ValueError) as exc:
            raise ExtractionError("LLM response content could not be repaired") from exc

        if not isinstance(extracted_data, dict):
            raise ExtractionError("LLM response content was not a JSON object")

        normalized_data: dict[str, Any] = {}
        for key, value in extracted_data.items():
            field = (
                _RESPONSE_FIELDS.get(key.casefold()) if isinstance(key, str) else None
            )
            if field is None:
                continue
            if field in normalized_data and normalized_data[field] != value:
                raise ExtractionError(
                    f"LLM response contained conflicting values for {field}"
                )
            normalized_data[field] = value

        try:
            extracted = ExtractedNotification.model_validate(normalized_data)
        except ValidationError as exc:
            error_fields = sorted(
                {
                    ".".join(str(part) for part in error["loc"])
                    for error in exc.errors()
                }
            )
            fields = ", ".join(error_fields) if error_fields else "model-level data"
            raise ExtractionError(
                "LLM response failed ExtractedNotification validation "
                f"(invalid field(s): {fields})"
            ) from exc

        if not extracted.is_valid:
            raise ExtractionError(
                "Extraction is incomplete; missing fields: "
                + ", ".join(extracted.missing_fields)
            )
        return extracted

    @staticmethod
    def _validate_recipient_grounding(
        extracted: ExtractedNotification, user_input: str
    ) -> None:
        if extracted.recipient is None:
            return

        if extracted.channel == "email":
            email_characters = r"A-Za-z0-9!#$%&'*+/=?^_`{|}~@-"
            recipient_pattern = re.compile(
                r"(?<![." + email_characters + r"])"
                + re.escape(extracted.recipient)
                + r"(?![" + email_characters + r"])"
                + r"(?!\.[." + email_characters + r"])",
                re.IGNORECASE,
            )
            grounded = recipient_pattern.search(user_input) is not None
        elif extracted.channel == "sms":
            recipient_digits = "".join(
                character for character in extracted.recipient if character.isdigit()
            )
            grounded = any(
                "".join(
                    character for character in match.group() if character.isdigit()
                )
                == recipient_digits
                for match in _PHONE_CANDIDATE_PATTERN.finditer(user_input)
            )
        else:
            raise ExtractionError("Extracted notification channel is unsupported")

        if not grounded:
            raise ExtractionError(
                "Extracted recipient was not present in the user input"
            )
