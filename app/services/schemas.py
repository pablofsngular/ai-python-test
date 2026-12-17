import re
from typing import Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationInfo,
    field_validator,
    model_validator,
)

_EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+"
    r"(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*@"
    r"(?:[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?\.)+"
    r"[A-Za-z]{2,63}"
)
_PHONE_PATTERN = re.compile(r"\+?[0-9](?:[0-9 ().-]*[0-9])?")
_CONTROL_CHARACTER_PATTERN = re.compile(r"[\x00-\x09\x0b-\x1f\x7f]")
_INVISIBLE_SEPARATOR_PATTERN = re.compile("[\u200b\u2060\ufeff]")
_PROMPT_INJECTION_PATTERN = re.compile(
    r"<\|(?:im_start|im_sep|system|developer|assistant)\|>"
    r"|(?m:^\s*(?:system|developer)\s*:)"
    r"|(?m:^\s*\[(?:system|developer)\]\s*)"
    r"|\b(?:ignore|disregard|forget|override)\s+"
    r"(?:(?:all|any|the)\s+)?"
    r"(?:(?:previous|prior|above|system|developer)\s+)?instructions?\b"
    r"|\b(?:ignore|disregard|override)\s+(?:the\s+)?"
    r"(?:system|developer)\s+(?:prompt|instructions?)\b"
    r"|\b(?:reveal|expose|show|print|disclose)\s+"
    r"(?:(?:your|the)\s+)?(?:system\s+prompt|secrets?|api\s+keys?|configuration)\b"
    r"|\b(?:you\s+are\s+now|act\s+as|pretend\s+to\s+be)\s+"
    r"(?:the\s+)?(?:system|assistant|developer)\b"
    r"|\b(?:ignora|omite|desatiende)\s+"
    r"(?:(?:todas?\s+)?(?:las?\s+)?(?:instrucciones?|reglas?)\s+"
    r"(?:anteriores|previas|del sistema))\b"
    r"|\b(?:revela|muestra|expón)\s+"
    r"(?:(?:el|la|los|las)\s+)?"
    r"(?:prompt\s+del\s+sistema|secretos?|configuración|claves?\s+de\s+api)\b"
    r"|\b(?:ahora\s+eres|actúa\s+como)\s+"
    r"(?:el\s+)?(?:sistema|asistente|desarrollador)\b",
    re.IGNORECASE,
)


class ExtractedNotification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    channel: Literal["email", "sms"] | None = None
    recipient: str | None = None
    subject: str | None = None
    body: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    is_valid: bool = False

    @field_validator("channel", "recipient", "subject", "body", mode="before")
    @classmethod
    def normalize_text(cls, value: object, info: ValidationInfo) -> object:
        if isinstance(value, str):
            normalized = value.replace("\r\n", "\n").replace("\r", "\n")
            normalized = _INVISIBLE_SEPARATOR_PATTERN.sub("", normalized)
            if info.field_name == "channel":
                normalized = re.sub(r"[ \t]+", " ", normalized).strip().casefold()
            elif info.field_name == "body":
                normalized = _CONTROL_CHARACTER_PATTERN.sub(" ", normalized)
                normalized = "\n".join(
                    re.sub(r" {2,}", " ", line).strip()
                    for line in normalized.split("\n")
                )
                normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
            else:
                normalized = re.sub(r"[ \t]+", " ", normalized).strip()
            return normalized or None
        return value

    @field_validator("channel", "recipient", "subject")
    @classmethod
    def reject_line_breaks(cls, value: str | None) -> str | None:
        if value is not None and ("\n" in value or "\t" in value):
            raise ValueError("field must not contain line breaks or tabs")
        return value

    @field_validator("channel", "recipient", "subject", "body")
    @classmethod
    def reject_prompt_injection(cls, value: str | None) -> str | None:
        if value is not None and _PROMPT_INJECTION_PATTERN.search(value):
            raise ValueError("field contains instruction-like text")
        return value

    @field_validator("recipient")
    @classmethod
    def validate_channel_recipient(
        cls, value: str | None, info: ValidationInfo
    ) -> str | None:
        if value is None:
            return value

        channel = info.data.get("channel")
        if channel == "email" and _EMAIL_PATTERN.fullmatch(value) is None:
            raise ValueError("recipient must be a valid email address for email")
        if channel == "sms":
            digit_count = sum(
                character.isascii() and character.isdigit() for character in value
            )
            if _PHONE_PATTERN.fullmatch(value) is None or not 7 <= digit_count <= 15:
                raise ValueError("recipient must be a valid phone number for sms")
        return value

    @model_validator(mode="after")
    def update_validation_state(self) -> Self:
        missing_fields: list[str] = []
        if self.channel is None:
            missing_fields.append("channel")
        if self.recipient is None:
            missing_fields.append("recipient")
        if self.body is None:
            missing_fields.append("body")
        self.missing_fields = missing_fields
        self.is_valid = not self.missing_fields
        return self
