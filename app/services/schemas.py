from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ExtractedNotification(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    channel: str | None = None
    recipient: str | None = None
    subject: str | None = None
    body: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    is_valid: bool = False

    @field_validator("channel", "recipient", "subject", "body", mode="before")
    @classmethod
    def normalize_text(cls, value: object) -> object:
        if isinstance(value, str):
            normalized = value.strip()
            return normalized or None
        return value

    @field_validator("channel")
    @classmethod
    def normalize_channel(cls, value: str | None) -> str | None:
        return value.casefold() if value is not None else None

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
