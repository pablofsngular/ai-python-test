class ExtractionError(RuntimeError):
    """Raised when an LLM response cannot be extracted or validated."""


class ProviderError(RuntimeError):
    """Raised when a notification cannot be delivered by the provider."""
