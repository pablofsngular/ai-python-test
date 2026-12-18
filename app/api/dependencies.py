from fastapi import Request

if __package__ and __package__.startswith("app."):
    from ..domain.repository import RequestRepository
    from ..services.processor import NotificationProcessor
else:
    from domain.repository import RequestRepository
    from services.processor import NotificationProcessor


def get_repository(request: Request) -> RequestRepository:
    repository = getattr(request.app.state, "repository", None)
    if repository is None:
        raise RuntimeError("Request repository is not initialized")
    return repository


def get_processor(request: Request) -> NotificationProcessor:
    processor = getattr(request.app.state, "processor", None)
    if processor is None:
        raise RuntimeError("Notification processor is not initialized")
    return processor
