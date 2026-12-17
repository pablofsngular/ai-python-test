import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

if __package__:
    from .api.routes import router
    from .core.config import settings
    from .core.logging import setup_logging
    from .domain import InMemoryRequestRepository
    from .services import LLMExtractor, NotificationProcessor, ProviderClient
else:
    from api.routes import router
    from core.config import settings
    from core.logging import setup_logging
    from domain import InMemoryRequestRepository
    from services import LLMExtractor, NotificationProcessor, ProviderClient


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    setup_logging()
    application.state.repository = InMemoryRequestRepository()
    application.state.processing_tasks = set()
    application.state.processor = NotificationProcessor(
        application.state.repository,
        LLMExtractor(),
        ProviderClient(),
        settings.max_concurrent_tasks,
    )
    try:
        yield
    finally:
        tasks = application.state.processing_tasks
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)


app = FastAPI(title=settings.app_name, lifespan=lifespan)
app.include_router(router)
