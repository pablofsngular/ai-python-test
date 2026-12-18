import asyncio
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status

if __package__ and __package__.startswith("app."):
    from ..domain import (
        RequestCreate,
        RequestCreatedResponse,
        RequestRepository,
        RequestStatusResponse,
    )
    from ..services.processor import NotificationProcessor
    from .dependencies import get_processor, get_repository
else:
    from domain import (
        RequestCreate,
        RequestCreatedResponse,
        RequestRepository,
        RequestStatusResponse,
    )
    from services.processor import NotificationProcessor
    from api.dependencies import get_processor, get_repository

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post(
    "/v1/requests",
    response_model=RequestCreatedResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_request(
    payload: RequestCreate,
    repository: Annotated[RequestRepository, Depends(get_repository)],
) -> RequestCreatedResponse:
    created = await repository.create(payload.user_input)
    return RequestCreatedResponse(id=created.id)


@router.get(
    "/v1/requests/{request_id}",
    response_model=RequestStatusResponse,
    status_code=status.HTTP_200_OK,
)
async def get_request(
    request_id: str,
    repository: Annotated[RequestRepository, Depends(get_repository)],
) -> RequestStatusResponse:
    request = await repository.get(request_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Request not found",
        )
    return RequestStatusResponse(id=request.id, status=request.status)


@router.post(
    "/v1/requests/{request_id}/process",
    response_model=RequestStatusResponse,
    status_code=status.HTTP_202_ACCEPTED,
)
async def process_request(
    request_id: str,
    http_request: Request,
    repository: Annotated[RequestRepository, Depends(get_repository)],
    processor: Annotated[NotificationProcessor, Depends(get_processor)],
) -> RequestStatusResponse:
    request, acquired = await repository.try_acquire_for_processing(request_id)
    if request is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Request not found",
        )

    if acquired:
        processing = processor.process(request)
        try:
            task = asyncio.create_task(processing)
        except Exception:
            processing.close()
            await repository.mark_failed(request_id, "Could not schedule processing")
            raise
        tasks: set[asyncio.Task[None]] = http_request.app.state.processing_tasks
        tasks.add(task)

        def on_done(completed: asyncio.Task[None]) -> None:
            tasks.discard(completed)
            if not completed.cancelled():
                error = completed.exception()
                if error is not None:
                    logger.error(
                        "Background processing failed for request %s",
                        request_id,
                        exc_info=(type(error), error, error.__traceback__),
                    )

        task.add_done_callback(on_done)

    return RequestStatusResponse(id=request.id, status=request.status)