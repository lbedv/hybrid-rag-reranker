from collections.abc import Iterator
from contextlib import contextmanager
import logging
from typing import Any, Literal, Protocol

from langfuse import Langfuse

from app.core.config import settings


logger = logging.getLogger(__name__)

ObservationType = Literal[
    "generation",
    "embedding",
    "span",
    "agent",
    "tool",
    "chain",
    "retriever",
    "evaluator",
    "guardrail",
]


class ObservationHandle(Protocol):
    def update(self, **kwargs: Any) -> Any: ...


class _NoopObservation:
    def update(self, **kwargs: Any) -> None:
        return None


class TracingService:
    def __init__(self) -> None:
        self._client: Langfuse | None = None
        self._initialization_failed = False
        self._incomplete_keys_warned = False

    def _get_client(self) -> Langfuse | None:
        if self._client is not None or self._initialization_failed:
            return self._client

        public_key = (
            settings.LANGFUSE_PUBLIC_KEY.strip()
            if settings.LANGFUSE_PUBLIC_KEY
            else None
        )
        secret_key = (
            settings.LANGFUSE_SECRET_KEY.strip()
            if settings.LANGFUSE_SECRET_KEY
            else None
        )
        if not public_key and not secret_key:
            return None
        if not public_key or not secret_key:
            if not self._incomplete_keys_warned:
                logger.warning(
                    "Langfuse tracing disabled: both public and secret keys are required"
                )
                self._incomplete_keys_warned = True
            return None

        try:
            self._client = Langfuse(
                public_key=public_key,
                secret_key=secret_key,
                base_url=(settings.LANGFUSE_BASE_URL or "").strip() or None,
            )
        except Exception:
            self._initialization_failed = True
            logger.exception("Langfuse tracing initialization failed; tracing disabled")
        return self._client

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        model: str | None = None,
        input: Any | None = None,
        output: Any | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        client = self._get_client()
        if client is None:
            yield _NoopObservation()
            return

        observation_options: dict[str, Any] = {
            "name": name,
            "as_type": as_type,
        }
        if model is not None:
            observation_options["model"] = model
        if input is not None:
            observation_options["input"] = input
        if output is not None:
            observation_options["output"] = output
        if metadata is not None:
            observation_options["metadata"] = metadata

        with client.start_as_current_observation(**observation_options) as span:
            yield span

    def flush(self) -> None:
        if self._client is None:
            return
        try:
            self._client.flush()
        except Exception:
            logger.exception("Failed to flush Langfuse traces")


def record_token_usage(
    observation: ObservationHandle,
    response: Any,
) -> None:
    usage = getattr(response, "usage", None)
    if usage is None:
        observation.update(metadata={"token_usage_available": False})
        return

    input_tokens = getattr(usage, "prompt_tokens", None)
    if input_tokens is None:
        input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    if output_tokens is None:
        output_tokens = getattr(usage, "output_tokens", None)

    usage_details = {
        key: value
        for key, value in (("input", input_tokens), ("output", output_tokens))
        if isinstance(value, int) and not isinstance(value, bool)
    }
    if usage_details:
        observation.update(usage_details=usage_details)
    else:
        observation.update(metadata={"token_usage_available": False})


tracing = TracingService()
