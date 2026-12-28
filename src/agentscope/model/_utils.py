# -*- coding: utf-8 -*-
"""Internal utilities for the model module."""
import asyncio
import base64
import inspect
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from typing import Any, Self, TypeAlias
from urllib.parse import urlparse

from pydantic import Field

from ._model_response import ChatResponse, FinishedReason
from ._model_usage import ChatUsage
from .._logging import logger
from .._utils._audio import _finalize_streaming_wav
from ..exception import ModelGenerationError
from ..message import (
    Base64Source,
    DataBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    URLSource,
)


# The name the chat-model adapters record for a tool-call delta that carries
# no name; it is replaced as soon as a delta supplies the real one.
_UNKNOWN_TOOL_NAME = "unknown"

_OPENAI_ENDPOINTS = (
    ("api.openai.com", "openai"),
    ("dashscope", "dashscope"),
    ("deepseek", "deepseek"),
    ("moonshot", "moonshot"),
    ("minimax.io", "minimax"),
    ("minimax.cn", "minimax"),
    ("minimaxi.com", "minimax"),
    ("volces.com", "volcengine"),
    ("bigmodel.cn", "zhipu"),
    ("z.ai", "zhipu"),
    ("generativelanguage.googleapis.com", "gemini"),
    ("openai.azure.com", "azure_openai"),
    ("amazonaws.com", "bedrock"),
    ("api.x.ai", "xai"),
)


def _response_delta(response: ChatResponse) -> ChatResponse:
    """Expose buffered content without sharing mutations or repeating usage."""
    return replace(
        response,
        content=deepcopy(response.content),
        metadata=deepcopy(response.metadata),
        is_last=False,
        usage=None,
    )


def _reraise_masked_cancellation(
    error: Exception,
    task: asyncio.Task | None,
    before: int,
) -> None:
    """Restore a new caller cancellation wrapped by provider cleanup."""
    if task is None or task.cancelling() <= before:
        return
    cancelled = None
    # Explicit chaining can hide cancellation in __context__. Check both
    # links without changing which cause takes priority for error messages.
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    while pending:
        cause = pending.pop()
        if id(cause) in seen:
            continue
        seen.add(id(cause))
        if isinstance(cause, asyncio.CancelledError):
            cancelled = cause
            break
        if isinstance(cause, GeneratorExit):
            # Delegated cleanup can leave only GeneratorExit as the context
            # of an error raised after the new cancellation.
            cancelled = asyncio.CancelledError()
        if cause.__cause__ is not None:
            pending.append(cause.__cause__)
        if cause.__context__ is not None:
            pending.append(cause.__context__)
        if isinstance(cause, BaseExceptionGroup):
            pending.extend(cause.exceptions)
    if cancelled is not None:
        logger.warning(
            "Model stream cleanup failed (%s).",
            type(error).__name__,
        )
        raise cancelled from None


async def _next_model_chunk(
    stream: AsyncIterator[ChatResponse],
) -> ChatResponse:
    """Preserve a read cancellation masked by the provider's own cleanup."""
    task = asyncio.current_task()
    before = task.cancelling() if task is not None else 0
    try:
        return await anext(stream)
    except Exception as error:
        _reraise_masked_cancellation(error, task, before)
        raise


@asynccontextmanager
async def _closing_model_stream(stream: Any) -> AsyncIterator[None]:
    """Await delegated cleanup without masking a pending stream failure."""

    async def close(*, preserve_error: bool) -> None:
        task = asyncio.current_task()
        before = task.cancelling() if task is not None else 0
        try:
            aclose = getattr(stream, "aclose", None)
            if aclose is None:
                return
            result = aclose()
            if inspect.isawaitable(result):
                await result
        except (Exception, asyncio.CancelledError) as error:
            # Awaiting a cancelled worker does not cancel the caller.
            if isinstance(error, asyncio.CancelledError):
                if task is None or task.cancelling() > before:
                    raise
            else:
                _reraise_masked_cancellation(error, task, before)
            if not preserve_error:
                raise
            logger.warning(
                "Model stream cleanup failed (%s).",
                type(error).__name__,
            )

    try:
        yield
    except BaseException as exc:
        # Explicit aclose has no pending failure to protect.
        await close(preserve_error=not isinstance(exc, GeneratorExit))
        raise
    await close(preserve_error=False)


def _openai_provider(base_url: str) -> str:
    """Identify a known compatible endpoint without exposing its URL."""
    try:
        hostname = urlparse(base_url).hostname
        if hostname is None and "://" not in base_url:
            hostname = urlparse(f"//{base_url}").hostname
    except ValueError:
        return "openai"
    host = (hostname or "").rstrip(".").lower()
    for pattern, provider in _OPENAI_ENDPOINTS:
        if "." in pattern:
            if host == pattern or host.endswith(f".{pattern}"):
                return provider
        elif pattern in host:
            return provider
    return "openai"


def _sdk_model_name(
    configured: str,
    kwargs: dict,
    default_body: dict | None = None,
) -> str:
    """Resolve OpenAI and Anthropic SDK model overrides in wire order."""
    # Per-call extra_body replaces the default, even when empty or None.
    body = kwargs.get("extra_body", default_body)
    model = kwargs.get("model", configured)
    if isinstance(body, Mapping):
        model = body.get("model", model)
    return model if isinstance(model, str) else configured


def _response_model(response: Any, field: str = "model") -> str | None:
    """Read a provider-reported model without inferring it from the alias."""
    value = getattr(response, field, None)
    return value if isinstance(value, str) and value else None


def _chat_choice(response: Any) -> Any:
    """Select the same candidate in streaming and non-streaming mode."""
    return next(
        (
            choice
            for choice in getattr(response, "choices", None) or []
            if getattr(choice, "index", 0) == 0
        ),
        None,
    )


def _chat_finish_reason(
    choice: Any,
    provider: str,
    request_id: str | None,
) -> FinishedReason:
    """Validate a terminal choice before accepting any tool arguments."""
    reason = getattr(choice, "finish_reason", None)
    if reason in ("stop", "tool_calls", "function_call"):
        return FinishedReason.COMPLETED
    if reason in ("content_filter", "sensitive"):
        return FinishedReason.CONTENT_FILTER
    if reason == "length":
        return FinishedReason.LENGTH
    detail = reason or "missing finish_reason"
    if choice is None:
        detail = "missing choice zero"
    raise ModelGenerationError(
        f"{provider} generation failed: {detail}.",
        provider=provider,
        reason=reason,
        request_id=request_id,
        retryable=reason == "insufficient_system_resource",
        fallback_allowed=reason not in ("queued", "in_progress"),
    )


async def _iter_chat_choices(
    stream: AsyncIterator[Any],
) -> AsyncIterator[tuple[Any, Any | None, bool]]:
    """Read choice zero to its terminal chunk and retain trailing usage."""
    finished = False
    async for chunk in stream:
        choice = None if finished else _chat_choice(chunk)
        if choice is not None:
            finished = getattr(choice, "finish_reason", None) not in (None, "")
        yield chunk, choice, finished

    # The SDK consumes [DONE] and also stops iterating on transport EOF.
    if not finished:
        raise EOFError("Chat completion stream ended without a finish_reason.")


class _AccTextBlock(TextBlock):
    """The accumulating counterpart of ``TextBlock``, whose ``text`` field
    holds the incremental fragments until they are joined in ``build``."""

    text: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: TextBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`TextBlock`):
                The delta block to collect.
        """
        self.text.append(block.text)

    def build(self) -> TextBlock:
        """Join the fragments into a plain ``TextBlock``."""
        return TextBlock(**{**self.model_dump(), "text": "".join(self.text)})


class _AccThinkingBlock(ThinkingBlock):
    """The accumulating counterpart of ``ThinkingBlock``, whose ``thinking``
    field holds the incremental fragments until they are joined in
    ``build``."""

    thinking: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: ThinkingBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`ThinkingBlock`):
                The delta block to collect.
        """
        self.thinking.append(block.thinking)
        # Provider-specific extras (e.g. Anthropic's ``signature``) are
        # often only emitted on the closing delta of the block.
        for key, value in (block.model_extra or {}).items():
            if value is not None:
                setattr(self, key, value)

    def build(self) -> ThinkingBlock:
        """Join the fragments into a plain ``ThinkingBlock``."""
        return ThinkingBlock(
            **{**self.model_dump(), "thinking": "".join(self.thinking)},
        )


class _AccToolCallBlock(ToolCallBlock):
    """The accumulating counterpart of ``ToolCallBlock``, whose ``input``
    field holds the incremental JSON fragments until they are joined in
    ``build``."""

    name: str
    input: list[str] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, block: ToolCallBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`ToolCallBlock`):
                The delta block to collect.
        """
        self.input.append(block.input)
        # Most providers carry ``name`` on the opening delta only, but some
        # send an empty one first and fill the name in afterwards. The
        # adapters record ``"unknown"`` for a delta without a name, so that
        # placeholder must not win over a name that arrives later.
        if block.name and self.name in ("", _UNKNOWN_TOOL_NAME):
            self.name = block.name

    def build(self) -> ToolCallBlock:
        """Join the fragments into a plain ``ToolCallBlock``."""
        return ToolCallBlock(
            **{**self.model_dump(), "input": "".join(self.input)},
        )


class _AccBase64Source(Base64Source):
    """The accumulating counterpart of ``Base64Source`` for audio streams,
    whose ``data`` field holds the raw decoded bytes of each delta.

    Base64 strings cannot be concatenated directly: a delta whose byte
    length is not a multiple of three is padded with ``=``, and everything
    after that padding is silently dropped on decoding. So each delta is
    decoded on arrival and the bytes are encoded once in ``build``.
    """

    data: list[bytes] = Field(  # type: ignore[assignment]
        default_factory=list,
    )

    def append(self, source: Base64Source) -> None:
        """Decode one delta source and collect its raw bytes.

        Args:
            source (`Base64Source`):
                The delta source to collect.
        """
        if source.data:
            self.data.append(base64.b64decode(source.data))

    def build(self) -> Base64Source:
        """Join the raw bytes and base64-encode them once."""
        data = b"".join(self.data)
        if self.media_type == "audio/wav":
            # The stream began with the placeholder WAV header; now that
            # the buffer is complete, declare its real chunk sizes.
            data = _finalize_streaming_wav(data)
        return Base64Source(
            data=base64.b64encode(data).decode("ascii"),
            media_type=self.media_type,
        )


class _AccDataBlock(DataBlock):
    """The accumulating counterpart of ``DataBlock``.

    Only ``audio/*`` is a streamable delta whose concatenation is
    well-defined. Other media types and URL sources are standalone assets,
    so the latest delta replaces the previous one.
    """

    source: (  # type: ignore[assignment]
        _AccBase64Source | Base64Source | URLSource
    )

    def append(self, block: DataBlock) -> None:
        """Collect one delta block in constant time.

        Args:
            block (`DataBlock`):
                The delta block to collect.
        """
        if block.name is not None:
            self.name = block.name

        source = block.source
        if (
            isinstance(self.source, _AccBase64Source)
            and isinstance(source, Base64Source)
            and source.media_type == self.source.media_type
        ):
            self.source.append(source)

        elif isinstance(source, Base64Source) and source.media_type.startswith(
            "audio/",
        ):
            # A new audio stream starts here, either because this is the
            # first delta or because the media type changed mid-stream.
            self.source = _AccBase64Source(
                data=[],
                media_type=source.media_type,
            )
            self.source.append(source)

        else:
            # Standalone asset: the latest delta replaces the previous one
            self.source = source

    def build(self) -> DataBlock:
        """Join the fragments into a plain ``DataBlock``."""
        source = self.source
        return DataBlock(
            **{
                **self.model_dump(),
                "source": (
                    source.build()
                    if isinstance(source, _AccBase64Source)
                    else source
                ),
            },
        )


_AccBlock: TypeAlias = (
    _AccTextBlock | _AccThinkingBlock | _AccToolCallBlock | _AccDataBlock
)


class _StreamAccumulator:
    """Accumulates the streaming ``ChatResponse`` deltas of one model call.

    Each block keeps its deltas in a fragment list that is joined exactly
    once in ``build``, which makes the accumulation O(n) in the total
    payload size. The ``ChatResponse.append_chat_response`` it replaces
    grows the blocks with ``block.field += delta`` instead, which is
    O(n^2) for large payloads (e.g. tool call arguments of 100k+ chars)
    and can block the event loop long enough to drop the connection.
    """

    def __init__(self) -> None:
        """Initialize an empty accumulator."""
        # Keyed by block id, the insertion order is the block order
        self._blocks: dict[str, _AccBlock] = {}

        self.id: str | None = None
        """The id of the latest delta, if any."""

        self.usage: ChatUsage | None = None
        """The usage of the latest delta that reported one, if any."""

        self.model_name: str | None = None
        self.provider: str | None = None
        self.response_model: str | None = None

        self.finished_reason: FinishedReason = FinishedReason.COMPLETED
        """The finished reason to report in ``build``."""

    @classmethod
    async def collect(
        cls,
        chunks: AsyncIterator[ChatResponse],
    ) -> ChatResponse:
        """Return the explicit final response or combine raw deltas."""
        result = cls()
        async for chunk in chunks:
            if chunk.is_last:
                return chunk
            result.append_chat_response(chunk)
            result.id = chunk.id
        return result.build()

    def append_chat_response(self, chat_response: ChatResponse) -> Self:
        """Collect one delta chunk in constant time per block.

        Args:
            chat_response (`ChatResponse`):
                The streaming delta chunk to collect.
        """
        for block in chat_response.content:
            acc = self._blocks.get(block.id)
            if acc is not None and acc.type != block.type:
                logger.warning(
                    "Block %s changed its type from %s to %s during "
                    "streaming, dropping the accumulated fragments.",
                    block.id,
                    acc.type,
                    block.type,
                )
                acc = None

            if acc is None:
                # Seed the accumulator with every field of the delta, so
                # that the ones it does not accumulate are carried over.
                fields = block.model_dump()
                if isinstance(block, TextBlock):
                    acc = _AccTextBlock(**{**fields, "text": []})
                elif isinstance(block, ThinkingBlock):
                    acc = _AccThinkingBlock(**{**fields, "thinking": []})
                elif isinstance(block, ToolCallBlock):
                    acc = _AccToolCallBlock(**{**fields, "input": []})
                else:
                    # ``source`` is not emptied here, ``append`` replaces
                    # it with a byte accumulator for audio streams.
                    acc = _AccDataBlock(**fields)
                self._blocks[block.id] = acc

            # The type check above guarantees the accumulator and the
            # delta block are of the same kind.
            acc.append(block)  # type: ignore[arg-type]

        if chat_response.usage:
            self.usage = chat_response.usage

        self.model_name = chat_response.get("model_name") or self.model_name
        self.provider = chat_response.get("provider") or self.provider
        self.response_model = (
            chat_response.get("response_model") or self.response_model
        )

        if chat_response.finished_reason != FinishedReason.COMPLETED:
            self.finished_reason = chat_response.finished_reason

        return self

    def build(self) -> ChatResponse:
        """Join the fragments of every block into a final response."""
        kwargs: dict[str, Any] = {}
        if self.id is not None:
            kwargs["id"] = self.id

        return ChatResponse(
            content=[_.build() for _ in self._blocks.values()],
            is_last=True,
            model_name=self.model_name,
            provider=self.provider,
            response_model=self.response_model,
            usage=self.usage,
            finished_reason=self.finished_reason,
            **kwargs,
        )
