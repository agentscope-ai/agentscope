# -*- coding: utf-8 -*-
"""The OpenAI Responses API chat model implementation."""
from collections import OrderedDict
from datetime import datetime
from typing import Literal, Any, AsyncGenerator, List, TYPE_CHECKING, Type

from pydantic import Field

from . import _oauth
from .._oauth import client_for
from .._utils import (
    _openai_provider,
    _response_model,
    _sdk_model_name,
    _StreamAccumulator,
)
from ..._utils._common import _generate_id
from .._base import ChatModelBase, _TOOL_CHOICE_LITERAL_MODES
from .._content_block import (
    _enum_name,
    _normalize_openai_compatible_content_error,
)
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from ...credential import OpenAICredential, OpenAIOAuthCredential
from ...exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from ...formatter import FormatterBase, OpenAIResponseFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...tool import ToolChoice

if TYPE_CHECKING:
    from openai.types.responses import Response
    from openai.types.responses import ResponseStreamEvent
    from openai import AsyncStream
else:
    Response = Any
    ResponseStreamEvent = Any
    AsyncStream = Any

# kwargs accepted by Chat Completions but NOT by the Responses API.
_RESPONSES_UNSUPPORTED_KWARGS = frozenset({"modalities", "audio"})
_PENDING_STATUSES = ("queued", "in_progress")
_RESPONSE_REVIEW_ERROR_CODES = frozenset(
    {
        "BIO_POLICY",
        "MISALIGNMENT_POLICY_VIOLATION",
    },
)
_RESPONSE_BLOCK_ERROR_CODES = _RESPONSE_REVIEW_ERROR_CODES | {
    "IMAGE_CONTENT_POLICY_VIOLATION",
}


def _openai_response_error(
    error: Any,
    *,
    request_id: str | None,
    partial_output: bool = False,
) -> ContentBlockedError | None:
    """Build an error from a recognized Responses API safety code.

    Return ``None`` for a missing or unrecognized ``error.code``; do not
    classify error text. The returned error has UNKNOWN phase because the
    code alone does not establish whether input or output was blocked.
    Copy the caller's ``request_id`` and ``partial_output`` flag unchanged;
    the latter indicates output emitted before this signal. Mark policy
    review stops explicitly; the shared exception does not classify codes.
    """
    code = _enum_name(getattr(error, "code", None))
    if code not in _RESPONSE_BLOCK_ERROR_CODES:
        return None
    message = getattr(error, "message", None)
    return ContentBlockedError(
        message or f"OpenAI blocked the response: {code}.",
        phase=ContentBlockedPhase.UNKNOWN,
        provider="openai",
        original_code=code.casefold(),
        request_id=request_id,
        partial_output=partial_output,
        requires_review=code in _RESPONSE_REVIEW_ERROR_CODES,
    )


def _unfinished_call(item: Any, previous: str | None) -> str | None:
    """Keep an unfinished call visible even if a snapshot omits it."""
    if getattr(item, "type", None) == "function_call":
        status = getattr(item, "status", None)
        if status in _PENDING_STATUSES:
            return status
        if isinstance(status, str) and status != "completed":
            return previous or status
    return previous


def _response_finish_reason(
    response: Any,
    event_type: str | None = None,
    call_status: str | None = None,
) -> FinishedReason:
    """Require a terminal status consistent with the stream event."""
    status = getattr(response, "status", None)
    request_id = getattr(response, "id", None)
    details = getattr(response, "incomplete_details", None)
    reason = getattr(details, "reason", None)
    error = getattr(response, "error", None)
    if error is None and (
        event_type is None or event_type == f"response.{status}"
    ):
        if status == "completed" and reason is None:
            for item in getattr(response, "output", None) or []:
                call_status = _unfinished_call(item, call_status)
            if call_status is not None:
                raise ModelGenerationError(
                    f"OpenAI response '{request_id}' contains a function "
                    f"call with status '{call_status}'.",
                    provider="openai",
                    reason=call_status,
                    request_id=request_id,
                    fallback_allowed=call_status not in _PENDING_STATUSES,
                )
            return FinishedReason.COMPLETED
        if status == "incomplete":
            if reason == "max_output_tokens":
                return FinishedReason.LENGTH
            if reason == "content_filter":
                return FinishedReason.CONTENT_FILTER

    if status == "failed":
        code = error.code if error else None
        message = f"{code}: {error.message}" if error else "no error details"
        raise ModelGenerationError(
            f"OpenAI response '{request_id}' failed: {message}",
            provider="openai",
            reason=code or status,
            request_id=request_id,
            retryable=code == "server_error",
        )

    raise ModelGenerationError(
        f"OpenAI response '{request_id}' ended with status '{status}' "
        f"(reason={reason}, event={event_type}).",
        provider="openai",
        reason=reason if status == "incomplete" and reason else status,
        request_id=request_id,
        fallback_allowed=status not in _PENDING_STATUSES,
    )


def _openai_response_block_error(
    response: Any,
    *,
    partial_output: bool = False,
    include_refusal: bool = False,
    include_content_filter: bool = True,
) -> ContentBlockedError | None:
    """Build an error from explicit signals on a full Responses object.

    Inspect the content-filter incomplete reason, then the safety error
    object, then refusal content parts when ``include_refusal=True``.
    Content filters and safety codes require ``include_content_filter``.
    They do not depend on the refusal option. Ordinary
    response text is never scanned for refusal phrases.

    Return ``None`` if no supported signal is present. Otherwise use the
    response ID and copy ``partial_output``, which the caller sets if output
    was emitted before this signal. This helper does not consume a stream
    or raise the returned error.
    """
    request_id = getattr(response, "id", None)
    details = getattr(response, "incomplete_details", None)
    reason = _enum_name(getattr(details, "reason", None))
    if include_content_filter and reason == "CONTENT_FILTER":
        return ContentBlockedError(
            "OpenAI filtered the generated response.",
            phase=ContentBlockedPhase.OUTPUT,
            provider="openai",
            original_code="content_filter",
            request_id=request_id,
            partial_output=partial_output,
        )

    error = _openai_response_error(
        getattr(response, "error", None),
        request_id=request_id,
        partial_output=partial_output,
    )
    if include_content_filter and error is not None:
        return error

    if include_refusal:
        for item in getattr(response, "output", []) or []:
            if getattr(item, "type", None) != "message":
                continue
            for part in getattr(item, "content", []) or []:
                if getattr(part, "type", None) != "refusal":
                    continue
                refusal = getattr(part, "refusal", None)
                return ContentBlockedError(
                    refusal or "OpenAI refused to generate the response.",
                    phase=ContentBlockedPhase.OUTPUT,
                    provider="openai",
                    original_code="refusal",
                    request_id=request_id,
                    partial_output=partial_output,
                )

    return None


def _dump_reasoning_item(item: Any) -> dict[str, Any]:
    """Serialize a Responses API reasoning item for history replay.

    ``exclude_none=True`` avoids emitting optional response-only fields as
    explicit ``null`` values, which some Responses-compatible APIs reject
    when the item is replayed as input.

    Args:
        item (`Any`):
            The reasoning item returned by the OpenAI SDK.

    Returns:
        `dict[str, Any]`:
            The JSON-safe item dictionary.
    """
    return item.model_dump(
        mode="json",
        exclude_none=True,
    )


def _with_thinking_replay(response: ChatResponse) -> ChatResponse:
    """Track each part from its first delta, before the final item arrives."""
    if any(isinstance(b, ThinkingBlock) for b in response.content):
        response.metadata["agentscope.thinking_replay_fields"] = [
            "reasoning_item_id",
            "reasoning_item_raw",
        ]
    return response


class OpenAIResponseModel(ChatModelBase):
    """The OpenAI Responses API chat model.

    Compared with the Chat Completions API, the Responses API provides
    first-class streaming events for reasoning / thinking, text output
    and function-call arguments, which makes it a natural fit for models
    that expose chain-of-thought reasoning (e.g. ``o3``, ``o4-mini``).
    """

    _provider = "openai"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the OpenAI Response API model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description="The maximum number of output tokens.",
            gt=0,
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description=(
                "None and True forward reasoning_effort as reasoning.effort "
                "when it is set, including 'none'. If reasoning_effort is "
                "unset, neither adds reasoning parameters; the provider "
                "default applies. False overrides reasoning.effort with "
                "'none' to request that reasoning be disabled."
            ),
        )

        reasoning_effort: (
            Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
            | None
        ) = Field(
            default=None,
            title="Reasoning Effort",
            description=(
                "Controls the depth of reasoning for reasoning models "
                "(e.g. o3, o4-mini, gpt-5.5). Supported values are "
                "model-dependent and may include: none, minimal, low, "
                "medium, high, xhigh, max."
            ),
            json_schema_extra={
                "x-reset-hidden-on-change": {"thinking_enable": None},
            },
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=2,
        )

    type: Literal["openai_response"] = "openai_response"
    """The type of the chat model."""

    def __init__(
        self,
        credential: OpenAICredential | OpenAIOAuthCredential,
        model: str,
        parameters: "OpenAIResponseModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 200000,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_refusal: bool = False,
        raise_on_content_filter: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the OpenAI Responses API chat model.

        Args:
            credential (`OpenAICredential | OpenAIOAuthCredential`):
                An API key or a local ChatGPT plan registration.
            model (`str`):
                The OpenAI model name, e.g. ``o3`` or ``o4-mini``.
            parameters (`OpenAIResponseModel.Parameters | None`, defaults \
            to `None`):
                The OpenAI Responses API parameters. When ``None``, the
                default parameters will be used.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the OpenAI Responses API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `200000`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the OpenAI Responses API. When ``None``, an
                ``OpenAIResponseFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``openai.AsyncClient``
                (e.g. ``timeout``, ``default_headers``, ``http_client``).
            raise_on_refusal (`bool`, defaults to `False`):
                Whether an explicit OpenAI refusal should raise a
                ``ContentBlockedError`` instead of remaining normal output.
            raise_on_content_filter (`bool`, defaults to `False`):
                Raise ``ContentBlockedError`` for supported filter signals.
                Disabled by default. See ``ChatModelBase.__init__`` for
                compatibility, structured-output, and stream retry limits.
        """
        super().__init__(
            credential=credential,
            model=model,
            parameters=parameters or self.Parameters(),
            stream=stream,
            max_retries=max_retries,
            max_continuations=max_continuations,
            retry_delay=retry_delay,
            context_size=context_size,
            raise_on_content_filter=raise_on_content_filter,
            raise_on_refusal=raise_on_refusal,
        )
        self.formatter = formatter or OpenAIResponseFormatter()
        self.client_kwargs = client_kwargs or {}

        import openai

        if isinstance(credential, OpenAIOAuthCredential):
            self.allow_agent_recovery = False
            self.client = client_for(credential, self.client_kwargs)
        else:
            # ChatModelBase owns the retry budget; disable the SDK's own
            # retries unless client_kwargs explicitly overrides it.
            client_options: dict[str, Any] = {
                "max_retries": 0,
                **self.client_kwargs,
            }
            self.client = openai.AsyncClient(
                api_key=credential.api_key.get_secret_value(),
                organization=credential.organization,
                base_url=credential.base_url,
                **client_options,
            )
            if self._provider == "openai":
                self._provider = _openai_provider(str(self.client.base_url))

    def _should_skip_continuation(self, kwargs: dict) -> bool:
        """Avoid replaying history into a server-managed conversation."""
        body = kwargs.get("extra_body") or {}
        return any(
            body.get(key, kwargs.get(key)) is not None
            for key in ("conversation", "previous_response_id")
        ) or super()._should_skip_continuation(kwargs)

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        import openai

        return (
            _oauth.TemporaryFailure,
            openai.APIConnectionError,
            openai.APITimeoutError,
            openai.RateLimitError,
            openai.InternalServerError,
        )

    @classmethod
    def _get_structured_output_fallback_exceptions(
        cls,
    ) -> tuple[Type[Exception], ...]:
        import openai

        return (openai.BadRequestError,)

    def _normalize_exception(self, error: Exception) -> Exception:
        """Normalize structured OpenAI Responses content-filter errors."""
        if not self.raise_on_content_filter:
            return error
        normalized = _normalize_openai_compatible_content_error(
            error,
            provider="openai",
            blocked_codes={
                code.casefold() for code in _RESPONSE_BLOCK_ERROR_CODES
            },
            phase=ContentBlockedPhase.UNKNOWN,
        )
        if normalized is not None:
            normalized.requires_review = (
                _enum_name(normalized.original_code)
                in _RESPONSE_REVIEW_ERROR_CODES
            )
            return normalized
        return error

    def _request_model_name(self, kwargs: dict) -> str:
        """Resolve the model name after SDK overrides."""
        return _sdk_model_name(self.model, kwargs)

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        **generate_kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the OpenAI Responses API.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                A list of input items for the Responses API.
            tools (`list[dict]`, default `None`):
                The tools JSON schemas.
            tool_choice (`ToolChoice | None`, optional):
                Controls which (if any) tool is called by the model.
            **generate_kwargs (`Any`):
                Extra keyword arguments forwarded to the API.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                A ``ChatResponse`` when streaming is disabled, or an async
                generator of ``ChatResponse`` objects when streaming is
                enabled.
        """
        oauth = isinstance(self.credential, OpenAIOAuthCredential)
        if oauth:
            _oauth.check_inputs(messages)
        try:
            formatted_messages = await self.formatter.format(messages)
        except Exception:
            if oauth:
                raise _oauth.failure("invalid_input") from None
            raise

        api_kwargs: dict[str, Any] = {
            "model": model_name,
            "input": formatted_messages,
            "stream": self.stream,
        }

        if self.parameters.max_tokens is not None:
            api_kwargs["max_output_tokens"] = self.parameters.max_tokens

        if self.parameters.temperature is not None:
            api_kwargs["temperature"] = self.parameters.temperature

        if self.parameters.thinking_enable is False:
            api_kwargs["reasoning"] = {"effort": "none"}
        elif self.parameters.reasoning_effort is not None:
            api_kwargs["reasoning"] = {
                "effort": self.parameters.reasoning_effort,
            }

        # The Responses API does not yet support audio output
        # (modalities / audio params).  Strip them so callers that
        # mistakenly pass Chat-Completions-style audio kwargs don't
        # trigger a TypeError.
        # https://developers.openai.com/api/docs/guides/migrate-to-responses
        api_kwargs.update(
            {
                k: v
                for k, v in generate_kwargs.items()
                if k not in _RESPONSES_UNSUPPORTED_KWARGS
            },
        )

        if oauth:
            try:
                _oauth.prepare(api_kwargs, generate_kwargs)
                self._validate_tool_choice(tool_choice, tools)
                functions, _ = self._format_tools(tools, None)
                policy = _oauth.ToolPolicy(functions or [], tool_choice)
            except (ValueError, KeyError, TypeError):
                raise _oauth.failure("invalid_tool_choice") from None
            policy.apply(api_kwargs)
            started = datetime.now()
            response = await _oauth.create(
                self.client,
                self.credential,
                api_kwargs,
                self._normalize_exception,
            )
            chunks = _oauth.guarded(
                self._parse_stream_response(started, response, policy),
            )
            if self.stream:
                return chunks
            return _with_thinking_replay(
                await _StreamAccumulator.collect(chunks),
            )

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)
        if fmt_tools is not None:
            api_kwargs["tools"] = fmt_tools
        if fmt_tool_choice is not None:
            api_kwargs["tool_choice"] = fmt_tool_choice

        start_datetime = datetime.now()
        response = await self.client.responses.create(**api_kwargs)

        if self.stream:
            return self._parse_stream_response(start_datetime, response)

        return self._parse_completion_response(start_datetime, response)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: "AsyncStream[ResponseStreamEvent]",
        policy: _oauth.ToolPolicy | None = None,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the OpenAI Responses API streaming response.

        Each event yields only the *delta* content produced by that event so
        that the base ``ChatModelBase.__call__`` can accumulate the full
        response. Use a local id until the provider supplies a response id,
        usually in the ``response.created`` event.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`AsyncStream[ResponseStreamEvent]`):
                The OpenAI Responses API async stream object.
            policy (`ToolPolicy`, optional):
                Validate calls against the subscription request.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``.
                The base class ``__call__`` accumulates them and emits the
                final ``is_last=True`` chunk.
        """
        import openai

        usage: ChatUsage | None = None
        response_id: str = _generate_id()
        text_block_ids: dict[tuple[str, int], str] = {}
        reasoning_block_ids: dict[str, dict[tuple[str, int], str]] = {}
        # Track the call identity and latest snapshot by Responses item id.
        tool_call_mapping: dict = OrderedDict()
        emitted_tool_calls: set[str] = set()
        call_status = None
        has_output = False
        finished = False

        def stream_finish_reason(event: ResponseStreamEvent) -> FinishedReason:
            """Preserve the SDK failure details for stream consumers."""
            try:
                reason = _response_finish_reason(
                    event.response,
                    event.type,
                    call_status,
                )
            except ModelGenerationError as exc:
                if event.type != "response.failed":
                    raise
                error = event.response.error
                raise exc from openai.APIError(
                    message=error.message if error else str(exc),
                    request=stream.response.request,
                    body=error.model_dump() if error else None,
                )
            if policy:
                policy.finish(
                    event.response.output or [],
                    complete=reason == FinishedReason.COMPLETED,
                )
            return reason

        def append_pending_calls(
            chunk: ChatResponse,
            output: list | None = None,
        ) -> None:
            # Calls can appear only in the terminal snapshot.
            for item in output or []:
                if item.type == "function_call":
                    tool_call_mapping[item.id] = (
                        item.call_id,
                        item.name,
                        item.arguments or "",
                    )
            for item_id, (call_id, name, args) in tool_call_mapping.items():
                if item_id not in emitted_tool_calls:
                    chunk.append_tool_call(
                        block_id=call_id,
                        name=name,
                        input=args,
                    )

        async with response as stream:
            async for event in stream:
                if finished:
                    continue
                event_type = event.type
                snapshot = getattr(event, "response", None)
                response_id = getattr(snapshot, "id", None) or response_id
                if policy:
                    policy.observe(event)
                if event_type in {
                    "response.failed",
                    "response.incomplete",
                    "response.completed",
                }:
                    blocked_error = _openai_response_block_error(
                        event.response,
                        include_content_filter=self.raise_on_content_filter,
                        partial_output=has_output,
                        include_refusal=self.raise_on_refusal,
                    )
                    if blocked_error is not None:
                        raise blocked_error

                # Preserve SDK errors separately from failed generations.
                if event_type == "error":
                    if self.raise_on_content_filter:
                        blocked_error = _openai_response_error(
                            event,
                            request_id=response_id,
                            partial_output=has_output,
                        )
                        if blocked_error is not None:
                            raise blocked_error
                    raise openai.APIError(
                        message=event.message,
                        request=stream.response.request,
                        body=event.model_dump(),
                    )

                if (
                    event_type == "response.refusal.delta"
                    and self.raise_on_refusal
                ):
                    raise ContentBlockedError(
                        "OpenAI refused to generate the response.",
                        phase=ContentBlockedPhase.OUTPUT,
                        provider="openai",
                        original_code="refusal",
                        request_id=response_id,
                        partial_output=has_output,
                    )

                delta_res = ChatResponse(
                    response_model=_response_model(snapshot),
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                if event_type in {
                    "response.reasoning_summary_text.delta",
                    "response.reasoning_text.delta",
                }:
                    # Summary and raw reasoning are distinct representations
                    # and can both contain multiple parts for the same item.
                    part_index = (
                        event.summary_index
                        if event_type
                        == "response.reasoning_summary_text.delta"
                        else event.content_index
                    )
                    delta_res.append_thinking(
                        event.delta,
                        block_id=reasoning_block_ids.setdefault(
                            event.item_id,
                            {},
                        ).setdefault(
                            (event_type, part_index),
                            _generate_id(),
                        ),
                    )

                elif event_type in (
                    "response.output_text.delta",
                    "response.refusal.delta",
                ):
                    # Keep message content parts separate while accumulating
                    # fragmented deltas into their original ordered blocks.
                    delta_res.append_text(
                        event.delta,
                        block_id=text_block_ids.setdefault(
                            (event.item_id, event.content_index),
                            _generate_id(),
                        ),
                    )

                elif event_type == "response.output_item.done":
                    call_status = _unfinished_call(event.item, call_status)

                elif event_type == "response.output_item.added":
                    item = event.item
                    if getattr(item, "type", None) == "function_call":
                        if getattr(item, "status", None) == "incomplete":
                            call_status = call_status or "incomplete"
                        # item.call_id (call_xxx) is used as ToolCallBlock.id
                        # so the formatter can echo it back as
                        # function_call.call_id / function_call_output.call_id.
                        # Only record the mapping here — do NOT emit an
                        # empty-input delta so downstream consumers don't see
                        # a leading no-op chunk. The block is created on the
                        # first argument delta below, or on the arguments-done
                        # event when the call carries no arguments at all.
                        tool_call_mapping[item.id] = (
                            item.call_id,
                            getattr(item, "name", "") or "unknown",
                            getattr(item, "arguments", "") or "",
                        )

                elif event_type == "response.function_call_arguments.delta":
                    item_id = event.item_id
                    if item_id in tool_call_mapping and event.delta:
                        call_id, name, _ = tool_call_mapping[item_id]
                        emitted_tool_calls.add(item_id)
                        delta_res.append_tool_call(
                            block_id=call_id,
                            name=name,
                            input=event.delta,
                        )

                elif event_type == "response.function_call_arguments.done":
                    # A call without arguments streams no argument deltas, so
                    # the block would never be created above; close it with
                    # the empty object the non-streaming response carries.
                    item_id = event.item_id
                    if (
                        item_id in tool_call_mapping
                        and item_id not in emitted_tool_calls
                    ):
                        call_id, name, _ = tool_call_mapping[item_id]
                        emitted_tool_calls.add(item_id)
                        delta_res.append_tool_call(
                            block_id=call_id,
                            name=name,
                            input=event.arguments or "{}",
                        )

                elif event_type in {
                    "response.completed",
                    "response.incomplete",
                    "response.failed",
                    "response.cancelled",
                }:
                    finished = True
                    resp = event.response
                    delta_res.finished_reason = stream_finish_reason(event)
                    if (
                        policy
                        or delta_res.finished_reason == FinishedReason.LENGTH
                    ):
                        append_pending_calls(delta_res, resp.output)
                    if getattr(resp, "usage", None):
                        u = resp.usage
                        details = getattr(u, "input_tokens_details", None)
                        usage = ChatUsage(
                            input_tokens=u.input_tokens or 0,
                            output_tokens=u.output_tokens or 0,
                            time=(
                                datetime.now() - start_datetime
                            ).total_seconds(),
                            cache_input_tokens=getattr(
                                details,
                                "cached_tokens",
                                0,
                            )
                            or 0
                            if details
                            else 0,
                        )
                    # Attach reasoning item id metadata from the completed
                    # response so the formatter can echo it back in
                    # multi-turn history. The Responses API requires every
                    # function_call item to be accompanied by its preceding
                    # reasoning item (see the function-calling guide); the
                    # reasoning item may have an empty summary when the model
                    # does not expose it (e.g. o1/o4-mini as of 2026-05).
                    for output_item in getattr(resp, "output", []):
                        if getattr(output_item, "type", None) == "reasoning":
                            reasoning_item_id = getattr(
                                output_item,
                                "id",
                                None,
                            )
                            if reasoning_item_id:
                                block_ids = reasoning_block_ids.setdefault(
                                    reasoning_item_id,
                                    {},
                                )
                                if not block_ids:
                                    block_ids[("metadata", 0)] = _generate_id()
                                reasoning_item_raw = _dump_reasoning_item(
                                    output_item,
                                )
                                for block_id in block_ids.values():
                                    delta_res.append_thinking(
                                        thinking="",
                                        block_id=block_id,
                                        reasoning_item_id=reasoning_item_id,
                                        reasoning_item_raw=reasoning_item_raw,
                                    )

                # A terminal event may carry only the response id.
                if delta_res.content or delta_res.response_model or finished:
                    has_output = has_output or bool(delta_res.content)
                    delta_res.usage = usage
                    yield _with_thinking_replay(delta_res)

        if not finished:
            pending = ChatResponse(content=[], is_last=False, id=response_id)
            append_pending_calls(pending)
            if pending.content:
                yield pending
            raise EOFError(
                "OpenAI Responses stream ended without a terminal event.",
            )

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: "Response",
    ) -> ChatResponse:
        """Parse the OpenAI Responses API non-streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`Response`):
                The OpenAI Responses API response object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.

        Raises:
            `RuntimeError`:
                If the response generation does not complete successfully.
        """
        blocked_error = _openai_response_block_error(
            response,
            include_content_filter=self.raise_on_content_filter,
            include_refusal=self.raise_on_refusal,
        )
        if blocked_error is not None:
            raise blocked_error

        finish_reason = _response_finish_reason(response)
        content_blocks: List[TextBlock | ToolCallBlock | ThinkingBlock] = []

        for item in response.output:
            item_type = getattr(item, "type", None)

            if item_type == "reasoning":
                reasoning_item_id = getattr(item, "id", None)
                reasoning_item_raw = _dump_reasoning_item(item)
                # Serialize once to handle both SDK content objects and
                # provider-specific content dictionaries uniformly. Keep
                # summary and raw reasoning in separate thinking blocks.
                summary_parts = [
                    part["text"]
                    for part in reasoning_item_raw.get("summary", []) or []
                    if part.get("text")
                ]
                reasoning_parts = [
                    part["text"]
                    for part in reasoning_item_raw.get("content", []) or []
                    if part.get("type") == "reasoning_text"
                    and part.get("text")
                ]
                thinking_texts = summary_parts + reasoning_parts
                # Keep even empty-summary reasoning items: the API requires
                # reasoning_item_id to be echoed back in multi-turn history.
                if not thinking_texts and reasoning_item_id:
                    thinking_texts = [""]
                for thinking in thinking_texts:
                    content_blocks.append(
                        ThinkingBlock(
                            type="thinking",
                            thinking=thinking,
                            reasoning_item_id=reasoning_item_id,
                            reasoning_item_raw=reasoning_item_raw,
                        ),
                    )

            elif item_type == "message":
                for part in getattr(item, "content", []):
                    if getattr(part, "type", None) == "output_text":
                        content_blocks.append(
                            TextBlock(type="text", text=part.text),
                        )
                    elif getattr(part, "type", None) == "refusal":
                        content_blocks.append(
                            TextBlock(type="text", text=part.refusal),
                        )

            elif item_type == "function_call":
                arguments = getattr(item, "arguments", "") or ""
                if not arguments and finish_reason != FinishedReason.LENGTH:
                    arguments = "{}"
                content_blocks.append(
                    ToolCallBlock(
                        id=item.call_id,
                        name=item.name,
                        input=arguments,
                    ),
                )

        usage = None
        if response.usage:
            u = response.usage
            details = getattr(u, "input_tokens_details", None)
            usage = ChatUsage(
                input_tokens=u.input_tokens or 0,
                output_tokens=u.output_tokens or 0,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    details,
                    "cached_tokens",
                    0,
                )
                or 0
                if details
                else 0,
            )

        resp_kwargs: dict[str, Any] = {
            "response_model": _response_model(response),
            "finished_reason": finish_reason,
            "content": content_blocks,
            "is_last": True,
            "usage": usage,
        }
        response_id = getattr(response, "id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return _with_thinking_replay(ChatResponse(**resp_kwargs))

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list[dict] | None, str | dict | None]:
        """Validate and format tools and tool_choice for the Responses API.

        The full ``tools`` list is always sent unchanged to maximise prompt
        cache hits.  When ``tool_choice.tools`` restricts the callable
        subset, the ``allowed_tools`` tool_choice format is used instead of
        filtering the schemas list.

        Args:
            tools (`list[dict] | None`, optional):
                The raw tool schemas.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice configuration.

        Returns:
            `tuple[list[dict] | None, str | dict | None]`:
                A tuple of ``(formatted_tools, formatted_tool_choice)``
                ready for the Responses API.
        """
        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)

        fmt_tools = None
        if tools:
            fmt_tools = [
                {"type": "function", **tool["function"]} for tool in tools
            ]

        if not tool_choice:
            return fmt_tools, None

        mode = tool_choice.mode

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            return fmt_tools, {"type": "function", "name": mode}

        # ``allowed_tools`` only accepts "auto" and "required"
        # as its ``mode``; wrapping "none" in it produces a
        # payload the API rejects, so a disabled tool set goes out
        # as plain "none".
        if tool_choice.tools and mode != "none":
            return fmt_tools, {
                "type": "allowed_tools",
                "mode": mode,
                "tools": [
                    {"type": "function", "name": name}
                    for name in tool_choice.tools
                ],
            }

        return fmt_tools, mode
