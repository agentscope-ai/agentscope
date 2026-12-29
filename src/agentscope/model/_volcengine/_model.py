# -*- coding: utf-8 -*-
"""The Volcengine Ark chat model implementation."""

from collections import OrderedDict
from datetime import datetime
from typing import Literal, Any, AsyncGenerator, TYPE_CHECKING, List, Type

from pydantic import Field

from .._base import ChatModelBase, _TOOL_CHOICE_LITERAL_MODES
from .._content_block import (
    _normalize_openai_compatible_content_error,
    _openai_compatible_response_block_error,
)
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from .._utils import (
    _chat_choice,
    _chat_finish_reason,
    _iter_chat_choices,
    _response_model,
    _sdk_model_name,
)
from ..._utils._common import _generate_id
from ...credential import VolcengineCredential
from ...exception import ContentBlockedPhase
from ...formatter import FormatterBase, VolcengineChatFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...tool import ToolChoice

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion
    from openai import AsyncStream
else:
    ChatCompletion = Any
    AsyncStream = Any


class VolcengineChatModel(ChatModelBase):
    """The Volcengine Ark chat model.

    Known model IDs use their native Chat API prefill protocol. Other IDs,
    including opaque endpoint IDs, use a follow-up turn.
    """

    _provider = "volcengine"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the Volcengine Ark chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description="The maximum number of tokens for the LLM output.",
            gt=0,
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description=(
                "Whether to enable or disable thinking mode. When unset, "
                "Ark uses its default auto mode."
            ),
        )

        reasoning_effort: (
            Literal["minimal", "low", "medium", "high", "max"] | None
        ) = Field(
            default=None,
            title="Reasoning Effort",
            description=(
                "Controls the depth of reasoning in thinking mode. "
                "Available levels and their meanings depend on the model."
            ),
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=2,
        )

        top_p: float | None = Field(
            default=None,
            title="Top P",
            description="The top P value for the LLM output.",
            gt=0,
            le=1,
        )

    type: Literal["volcengine_chat"] = "volcengine_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: VolcengineCredential,
        model: str,
        parameters: "VolcengineChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 256000,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_content_filter: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the Volcengine Ark chat model.

        Args:
            credential (`VolcengineCredential`):
                The Volcengine Ark credential used to authenticate API calls.
            model (`str`):
                The versioned Ark model ID, e.g.
                ``doubao-seed-2-1-pro-260628``.
            parameters (`VolcengineChatModel.Parameters | None`, defaults to \
            `None`):
                The Volcengine Ark API parameters. When ``None``, the default
                parameters will be used.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the Volcengine Ark API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `256000`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the Volcengine Ark API. When ``None``, a
                ``VolcengineChatFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``openai.AsyncClient``
                (e.g. ``timeout``, ``default_headers``, ``http_client``).
            raise_on_content_filter (`bool`, defaults to `False`):
                Raise ``ContentBlockedError`` for supported filter signals.
                Disabled by default. See ``ChatModelBase.__init__`` for
                compatibility, structured-output, and stream retry limits.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
                Zero disables automatic continuation.
        """
        super().__init__(
            credential=credential,
            model=model,
            parameters=parameters or self.Parameters(),
            stream=stream,
            max_retries=max_retries,
            retry_delay=retry_delay,
            context_size=context_size,
            raise_on_content_filter=raise_on_content_filter,
            max_continuations=max_continuations,
        )
        self.formatter = formatter or VolcengineChatFormatter()
        self.client_kwargs = client_kwargs or {}

        import openai

        self.client: openai.AsyncClient = openai.AsyncClient(
            api_key=self.credential.api_key.get_secret_value(),
            base_url=self.credential.base_url,
            **self.client_kwargs,
        )

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        import openai

        return (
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
        """Normalize explicit Volcengine content-filter errors."""
        if not self.raise_on_content_filter:
            return error
        for phase, codes in (
            (
                ContentBlockedPhase.INPUT,
                {
                    "sensitivecontentdetected",
                    "sensitivecontentdetected.severeviolation",
                    "sensitivecontentdetected.violence",
                    "inputtextsensitivecontentdetected",
                    "inputtextsensitivecontentdetected.policyviolation",
                    "inputimagesensitivecontentdetected",
                    "inputimagesensitivecontentdetected.policyviolation",
                },
            ),
            (
                ContentBlockedPhase.OUTPUT,
                {"outputtextsensitivecontentdetected"},
            ),
        ):
            normalized = _normalize_openai_compatible_content_error(
                error,
                provider="volcengine",
                blocked_codes=codes,
                phase=phase,
            )
            if normalized is not None:
                return normalized
        return error

    def _native_prefix(self, kwargs: dict) -> dict | None:
        """Select the Ark Chat API protocol for the deployed model."""
        if self.model in {
            "deepseek-v4-1-flash-261017",
            "deepseek-v4-1-flash-260910",
            "deepseek-v4-1-flash-economy-261017",
            "kimi-k3-1-pro-261024",
        }:
            return {"prefix": True}
        if self.model in {
            "doubao-seed-evolving",
            "doubao-seed-2-1-pro-260915",
            "doubao-seed-2-1-lite-260915",
            "doubao-seed-2-1-pro-260628",
            "doubao-seed-2-1-turbo-260628",
            "doubao-seed-2-0-lite-260428",
            "doubao-seed-2-0-mini-260428",
            "doubao-seed-2-0-pro-260215",
            "doubao-seed-character-260628",
            "glm-5-3-flash-260828",
        }:
            return {}
        return None

    def _request_model_name(self, kwargs: dict) -> str:
        """Resolve the model name after SDK overrides."""
        return _sdk_model_name(self.model, kwargs)

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        *,
        _continuation: dict | None = None,
        **generate_kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the Volcengine Ark chat completions API.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                A list of message dicts with ``role`` and ``content`` keys.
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
        formatted_messages = await self.formatter.format(messages)
        if _continuation is not None:
            formatted_messages = [*formatted_messages, _continuation]

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": self.stream,
        }

        if self.parameters.max_tokens is not None:
            kwargs["max_tokens"] = self.parameters.max_tokens

        if self.parameters.temperature is not None:
            kwargs["temperature"] = self.parameters.temperature

        if self.parameters.top_p is not None:
            kwargs["top_p"] = self.parameters.top_p

        if self.parameters.reasoning_effort is not None:
            kwargs["reasoning_effort"] = self.parameters.reasoning_effort

        kwargs.update(generate_kwargs)

        if self.parameters.thinking_enable is not None:
            thinking_type = (
                "enabled" if self.parameters.thinking_enable else "disabled"
            )
            # Build a new dict so the caller's extra_body is never mutated
            extra_body = kwargs.get("extra_body") or {}
            kwargs["extra_body"] = {
                **extra_body,
                "thinking": {
                    "type": thinking_type,
                    **extra_body.get("thinking", {}),
                },
            }

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)

        if fmt_tools:
            kwargs["tools"] = fmt_tools

        if fmt_tool_choice is not None:
            kwargs["tool_choice"] = fmt_tool_choice

        if self.stream:
            kwargs["stream_options"] = {"include_usage": True}

        start_datetime = datetime.now()
        response = await self.client.chat.completions.create(**kwargs)

        if self.stream:
            return self._parse_stream_response(start_datetime, response)

        return self._parse_completion_response(start_datetime, response)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: AsyncStream,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the Volcengine streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`AsyncStream`):
                The OpenAI-compatible async stream object.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``
                followed by a final one with ``is_last=True``.
        """
        usage = None
        response_id: str = _generate_id()
        text_id: str = _generate_id()
        thinking_id: str = _generate_id()
        # The mapping from index to tool call id
        tool_call_mapping: dict = OrderedDict()
        has_output = False

        async with response as stream:
            async for chunk, choice, terminal in _iter_chat_choices(stream):
                delta_res = ChatResponse(
                    response_model=_response_model(chunk),
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                # Update the response ID if exists
                response_id = getattr(chunk, "id", None) or response_id
                delta_res.id = response_id

                if chunk.usage:
                    u = chunk.usage
                    details = getattr(u, "prompt_tokens_details", None)
                    usage = ChatUsage(
                        input_tokens=u.prompt_tokens or 0,
                        output_tokens=u.completion_tokens or 0,
                        time=(datetime.now() - start_datetime).total_seconds(),
                        cache_input_tokens=(
                            getattr(details, "cached_tokens", 0) or 0
                            if details
                            else 0
                        ),
                    )

                if choice is None:
                    # Volcengine emits a trailing usage-only chunk with no
                    # choices; forward it as an empty-content delta so the
                    # base class ``__call__`` can absorb ``usage`` into
                    # ``acc_res``. The empty delta itself is filtered out
                    # of the surfaced stream by ``_stream``.
                    if usage is not None or delta_res.response_model:
                        delta_res.usage = usage
                        yield delta_res
                    continue

                blocked_error = _openai_compatible_response_block_error(
                    choice,
                    include_content_filter=self.raise_on_content_filter,
                    provider="volcengine",
                    request_id=response_id,
                    partial_output=has_output,
                )
                if blocked_error is not None:
                    raise blocked_error
                if terminal:
                    delta_res.finished_reason = _chat_finish_reason(
                        choice,
                        "volcengine",
                        response_id,
                    )
                delta = choice.delta

                # Thinking block
                if getattr(delta, "reasoning_content", None):
                    delta_res.append_thinking(
                        block_id=thinking_id,
                        thinking=delta.reasoning_content,
                    )

                # Text
                if getattr(delta, "content", None):
                    delta_res.append_text(
                        block_id=text_id,
                        text=delta.content,
                    )

                # Tool call
                for tool_call in getattr(delta, "tool_calls", None) or []:
                    index = getattr(tool_call, "index", None)
                    fn = getattr(tool_call, "function", None)
                    delta_name = getattr(fn, "name", None) if fn else None
                    delta_args = getattr(fn, "arguments", None) if fn else None

                    # Some OpenAI-compatible servers omit ``index``.
                    # Key those deltas by id instead, so parallel calls
                    # don't collapse into a single block: a delta that
                    # carries a new id starts a new call, and a delta
                    # without one continues the most recent call.
                    if index is None:
                        if tool_call.id:
                            key = ("id", tool_call.id)
                        elif tool_call_mapping:
                            key = list(tool_call_mapping)[-1]
                        else:
                            key = ("anonymous", 0)
                    else:
                        key = index

                    # Record the id and name in case following deltas
                    # don't provide them
                    if key not in tool_call_mapping:
                        tool_call_mapping[key] = (
                            tool_call.id,
                            delta_name or "unknown",
                        )

                    stored_id, stored_name = tool_call_mapping[key]

                    delta_res.append_tool_call(
                        block_id=tool_call.id or stored_id,
                        name=delta_name or stored_name,
                        input=delta_args or "",
                    )

                if (
                    delta_res.content
                    or delta_res.response_model
                    or usage
                    or delta_res.finished_reason != FinishedReason.COMPLETED
                ):
                    has_output = has_output or bool(delta_res.content)
                    delta_res.usage = usage
                    yield delta_res

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: ChatCompletion,
    ) -> ChatResponse:
        """Parse the Volcengine non-streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`ChatCompletion`):
                The OpenAI-compatible chat completion object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.
        """
        content_blocks: List[TextBlock | ToolCallBlock | ThinkingBlock] = []

        choice = _chat_choice(response)
        blocked_error = _openai_compatible_response_block_error(
            choice,
            include_content_filter=self.raise_on_content_filter,
            provider="volcengine",
            request_id=getattr(response, "id", None),
        )
        if blocked_error is not None:
            raise blocked_error
        reason = _chat_finish_reason(
            choice,
            "volcengine",
            getattr(response, "id", None),
        )
        if choice is not None:
            reasoning = getattr(choice.message, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                content_blocks.append(ThinkingBlock(thinking=reasoning))

            if choice.message.content:
                content_blocks.append(TextBlock(text=choice.message.content))

            for tool_call in choice.message.tool_calls or []:
                content_blocks.append(
                    ToolCallBlock(
                        id=tool_call.id,
                        name=tool_call.function.name,
                        input=tool_call.function.arguments,
                    ),
                )

        usage = None
        if response.usage:
            u = response.usage
            details = getattr(u, "prompt_tokens_details", None)
            usage = ChatUsage(
                input_tokens=u.prompt_tokens or 0,
                output_tokens=u.completion_tokens or 0,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=(
                    getattr(details, "cached_tokens", 0) or 0 if details else 0
                ),
            )

        resp_kwargs: dict[str, Any] = {
            "response_model": _response_model(response),
            "finished_reason": reason,
            "content": content_blocks,
            "is_last": True,
            "usage": usage,
        }
        response_id = getattr(response, "id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return ChatResponse(**resp_kwargs)

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list[dict] | None, str | dict | None]:
        """Validate, filter, and format tools and tool choice for the
        Volcengine Ark API.

        When ``tool_choice.tools`` is specified the schemas list is filtered
        to only those tools. When ``tool_choice.mode`` is a specific tool name
        (str) the model is forced to call exactly that tool without needing to
        filter the list, preserving prompt-cache efficiency.

        Args:
            tools (`list[dict] | None`, optional):
                The raw tool schemas.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice configuration.

        Returns:
            `tuple[list[dict] | None, str | dict | None]`:
                A tuple of (formatted_tools, formatted_tool_choice).
        """
        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)
            if tool_choice.tools:
                allowed = set(tool_choice.tools)
                tools = [t for t in tools if t["function"]["name"] in allowed]

        if not tool_choice:
            return tools, None

        mode = tool_choice.mode

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            return tools, {"type": "function", "function": {"name": mode}}

        return tools, mode

    def _get_disable_thinking_kwargs(self) -> dict:
        """Volcengine Ark uses ``thinking.type=disabled`` in extra_body."""
        return {
            "extra_body": {"thinking": {"type": "disabled"}},
        }
