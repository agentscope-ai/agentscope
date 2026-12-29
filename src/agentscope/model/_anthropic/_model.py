# -*- coding: utf-8 -*-
"""The Anthropic chat model implementation."""
import json
from collections import OrderedDict
from dataclasses import replace
from datetime import datetime
from typing import Literal, Any, AsyncGenerator, TYPE_CHECKING, List, Type

from pydantic import Field

from .._base import ChatModelBase, _TOOL_CHOICE_LITERAL_MODES
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from .._utils import _response_model, _sdk_model_name
from ..._utils._common import _generate_id
from ...credential import AnthropicCredential
from ...exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from ...formatter import FormatterBase, AnthropicChatFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...tool import ToolChoice

if TYPE_CHECKING:
    from anthropic.types.message import Message
    from anthropic import AsyncStream
else:
    Message = Any
    AsyncStream = Any


_DEFAULT_MAX_TOKENS = 8192


def _has_cache_control(body: dict[str, Any]) -> bool:
    """Check for explicit request or block-level cache controls."""

    def marked(blocks: Any) -> bool:
        return isinstance(blocks, (list, tuple)) and any(
            "cache_control" in block
            or (
                block.get("type") == "tool_result"
                and marked(block.get("content"))
            )
            for block in blocks
        )

    return (
        "cache_control" in body
        or marked(body.get("tools"))
        or marked(body.get("system"))
        or any(marked(msg["content"]) for msg in body.get("messages", ()))
    )


def _total_input_tokens(usage: Any) -> int:
    """The input tokens of an Anthropic usage, including the cached ones.

    Anthropic reports the cache reads and writes apart from
    ``input_tokens``, while the other providers count them in it. Summing
    them keeps ``ChatUsage.input_tokens`` the whole prompt everywhere.
    """
    return (
        (getattr(usage, "input_tokens", 0) or 0)
        + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        + (getattr(usage, "cache_read_input_tokens", 0) or 0)
    )


def _build_chat_usage(usage: Any, start_datetime: datetime) -> ChatUsage:
    """Convert Anthropic token counts and elapsed time to chat usage."""
    return ChatUsage(
        input_tokens=_total_input_tokens(usage),
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        time=(datetime.now() - start_datetime).total_seconds(),
        cache_creation_input_tokens=getattr(
            usage,
            "cache_creation_input_tokens",
            0,
        )
        or 0,
        cache_input_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
    )


def _record_pause_delta(
    index: int,
    delta: Any,
    fragments: dict[int, list[str]],
    extras: list[tuple[int, Any]],
) -> None:
    """Retain fragment references without keeping full SDK events."""
    if index not in fragments:
        return
    if delta.type == "text_delta":
        fragments[index].append(delta.text)
    elif delta.type == "thinking_delta":
        fragments[index].append(delta.thinking)
    elif delta.type == "input_json_delta" and delta.partial_json:
        fragments[index].append(delta.partial_json)
    elif delta.type in ("signature_delta", "citations_delta"):
        extras.append((index, delta))


def _paused_content(
    blocks: dict[int, Any],
    fragments: dict[int, list[str]],
    extras: list[tuple[int, Any]],
) -> list[dict]:
    """Rebuild provider blocks, including server tools absent from chat."""
    content = {
        i: block.model_dump(exclude_unset=True) for i, block in blocks.items()
    }
    for index, parts in fragments.items():
        block = content[index]
        value = "".join(parts)
        if block["type"] in ("text", "thinking"):
            key = block["type"]
            block[key] = block.get(key, "") + value
        elif value:
            try:
                block["input"] = json.loads(value)
            except json.JSONDecodeError:
                # Preserve malformed input for diagnosis without repair.
                block["input"] = value
    for index, delta in extras:
        block = content[index]
        if delta.type == "signature_delta":
            block["signature"] = delta.signature
        elif delta.type == "citations_delta":
            citations = block.get("citations") or []
            citations.append(delta.citation.model_dump(exclude_unset=True))
            block["citations"] = citations
    return [content[i] for i in sorted(content)]


class AnthropicChatModel(ChatModelBase):
    """The Anthropic chat model."""

    _provider = "anthropic"

    type: Literal["anthropic_chat"] = "anthropic_chat"
    """The type of the chat model."""

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the Anthropic chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description=(
                "The maximum number of tokens to generate in the chat "
                "completion."
            ),
            gt=0,
        )

        prompt_caching: bool = Field(
            default=False,
            title="Prompt Caching",
            description=(
                "Enable Anthropic's automatic 5-minute prompt caching for "
                "repeated prefixes. Cache writes cost more than ordinary "
                "input tokens. Explicit cache_control settings take "
                "precedence."
            ),
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description=(
                "Whether to enable budget-based thinking. False sends "
                "thinking.type='disabled'. When None, this toggle does not "
                "add a thinking configuration. An explicit thinking_mode "
                "takes precedence."
            ),
        )

        thinking_budget: int | None = Field(
            default=None,
            title="Thinking Budget",
            description="The thinking budget for the LLM output.",
            gt=0,
        )

        thinking_mode: (
            Literal["adaptive", "enabled", "disabled"] | None
        ) = Field(
            default=None,
            title="Thinking Mode",
            description=(
                "How Claude thinks. ``adaptive`` lets the model decide when "
                "and how deeply, and is the only mode Claude Opus 4.7 and "
                "later accept — those models reject the ``enabled`` "
                "(budget-based) mode. Takes precedence over "
                "``thinking_enable``; leave unset to fall back to it."
            ),
        )

        thinking_display: Literal["summarized", "omitted"] | None = Field(
            default=None,
            title="Thinking Display",
            description=(
                "Whether thinking blocks carry readable summaries or come "
                "back empty. Claude Opus 4.7 and later default to "
                "``omitted``, so set ``summarized`` to see the reasoning."
            ),
        )

        reasoning_effort: (
            Literal["low", "medium", "high", "xhigh", "max"] | None
        ) = Field(
            default=None,
            title="Reasoning Effort",
            description=(
                "How many tokens Claude spends on the whole response — "
                "not just thinking, but tool calls and explanation too. "
                "Sent as Anthropic's ``output_config.effort``. The API "
                "default is ``high``. Supported levels vary by model — see "
                "the model card, and note that Claude Sonnet 4.5 and "
                "Claude Haiku 4.5 do not accept this parameter at all."
            ),
        )

    def __init__(
        self,
        credential: AnthropicCredential,
        model: str,
        parameters: "AnthropicChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 200000,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_refusal: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the Anthropic chat model.

        Args:
            credential (`AnthropicCredential`):
                The Anthropic credential used to authenticate API calls.
            model (`str`):
                The Anthropic model name, e.g. ``claude-opus-4-7``.
            parameters (`AnthropicChatModel.Parameters | None`, defaults to \
            `None`):
                The Anthropic API parameters. When ``None``, the default
                parameters will be used.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the Anthropic API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `200000`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the Anthropic API. When ``None``, an
                ``AnthropicChatFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to
                ``anthropic.AsyncAnthropic`` (e.g. ``timeout``,
                ``default_headers``, ``http_client``, ``auth_token``).
            raise_on_refusal (`bool`, defaults to `False`):
                Whether an explicit provider refusal should raise a
                ``ContentBlockedError`` instead of remaining normal output.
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
            raise_on_refusal=raise_on_refusal,
        )
        self.formatter = formatter or AnthropicChatFormatter()
        self.client_kwargs = client_kwargs or {}

        import anthropic

        self.client: anthropic.AsyncAnthropic = anthropic.AsyncAnthropic(
            api_key=self.credential.api_key.get_secret_value(),
            base_url=self.credential.base_url,
            **self.client_kwargs,
        )

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        import anthropic

        return (
            anthropic.APIConnectionError,
            anthropic.APITimeoutError,
            anthropic.RateLimitError,
            anthropic.InternalServerError,
        )

    @classmethod
    def _get_structured_output_fallback_exceptions(
        cls,
    ) -> tuple[Type[Exception], ...]:
        import anthropic

        return (anthropic.BadRequestError,)

    def _thinking_mode(self) -> str | None:
        """Resolve the effective thinking mode.

        ``thinking_mode`` is the modern control; ``thinking_enable`` is the
        legacy toggle that enables budget-based thinking or disables it.
        """
        if self.parameters.thinking_mode is not None:
            return self.parameters.thinking_mode
        if self.parameters.thinking_enable is False:
            return "disabled"
        return "enabled" if self.parameters.thinking_enable else None

    def _build_thinking_config(
        self,
        max_tokens: int,
    ) -> tuple[dict[str, Any] | None, int]:
        """Build thinking defaults and return a suggested output limit.

        Only manual (``enabled``) thinking needs a budget. If the caller
        omits it, use half the effective output limit, rounded down, with
        a minimum of 1024 tokens. Raise ``ValueError`` if the resulting
        budget would reach or exceed the limit.

        Forward an explicit budget and any explicit output limit as given
        for the provider to validate. If the caller omitted the limit and
        the budget reaches or exceeds the 8192-token default, set the limit
        to the budget plus 1024 to leave room for the answer.
        """
        mode = self._thinking_mode()
        if mode is None:
            return None, max_tokens

        thinking: dict[str, Any] = {"type": mode}
        if mode == "enabled":
            budget = self.parameters.thinking_budget
            if budget is None:
                budget = max(1024, max_tokens // 2)
                if budget >= max_tokens:
                    raise ValueError(
                        "Cannot fit an automatic thinking budget under "
                        f"max_tokens={max_tokens}. Raise max_tokens above "
                        "1024 or disable thinking for this call.",
                    )
            elif budget >= max_tokens:
                max_tokens = budget + 1024
            thinking["budget_tokens"] = budget

        # ``display`` is invalid alongside ``type: "disabled"``.
        if mode != "disabled" and self.parameters.thinking_display:
            thinking["display"] = self.parameters.thinking_display

        return thinking, max_tokens

    def _build_output_config(self) -> dict[str, Any] | None:
        """Build the provider-specific output configuration."""
        if self.parameters.reasoning_effort:
            return {"effort": self.parameters.reasoning_effort}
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
        **generate_kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Get the response from Anthropic chat completions API by the given
        arguments.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list[dict]`):
                A list of dictionaries, where `role` and `content` fields are
                required, and `name` field is optional.
            tools (`list[dict]`, default `None`):
                The tools JSON schemas.
            tool_choice (`ToolChoice | None`, optional):
                Controls which (if any) tool is called by the model.
            **generate_kwargs (`Any`):
                The keyword arguments for Anthropic chat completions API.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                A ``ChatResponse`` when streaming is disabled, or an async
                generator of ``ChatResponse`` objects when streaming is
                enabled.
        """

        kwargs: dict[str, Any] = {
            "model": model_name,
            "stream": self.stream,
            **generate_kwargs,
        }
        # Resolve max_tokens in SDK precedence order: extra_body, per-call
        # argument, then model parameters. Leave it unset if none applies so
        # the thinking policy can distinguish the default from an explicit cap.
        if self.parameters.max_tokens is not None:
            kwargs.setdefault("max_tokens", self.parameters.max_tokens)
        extra_body = kwargs.get("extra_body") or {}
        if "max_tokens" in extra_body:
            # The SDK merges extra_body after validating its named arguments.
            kwargs["max_tokens"] = extra_body["max_tokens"]

        # Effort travels inside ``output_config``, not as a top-level field.
        if "output_config" not in kwargs:
            output_config = self._build_output_config()
            if output_config is not None:
                kwargs["output_config"] = output_config

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)
        if fmt_tools:
            kwargs["tools"] = fmt_tools
        if fmt_tool_choice is not None:
            kwargs["tool_choice"] = fmt_tool_choice

        default_limit = _DEFAULT_MAX_TOKENS
        if "thinking" not in kwargs and "thinking" not in extra_body:
            thinking, default_limit = self._build_thinking_config(
                kwargs.get("max_tokens", default_limit),
            )
            if thinking is not None:
                kwargs["thinking"] = thinking
        kwargs.setdefault("max_tokens", default_limit)

        formatted_messages = await self.formatter.format(messages)

        # Extract the system message
        if formatted_messages and formatted_messages[0]["role"] == "system":
            kwargs["system"] = formatted_messages[0]["content"]
            formatted_messages = formatted_messages[1:]

        kwargs["messages"] = formatted_messages

        # Automatic caching follows the last eligible block. Don't mix it
        # with explicit breakpoints: a fifth slot or conflicting TTL is a 400.
        if (
            getattr(self.parameters, "prompt_caching", False)
            and not _has_cache_control(kwargs)
            and not _has_cache_control(extra_body)
        ):
            # Older SDKs don't accept cache_control as a named argument.
            kwargs["extra_body"] = {
                **extra_body,
                "cache_control": {"type": "ephemeral"},
            }

        start_datetime = datetime.now()

        response = await self.client.messages.create(**kwargs)

        if self.stream:
            return self._parse_anthropic_stream_completion_response(
                start_datetime,
                response,
            )

        # Non-streaming response
        parsed_response = await self._parse_anthropic_completion_response(
            start_datetime,
            response,
        )

        return parsed_response

    def _finish_reason(
        self,
        reason: str | None,
        request_id: str | None,
        continuation_content: list[dict] | None = None,
    ) -> FinishedReason:
        """Accept only a terminal message, never a paused server turn."""
        if reason in ("end_turn", "stop_sequence", "tool_use"):
            return FinishedReason.COMPLETED
        if reason in ("max_tokens", "model_context_window_exceeded"):
            return FinishedReason.LENGTH
        if reason == "refusal":
            return FinishedReason.CONTENT_FILTER
        error = ModelGenerationError(
            f"{self._provider} generation stopped: {reason}.",
            provider=self._provider,
            reason=reason,
            request_id=request_id,
            fallback_allowed=reason != "pause_turn",
        )
        if reason == "pause_turn":
            error.continuation_content = continuation_content
        raise error

    async def _parse_anthropic_completion_response(
        self,
        start_datetime: datetime,
        response: Message,
    ) -> ChatResponse:
        """Given an Anthropic Message object, extract the content blocks and
        usages from it.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`Message`):
                Anthropic Message object to parse.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True`` containing
                the extracted content blocks and usage.
        """
        stop_reason = getattr(response, "stop_reason", None)
        reason = self._finish_reason(
            stop_reason,
            getattr(response, "id", None),
            [b.model_dump(exclude_unset=True) for b in response.content]
            if stop_reason == "pause_turn"
            else None,
        )
        if self.raise_on_refusal and reason == FinishedReason.CONTENT_FILTER:
            stop_details = getattr(response, "stop_details", None)
            explanation = getattr(stop_details, "explanation", None)
            raise ContentBlockedError(
                explanation or f"{self._provider} refused the response.",
                phase=ContentBlockedPhase.OUTPUT,
                provider=self._provider,
                original_code="refusal",
                request_id=getattr(response, "id", None),
            )

        content_blocks: List[ThinkingBlock | TextBlock | ToolCallBlock] = []

        if hasattr(response, "content") and response.content:
            for content_block in response.content:
                if (
                    hasattr(content_block, "type")
                    and content_block.type == "thinking"
                ):
                    thinking_block = ThinkingBlock(
                        thinking=content_block.thinking,
                        signature=getattr(
                            content_block,
                            "signature",
                            "",
                        )
                        or "",
                    )
                    content_blocks.append(thinking_block)

                elif (
                    hasattr(content_block, "type")
                    and content_block.type == "redacted_thinking"
                ):
                    content_blocks.append(
                        ThinkingBlock(
                            thinking="",
                            redacted_thinking_data=getattr(
                                content_block,
                                "data",
                                "",
                            ),
                        ),
                    )

                elif (
                    hasattr(content_block, "type")
                    and content_block.type == "text"
                ):
                    content_blocks.append(
                        TextBlock(text=content_block.text),
                    )

                elif (
                    hasattr(content_block, "type")
                    and content_block.type == "tool_use"
                ):
                    content_blocks.append(
                        ToolCallBlock(
                            id=content_block.id,
                            name=content_block.name,
                            input=json.dumps(
                                content_block.input,
                                ensure_ascii=False,
                            ),
                        ),
                    )

        usage = None
        if response.usage:
            usage = _build_chat_usage(response.usage, start_datetime)

        resp_kwargs: dict[str, Any] = {
            "response_model": _response_model(response),
            "content": content_blocks,
            "is_last": True,
            "usage": usage,
            "finished_reason": reason,
        }
        response_id = getattr(response, "id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return ChatResponse(**resp_kwargs)

    async def _parse_anthropic_stream_completion_response(
        self,
        start_datetime: datetime,
        response: AsyncStream,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Given an Anthropic streaming response, extract the content blocks
        and usages from it and yield ChatResponse objects.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`AsyncStream`):
                Anthropic AsyncStream object to parse.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``
                followed by a final one with ``is_last=True`` containing the
                fully accumulated content blocks and usage.
        """

        usage = None
        uncached_input_tokens = 0
        response_id: str = _generate_id()
        has_response_id = False
        # Keep text and thinking blocks distinct, including their signatures.
        block_id_mapping: dict[int, str] = {}
        # The mapping from index to tool call id
        tool_call_mapping: dict = OrderedDict()
        # The indexes of the tool calls that received argument text
        tool_call_with_input: set[int] = set()
        # Only join provider content on pause_turn.
        blocks: dict[int, Any] = {}
        fragments: dict[int, list[str]] = {}
        extras: list[tuple[int, Any]] = []
        has_output = False
        finished = False

        async with response as stream:
            async for event in stream:
                if finished and event.type != "message_delta":
                    continue
                delta_res = ChatResponse(
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                if event.type == "message_start":
                    message = event.message
                    delta_res.response_model = _response_model(message)

                    # Update the response ID if exists
                    upstream_id = getattr(message, "id", None)
                    if upstream_id:
                        response_id = upstream_id
                        has_response_id = True
                    delta_res.id = response_id

                    if message.usage:
                        u = message.usage
                        uncached_input_tokens = u.input_tokens or 0
                        usage = _build_chat_usage(u, start_datetime)

                elif event.type == "content_block_start":
                    blocks[event.index] = event.content_block
                    fragments[event.index] = []
                    if event.content_block.type in ("text", "thinking"):
                        block_id_mapping[event.index] = _generate_id()

                    elif event.content_block.type == "tool_use":
                        tool_block = event.content_block
                        # Record the id and name
                        tool_call_mapping[event.index] = (
                            tool_block.id,
                            tool_block.name,
                        )
                        # New tool call block with empty input
                        delta_res.append_tool_call(
                            block_id=tool_block.id,
                            name=tool_block.name,
                            input="",
                        )

                    elif event.content_block.type == "redacted_thinking":
                        delta_res.append_thinking(
                            "",
                            block_id=_generate_id(),
                            redacted_thinking_data=getattr(
                                event.content_block,
                                "data",
                                "",
                            ),
                        )

                elif event.type == "content_block_delta":
                    block_index = event.index
                    delta = event.delta
                    _record_pause_delta(block_index, delta, fragments, extras)

                    # Text block
                    if delta.type == "text_delta":
                        delta_res.append_text(
                            delta.text,
                            block_id=block_id_mapping[block_index],
                        )

                    # Thinking block
                    elif delta.type == "thinking_delta":
                        delta_res.append_thinking(
                            delta.thinking,
                            block_id=block_id_mapping[block_index],
                        )

                    # Special handling for Anthropic API that requires
                    # signature
                    elif delta.type == "signature_delta":
                        delta_res.append_thinking(
                            "",
                            block_id=block_id_mapping[block_index],
                            signature=delta.signature,
                        )

                    # Tool call block
                    elif (
                        delta.type == "input_json_delta"
                        and block_index in tool_call_mapping
                    ):
                        block_id, name = tool_call_mapping[block_index]
                        if delta.partial_json:
                            tool_call_with_input.add(block_index)
                        delta_res.append_tool_call(
                            block_id=block_id,
                            name=name,
                            input=delta.partial_json or "",
                        )

                # A call without arguments streams no JSON text, so close it
                # with the empty object the non-streaming response carries
                elif (
                    event.type == "content_block_stop"
                    and event.index in tool_call_mapping
                    and event.index not in tool_call_with_input
                ):
                    block_id, name = tool_call_mapping[event.index]
                    delta_res.append_tool_call(
                        block_id=block_id,
                        name=name,
                        input="{}",
                    )

                elif event.type == "message_delta":
                    stop_reason = (
                        None
                        if finished
                        else getattr(event.delta, "stop_reason", None)
                    )
                    if stop_reason is not None:
                        delta_res.finished_reason = self._finish_reason(
                            stop_reason,
                            response_id if has_response_id else None,
                            _paused_content(blocks, fragments, extras)
                            if stop_reason == "pause_turn"
                            else None,
                        )
                        finished = True
                    if self.raise_on_refusal and stop_reason == "refusal":
                        stop_details = getattr(
                            event.delta,
                            "stop_details",
                            None,
                        )
                        explanation = getattr(
                            stop_details,
                            "explanation",
                            None,
                        )
                        raise ContentBlockedError(
                            explanation
                            or f"{self._provider} refused the response.",
                            phase=ContentBlockedPhase.OUTPUT,
                            provider=self._provider,
                            original_code="refusal",
                            request_id=response_id,
                            partial_output=has_output,
                        )
                    if event.usage and usage is None:
                        u = event.usage
                        uncached_input_tokens = (
                            getattr(u, "input_tokens", 0) or 0
                        )
                        usage = _build_chat_usage(u, start_datetime)
                        # Forward late usage through an empty chunk.
                        delta_res.usage = usage

                    elif event.usage:
                        # Update cumulative counts before adding cache tokens.
                        value = getattr(event.usage, "input_tokens", None)
                        if isinstance(value, int):
                            uncached_input_tokens = max(
                                uncached_input_tokens,
                                value,
                            )
                        cache_creation = usage.cache_creation_input_tokens
                        value = getattr(
                            event.usage,
                            "cache_creation_input_tokens",
                            None,
                        )
                        if isinstance(value, int) and value > cache_creation:
                            cache_creation = value

                        cache_input = usage.cache_input_tokens
                        value = getattr(
                            event.usage,
                            "cache_read_input_tokens",
                            None,
                        )
                        if isinstance(value, int) and value > cache_input:
                            cache_input = value

                        # Build a fresh ChatUsage so previously yielded chunks
                        # keep their snapshot intact, and attach it to
                        # delta_res so empty-content streams forward final
                        # usage and response_id to the stream accumulator.
                        usage = ChatUsage(
                            input_tokens=(
                                uncached_input_tokens
                                + cache_creation
                                + cache_input
                            ),
                            output_tokens=event.usage.output_tokens or 0,
                            time=(
                                datetime.now() - start_datetime
                            ).total_seconds(),
                            cache_creation_input_tokens=cache_creation,
                            cache_input_tokens=cache_input,
                            metadata=usage.metadata,
                        )
                        delta_res.usage = usage

                    elif (
                        finished
                        and stop_reason is not None
                        and usage is not None
                    ):
                        # Keep earlier chunks at their original elapsed time.
                        elapsed = datetime.now() - start_datetime
                        usage = replace(usage, time=elapsed.total_seconds())
                        delta_res.usage = usage

                emit_id_only = (
                    event.type == "message_delta"
                    and finished
                    and not has_output
                    and has_response_id
                    and usage is None
                )
                if (
                    delta_res.content
                    or delta_res.usage
                    or delta_res.response_model
                    or delta_res.finished_reason != FinishedReason.COMPLETED
                    or emit_id_only
                ):
                    has_output = has_output or bool(delta_res.content)
                    delta_res.usage = usage
                    yield delta_res

        if not finished:
            raise EOFError(
                "Anthropic message stream ended without a stop_reason.",
            )

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list[dict] | None, dict | None]:
        """Validate and format tools and tool_choice for Anthropic.

        Converts tool schemas to Anthropic's flat format and maps
        tool_choice modes to Anthropic's type-based format. When
        ``tool_choice.tools`` is specified the schemas list is filtered
        to only those tools. When ``tool_choice.mode`` is a specific tool
        name (str) the model is forced to call exactly that tool without
        needing to filter the list, preserving prompt-cache efficiency.

        Args:
            tools (`list[dict] | None`, optional):
                The raw tool schemas.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice configuration.

        Returns:
            `tuple[list[dict] | None, dict | None]`:
                A tuple of (formatted_tools, formatted_tool_choice).
        """
        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)
            if tool_choice.tools:
                allowed = set(tool_choice.tools)
                tools = [t for t in tools if t["function"]["name"] in allowed]

        fmt_tools = None
        if tools:
            fmt_tools = []
            for schema in tools:
                assert (
                    "function" in schema
                ), f"Invalid schema: {schema}, expect key 'function'."
                assert "name" in schema["function"], (
                    f"Invalid schema: {schema}, "
                    "expect key 'name' in 'function' field."
                )
                fmt_tools.append(
                    {
                        "name": schema["function"]["name"],
                        "description": schema["function"].get(
                            "description",
                            "",
                        ),
                        "input_schema": schema["function"].get(
                            "parameters",
                            {},
                        ),
                    },
                )

        if not tool_choice:
            return fmt_tools, None

        mode = tool_choice.mode

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            # mode is a specific tool name — force call it
            return fmt_tools, {"type": "tool", "name": mode}

        type_mapping = {
            "auto": {"type": "auto"},
            "none": {"type": "none"},
            "required": {"type": "any"},
        }
        return fmt_tools, type_mapping[mode]

    def _get_disable_thinking_kwargs(self) -> dict:
        """Anthropic uses ``thinking.type=disabled`` as a top-level kwarg."""
        return {"thinking": {"type": "disabled"}}
