# -*- coding: utf-8 -*-
"""The Zhipu (GLM) chat model implementation."""
from collections import OrderedDict
from datetime import datetime
import re
from typing import Literal, Any, AsyncGenerator, TYPE_CHECKING, List, Type

from pydantic import Field

from .._base import ChatModelBase
from .._content_block import (
    _enum_name,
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
from ...credential import ZhipuCredential
from ...exception import ContentBlockedError, ContentBlockedPhase
from ...formatter import FormatterBase, ZhipuChatFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...tool import ToolChoice

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion
    from openai import AsyncStream
else:
    ChatCompletion = Any
    AsyncStream = Any


def _glm_version(model: str) -> tuple[int, int] | None:
    """Read the GLM family version, including names such as glm-4-flash."""
    match = re.match(r"^glm-(\d+)(?:\.(\d+))?", model.lower())
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _thinking_support(
    model: str,
) -> Literal["unsupported", "required", "optional"]:
    """Keep custom deployment aliases configurable when version is unknown."""
    version = _glm_version(model)
    if version in ((5, 3), (5, 4)):
        return "required"
    if version is not None and version < (4, 5):
        return "unsupported"
    return "optional"


def _zhipu_response_block_error(
    choice: Any,
    *,
    request_id: str | None,
    partial_output: bool = False,
) -> ContentBlockedError | None:
    """Build an output-block error for GLM's own filter signal.

    GLM reports ``finish_reason="sensitive"``; the shared OpenAI-compatible
    helper only recognizes ``content_filter``, so both are mapped here. The
    caller decides whether filtering raises by checking
    ``raise_on_content_filter`` first.
    """
    finish_reason = _enum_name(getattr(choice, "finish_reason", None))
    if finish_reason == "SENSITIVE":
        return ContentBlockedError(
            "zhipu blocked the generated content.",
            phase=ContentBlockedPhase.OUTPUT,
            provider="zhipu",
            original_code="sensitive",
            request_id=request_id,
            partial_output=partial_output,
        )
    return _openai_compatible_response_block_error(
        choice,
        provider="zhipu",
        request_id=request_id,
        partial_output=partial_output,
        include_content_filter=True,
    )


class ZhipuChatModel(ChatModelBase):
    """The Zhipu AI (GLM) chat model.

    The model talks to the OpenAI-compatible endpoint served by the BigModel
    Open Platform (``https://open.bigmodel.cn/api/paas/v4``), so the official
    ``openai`` async client is reused instead of adding the ``zhipuai`` SDK as
    a new dependency.
    """

    _provider = "zhipu"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the Zhipu chat model."""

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
                "Whether to enable thinking mode. When unset, the provider "
                "default for the model is used. GLM-5.3 and GLM-5.4 always "
                "think and raise ``ValueError`` when set to False. Models "
                "older than GLM-4.5 omit the thinking field."
            ),
        )

        reasoning_effort: Literal["low", "high", "max"] | None = Field(
            default=None,
            title="Reasoning Effort",
            description=(
                "The thinking depth, forwarded only to GLM-5.2 and newer "
                "models. ``low`` is lightweight reasoning, ``high`` is "
                "enhanced reasoning, and ``max`` is deep reasoning (the "
                "provider default). Older models, including GLM-4.6, GLM-4.7 "
                "and GLM-5.1, do not accept this field, so it is silently "
                "skipped for them."
            ),
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=1,
        )

        top_p: float | None = Field(
            default=None,
            title="Top P",
            description="The top P value for the LLM output.",
            ge=0.01,
            le=1,
        )

    type: Literal["zhipu_chat"] = "zhipu_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: ZhipuCredential,
        model: str,
        parameters: "ZhipuChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 200000,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_content_filter: bool = False,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the Zhipu chat model.

        Args:
            credential (`ZhipuCredential`):
                The Zhipu AI credential used to authenticate API calls.
            model (`str`):
                The GLM model name, e.g. ``glm-5.3`` or ``glm-4.6``.
            parameters (`ZhipuChatModel.Parameters | None`, defaults to \
            `None`):
                The Zhipu API parameters. When ``None``, the default
                parameters will be used.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the Zhipu API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `200000`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the GLM API. When ``None``, a
                ``ZhipuChatFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``openai.AsyncClient``
                (e.g. ``timeout``, ``default_headers``, ``http_client``).
            raise_on_content_filter (`bool`, defaults to `False`):
                Raise ``ContentBlockedError`` for supported filter signals.
                Disabled by default. See ``ChatModelBase.__init__`` for
                compatibility, structured-output, and stream retry limits.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests for length-truncated text.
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
        self.formatter = formatter or ZhipuChatFormatter()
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

    def _accepts_reasoning_effort(self) -> bool:
        """Whether the configured model accepts ``reasoning_effort``."""
        version = _glm_version(self.model)
        return version is not None and version >= (5, 2)

    def _get_disable_thinking_kwargs(self) -> dict:
        """GLM disables thinking with ``thinking.type=disabled``.

        This is also used by the structured-output fallback ladder in
        ``ChatModelBase``, so it returns an empty dict for models that
        cannot stop thinking — otherwise the fallback would always fail
        with a 400.
        """
        if _thinking_support(self.model) != "optional":
            return {}
        return {"extra_body": {"thinking": {"type": "disabled"}}}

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
        """Call the GLM chat completions API.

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
        support = _thinking_support(model_name)
        extra_body = generate_kwargs.get("extra_body") or {}
        thinking = extra_body.get("thinking") or {}
        if support == "required" and (
            self.parameters.thinking_enable is False
            or (
                isinstance(thinking, dict)
                and thinking.get("type") == "disabled"
            )
        ):
            raise ValueError(
                f"Model '{model_name}' always thinks and does not support "
                "disabling it. Unset thinking_enable and use "
                "reasoning_effort to control the thinking depth instead.",
            )

        formatted_messages = await self.formatter.format(messages)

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

        if (
            self.parameters.reasoning_effort is not None
            and self._accepts_reasoning_effort()
        ):
            kwargs["reasoning_effort"] = self.parameters.reasoning_effort

        kwargs.update(generate_kwargs)

        if support == "unsupported":
            if "thinking" in extra_body:
                kwargs["extra_body"] = extra_body.copy()
                del kwargs["extra_body"]["thinking"]
        elif self.parameters.thinking_enable is not None:
            # ``thinking`` is a top-level body field of the GLM API; the
            # OpenAI SDK forwards unknown body fields only through
            # ``extra_body``. An explicit ``extra_body`` from the caller is
            # merged rather than overwritten.
            kwargs["extra_body"] = {
                **extra_body,
                "thinking": {
                    "type": (
                        "enabled"
                        if self.parameters.thinking_enable
                        else "disabled"
                    ),
                    **thinking,
                },
            }

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)

        if fmt_tools:
            kwargs["tools"] = fmt_tools

        if fmt_tool_choice is not None:
            kwargs["tool_choice"] = fmt_tool_choice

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
        """Parse the GLM streaming response.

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
                    usage = ChatUsage(
                        input_tokens=u.prompt_tokens or 0,
                        output_tokens=u.completion_tokens or 0,
                        time=(datetime.now() - start_datetime).total_seconds(),
                        cache_input_tokens=getattr(
                            getattr(u, "prompt_tokens_details", None),
                            "cached_tokens",
                            0,
                        )
                        or 0,
                    )

                if choice is None:
                    # The GLM stream may end with a usage-only chunk that has
                    # no choices (this also happens for ``stream_options``
                    # consumers). Forward it as an empty-content delta so the
                    # base class ``__call__`` can absorb ``usage`` into
                    # ``acc_res``; the empty delta itself is filtered out of
                    # the surfaced stream by ``_stream``.
                    if usage is not None or delta_res.response_model:
                        delta_res.usage = usage
                        yield delta_res
                    continue

                if self.raise_on_content_filter:
                    blocked_error = _zhipu_response_block_error(
                        choice,
                        request_id=response_id,
                        partial_output=has_output,
                    )
                    if blocked_error is not None:
                        raise blocked_error
                if terminal:
                    delta_res.finished_reason = _chat_finish_reason(
                        choice,
                        "zhipu",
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
        """Parse the GLM non-streaming response.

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
        if self.raise_on_content_filter:
            blocked_error = _zhipu_response_block_error(
                choice,
                request_id=getattr(response, "id", None),
            )
            if blocked_error is not None:
                raise blocked_error
        reason = _chat_finish_reason(
            choice,
            "zhipu",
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
            usage = ChatUsage(
                input_tokens=u.prompt_tokens or 0,
                output_tokens=u.completion_tokens or 0,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    getattr(u, "prompt_tokens_details", None),
                    "cached_tokens",
                    0,
                )
                or 0,
            )

        resp_kwargs: dict[str, Any] = {
            "response_model": _response_model(response),
            "content": content_blocks,
            "finished_reason": reason,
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
        """Validate, filter, and format tools and tool_choice for the GLM API.

        The GLM ``tool_choice`` field accepts ``"auto"`` **only** — there is
        no way to force a named function, ``"required"`` or ``"none"``
        (https://docs.bigmodel.cn/cn/guide/capabilities/function-calling).
        Sending any other value is rejected by the API, so every request that
        carries tools is downgraded to ``"auto"``:

        - ``tool_choice.tools`` still filters the schema list, which is the
          supported way to narrow the candidate set;
        - a named ``mode`` cannot be enforced and therefore becomes ``auto``
          — the caller keeps the tool schemas, the model decides;
        - ``"none"`` drops the schemas entirely, which is the faithful
          equivalent of "do not call a tool" for this API.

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

        if tool_choice.mode == "none":
            return None, None

        return tools, "auto"
