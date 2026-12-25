# -*- coding: utf-8 -*-
"""The xAI chat model implementation using the official xai_sdk."""
from datetime import datetime
from typing import Any, AsyncGenerator, List, Literal, TYPE_CHECKING, Type

from pydantic import Field

from ..._utils._common import _generate_id
from .._base import ChatModelBase, _TOOL_CHOICE_LITERAL_MODES
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from .._utils import _response_model
from ...credential import XAICredential
from ...formatter import XAIChatFormatter
from ...message import (
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from ...types._tool_choice import ToolChoice

if TYPE_CHECKING:
    from xai_sdk import AsyncClient
    from xai_sdk.chat import Response
else:
    AsyncClient = Any
    Response = Any


def _xai_finish_reason(response: Response) -> FinishedReason:
    """Require a successful terminal reason before accepting tool calls."""
    reason = getattr(response, "finish_reason", None)
    if reason in ("REASON_STOP", "REASON_TOOL_CALLS"):
        return FinishedReason.COMPLETED
    if reason in ("REASON_MAX_LEN", "REASON_MAX_CONTEXT"):
        return FinishedReason.LENGTH
    if reason == "REASON_TIME_LIMIT":
        raise TimeoutError("xAI stopped generation at its time limit.")
    raise EOFError(f"xAI returned no valid finish_reason: {reason}.")


class XAIChatModel(ChatModelBase):
    """The xAI chat model using the official ``xai_sdk`` gRPC client.

    This model provides native access to xAI-specific features such as
    server-side agentic tools (web search, X search, code execution) and
    reasoning effort control, which are not available through the
    OpenAI-compatible REST endpoint.
    """

    _provider = "xai"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the xAI chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description="The maximum number of tokens for the LLM output.",
            gt=0,
        )
        """The maximum number of tokens to generate."""

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description=(
                "None and True forward reasoning_effort when it is set. "
                "If reasoning_effort is unset, neither adds reasoning "
                "parameters; the provider default applies. False raises "
                "ValueError before making a request because this adapter "
                "does not support disabling thinking."
            ),
        )

        reasoning_effort: Literal["low", "medium", "high"] | None = Field(
            default=None,
            title="Reasoning Effort",
            description=(
                "Controls the depth of reasoning for models that support "
                "extended thinking (e.g. ``grok-3-mini``). Set to "
                "``'low'``, ``'medium'``, or ``'high'`` to enable reasoning "
                "with the corresponding effort level. When None, no "
                "reasoning effort is sent."
            ),
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=2,
        )
        """The sampling temperature."""

        top_p: float | None = Field(
            default=None,
            title="Top P",
            description="The top-p nucleus sampling value.",
            gt=0,
            le=1,
        )
        """The top-p sampling parameter."""

    type: Literal["xai_chat"] = "xai_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: XAICredential,
        model: str,
        parameters: "XAIChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 131072,
        formatter: XAIChatFormatter | None = None,
        client_kwargs: dict[str, Any] | None = None,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the xAI chat model.

        Args:
            credential (`XAICredential`):
                The xAI credential used to authenticate API calls.
            model (`str`):
                The xAI model name, e.g. ``grok-3`` or ``grok-3-mini``.
            parameters (`XAIChatModel.Parameters | None`, defaults to \
            `None`):
                The xAI API parameters. When ``None``, the default
                parameters will be used.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the xAI API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `131072`):
                The model context size used for context compression.
            formatter (`XAIChatFormatter | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to xai_sdk
                proto messages. When ``None``, an ``XAIChatFormatter``
                instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``xai_sdk.AsyncClient``
                (e.g. ``timeout``, ``metadata``, ``channel_options``). Keys
                that overlap with credential-derived arguments (such as
                ``api_key`` or ``api_host``) take precedence over the
                credential values.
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
        )
        self.formatter = formatter or XAIChatFormatter()
        self.client_kwargs = client_kwargs or {}

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        import grpc

        # xai_sdk uses grpc.aio under the hood; transport/API failures surface
        # as grpc.aio.AioRpcError (subclass of grpc.RpcError). We retry the
        # whole class because the retry mechanism here only filters by type,
        # not by status code — so 4xx-equivalents (UNAUTHENTICATED, INVALID
        # _ARGUMENT) will also be retried a few times before failing, which
        # we accept. Note xai_sdk additionally retries UNAVAILABLE 5 times at
        # the gRPC layer with exponential backoff before raising to us.
        return (grpc.RpcError,)

    def _request_model_name(self, kwargs: dict) -> str:
        """Resolve the model name after top-level overrides."""
        model = kwargs.get("model")
        return model if isinstance(model, str) else self.model

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        **generate_kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the xAI API using the official ``xai_sdk`` gRPC client.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                A list of ``Msg`` objects representing the conversation.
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
        if self.parameters.thinking_enable is False:
            raise ValueError(
                "The xAI SDK does not support disabling thinking. "
                "Set thinking_enable to None or True and use "
                "reasoning_effort to control reasoning depth.",
            )

        from xai_sdk import AsyncClient

        client = AsyncClient(
            **{
                "api_key": self.credential.api_key.get_secret_value(),
                "api_host": self.credential.api_host,
                **self.client_kwargs,
            },
        )

        xai_messages = await self.formatter.format(messages)

        xai_tools, xai_tool_choice = self._format_tools(tools, tool_choice)

        create_kwargs: dict[str, Any] = {"model": model_name}
        if self.parameters.max_tokens is not None:
            create_kwargs["max_tokens"] = self.parameters.max_tokens
        if self.parameters.temperature is not None:
            create_kwargs["temperature"] = self.parameters.temperature
        if self.parameters.top_p is not None:
            create_kwargs["top_p"] = self.parameters.top_p
        if self.parameters.reasoning_effort is not None:
            create_kwargs[
                "reasoning_effort"
            ] = self.parameters.reasoning_effort
        if xai_tools:
            create_kwargs["tools"] = xai_tools
        if xai_tool_choice is not None:
            create_kwargs["tool_choice"] = xai_tool_choice

        create_kwargs.update(generate_kwargs)

        chat = client.chat.create(**create_kwargs)
        for xai_msg in xai_messages:
            chat.append(xai_msg)

        start_datetime = datetime.now()

        if self.stream:
            return self._parse_stream_response(start_datetime, chat, client)

        try:
            response = await chat.sample()
        finally:
            await client.close()

        return self._parse_completion_response(start_datetime, response)

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list | None, Any]:
        """Validate, filter, and format tools and tool_choice for the xAI API.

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
            `tuple[list | None, Any]`:
                A tuple of (xai_tools, xai_tool_choice) ready for the
                ``xai_sdk`` client.
        """
        from xai_sdk.chat import required_tool, tool

        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)
            if tool_choice.tools:
                allowed = set(tool_choice.tools)
                tools = [t for t in tools if t["function"]["name"] in allowed]

        xai_tools = None
        if tools:
            xai_tools = []
            for t in tools:
                if t.get("type") == "function" and "function" in t:
                    fn = t["function"]
                    xai_tools.append(
                        tool(
                            name=fn["name"],
                            description=fn.get("description", ""),
                            parameters=fn.get("parameters", {}),
                        ),
                    )

        if not tool_choice:
            return xai_tools, None

        mode = tool_choice.mode

        if mode in _TOOL_CHOICE_LITERAL_MODES:
            return xai_tools, mode

        return xai_tools, required_tool(mode)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        chat: Any,
        client: AsyncClient,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the xAI streaming response from ``xai_sdk``.

        Each iteration yields only the incremental *delta* content; the
        base ``ChatModelBase.__call__`` accumulates them and emits the
        final ``is_last=True`` chunk. ``xai_sdk`` does not stream tool
        calls or usage — both are only available on the final response
        object — so after the delta loop exits we emit one last carrier
        delta containing the full ``ToolCallBlock`` list and ``usage``
        for the accumulator to merge.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            chat (`Any`):
                The ``xai_sdk`` chat session object.
            client (`AsyncClient`):
                The ``xai_sdk.AsyncClient`` instance; closed when the
                generator is exhausted or abandoned.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``.
        """
        # xAI exposes the upstream response id from the very first
        # streamed ``response`` object; fall back to a locally-generated
        # id so every delta carries a stable identifier before then.
        response_id: str = _generate_id()
        text_id: str = _generate_id()
        thinking_id: str = _generate_id()
        last_response = None

        try:
            async for response, chunk in chat.stream():
                upstream_id = getattr(response, "id", None)
                if upstream_id:
                    response_id = upstream_id

                delta_res = ChatResponse(
                    response_model=_response_model(
                        getattr(chunk, "proto", None),
                    ),
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                delta_thinking: str = chunk.reasoning_content or ""
                if delta_thinking:
                    delta_res.append_thinking(
                        delta_thinking,
                        block_id=thinking_id,
                    )

                delta_text: str = chunk.content or ""
                if delta_text:
                    delta_res.append_text(delta_text, block_id=text_id)

                if delta_res.content or delta_res.response_model:
                    yield delta_res

                last_response = response

        finally:
            await client.close()

        # ``xai_sdk`` does not stream tool calls or usage — both are only
        # populated on the final accumulated ``response`` object. Emit a
        # single trailing carrier delta so the base accumulator picks up
        # the ``ToolCallBlock``s and ``ChatUsage``.
        trailing = ChatResponse(
            content=[],
            is_last=False,
            id=response_id,
        )

        if last_response is None:
            raise EOFError("xAI stream ended without a response.")
        trailing.response_model = _response_model(
            getattr(last_response, "proto", None),
        )
        for tc in getattr(last_response, "tool_calls", None) or []:
            trailing.append_tool_call(
                block_id=tc.id,
                name=tc.function.name,
                input=tc.function.arguments,
            )

        if getattr(last_response, "usage", None) is not None:
            u = last_response.usage
            trailing.usage = ChatUsage(
                input_tokens=u.prompt_tokens,
                output_tokens=u.completion_tokens + u.reasoning_tokens,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    u,
                    "cached_prompt_text_tokens",
                    0,
                ),
            )

        try:
            trailing.finished_reason = _xai_finish_reason(last_response)
        except (TimeoutError, EOFError):
            # Retain the last argument snapshot for diagnostics.
            if trailing.content or trailing.usage:
                yield trailing
            raise

        if (
            trailing.content
            or trailing.response_model
            or trailing.usage
            or trailing.finished_reason == FinishedReason.LENGTH
        ):
            yield trailing

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: Response,
    ) -> ChatResponse:
        """Parse the xAI non-streaming response from ``xai_sdk``.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`Any`):
                The ``xai_sdk`` ``Response`` object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.
        """
        reason = _xai_finish_reason(response)
        content_blocks: List[TextBlock | ToolCallBlock | ThinkingBlock] = []

        if response.reasoning_content:
            content_blocks.append(
                ThinkingBlock(thinking=response.reasoning_content),
            )
        if response.content:
            content_blocks.append(TextBlock(text=response.content))

        for tc in response.tool_calls or []:
            content_blocks.append(
                ToolCallBlock(
                    id=tc.id,
                    name=tc.function.name,
                    input=tc.function.arguments,
                ),
            )

        usage = None
        if response.usage is not None:
            u = response.usage
            usage = ChatUsage(
                input_tokens=u.prompt_tokens,
                output_tokens=u.completion_tokens + u.reasoning_tokens,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    u,
                    "cached_prompt_text_tokens",
                    0,
                ),
            )

        resp_kwargs: dict[str, Any] = {
            "response_model": _response_model(
                getattr(response, "proto", None),
            ),
            "content": content_blocks,
            "finished_reason": reason,
            "is_last": True,
            "usage": usage,
        }
        response_id = getattr(response, "id", None)
        if response_id:
            resp_kwargs["id"] = response_id

        return ChatResponse(**resp_kwargs)
