# -*- coding: utf-8 -*-
"""The Ollama chat model implementation."""
import inspect
import json
from datetime import datetime
from typing import Literal, Any, AsyncGenerator, TYPE_CHECKING, List, Type

from pydantic import Field

from ..._utils._common import _generate_id, _flatten_json_schema
from .._base import ChatModelBase
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from .._utils import _response_model
from ...credential import OllamaCredential
from ...exception import ModelGenerationError
from ...formatter import FormatterBase, OllamaChatFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...tool import ToolChoice
from ..._logging import logger

if TYPE_CHECKING:
    from ollama._types import ChatResponse as OllamaChatResponse
else:
    OllamaChatResponse = Any


def _ollama_finish_reason(response: OllamaChatResponse) -> FinishedReason:
    """Require done=true. Older servers may omit done_reason."""
    reason = getattr(response, "done_reason", None)
    if getattr(response, "done", False) is True:
        if reason in (None, "stop"):
            return FinishedReason.COMPLETED
        if reason == "length":
            return FinishedReason.LENGTH
    raise ModelGenerationError(
        f"Ollama returned no valid completion: {reason}.",
        provider="ollama",
        reason=reason,
        request_id=getattr(response, "id", None),
    )


def _simplify_union(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema
    union = schema.get("anyOf") or schema.get("oneOf")
    if not union or not all(isinstance(branch, dict) for branch in union):
        return schema
    rest = {k: v for k, v in schema.items() if k not in ("anyOf", "oneOf")}
    branches = [
        _simplify_union(branch)
        for branch in union
        if branch.get("type") != "null"
    ]
    if len(branches) == 1:
        return {**branches[0], **rest}
    types = [branch.get("type") for branch in branches]
    if types and all(isinstance(type_, str) for type_ in types):
        return {"type": list(dict.fromkeys(types)), **rest}
    return schema


def _keep_parameter_types(tool: dict) -> dict:
    function = tool["function"]
    parameters = function.get("parameters")
    if not parameters or not parameters.get("properties"):
        return tool
    properties = {
        name: _simplify_union(schema)
        for name, schema in _flatten_json_schema(parameters)[
            "properties"
        ].items()
    }
    return {
        **tool,
        "function": {
            **function,
            "parameters": {**parameters, "properties": properties},
        },
    }


class OllamaChatModel(ChatModelBase):
    """The Ollama chat model."""

    _provider = "ollama"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the Ollama chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description="The maximum number of tokens for the LLM output.",
            gt=0,
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description="Whether to enable thinking"
            " (for models like qwen3, deepseek-r1)."
            " When None, the ``think`` option is not sent and the"
            " model's default behavior applies.",
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=2,
        )

    type: Literal["ollama_chat"] = "ollama_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: OllamaCredential | None = None,
        model: str = "",
        parameters: "OllamaChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 32768,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the Ollama chat model.

        Args:
            credential (`OllamaCredential | None`, defaults to `None`):
                The Ollama connection settings. When ``None``, a default
                ``OllamaCredential`` (localhost) will be used.
            model (`str`):
                The Ollama model name, e.g. ``llama3.3`` or ``qwen3:14b``.
            parameters (`OllamaChatModel.Parameters | None`, defaults to \
            `None`):
                The Ollama API parameters. When ``None``, the default
                parameters will be used.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the Ollama API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `32768`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the Ollama API. When ``None``, an
                ``OllamaChatFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``ollama.AsyncClient``
                and onward to the underlying ``httpx.AsyncClient``
                (e.g. ``timeout``, ``headers``, ``verify``).
        """
        resolved_credential = credential or OllamaCredential()

        super().__init__(
            credential=resolved_credential,
            model=model,
            parameters=parameters or self.Parameters(),
            stream=stream,
            max_retries=max_retries,
            max_continuations=max_continuations,
            retry_delay=retry_delay,
            context_size=context_size,
        )

        self.formatter = formatter or OllamaChatFormatter()
        self.client_kwargs = client_kwargs or {}

        try:
            import ollama
        except ModuleNotFoundError as error:
            raise ImportError(
                "OllamaChatModel requires ollama. "
                'Install it with: pip install "agentscope[model-ollama]"',
            ) from error

        self.client: ollama.AsyncClient = ollama.AsyncClient(
            host=self.credential.host,
            **self.client_kwargs,
        )

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        import httpx

        # Local service: retry transient transport-layer failures only.
        # ollama.ResponseError wraps server-side errors regardless of cause
        # (incl. 4xx like "model not found"), so we don't retry on it.
        return (
            httpx.ConnectError,
            httpx.ReadTimeout,
            httpx.RemoteProtocolError,
        )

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
        """Call the Ollama chat API.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                A list of message dicts with ``role`` and ``content`` keys.
            tools (`list[dict]`, default `None`):
                The tools JSON schemas.
            tool_choice (`ToolChoice | None`, optional):
                Not supported by Ollama yet (ignored with warning).
            **generate_kwargs (`Any`):
                Extra keyword arguments forwarded to the Ollama API.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                A ``ChatResponse`` when streaming is disabled, or an async
                generator of ``ChatResponse`` objects when streaming is
                enabled.
        """
        formatted_messages = await self.formatter.format(messages)

        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": self.stream,
        }

        options: dict[str, Any] = {}
        if self.parameters.max_tokens is not None:
            options["num_predict"] = self.parameters.max_tokens
        if self.parameters.temperature is not None:
            options["temperature"] = self.parameters.temperature
        if options:
            kwargs["options"] = options

        if self.parameters.thinking_enable is not None:
            kwargs["think"] = self.parameters.thinking_enable

        kwargs.update(generate_kwargs)

        fmt_tools, _ = self._format_tools(tools, tool_choice)

        if fmt_tools:
            kwargs["tools"] = fmt_tools

        start_datetime = datetime.now()
        response = await self.client.chat(**kwargs)

        if self.stream:
            return self._parse_stream_response(start_datetime, response)

        return await self._parse_completion_response(start_datetime, response)

    def _get_disable_thinking_kwargs(self) -> dict:
        """Ollama uses a top-level ``think`` option."""
        return {"think": False}

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list[dict] | None, None]:
        """Validate, filter tools, and warn if tool_choice is set.

        Ollama does not support ``tool_choice`` natively. When
        ``tool_choice.tools`` is specified the schemas list is filtered to
        only those tools. Any ``tool_choice.mode`` value is ignored with a
        warning.

        Args:
            tools (`list[dict] | None`, optional):
                The raw tool schemas.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice configuration.

        Returns:
            `tuple[list[dict] | None, None]`:
                A tuple of (filtered_tools, None) — tool_choice is always
                ``None`` since Ollama does not support it.
        """
        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)
            if tool_choice.tools:
                allowed = set(tool_choice.tools)
                tools = [t for t in tools if t["function"]["name"] in allowed]

        if tool_choice:
            logger.warning(
                "Ollama ignores tool_choice.mode; "
                "tool_choice.tools is still applied to filter tool schemas.",
            )

        if tools:
            tools = [_keep_parameter_types(tool) for tool in tools]

        return tools, None

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: Any,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the Ollama streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`Any`):
                The Ollama async stream object.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``
                followed by a final one with ``is_last=True``.
        """
        response_id: str = _generate_id()
        text_id: str = _generate_id()
        thinking_id: str = _generate_id()

        finished = False
        try:
            async for chunk in response:
                if finished:
                    continue
                finished = getattr(chunk, "done", False) is True
                delta_res = ChatResponse(
                    response_model=_response_model(chunk),
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                if finished:
                    delta_res.finished_reason = _ollama_finish_reason(chunk)
                elif getattr(chunk, "done_reason", None) == "length":
                    delta_res.finished_reason = FinishedReason.LENGTH
                msg = chunk.message

                # Thinking
                if getattr(msg, "thinking", None):
                    delta_res.append_thinking(
                        block_id=thinking_id,
                        thinking=msg.thinking,
                    )

                # Text
                if msg.content:
                    delta_res.append_text(
                        block_id=text_id,
                        text=msg.content,
                    )

                # The client drops the server's call id; positions repeat
                # in the next round, so allocate a fresh id per call.
                for tool_call in msg.tool_calls or []:
                    delta_res.append_tool_call(
                        block_id=_generate_id(),
                        name=tool_call.function.name,
                        input=json.dumps(
                            tool_call.function.arguments,
                            ensure_ascii=False,
                        ),
                    )

                current_time = (
                    datetime.now() - start_datetime
                ).total_seconds()
                delta_res.usage = ChatUsage(
                    input_tokens=getattr(chunk, "prompt_eval_count", 0) or 0,
                    output_tokens=getattr(chunk, "eval_count", 0) or 0,
                    time=current_time,
                )

                yield delta_res
        finally:
            # Closing the parser does not implicitly close its delegated
            # SDK generator. Await its response cleanup before returning.
            aclose = getattr(response, "aclose", None)
            if aclose is not None:
                result = aclose()
                if inspect.isawaitable(result):
                    await result

        if not finished:
            raise EOFError("Ollama stream ended without done=true.")

    async def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: OllamaChatResponse,
    ) -> ChatResponse:
        """Parse the Ollama non-streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`OllamaChatResponse`):
                The Ollama chat response object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.
        """
        reason = _ollama_finish_reason(response)
        content_blocks: List[TextBlock | ToolCallBlock | ThinkingBlock] = []

        message_thinking = getattr(response.message, "thinking", None)
        if message_thinking:
            content_blocks.append(ThinkingBlock(thinking=message_thinking))

        if response.message.content:
            content_blocks.append(TextBlock(text=response.message.content))

        for tool_call in response.message.tool_calls or []:
            content_blocks.append(
                ToolCallBlock(
                    id=_generate_id(),
                    name=tool_call.function.name,
                    input=json.dumps(
                        tool_call.function.arguments,
                        ensure_ascii=False,
                    ),
                ),
            )

        usage = None
        prompt_eval = getattr(response, "prompt_eval_count", None)
        eval_count = getattr(response, "eval_count", None)
        if prompt_eval is not None and eval_count is not None:
            usage = ChatUsage(
                input_tokens=prompt_eval,
                output_tokens=eval_count,
                time=(datetime.now() - start_datetime).total_seconds(),
            )

        return ChatResponse(
            response_model=_response_model(response),
            id=getattr(response, "id", None) or _generate_id(),
            finished_reason=reason,
            content=content_blocks,
            is_last=True,
            usage=usage,
        )
