# -*- coding: utf-8 -*-
"""The DashScope chat model class (OpenAI-compatible implementation)."""
import base64
import re
import warnings
from collections import OrderedDict
from datetime import datetime
from typing import Any, AsyncGenerator, List, Literal, Type, TYPE_CHECKING

from pydantic import Field

from ..._utils._audio import _build_streaming_wav_header, _build_wav_header
from ..._utils._common import _generate_id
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
from ...credential import DashScopeCredential
from ...exception import ContentBlockedPhase
from ...formatter import FormatterBase, DashScopeChatFormatter
from ...message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from ...tool import ToolChoice

if TYPE_CHECKING:
    from openai.types.chat import ChatCompletion
    from openai import AsyncStream
else:
    ChatCompletion = Any
    AsyncStream = Any


class DashScopeChatModel(ChatModelBase):
    """The DashScope chat model (OpenAI-compatible implementation).

    This implementation uses the OpenAI Python SDK to call DashScope's
    OpenAI-compatible endpoint (``compatible-mode/v1``), which supports
    both text-only and multimodal (image/video) inputs through the same
    unified API.

    Set ``max_continuations`` to continue length-truncated text. Supported
    models use native Partial Mode. If a model requires non-thinking mode,
    disable thinking explicitly or use a known non-thinking default.
    """

    _provider = "dashscope"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for DashScope LLM API."""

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
                "DashScope uses its default behavior for the model."
            ),
        )

        thinking_budget: int | None = Field(
            default=None,
            title="Thinking Budget",
            description="The thinking budget for the LLM output.",
            gt=0,
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            lt=2,
        )

        top_p: float | None = Field(
            default=None,
            title="Top P",
            description="The top P value for the LLM output.",
            gt=0,
            le=1,
        )

        top_k: int | None = Field(
            default=None,
            title="Top K",
            description="The top K value for the LLM output.",
            gt=0,
            le=100,
        )

        parallel_tool_calls: bool = Field(
            default=True,
            title="Parallel Tool Calls",
            description="If enable parallel tool calls for the LLM output.",
        )

        voice: str | None = Field(
            default=None,
            title="Voice",
            description=(
                "Voice for audio output on omni-style models (e.g. "
                "``qwen3.5-omni-plus``). Setting this implicitly asks the "
                "model to speak its response — ``modalities`` is filled in "
                "automatically. Supported voices vary by model — see the "
                "model card's ``voice.suggestions``. Any value the API "
                "accepts works — the suggestions are convenience-only. "
                "Leave unset for text-only "
                "responses."
            ),
        )

    type: Literal["dashscope_chat"] = "dashscope_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: DashScopeCredential,
        model: str,
        parameters: "DashScopeChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 131072,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_content_filter: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the DashScope chat model.

        Args:
            credential (`DashScopeCredential`):
                The DashScope credential used to authenticate API calls.
            model (`str`):
                The DashScope model name, e.g. ``qwen-plus``.
            parameters (`DashScopeChatModel.Parameters | None`, defaults to \
            `None`):
                The DashScope API parameters. When ``None``, the default
                parameters will be used.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the DashScope API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `131072`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the DashScope API. When ``None``, a
                ``DashScopeChatFormatter`` instance will be used.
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
        self.formatter = formatter or DashScopeChatFormatter()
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
        """Normalize structured DashScope data-inspection errors."""
        if not self.raise_on_content_filter:
            return error
        normalized = _normalize_openai_compatible_content_error(
            error,
            provider="dashscope",
            blocked_codes={
                "datainspectionfailed",
                "data_inspection_failed",
            },
            phase=ContentBlockedPhase.UNKNOWN,
        )
        return normalized or error

    def _native_prefix(self, kwargs: dict) -> dict | None:
        """Select Partial Mode for documented model families and modes."""
        name = self.model.lower()
        if name in {
            "qwen4-max",
            "vanchin/deepseek-v3.2-think",
            "antdigital/ling-3.1-flash",
            "siliconflow/deepseek-v3-0324",
            "kimi/kimi-k2.5",
            "kimi/kimi-k2.6",
            "kimi/kimi-k3",
            "kimi/kimi-k3.1-pro",
            "kimi/kimi-k3.1-pro-highspeed",
        } or re.match(
            r"^qwen(?:2\.5|3)?-coder(?:-|$)"
            r"|^qwen(?:2\.5)?-math(?:-|$)"
            r"|^qwen(?:3-vl-(?:plus|flash)|-vl-(?:plus|max))(?:-|$)"
            r"|^qwen2\.5-[0-9]",
            name,
        ):
            return {"partial": True}
        thinking = (kwargs.get("extra_body") or {}).get(
            "enable_thinking",
            self.parameters.thinking_enable,
        )
        if thinking is None and (
            name == "siliconflow/deepseek-v3.1-terminus"
            or re.fullmatch(
                r"qwen-(?:max|plus|flash)(?:-latest|-\d{4}-\d\d-\d\d)?",
                name,
            )
        ):
            return {"partial": True}
        if thinking is False and (
            name == "siliconflow/deepseek-v3.1-terminus"
            or re.match(
                r"^qwen(?:3(?:\.[678])?)?-max(?:-|$)"
                r"|^qwen(?:3\.[567])?-(?:plus|flash)(?:-|$)"
                r"|^qwen-turbo(?:-|$)"
                r"|^qwen3(?:\.[56]|-vl)?-[0-9]",
                name,
            )
        ):
            return {"partial": True}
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
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the DashScope chat completions API via OpenAI-compatible
        endpoint.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                The Msg objects that will be formatted and sent to the API.
            tools (`list[dict] | None`, default `None`):
                The tools JSON schemas that the model can use.
            tool_choice (`ToolChoice | None`, default `None`):
                Controls which (if any) tool is called by the model.
            **kwargs (`Any`):
                The keyword arguments for DashScope chat completions API,
                e.g. ``temperature``, ``max_tokens``, ``top_p``, etc.
        """
        formatted_messages = await self.formatter.format(messages)
        if _continuation is not None:
            formatted_messages = [*formatted_messages, _continuation]

        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": formatted_messages,
            "stream": self.stream,
        }

        if self.parameters.max_tokens is not None:
            request_kwargs["max_tokens"] = self.parameters.max_tokens

        if self.parameters.temperature is not None:
            request_kwargs["temperature"] = self.parameters.temperature

        if self.parameters.top_p is not None:
            request_kwargs["top_p"] = self.parameters.top_p

        if self.parameters.voice is not None:
            # Requesting audio output implies ``modalities`` must include
            # ``"audio"``; set it automatically so callers don't have to.
            # ``format`` is forced to ``pcm16``: omni streaming delivers raw
            # PCM upstream regardless of the requested format, and we wrap
            # it as WAV in ``_parse_stream_response`` before yielding.
            request_kwargs["audio"] = {
                "voice": self.parameters.voice,
                "format": "pcm16",
            }
            request_kwargs["modalities"] = ["text", "audio"]

        request_kwargs.update(kwargs)

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)
        if fmt_tools is not None:
            request_kwargs["tools"] = fmt_tools
            if not self.parameters.parallel_tool_calls:
                request_kwargs["parallel_tool_calls"] = False
        if fmt_tool_choice is not None:
            request_kwargs["tool_choice"] = fmt_tool_choice

        eb = dict(request_kwargs.get("extra_body") or {})
        request_kwargs["extra_body"] = eb

        if self.parameters.thinking_enable is not None:
            eb.setdefault(
                "enable_thinking",
                self.parameters.thinking_enable,
            )
        if self.parameters.thinking_budget is not None:
            eb.setdefault(
                "thinking_budget",
                self.parameters.thinking_budget,
            )
        if self.parameters.top_k is not None:
            eb.setdefault("top_k", self.parameters.top_k)

        if self.stream:
            request_kwargs["stream_options"] = {"include_usage": True}

        start_datetime = datetime.now()
        response = await self.client.chat.completions.create(**request_kwargs)

        if self.stream:
            return self._parse_stream_response(start_datetime, response)

        return self._parse_completion_response(start_datetime, response)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: AsyncStream,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the DashScope streaming response (OpenAI-compatible format).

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
        # ``True`` once the first audio chunk has been prefixed with a
        # streaming WAV header and yielded.
        audio_header_sent: bool = False

        usage = None
        response_id: str = _generate_id()
        text_id = _generate_id()
        thinking_id: str = _generate_id()
        audio_id = _generate_id()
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
                    ptd = getattr(u, "prompt_tokens_details", None)
                    if ptd and hasattr(ptd, "cached_tokens"):
                        cache_read = ptd.cached_tokens or 0
                    else:
                        cache_read = 0
                    usage = ChatUsage(
                        input_tokens=u.prompt_tokens or 0,
                        output_tokens=u.completion_tokens or 0,
                        time=(datetime.now() - start_datetime).total_seconds(),
                        cache_input_tokens=cache_read,
                    )

                if choice is None:
                    if usage is not None or delta_res.response_model:
                        delta_res.usage = usage
                        yield delta_res
                    continue

                blocked_error = _openai_compatible_response_block_error(
                    choice,
                    include_content_filter=self.raise_on_content_filter,
                    provider="dashscope",
                    request_id=response_id,
                    partial_output=has_output,
                )
                if blocked_error is not None:
                    raise blocked_error
                if terminal:
                    delta_res.finished_reason = _chat_finish_reason(
                        choice,
                        "dashscope",
                        response_id,
                    )
                delta = choice.delta

                # Thinking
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
                    index = tool_call.index
                    fn = getattr(tool_call, "function", None)
                    delta_name = getattr(fn, "name", None) if fn else None
                    delta_args = getattr(fn, "arguments", None) if fn else None

                    # Record the id and name in case following deltas
                    # don't provide them
                    if index not in tool_call_mapping:
                        tool_call_mapping[index] = (
                            tool_call.id,
                            delta_name or "unknown",
                        )

                    stored_id, stored_name = tool_call_mapping[index]

                    delta_res.append_tool_call(
                        block_id=tool_call.id or stored_id,
                        name=delta_name or stored_name,
                        input=delta_args or "",
                    )

                # Data block
                if getattr(delta, "audio", None):
                    delta_audio = getattr(delta, "audio", None)
                    if isinstance(delta_audio, dict):
                        audio_chunk = delta_audio.get("data", "")
                        transcript_chunk = (
                            delta_audio.get("transcript", "") or ""
                        )
                    else:
                        audio_chunk = getattr(delta_audio, "data", "")
                        transcript_chunk = (
                            getattr(delta_audio, "transcript", "") or ""
                        )

                    # Omni models deliver the spoken text in
                    # ``delta.audio.transcript`` rather than in
                    # ``delta.content``. Append it to the same text block id
                    # so the agent receives the text as well as the audio,
                    # mirroring the OpenAI Chat model.
                    if transcript_chunk:
                        delta_res.append_text(
                            block_id=text_id,
                            text=transcript_chunk,
                        )

                    if audio_chunk:
                        pcm_bytes = base64.b64decode(audio_chunk)
                        if not audio_header_sent:
                            payload = _build_streaming_wav_header() + pcm_bytes
                            audio_header_sent = True
                        else:
                            payload = pcm_bytes
                        # ``append_data_block`` expects the raw incremental
                        # media bytes and handles base64 encoding internally
                        # (see ``ChatResponse.append_data_block``); passing an
                        # already base64-encoded string here would result in
                        # double-encoding.
                        delta_res.append_data_block(
                            block_id=audio_id,
                            data=payload,
                            media_type="audio/wav",
                        )

                if (
                    delta_res.content
                    or delta_res.response_model
                    or usage
                    or delta_res.finished_reason != FinishedReason.COMPLETED
                ):
                    delta_res.usage = usage
                    has_output = has_output or bool(delta_res.content)
                    yield delta_res

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: ChatCompletion,
    ) -> ChatResponse:
        """Parse the DashScope non-streaming response (OpenAI-compatible
        format).

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`ChatCompletion`):
                The OpenAI-compatible chat completion object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.
        """
        content_blocks: List[
            TextBlock | ToolCallBlock | ThinkingBlock | DataBlock
        ] = []

        choice = _chat_choice(response)
        blocked_error = _openai_compatible_response_block_error(
            choice,
            include_content_filter=self.raise_on_content_filter,
            provider="dashscope",
            request_id=getattr(response, "id", None),
        )
        if blocked_error is not None:
            raise blocked_error
        reason = _chat_finish_reason(
            choice,
            "dashscope",
            getattr(response, "id", None),
        )
        if choice is not None:
            reasoning = getattr(choice.message, "reasoning_content", None)
            if isinstance(reasoning, str) and reasoning:
                content_blocks.append(ThinkingBlock(thinking=reasoning))

            if choice.message.content:
                content_blocks.append(TextBlock(text=choice.message.content))

            # An omni model with ``voice`` set answers through
            # ``message.audio``: the spoken text is in ``transcript`` and
            # ``content`` is usually ``None``, so without this the whole
            # reply is dropped. The request forces ``format: pcm16`` (see
            # the ``audio`` request block), i.e. headerless raw PCM; wrap
            # it as a complete WAV, like the streaming path and the
            # OpenAI Chat model do.
            audio_obj = getattr(choice.message, "audio", None)
            if audio_obj is not None:
                if isinstance(audio_obj, dict):
                    audio_data = audio_obj.get("data", "") or ""
                    audio_transcript = audio_obj.get("transcript", "") or ""
                else:
                    audio_data = getattr(audio_obj, "data", "") or ""
                    audio_transcript = (
                        getattr(audio_obj, "transcript", "") or ""
                    )
                if not choice.message.content and audio_transcript:
                    content_blocks.append(TextBlock(text=audio_transcript))
                if audio_data:
                    payload = base64.b64decode(audio_data)
                    payload = _build_wav_header(len(payload)) + payload
                    content_blocks.append(
                        DataBlock(
                            source=Base64Source(
                                data=base64.b64encode(payload).decode("ascii"),
                                media_type="audio/wav",
                            ),
                        ),
                    )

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
            ptd = getattr(u, "prompt_tokens_details", None)
            if ptd and hasattr(ptd, "cached_tokens"):
                cache_read = ptd.cached_tokens or 0
            else:
                cache_read = 0
            usage = ChatUsage(
                input_tokens=u.prompt_tokens or 0,
                output_tokens=u.completion_tokens or 0,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=cache_read,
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
        """Validate and format tools and tool_choice for DashScope.

        DashScope supports "auto", "none", and "required" modes in
        OpenAI-compatible format. When ``tool_choice.tools`` is specified
        the schemas list is filtered to only those tools. When
        ``tool_choice.mode`` is a specific tool name (str) the model is
        forced to call exactly that tool.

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

        fmt_tools = None
        if tools:
            for value in tools:
                if (
                    not isinstance(value, dict)
                    or "type" not in value
                    or value["type"] != "function"
                    or "function" not in value
                ):
                    raise ValueError(
                        f"Each schema must be a dict with 'type' as "
                        f"'function' and 'function' key, got {value}",
                    )
            fmt_tools = tools

        if not tool_choice:
            return fmt_tools, None

        mode = tool_choice.mode

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            return fmt_tools, {
                "type": "function",
                "function": {"name": mode},
            }

        if mode == "required":
            warnings.warn(
                f"'{mode}' is not fully supported by DashScope API. "
                "It will be converted to 'auto'.",
                DeprecationWarning,
                stacklevel=2,
            )
            return fmt_tools, "auto"

        return fmt_tools, mode

    def _get_disable_thinking_kwargs(self) -> dict:
        """DashScope uses ``enable_thinking=False`` in extra_body."""
        return {"extra_body": {"enable_thinking": False}}
