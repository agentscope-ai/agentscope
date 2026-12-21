# -*- coding: utf-8 -*-
"""The base class for the chat models."""
import asyncio
import inspect
import json
from abc import abstractmethod
from collections.abc import Awaitable, Callable
from contextlib import aclosing
from contextvars import ContextVar
from copy import copy, deepcopy
from pathlib import Path
from typing import Type, Any, AsyncGenerator, cast

import jsonschema
from pydantic import (
    BaseModel,
    ConfigDict,
    ValidationError as PydanticValidationError,
)

from ._continuation import (
    _CONTINUATION_LIMIT,
    _CONTINUE_PROMPT,
    _append_continuation,
    _requires_single_response,
)
from ._model_response import StructuredResponse, ChatResponse, FinishedReason
from ._model_card import ModelCard
from ._utils import _StreamAccumulator
from .._logging import logger
from .._utils._common import _json_loads_with_repair
from ..credential import CredentialBase
from ..exception import (
    ContentBlockedError,
    ModelGenerationError,
    StructuredOutputError,
    ToolJSONDecodeError,
)
from ..exception._model import _IncompleteStructuredOutputError
from ..message import (
    Msg,
    TextBlock,
    UserMsg,
    AssistantMsg,
    ToolCallBlock,
    ThinkingBlock,
    ToolResultBlock,
    DataBlock,
    HintBlock,
)
from ..message._base import _join_text_blocks
from ..tool import ToolChoice

_TOOL_CHOICE_LITERAL_MODES = {"auto", "none", "required"}
_MULTIMODAL_DATA_BLOCK_TOKEN_ESTIMATE = 2000
_STRUCTURAL_ASCII = b"""{}[]():,;=<>"'_+-*/%\n"""
_DIGIT_MASK = bytes(i in b"0123456789" for i in range(256))


class _TokenEstimate:
    """Accumulate text statistics as if all text blocks were joined."""

    def __init__(self) -> None:
        self._text_bytes = 0
        self._non_ascii = 0
        self._ordinary = 0
        self._punctuation = 0
        self._digits = 0
        self._runs = 0
        self._ends_in_digit = False

    def add_text(self, text: str) -> None:
        """Extend the estimate without rounding at block boundaries."""
        if not text:
            return
        ascii_text = text.encode("ascii", errors="ignore")
        non_ascii = len(text) - len(ascii_text)
        non_digits = ascii_text.translate(None, b"0123456789")
        digits = len(ascii_text) - len(non_digits)
        ordinary = len(non_digits.translate(None, _STRUCTURAL_ASCII))

        self._text_bytes += len(text.encode("utf-8"))
        self._non_ascii += non_ascii
        self._ordinary += ordinary
        self._punctuation += len(non_digits) - ordinary
        self._digits += digits
        if digits:
            # Preserve separators in "1年2月" and runs spanning blocks.
            if non_ascii:
                ascii_text = text.encode("ascii", errors="replace")
            mask = ascii_text.translate(_DIGIT_MASK)
            if mask[0] and not self._ends_in_digit:
                self._runs += 1
            self._runs += mask.count(b"\x00\x01")
        self._ends_in_digit = "0" <= text[-1] <= "9"

    def count(self, data_blocks: int) -> int:
        """Apply the text weights and UTF-8 lower bound to the full prefix."""
        prose = self._ordinary / 4
        structured = 0.65 * self._punctuation
        # Separate fields in CSV and JSON break up mergeable digit runs.
        numeric = 0.8 * self._digits
        if self._digits:
            numeric += 0.7 * (self._runs - 1)
        weighted = int(self._non_ascii + prose + structured + numeric + 0.5)
        baseline = (self._text_bytes + 2) // 4
        return (
            max(weighted, baseline)
            + data_blocks * _MULTIMODAL_DATA_BLOCK_TOKEN_ESTIMATE
        )


def _skip_model_retry(
    error: Exception,
    retryable: tuple[Type[Exception], ...],
) -> bool:
    """Generation failures require an exact opt-in to the model retry budget.

    Broad SDK exception types must not replay a generation.
    """
    return (
        isinstance(error, ModelGenerationError)
        and type(error) not in retryable
    )


class _StructuredOutputInput:
    """Source messages and the corresponding native structured request."""

    def __init__(
        self,
        messages: list[Msg],
        structured_model: Type[BaseModel] | dict,
    ) -> None:
        self.messages = messages
        self.structured_model = deepcopy(structured_model)
        func_name = "generate_structured_output"
        if isinstance(self.structured_model, dict):
            input_schema = self.structured_model
        else:
            input_schema = self.structured_model.model_json_schema()

        instruction = (
            "<system-reminder>Now you **MUST** call the tool named "
            f"'{func_name}' to generate the structured output required "
            "by the user. DON'T do anything else.</system-reminder>"
        )

        copied_messages = deepcopy(messages)
        if copied_messages[-1].role == "user":
            copied_messages[-1].content = copied_messages[
                -1
            ].get_content_blocks() + [TextBlock(text=instruction)]
        else:
            copied_messages.append(
                UserMsg(name="user", content=[TextBlock(text=instruction)]),
            )

        self.api_messages = copied_messages
        self.tools: list[dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": func_name,
                    "description": "Call this function to generate "
                    "structured output required by "
                    "the user.",
                    "parameters": input_schema,
                },
            },
        ]


_PrepareInput = Callable[
    [list[Msg], Type[BaseModel] | dict],
    Awaitable[_StructuredOutputInput],
]
_structured_input_preparer: ContextVar[
    tuple["ChatModelBase", _PrepareInput] | None
] = ContextVar("structured_input_preparer", default=None)


def _fit_tool_result_prefix(
    blocks: list[TextBlock | DataBlock],
    limit: int,
) -> tuple[int, bool]:
    """Find the longest prefix of whole blocks that fits the token limit.

    Returns:
        `tuple[int, bool]`:
            The number of whole blocks to keep and whether they use
            the entire token budget.
    """
    counter = _TokenEstimate()
    data_blocks = 0
    boundary_index = 0
    budget_exhausted = False

    # The caller already counted the full result and found it too large.
    for index in range(len(blocks) - 1):
        block = blocks[index]
        if isinstance(block, TextBlock):
            counter.add_text(block.text)
        else:
            data_blocks += 1
        estimate = counter.count(data_blocks)
        if estimate > limit:
            break
        boundary_index = index + 1
        budget_exhausted = estimate == limit

    return boundary_index, budget_exhausted


def _is_replayable_reasoning_item(
    reasoning_item_id: Any,
    reasoning_item_raw: Any,
) -> bool:
    """Whether the Responses formatter replays the raw reasoning item."""
    return (
        bool(reasoning_item_id)
        and isinstance(reasoning_item_raw, dict)
        and reasoning_item_raw.get("type") == "reasoning"
        and reasoning_item_raw.get("id") == reasoning_item_id
    )


def _reasoning_item_text(reasoning_item_raw: dict[str, Any]) -> str:
    """Return the countable text of a replayed Responses reasoning item.

    ``encrypted_content`` is an opaque provider-issued payload which the
    provider interprets as its own reasoning state instead of tokenizing as
    user text. Its encoded length is not the number of tokens it occupies
    in the context window, so it must not be estimated as text by dividing
    its byte length. The readable fields (summary, reasoning text and item
    metadata) are counted instead.
    """
    return json.dumps(
        {
            key: value
            for key, value in reasoning_item_raw.items()
            if key != "encrypted_content"
        },
        ensure_ascii=False,
        default=str,
    )


def _repair_tool_call_arguments(response: ChatResponse) -> ChatResponse:
    """Repair incomplete tool arguments in a final model response."""
    if not response.is_last or (
        response.finished_reason != FinishedReason.COMPLETED
    ):
        # Keep incomplete calls verbatim for diagnostics.
        return response
    original = response.content
    for index, block in enumerate(original):
        if not isinstance(block, ToolCallBlock):
            continue

        try:
            parsed = json.loads(block.input)
            if isinstance(parsed, dict):
                continue
        except (json.JSONDecodeError, RecursionError):
            pass

        try:
            parsed = _json_loads_with_repair(block.input)
        except ToolJSONDecodeError:
            continue
        if response.content is original:
            response.content = original.copy()
        response.content[index] = block.model_copy(
            update={"input": json.dumps(parsed, ensure_ascii=False)},
        )

    return response


class ChatModelBase:
    """The base class for chat models."""

    class Parameters(BaseModel):
        """Each subclass should implement this inner class to define its
        parameters."""

        model_config = ConfigDict(extra="forbid")

    credential: CredentialBase
    """The API credential."""

    allow_agent_recovery: bool = True
    """Whether the agent may retry or fall back after using this model."""

    model: str
    """The model name."""

    _provider: str | None = None
    """Provider identifier used for response attribution."""

    stream: bool
    """The enable stream output for the LLM output."""

    max_retries: int
    """The maximum number of retries for the underlying API."""

    retry_delay: float
    """Seconds to sleep between retry attempts."""

    _include_prefix_reasoning = False

    max_continuations: int = 0
    """Maximum extra AgentScope turns for length-truncated text."""

    context_size: int
    """The model context size that will be used in the context compression."""

    def __init__(
        self,
        credential: CredentialBase,
        model: str,
        parameters: BaseModel,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 32768,
        raise_on_refusal: bool = False,
        raise_on_content_filter: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the chat model base.

        Args:
            credential (CredentialBase):
                The API credential.
            model (`str`):
                The model name.
            parameters (`BaseModel`):
                The model parameters.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output for the LLM.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for API calls. Only exceptions
                listed in ``_get_retryable_exceptions()`` count against this
                budget; other exceptions are raised immediately. Must be
                non-negative; zero still permits the initial API call.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `32768`):
                The model context size used for context compression.
            max_continuations (`int`, defaults to `0`):
                Maximum extra AgentScope turns for length-truncated text.
            raise_on_refusal (`bool`, defaults to `False`):
                Whether a provider's explicit refusal signal should raise a
                ``ContentBlockedError`` instead of remaining normal output.
            raise_on_content_filter (`bool`, defaults to `False`):
                Opt in to content-filter exceptions and SDK error
                normalization, including structured-output calls. When
                disabled, preserve legacy parsing and SDK exceptions.
                This does not change the provider's filtering policy.

        Content-block exceptions do not use this model's SDK retry budget.
        Before a result or stream is returned, Agent may retry OUTPUT blocks
        within ``ModelConfig.max_retries`` if no output was emitted and no
        review is required. After a stream is returned, content-block errors
        are surfaced without Agent retries or fallback-model switching,
        even before the first chunk. This boundary depends on when the error
        occurs, not just whether ``stream`` is enabled.
        """
        if max_retries < 0:
            raise ValueError(
                f"max_retries must be non-negative, got {max_retries}.",
            )

        self.credential = credential
        self.model = model
        self.parameters = parameters
        self.stream = stream
        self.max_continuations = _CONTINUATION_LIMIT.validate_python(
            max_continuations,
        )
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.context_size = context_size
        self.raise_on_refusal = raise_on_refusal
        self.raise_on_content_filter = raise_on_content_filter

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        """Return the exception types that should trigger a retry.

        Defaults to an empty tuple (no retries). Subclasses can override to
        declare provider-specific retryable exceptions. SDK exception types
        should be imported lazily inside the override so the SDK stays an
        optional dependency.
        """
        return ()

    def _normalize_exception(self, error: Exception) -> Exception:
        """Normalize a provider exception before retry classification.

        Provider implementations can override this hook to translate SDK
        exceptions into AgentScope exceptions such as
        :class:`~agentscope.exception.ContentBlockedError`. Returning the
        original exception preserves the default behavior.

        The hook is used for ordinary calls, stream-consumption failures,
        and structured-output calls. Return an exception rather than raising
        it here: the caller classifies retries or structured-output fallback
        and chains a replacement exception when raising it. Stream failures
        are normalized without retrying inside the model stream wrapper.
        This hook does not invoke agent recovery middleware.

        Args:
            error (`Exception`):
                The exception raised by the provider SDK.

        Returns:
            `Exception`:
                A normalized exception, or the original object unchanged
                when the provider signal is not recognized.
        """
        return error

    def _get_disable_thinking_kwargs(self) -> dict:
        """Return kwargs that disable thinking for this provider.

        Subclasses whose API supports a thinking/reasoning toggle
        should override this to return the appropriate kwargs dict
        (e.g. ``{"extra_body": {"enable_thinking": False}}``).

        Used by the structured-output fallback mechanism.
        """
        return {}

    @classmethod
    def _get_structured_output_fallback_exceptions(
        cls,
    ) -> tuple[Type[Exception], ...]:
        """Provider exceptions that indicate the request shape was rejected
        (e.g. a forced ``tool_choice`` while thinking is enabled), so that
        another structured-output strategy may succeed. Subclasses should
        return the provider's bad-request exception types; the default is
        empty, i.e. only local structured-output failures trigger a fallback.
        """
        return ()

    @classmethod
    def list_models(
        cls,
        custom_yaml_dir: str | None = None,
    ) -> list[ModelCard]:
        """List candidate models of the API.

        Args:
            custom_yaml_dir (`str | None`):
                The custom YAML directory.

        Returns:
            `list[ModelCard]`:
                A list of candidate models.
        """

        # Determine YAML directory
        if custom_yaml_dir is None:
            # Use the ``_models`` directory that sits next to the concrete
            # subclass's source file (not this base file).
            subclass_file = Path(inspect.getfile(cls))
            yaml_dir = subclass_file.parent / "_models"
        else:
            yaml_dir = Path(custom_yaml_dir)

        # Find all .yaml files
        yaml_files = list(yaml_dir.glob("*.yaml"))

        # Load each YAML file and create ModelCard
        model_class_type = getattr(cls, "type", "")
        model_cards = []
        continuation_schema = _CONTINUATION_LIMIT.json_schema()
        for yaml_file in yaml_files:
            try:
                card = ModelCard.from_yaml(
                    yaml_path=str(yaml_file),
                    parameter_class=cls.Parameters,
                    max_continuations_schema=continuation_schema,
                )
                card.model_class = model_class_type
                model_cards.append(card)
            except Exception as e:
                # Log error but continue with other files
                logger.warning(
                    "Warning: Failed to load %s: %s",
                    yaml_file,
                    str(e),
                )
                continue

        return model_cards

    # pylint: disable-next=unused-argument
    def _native_prefix(self, kwargs: dict) -> dict | None:
        """Return native assistant fields, or None for a follow-up turn."""
        return None

    def _should_skip_continuation(self, kwargs: dict) -> bool:
        """Check request options that require a single model response."""
        return _requires_single_response(
            kwargs,
            getattr(self, "extra_body", None),
        )

    async def __call__(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        *,
        _skip_text_continuation: bool = False,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Return one logical response, continuing length-limited text."""
        call = self._call_with_retries
        limit = self.max_continuations
        response = await call(messages, tools, tool_choice, **kwargs)
        if (
            not limit
            or _skip_text_continuation
            or (
                isinstance(response, ChatResponse)
                and response.finished_reason != FinishedReason.LENGTH
            )
            or self._should_skip_continuation(kwargs)
        ):
            return response

        async def segments() -> AsyncGenerator[ChatResponse, None]:
            current = response
            history = messages
            options = kwargs
            combined: ChatResponse | None = None
            last_text: TextBlock | None = None
            thinking = ""
            emitted = False
            for attempt in range(limit + 1):
                first_block_id: str | None = None
                first_text_id: str | None = None

                def align(chunk: ChatResponse) -> None:
                    # Join only adjacent text blocks across the boundary.
                    nonlocal first_block_id, first_text_id
                    if combined is None:
                        return
                    chunk.id = combined.id
                    if not chunk.content:
                        return
                    first_block_id = first_block_id or chunk.content[0].id
                    original = chunk.content
                    for index, block in enumerate(original):
                        if not isinstance(block, TextBlock):
                            continue
                        first_text_id = first_text_id or block.id
                        update: dict[str, str | bool]
                        if last_text and block.id == first_block_id:
                            update = {"id": last_text.id}
                        elif block.id == first_text_id:
                            update = {"continues_text": True}
                        else:
                            continue
                        if chunk.content is original:
                            chunk.content = original.copy()
                        chunk.content[index] = block.model_copy(update=update)

                partial = None
                try:
                    if combined is not None:
                        partial = _StreamAccumulator()
                        current = await call(
                            history,
                            tools,
                            tool_choice,
                            _accumulator=partial,
                            **options,
                        )
                    if isinstance(current, ChatResponse):
                        part = current
                    else:
                        part = None
                        async with aclosing(current):
                            async for chunk in current:
                                if chunk.is_last:
                                    part = chunk
                                else:
                                    align(chunk)
                                    emitted = True
                                    yield chunk
                        if part is None:
                            raise RuntimeError("Missing final model response.")
                except ContentBlockedError as error:
                    error.partial_output |= emitted
                    raise
                except Exception as error:
                    if isinstance(error, ModelGenerationError) and (
                        not error.fallback_allowed
                    ):
                        error.partial_output |= emitted
                        raise
                    if combined is None or partial is None:
                        raise
                    logger.warning(
                        "Continuation failed for model %s: %s",
                        self.model,
                        error,
                    )
                    part = partial.build()
                    if part.finished_reason != FinishedReason.CONTENT_FILTER:
                        part.finished_reason = FinishedReason.LENGTH
                    if part.content or part.usage:
                        align(part)
                        _append_continuation(combined, part)
                    else:
                        combined.finished_reason = part.finished_reason
                    yield combined
                    return

                assert part is not None
                align(part)
                can_continue = (
                    part.finished_reason == FinishedReason.LENGTH
                    and attempt < limit
                    and any(
                        isinstance(b, TextBlock) and b.text
                        for b in part.content
                    )
                    and all(
                        isinstance(b, (TextBlock, ThinkingBlock))
                        for b in part.content
                    )
                )
                if combined is None:
                    combined = part
                else:
                    _append_continuation(combined, part)
                if not can_continue:
                    yield combined
                    return

                tail = combined.content[-1]
                last_text = tail if isinstance(tail, TextBlock) else None

                prefix = _join_text_blocks(combined.content)
                # Adapters override the default with provider fields.
                # pylint: disable-next=assignment-from-none
                native = self._native_prefix(kwargs)
                if native is None:
                    options = kwargs
                    history = [
                        *messages,
                        AssistantMsg("assistant", prefix),
                        UserMsg("user", _CONTINUE_PROMPT),
                    ]
                else:
                    history = messages
                    message = {
                        "role": "assistant",
                        "content": prefix,
                        **native,
                    }
                    if self._include_prefix_reasoning:
                        latest = "".join(
                            b.thinking
                            for b in part.content
                            if isinstance(b, ThinkingBlock)
                        )
                        thinking = latest or thinking
                        if thinking:
                            message["reasoning_content"] = thinking
                    options = {**kwargs, "_continuation": message}

        stream = segments()
        if not isinstance(response, ChatResponse):
            return stream
        async with aclosing(stream):
            return await anext(stream)

    def _request_model_name(self, kwargs: dict) -> str:
        """Return the name sent to the provider.

        Adapters that accept model overrides should resolve them using
        the same precedence as their SDK request parameters.
        """
        del kwargs
        return self.model

    async def _call_with_retries(
        self,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        *,
        _accumulator: _StreamAccumulator | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the model with retry logic.

        Attempts to call the model up to ``max_retries + 1`` times. Only
        exceptions listed in ``_get_retryable_exceptions()`` count against
        this budget; other exceptions are raised immediately.

        Args:
            messages (`list[Msg]`):
                The messages to send to the model.
            tools (`list[dict] | None`, optional):
                The tools available to the model.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice mode or function name.
            _accumulator (`_StreamAccumulator | None`, optional):
                Holds the received deltas if a continuation stream fails.
            **kwargs:
                Additional keyword arguments passed to the underlying API.
        """

        configured_model = self.model
        model_name = self._request_model_name(kwargs)
        provider = self._provider
        retryable = self._get_retryable_exceptions()
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                if attempt:
                    await asyncio.sleep(self.retry_delay)
                res = await self._call_api(
                    configured_model,
                    messages=messages,
                    tools=tools,
                    tool_choice=tool_choice,
                    **kwargs,
                )
                break
            except asyncio.CancelledError:
                return ChatResponse(
                    content=[],
                    is_last=True,
                    model_name=model_name,
                    provider=provider,
                    finished_reason=FinishedReason.INTERRUPTED,
                )

            except Exception as e:
                if _skip_model_retry(e, retryable):
                    raise
                normalized_error = self._normalize_exception(e)
                if not isinstance(normalized_error, retryable):
                    if normalized_error is not e:
                        raise normalized_error from e
                    raise
                last_error = normalized_error
                if attempt < self.max_retries:
                    logger.warning(
                        "Attempt %d failed for model %s: %s. "
                        "Retrying in %.1fs...",
                        attempt + 1,
                        self.model,
                        str(normalized_error),
                        self.retry_delay,
                    )
                else:
                    logger.warning(
                        "All %d attempt(s) failed for model %s.",
                        self.max_retries + 1,
                        self.model,
                    )
        else:
            if last_error is not None:
                raise last_error
            raise RuntimeError(
                f"Failed to call model {self.model} after "
                f"{self.max_retries + 1} retries.",
            )

        # =====================================================================
        # Consume the model calling result
        # =====================================================================
        if isinstance(res, ChatResponse):
            # Adapters may reuse a cached response across requests.
            res = copy(res)
            res.model_name = res.model_name or model_name
            res.provider = res.provider or provider
            return _repair_tool_call_arguments(res)

        async def _stream() -> AsyncGenerator[ChatResponse, None]:
            """The wrapper around model calling."""
            # For backward compatibility
            yield_acc_res = True
            acc_res = _accumulator or _StreamAccumulator()
            acc_res.model_name = model_name
            acc_res.provider = provider
            emitted = False
            try:
                async for chunk in res:
                    is_last = chunk.is_last
                    if not is_last:
                        acc_res.append_chat_response(chunk)
                        acc_res.id = chunk.id
                        # Empty-content deltas are "carrier" chunks used
                        # by subclasses to propagate usage / id metadata
                        # (e.g. OpenAI-compatible APIs emit a trailing
                        # usage-only chunk with no choices). We absorb
                        # their metadata into ``acc_res`` above but do
                        # not surface them to the consumer, which keeps
                        # the visible stream free of spurious empty
                        # deltas.
                        if not chunk.content:
                            continue
                    chunk = copy(chunk)
                    if is_last:
                        yield_acc_res = False
                        _repair_tool_call_arguments(chunk)
                    chunk.model_name = (
                        chunk.get("model_name") or acc_res.model_name
                    )
                    chunk.provider = chunk.get("provider") or acc_res.provider
                    chunk.response_model = (
                        chunk.get("response_model") or acc_res.response_model
                    )
                    emitted = True
                    yield chunk
            except asyncio.CancelledError:
                if acc_res.finished_reason != FinishedReason.CONTENT_FILTER:
                    acc_res.finished_reason = FinishedReason.INTERRUPTED
                yield_acc_res = True
            except Exception as e:
                normalized_error = self._normalize_exception(e)
                if isinstance(
                    normalized_error,
                    (ContentBlockedError, ModelGenerationError),
                ):
                    normalized_error.partial_output |= emitted
                if normalized_error is not e:
                    raise normalized_error from e
                raise
            finally:
                # Closing this wrapper does not close the delegated iterator.
                # Wait for provider cleanup before ``aclose`` returns.
                aclose = getattr(res, "aclose", None)
                if aclose is not None:
                    maybe_awaitable = aclose()
                    if inspect.isawaitable(maybe_awaitable):
                        await maybe_awaitable

            if yield_acc_res:
                yield _repair_tool_call_arguments(acc_res.build())

        return _stream()

    @abstractmethod
    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the underlying API. Subclasses must implement this method.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list[Msg]`):
                The messages to send to the model.
            tools (`list[dict] | None`, optional):
                The tools available to the model.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice mode or function name.
            **kwargs:
                Additional keyword arguments for the underlying API.
        """

    def _validate_tool_choice(
        self,
        tool_choice: ToolChoice | None,
        tools: list[dict] | None,
    ) -> None:
        """Validate tool_choice parameter.

        Args:
            tool_choice (`ToolChoice | None`):
                Tool choice with ``mode`` and optional ``tools`` fields.
            tools (`list[dict] | None`):
                Available tools list.

        Raises:
            `ValueError`:
                If mode or tool names are invalid.
        """
        if tool_choice is None:
            return

        mode = tool_choice.mode
        available_functions = [
            tool["function"]["name"] for tool in (tools or [])
        ]

        tool_names = tool_choice.tools
        if tool_names is not None:
            for name in tool_names:
                if name not in available_functions:
                    raise ValueError(
                        f"Invalid tool name '{name}' in tool_choice.tools. "
                        f"Available tools: "
                        f"{', '.join(sorted(available_functions))}",
                    )

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            # mode is a specific tool name — validate it exists
            # Fall back to all available tools when tool_names is empty or None
            validation_scope = (
                tool_names if tool_names else available_functions
            )
            if mode not in validation_scope:
                raise ValueError(
                    f"Invalid tool name '{mode}' in tool_choice.mode. "
                    + (
                        f"Available tools in tool_choice.tools: "
                        f"{', '.join(sorted(tool_names))}"
                        if tool_names is not None
                        else f"Available tools: "
                        f"{', '.join(sorted(available_functions))}"
                    ),
                )

    async def count_tokens(
        self,
        messages: list[Msg],
        tools: list[dict] | None,
    ) -> int:
        """Estimate input tokens without a model-specific tokenizer.

        The fallback gives extra weight to digits, structural punctuation,
        line breaks and non-ASCII characters. It does not include provider
        chat templates.

        Readable ``ThinkingBlock`` content replayed by the formatters, such
        as the summary and reasoning text of a Responses reasoning item, is
        counted with the same text estimate. Opaque fields such as
        ``encrypted_content`` and Anthropic thinking signatures are serialized
        by the provider rather than tokenized as user text, so their encoded
        size is not counted as tokens.

        Subclasses may override this method to provide a more accurate
        implementation tailored to their specific tokenizer.

        Args:
            messages (`list[Msg]`):
                The messages to send to the model.
            tools (`list[dict] | None`):
                The tools available to the model.

        Returns:
            `int`:
                The number of tokens in the model.
        """
        acc_texts = []
        data_blocks = []
        for msg in messages:
            # The Responses formatter replays one reasoning item per
            # ``reasoning_item_id`` in a message, even when the item's
            # summary and raw content arrive in separate ThinkingBlocks.
            replayed_reasoning_items: set[str] = set()
            for block in msg.get_content_blocks():
                if isinstance(block, TextBlock):
                    acc_texts.append(block.text)

                elif isinstance(block, ThinkingBlock):
                    reasoning_item_id = getattr(
                        block,
                        "reasoning_item_id",
                        None,
                    )
                    reasoning_item_raw = getattr(
                        block,
                        "reasoning_item_raw",
                        None,
                    )
                    if reasoning_item_id:
                        if reasoning_item_id in replayed_reasoning_items:
                            continue
                        replayed_reasoning_items.add(reasoning_item_id)

                    if _is_replayable_reasoning_item(
                        reasoning_item_id,
                        reasoning_item_raw,
                    ):
                        # The raw item already contains the summary/content
                        # text held in ``thinking``; count the readable
                        # fields once instead of counting both.
                        acc_texts.append(
                            _reasoning_item_text(
                                cast(dict[str, Any], reasoning_item_raw),
                            ),
                        )
                    else:
                        acc_texts.append(block.thinking)
                        if reasoning_item_id:
                            acc_texts.append(reasoning_item_id)

                elif isinstance(block, HintBlock):
                    # ``hint`` may be a plain string or a list of
                    # ``TextBlock`` / ``DataBlock`` for multimodal
                    # content; mirror the ``ToolResultBlock.output``
                    # branching above.
                    if isinstance(block.hint, str):
                        acc_texts.append(block.hint)
                    else:
                        for item in block.hint:
                            if isinstance(item, TextBlock):
                                acc_texts.append(item.text)
                            elif isinstance(item, DataBlock):
                                data_blocks.append(item)

                elif isinstance(block, ToolCallBlock):
                    acc_texts.append(block.input)

                elif isinstance(block, ToolResultBlock):
                    if isinstance(block.output, str):
                        acc_texts.append(block.output)
                    elif isinstance(block.output, list):
                        for item in block.output:
                            if isinstance(item, TextBlock):
                                acc_texts.append(item.text)
                            elif isinstance(item, DataBlock):
                                data_blocks.append(item)

                elif isinstance(block, DataBlock):
                    data_blocks.append(block)

                else:
                    logger.warning(
                        "Unknown block type %s in token counting, skipping.",
                        type(block),
                    )

        # Count the tokens of the tool JSON schemas
        if tools:
            acc_texts.append(json.dumps(tools, ensure_ascii=False))

        # Add the multimodal tokens. Binary payloads are not consumed by
        # multimodal models as base64 text, and file URLs should not count as
        # only a path string. Use a stable flat estimate for all DataBlocks.
        counter = _TokenEstimate()
        counter.add_text("".join(acc_texts))
        return counter.count(len(data_blocks))

    async def generate_structured_output(
        self,
        messages: list[Msg],
        structured_model: Type[BaseModel] | dict,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Generate structured output, trying fallback strategies in order.

        Each strategy is retried on transient (retryable) errors. A
        :class:`~agentscope.exception.StructuredOutputError` (the model did
        not produce a valid structured output) or a provider error listed in
        ``_get_structured_output_fallback_exceptions()`` (e.g. a provider
        rejecting a forced ``tool_choice`` while thinking is enabled) moves
        on to the next strategy; any other error is raised immediately. The
        strategies are immutable and local to each call:

        - ``forced``: current config + forced ``tool_choice``
        - ``auto``: current config + ``auto`` ``tool_choice``
        - ``no_think``: thinking disabled + forced ``tool_choice`` (skipped
          when the provider exposes no thinking toggle)
        - ``none``: current config + no ``tool_choice``

        An explicit ``tool_choice`` in ``kwargs`` bypasses the strategy
        ladder and is forwarded unchanged.

        Args:
            messages (`list[Msg]`):
                The context for LLM to generate the structured output.
            structured_model (`Type[BaseModel] | dict`):
                A Pydantic model or a dict of JSON schemas.

        Returns:
            `StructuredResponse`:
                The structured response generated by the model.
        """
        if len(messages) == 0:
            raise ValueError(
                "The input messages cannot be empty for the "
                "`generate_structured_output` method.",
            )

        user_tool_choice = kwargs.pop("tool_choice", None)
        if user_tool_choice is None:
            forced_tc = ToolChoice(mode="generate_structured_output")
            disable_kwargs = self._get_disable_thinking_kwargs()
            # (name, extra `_call_api` kwargs, tool_choice), best first.
            # The no-think strategy only applies when the provider can
            # toggle it.
            strategies = (
                ("forced", {}, forced_tc),
                ("auto", {}, ToolChoice(mode="auto")),
                *(
                    (("no_think", disable_kwargs, forced_tc),)
                    if disable_kwargs
                    else ()
                ),
                ("none", {}, None),
            )
        else:
            strategies = (("explicit", {}, user_tool_choice),)

        retryable = tuple(self._get_retryable_exceptions())
        fallback: tuple[Type[Exception], ...] = (
            StructuredOutputError,
            *self._get_structured_output_fallback_exceptions(),
        )
        first_error: Exception | None = None
        last_error: Exception | None = None
        for name, extra_kwargs, tool_choice in strategies:
            # Overlay disable-thinking kwargs; a nested `extra_body` is
            # merged rather than overwritten so caller keys survive.
            merged = {**kwargs, **extra_kwargs}
            for key, val in extra_kwargs.items():
                if isinstance(val, dict) and isinstance(kwargs.get(key), dict):
                    merged[key] = {**kwargs[key], **val}

            for attempt in range(self.max_retries + 1):
                try:
                    result = await self._call_api_with_structured_output(
                        self.model,
                        messages=messages,
                        structured_model=structured_model,
                        tool_choice=tool_choice,
                        **merged,
                    )
                    if name not in ("forced", "explicit"):
                        logger.info(
                            "Structured output for %s: using fallback "
                            "strategy '%s'.",
                            self.model,
                            name,
                        )
                    return result
                except _IncompleteStructuredOutputError:
                    raise
                except Exception as e:  # pylint: disable=broad-except
                    if _skip_model_retry(e, retryable):
                        raise
                    # CancelledError / KeyboardInterrupt derive from
                    # BaseException and are not caught here, so they
                    # propagate as expected.
                    normalized_error = self._normalize_exception(e)
                    if first_error is None:
                        first_error = normalized_error
                    last_error = normalized_error
                    if isinstance(normalized_error, retryable):
                        # Transient error: retry the same strategy. A
                        # different strategy hits the same endpoint, so
                        # switching would not help a rate limit or timeout.
                        if attempt < self.max_retries:
                            logger.warning(
                                "Structured output attempt %d for %s "
                                "failed: %s. Retrying in %.1fs...",
                                attempt + 1,
                                self.model,
                                normalized_error,
                                self.retry_delay,
                            )
                            await asyncio.sleep(self.retry_delay)
                            continue
                        if normalized_error is not e:
                            raise normalized_error from e
                        raise
                    if not isinstance(normalized_error, fallback):
                        if normalized_error is not e:
                            raise normalized_error from e
                        raise
                    # Structured-output compatibility failure: try the next
                    # strategy.
                    logger.debug(
                        "Structured output strategy '%s' failed for %s: %s. "
                        "Trying next.",
                        name,
                        self.model,
                        normalized_error,
                    )
                    break

        if last_error is None:
            raise RuntimeError(
                f"No structured-output strategy is available for "
                f"{self.model}.",
            )
        if first_error is not None and first_error is not last_error:
            raise last_error from first_error
        raise last_error

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: list[Msg],
        structured_model: Type[BaseModel] | dict,
        tool_choice: ToolChoice | None = None,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Run a single structured-output attempt via a forced tool call.

        Constructs a ``generate_structured_output`` tool, asks the LLM to
        call it (via ``tool_choice``), and validates the returned
        arguments against ``structured_model``. Strategy selection and the
        retry loop live in ``generate_structured_output``; this method
        performs exactly one attempt with the given ``tool_choice`` and
        ``kwargs``, and uses ``tool_choice`` as-is (``None`` is forwarded
        unchanged, i.e. no forcing).

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list[Msg]`):
                The context for the LLM to generate the structured output.
            structured_model (`Type[BaseModel] | dict`):
                A Pydantic model class or a JSON schema dict describing the
                required output structure.
            tool_choice (`ToolChoice | None`, defaults to `None`):
                The tool_choice forwarded to ``_call_api``, used as-is.
            **kwargs (`Any`):
                Additional keyword arguments forwarded to ``_call_api``.
        """
        preparer = _structured_input_preparer.get()
        token = None
        if preparer is not None and preparer[0] is self:
            request = await preparer[1](messages, structured_model)
            # Isolate nested provider calls, including streamed responses.
            token = _structured_input_preparer.set(None)
        else:
            request = _StructuredOutputInput(messages, structured_model)

        try:
            return await self._send_structured_output(
                model_name,
                request,
                tool_choice,
                **kwargs,
            )
        finally:
            if token is not None:
                _structured_input_preparer.reset(token)

    async def _send_structured_output(
        self,
        model_name: str,
        request: _StructuredOutputInput,
        tool_choice: ToolChoice | None,
        /,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Send the prepared input and validate the provider response."""
        structured_model = request.structured_model
        function = request.tools[0]["function"]
        res = await self._call_api(
            model_name=model_name,
            messages=request.api_messages,
            tools=request.tools,
            tool_choice=tool_choice,
            **kwargs,
        )

        if res is None:
            raise StructuredOutputError(
                f"Failed to get a response from model {model_name}.",
            )
        if isinstance(res, ChatResponse):
            completed_response = res
        else:
            completed_response = await _StreamAccumulator.collect(res)
        if completed_response.finished_reason == FinishedReason.INTERRUPTED:
            raise asyncio.CancelledError()
        if completed_response.finished_reason == FinishedReason.LENGTH:
            raise StructuredOutputError(
                f"Structured output from model {model_name} reached "
                "the output token limit.",
            )
        if not completed_response.is_last or (
            completed_response.finished_reason != FinishedReason.COMPLETED
        ):
            raise _IncompleteStructuredOutputError(
                f"Incomplete structured output from model {model_name}: "
                f"{completed_response.finished_reason}.",
            )
        if not completed_response.content:
            raise StructuredOutputError(
                f"Failed to get the completed response from model "
                f"{model_name}.",
            )

        structured_output: dict[str, Any] | None = None
        try:
            for _ in completed_response.content:
                if isinstance(_, ToolCallBlock) and _.name == function["name"]:
                    structured_output = _json_loads_with_repair(
                        _.input,
                        function["parameters"],
                    )
                    break

            if structured_output is None:
                raise StructuredOutputError(
                    "Failed to generate structured output for model.",
                )

            # Validate the output
            if isinstance(structured_model, dict):
                jsonschema.validate(structured_output, structured_model)

            elif issubclass(structured_model, BaseModel):
                structured_model.model_validate(structured_output)

            else:
                raise ValueError(
                    "The structured_model is expected to be a subclass of "
                    "Pydantic.BaseModel or a dict, "
                    f"but got {type(structured_model)}.",
                )
        except (
            ToolJSONDecodeError,
            jsonschema.ValidationError,
            PydanticValidationError,
        ) as e:
            raise StructuredOutputError(
                f"Invalid structured output from model {model_name}: {e}",
            ) from e

        return StructuredResponse(
            id=completed_response.id,
            created_at=completed_response.created_at,
            content=structured_output,
            usage=completed_response.usage,
            finished_reason=completed_response.finished_reason,
        )
