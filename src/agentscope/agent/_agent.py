# -*- coding: utf-8 -*-
# pylint: disable=too-many-lines
"""The unified agent class in AgentScope library."""
import asyncio
import collections
import inspect
import json
import re
import warnings

from asyncio import Queue
from collections.abc import Collection
from copy import deepcopy
from contextlib import AsyncExitStack, aclosing
from fnmatch import fnmatch
from datetime import datetime
from itertools import groupby
from typing import (
    Any,
    Awaitable,
    Callable,
    AsyncGenerator,
    AsyncIterator,
    Iterator,
    Sequence,
    List,
    TYPE_CHECKING,
    Type,
)

import anyio
import jsonschema
from pydantic import BaseModel, ValidationError

from ._compression import (
    _adjust_compression_split_index,
    _append_offload_reminder,
    _append_truncation_notice,
    _messages_to_offload,
    _pending_request,
    _prune_compression_state,
    _reserve_latest_request,
    _should_stop_compression,
)
from ._tool_dispatch import (
    check_dispatch_inputs,
    dispatch_stream,
    input_failure,
)
from ._tool_replay import (
    close_unfinished_tool_calls,
    interrupted_tool_events,
    interrupt_running_results,
    replayed_results,
)
from ._config import (
    ContextConfig,
    ReActConfig,
    ModelConfig,
    InjectionConfig,
    _validate_context_config_ratios,
)
from ..state import AgentState, ReplyContext
from ..permission import PermissionContext, PermissionReviewer
from ..permission._evidence import contains_authorization_media
from ..permission._engine import ApprovalRecheck
from ..permission._review import ReviewInstructions
from ..permission.reviewer import ChatPermissionReviewer
from ._utils import _apply_reply_end, _ToolCallBatch, Acting, Exit, Reasoning
from ._utils import (
    _ModelAttempts,
    _model_retry_action,
    _recover_model_stream,
    _resolve_timezone,
    _stream_through_middleware,
    _thinking_events,
)
from .._logging import logger
from .._utils._common import (
    _generate_id,
    _json_loads_with_repair,
    _execute_async_or_sync_func,
)
from ..event import (
    AgentEvent,
    CustomEvent,
    ModelCallEndEvent,
    ModelCallStartEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    RequireUserConfirmEvent,
    RequireExternalExecutionEvent,
    ExternalExecutionResultEvent,
    UserConfirmResultEvent,
    DataBlockStartEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    ExceedMaxItersEvent,
    ReplyFinishedReason,
    UserInterruptEvent,
    HintBlockEvent,
)
from ..exception._tool import ExternalToolUnavailableError
from ..exception import (
    AgentOrientedException,
    ContentBlockedError,
    ModelGenerationError,
)
from ..exception._classification import _classify_error
from ..model import (
    ChatResponse,
    ChatUsage,
    ChatModelBase,
    FinishedReason,
)
from ..model._base import _fit_tool_result_prefix
from ..state._state import ActingRewrite
from ..message import (
    Msg,
    AssistantMsg,
    SystemMsg,
    UserMsg,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
    ToolResultBlock,
    DataBlock,
    Base64Source,
    URLSource,
    ToolCallState,
    ToolResultState,
    Usage,
    HintBlock,
)
from ..tool import (
    AskUser,
    AskUserParams,
    Toolkit,
    ToolBase,
    ToolChunk,
    ToolChoice,
    ToolResponse,
    FunctionTool,
)
from ..permission import (
    PermissionBehavior,
    PermissionEngine,
    PermissionMode,
    PermissionDecision,
    PermissionRule,
)
from ._structured_output_tool import _GenerateStructuredOutput
from ..workspace import Offloader, WorkspaceBase

# The name of the tool that the agent uses to compress its own context
_COMPRESSION_TOOL_NAME = "CompressContext"
_EXTERNAL_REQUEST_ID = "_agentscope_external_request_id"
_ToolProgress = list[ToolResultStartEvent | ToolResultDataDeltaEvent | str]
# Keep the original counter to detect runtime overrides on the base class.
_DEFAULT_COUNT_TOKENS = ChatModelBase.count_tokens

if TYPE_CHECKING:
    from ..middleware import MiddlewareBase
else:
    MiddlewareBase = Any


class Agent:
    """The agent class."""

    def __init__(
        self,
        name: str,
        system_prompt: str,
        model: ChatModelBase,
        toolkit: Toolkit | None = None,
        middlewares: list[MiddlewareBase] | None = None,
        state: AgentState | None = None,
        offloader: Offloader | None = None,
        # The agent configurations
        model_config: ModelConfig | None = None,
        context_config: ContextConfig | None = None,
        react_config: ReActConfig | None = None,
        injection_config: InjectionConfig | None = None,
        permission_reviewer: PermissionReviewer | None = None,
    ) -> None:
        """Initialize the agent class in AgentScope.

        Args:
            name (`str`):
                The agent identifier.
            system_prompt (`str`):
                The agent's system prompt. Additional instructions may be
                appended to it dynamically during operation.
            model (`ChatModelBase`):
                The chat model/llm used for this agent.
            toolkit (`Toolkit | None`, optional):
                The toolkit used for registering tools, MCPs and skills as the
                sole source.
            middlewares (`list[MiddlewareBase] | None`, optional):
                Middlewares applied to the agent to modify its behavior
                without altering its source code. Supported hook points
                include: reply, reasoning, permission checking, acting, model
                call, context compression, and system prompt retrieval.
            state (`AgentState | None`, optional):
                The agent state. A new state will be created if not provided.
            offloader (`Offloader | None`, optional):
                The context offloader. If provided, the compressed context and
                tool result will be offloaded.
            model_config (`ModelConfig | None`, optional):
                The additional chat model configuration including fallback
                model and retries.
            context_config (`ContextConfig | None`, optional):
                The context config for context compression and tool result
                compression.
            react_config (`ReActConfig | None`, optional):
                The config for the reasoning-acting loop.
            injection_config (`InjectionConfig | None`, optional):
                The runtime state injection config, which controls how the
                time, (plan) tasks and context usage are injected into the
                context to help the agent better reason and act.
            permission_reviewer (`PermissionReviewer | None`, optional):
                Independent reviewer for AUTO approvals. Defaults to an
                isolated structured-output call using this agent's model.
        """
        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = state or AgentState()

        self.model_config = model_config or ModelConfig()
        self.context_config = context_config or ContextConfig()
        self.react_config = react_config or ReActConfig()
        self.injection_config = injection_config or InjectionConfig()
        if self.injection_config.context_buffer_ratio is not None:
            warnings.warn(
                "The 'context_buffer_ratio' of the injection config is "
                "deprecated, set it in the context config instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            # Other agents may share the caller's config.
            self.context_config = self.context_config.model_copy(deep=True)
            self.context_config.context_buffer_ratio = (
                self.injection_config.context_buffer_ratio
            )
        self._validate_configs()

        # The permission engine
        self._engine = PermissionEngine(
            self.state.effective_permission_context,
            reviewer=permission_reviewer or ChatPermissionReviewer(model),
            context_provider=lambda: self.state.effective_permission_context,
            rule_context_provider=lambda: self.state.permission_context,
            authorization_provider=lambda: {
                "messages": self.state.context,
                **self.state.permission_review_context(),
            },
        )

        # The offloader/workspace
        self.offloader = offloader

        # ====================================================================
        # The Tool-related logics
        # ====================================================================
        self.toolkit = toolkit or Toolkit()
        self._prepared_receipt: ExternalExecutionResultEvent | None = None
        # Built here rather than in ``_prepare_model_input``, so that the
        # registration can tell this agent's tool from a tool of the same
        # name, e.g. another agent sharing the toolkit
        self._compression_tool = FunctionTool(
            self._compress_context_tool,
            name=_COMPRESSION_TOOL_NAME,
            is_concurrency_safe=False,
            permission=PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message=f"{_COMPRESSION_TOOL_NAME} is always allowed.",
            ),
        )

        # ====================================================================
        # The Middleware-related attributes
        # ====================================================================
        # Filter middlewares by implemented hooks (only once)
        middlewares = middlewares or []
        self._reply_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_reply")
        ]
        self._reasoning_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_reasoning")
        ]
        self._check_permission_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_check_permission")
        ]
        self._dispatch_guards = [
            mw
            for mw in middlewares
            if mw.is_implemented("tool_dispatch_guard")
        ]
        self._acting_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_acting")
        ]
        self._model_call_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_model_call")
        ]
        self._model_input_recorders = [
            mw._record_model_input  # pylint: disable=protected-access
            for mw in middlewares
            if mw.is_implemented("_record_model_input")
        ]
        self._system_prompt_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_system_prompt")
        ]
        self._permission_prompt_middlewares = [
            mw
            for mw in middlewares
            if mw.is_implemented("on_permission_prompt")
            or mw.is_implemented("on_system_prompt")
        ]
        self._compress_context_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_compress_context")
        ]

        # Set when a `ReplyEndEvent` escapes the reply middleware chain; the
        # reply loop only exits after the event is delivered (not swallowed)
        self._released_reply_end: ReplyEndEvent | None = None

    def _validate_configs(self) -> None:
        """Validate the config combinations that a single config class cannot
        check by itself.

        Raises:
            `ValueError`:
                If the reserved/buffer ratios don't leave room ahead of the
                context compression threshold.
        """
        _validate_context_config_ratios(
            self.context_config,
            self.injection_config.inject_runtime_state,
        )

    # =======================================================================
    # Agent public methods
    # =======================================================================

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
        structured_schema: Type[BaseModel] | None = None,
        yield_final_msg: bool = False,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Reply to the given inputs and stream agent events.

        Args:
            inputs (`Msg | list[Msg] | UserConfirmResultEvent | \
            UserInterruptEvent | ExternalExecutionResultEvent | None`, \
            optional):
                The inputs that trigger this reply. See :meth:`reply` for
                the full list of accepted variants.
            structured_schema (`Type[BaseModel] | None`, optional):
                The Pydantic model class that the reply's structured output
                must conform to. See :meth:`reply` for details.
            yield_final_msg (`bool`, defaults to `False`):
                If yield the final reply message. When requiring structured
                output, use this option to get the final message, and access
                it via the `structured_output` attribute.

        Yields:
            `AgentEvent | Msg`:
                Streamed events produced during the reply.

        .. note:: If requiring outside interaction for multiple tool calls
            and only receive partial confirmation or execution results, the
            agent won't re-send the requiring events for the unconfirmed
            or unexecuted tool calls.
        """
        async with aclosing(
            self._reply(inputs=inputs, structured_schema=structured_schema),
        ) as stream:
            async for chunk in stream:
                if isinstance(chunk, Msg) and not yield_final_msg:
                    continue
                yield chunk

    async def reply(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
        structured_schema: Type[BaseModel] | None = None,
    ) -> Msg:
        """Reply to the given inputs, consuming all streamed events.

        Args:
            inputs (`Msg | list[Msg] | UserConfirmResultEvent | \
            UserInterruptEvent | ExternalExecutionResultEvent | None`, \
            optional):
                The inputs that trigger this reply. It can be:

                - a single `Msg` or a list of `Msg` objects to start a new
                  reply,
                - a `UserConfirmResultEvent` or
                  `ExternalExecutionResultEvent` to continue from the
                  outside interaction required by the previous reply,
                - a `UserInterruptEvent` to abort a parked reply — the
                  agent closes all pending tool calls with an interrupted
                  tool result and ends the reply without entering the
                  reasoning-acting loop,
                - `None` if there is nothing new to feed in (e.g. just
                  continue from the current state).
            structured_schema (`Type[BaseModel] | None`, optional):
                The Pydantic model class that the reply's structured output
                must conform to, with the validated result carried on the
                final message's ``structured_output`` attribute as a dict.

        Returns:
            `Msg`:
                A final reply message.
        """
        final_msg: Msg | None = None
        async for evt_or_msg in self._reply(
            inputs=inputs,
            structured_schema=structured_schema,
        ):
            if isinstance(evt_or_msg, Msg):
                final_msg = evt_or_msg
        if final_msg is None:
            raise RuntimeError("Agent did not produce a final message.")
        return final_msg

    async def observe(self, msgs: Msg | list[Msg] | None = None) -> None:
        """Receive external observation message(s) and save them into
        context."""
        await self._handle_incoming_messages(msgs)

    async def compress_context(
        self,
        context_config: ContextConfig | None = None,
        instructions: HintBlock | None = None,
    ) -> None:
        """Compress the agent's context if the token count exceeds the
        threshold.

        Args:
            context_config (`ContextConfig | None`, optional):
                If provided, compress the context with the given context
                config. Otherwise, use the default context config in the
                agent.
            instructions (`HintBlock | None`, optional):
                Optional hints or instructions injected into the compression
                context to guide the summarization behavior.
        """
        if not self._compress_context_middlewares:
            await self._compress_context_impl(
                context_config=context_config,
                instructions=instructions,
            )
        else:

            async def execute_chain(
                index: int = 0,
                context_config: ContextConfig | None = context_config,
                instructions: HintBlock | None = instructions,
            ) -> None:
                """Execute the compress_context middleware chain."""
                if index >= len(self._compress_context_middlewares):
                    await self._compress_context_impl(
                        context_config=context_config,
                        instructions=instructions,
                    )
                else:
                    mw = self._compress_context_middlewares[index]
                    input_kwargs = {
                        "context_config": context_config,
                        "instructions": instructions,
                    }

                    async def next_handler(**kwargs: Any) -> None:
                        await execute_chain(
                            index + 1,
                            **{**input_kwargs, **kwargs},
                        )

                    await mw.on_compress_context(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    )

            await execute_chain()

    async def _compress_context_tool(self) -> ToolChunk:
        """Compress the older context into a continuation summary, while
        preserving the recent context needed for the upcoming work.

        Call it between tasks, where the completed work can be preserved
        accurately in a summary, rather than in the middle of a task. Keep
        the current context when the exact earlier details are still needed.
        The context is replaced only after the summary is generated
        successfully, and is left as-is when it's not long enough to be
        worth compressing.

        Returns:
            `ToolChunk`:
                Whether the context was compressed.
        """
        # The agent decides when to compress, so lower the trigger to the
        # ratio where the compression is recommended. A context below that
        # ratio is left untouched.
        context_config = self.context_config.model_copy(
            update={
                "trigger_ratio": self.context_config.trigger_ratio
                - self.context_config.context_buffer_ratio,
            },
        )

        context = self.state.context
        try:
            await self.compress_context(context_config=context_config)

        except Exception as e:  # pylint: disable=broad-exception-caught
            if _should_stop_compression(e):
                raise
            return ToolChunk(
                content=[TextBlock(text=f"Context compression failed: {e}")],
                state=ToolResultState.ERROR,
            )

        # A split can replace the context list without changing its length.
        if self.state.context is context:
            text = (
                "The context is not long enough to compress, so it remains "
                "unchanged."
            )
        else:
            text = "Context compressed successfully."

        return ToolChunk(
            content=[TextBlock(text=text)],
            state=ToolResultState.SUCCESS,
        )

    async def _compress_context_impl(
        self,
        context_config: ContextConfig | None = None,
        instructions: HintBlock | None = None,
    ) -> None:
        """Compress the agent's context if the token count exceeds the
        threshold.

        Args:
            context_config (`ContextConfig | None`, optional):
                If provided, compress the context with the given context
                config. Otherwise, use the default context config in the
                agent.
            instructions (`HintBlock | None`, optional):
                Optional hints or instructions injected into the compression
                context to guide the summarization behavior.
        """
        cfg: ContextConfig = context_config or self.context_config

        # Limit the number of images in the context first, so that the token
        # counting below reflects the images that actually remain
        await self._limit_context_images(cfg)

        # Count the current tokens
        kwargs = await self._prepare_model_input()
        estimated_tokens = await self.model.count_tokens(**kwargs)

        # Skip if no compression is needed
        threshold = cfg.trigger_ratio * self.model.context_size
        if estimated_tokens < threshold:
            return

        logger.info(
            "[AGENT %s]: Current token count %d exceeds the threshold %d, "
            "activating compression.",
            self.name,
            int(estimated_tokens),
            int(threshold),
        )

        if len(self.state.context) == 0:
            # The system prompt and the summary (if exists) exceeds the
            # threshold, which cannot be compressed, raise the error to the
            # developer!
            suffix = ""
            if self.state.summary:
                suffix = "and the compression summary "
            raise RuntimeError(
                f"The system prompt {suffix}exceed(s) the compression "
                f"threshold ({threshold} tokens), cannot be compressed.",
            )

        # Split the context into the ones to be compressed, and the others to
        # be reserved
        tools = kwargs.get("tools", [])
        (
            msgs_to_compress,
            msgs_to_reserve,
        ) = await self._split_context_for_compression(
            cfg.reserve_ratio * self.model.context_size,
            tools,
            full_context_tokens=int(estimated_tokens),
        )

        if len(msgs_to_compress) == 0:
            # The reserve ratio is too large so that although it exceeds the
            # trigger threshold, the context to be compressed is empty
            # Fallback by lowering the reserve ratio to compress more context.
            logger.warning(
                "The reserve ratio %.2f is too large to compress any context."
                "Lower the reserve ratio to 0 as a fallback.",
                cfg.reserve_ratio,
            )
            (
                msgs_to_compress,
                msgs_to_reserve,
            ) = await self._split_context_for_compression(
                0 * self.model.context_size,
                tools,
                full_context_tokens=int(estimated_tokens),
            )

            # An unfinished call and its thinking can pin the whole reply.
            if not msgs_to_compress:
                return

        # Prepare the messages to compress
        msgs_system = [
            SystemMsg(
                name="system",
                content=await self._get_system_prompt(),
            ),
        ]
        if self.state.summary:
            msgs_system.append(UserMsg("user", self.state.summary))

        instruction_msgs: list[Msg] = []
        if instructions is not None:
            instruction_msgs.append(
                AssistantMsg(
                    name=self.name,
                    content=[instructions],
                ),
            )

        # Same time text as the runtime injection; keeps other braces intact
        timezone = self.injection_config.timezone
        now = datetime.now(_resolve_timezone(timezone))
        compression_prompt = cfg.compression_prompt.replace(
            "{current_time}",
            f"{now.strftime(self.injection_config.time_format)} ({timezone})",
        )

        messages = (
            msgs_system
            + msgs_to_compress
            + instruction_msgs
            + [
                UserMsg(name="user", content=compression_prompt),
            ]
        )

        # The compression prompt may exceed the context length, here we mark
        # the overflow by a bool flag
        compression_tool_schema = [
            {
                "type": "function",
                "function": {
                    "name": "generate_structured_output",
                    "description": "Call this function to generate "
                    "structured output required by "
                    "the user.",
                    "parameters": cfg.summary_schema,
                },
            },
        ]
        context_overflow = False
        estimated_compression_tokens = await self.model.count_tokens(
            messages,
            compression_tool_schema,
        )
        if estimated_compression_tokens > self.model.context_size:
            logger.warning(
                "The current context length exceeds the model's context "
                "length (%d tokens), the compression maybe failed due to "
                "insufficient reserved context for compression.",
                self.model.context_size,
            )
            context_overflow = True

        # Compress the messages
        res = None
        try:
            res = await self.model.generate_structured_output(
                messages=messages,
                structured_model=cfg.summary_schema,
            )

        except Exception as error:
            if _should_stop_compression(error):
                raise
            if context_overflow:
                logger.warning(
                    "Failed to compress context, which may be caused by "
                    "insufficient reserved context for compression. "
                    "Trying to compress by removing the oldest context.",
                )
                for i in range(1, len(msgs_to_compress) + 1):
                    messages = (
                        msgs_system
                        + msgs_to_compress[i:]
                        + instruction_msgs
                        + [
                            UserMsg(
                                name="user",
                                content=compression_prompt,
                            ),
                        ]
                    )
                    estimated_compression_tokens = (
                        await self.model.count_tokens(
                            messages,
                            compression_tool_schema,
                        )
                    )
                    # Considering trigger_ratio <= 0.9, at least reserve 10%
                    # tokens for compression response
                    if (
                        estimated_compression_tokens
                        < self.model.context_size * cfg.trigger_ratio
                    ):
                        break

                try:
                    res = await self.model.generate_structured_output(
                        messages=messages,
                        structured_model=cfg.summary_schema,
                    )
                except Exception as retry_error:
                    if _should_stop_compression(retry_error):
                        raise
                    error = retry_error

            if res is None:
                if not cfg.compression_fallback_to_truncation:
                    raise error
                logger.warning(
                    "[AGENT %s]: Summary generation failed: %s. "
                    "Falling back to context truncation.",
                    self.name,
                    error,
                )

        if res is not None and (
            res.finished_reason == FinishedReason.INTERRUPTED
        ):
            logger.warning(
                "The context compression was interrupted and skipped. ",
            )
            raise asyncio.CancelledError()

        # Update the summary
        async def _apply_change() -> None:
            """Apply the context change with interruption protection."""
            if res is not None:
                new_summary = cfg.summary_template.format(**res.content)
            else:
                # Keep the previous summary if the compression failed
                new_summary = self.state.summary or (
                    "<system-info>Some earlier messages were truncated for "
                    "limited context.</system-info>"
                )

            # Offload the compressed context if offloader is provided
            archived = set(self.state.offloaded_user_blocks)
            if self.offloader:
                path = await self.offloader.offload_context(
                    self.state.session_id,
                    msgs=_messages_to_offload(msgs_to_compress, archived),
                )
                new_summary = _append_offload_reminder(new_summary, path)

            reserved = await _reserve_latest_request(
                self,
                msgs_to_reserve,
                msgs_system[0],
                new_summary,
                cfg.trigger_ratio,
                tools,
            )

            # Clear the read tool cache
            await self._clear_unreserved_read_cache(reserved)

            # The current reply msg may be fully compressed, so keep its usage
            current_reply_usage = self._get_reply_usage()

            # Update the context and summary
            self.state.retain_authorization(msgs_to_compress)
            self.state.summary = new_summary
            self.state.context = reserved
            _prune_compression_state(self.state, archived)

            if (
                current_reply_usage is not None
                and self._get_reply_usage() is None
            ):
                self.state.append_context(self.name, [])
                reply = self.state.get_reply_message(self.name)
                assert reply is not None
                reply.usage = current_reply_usage

            # The compression call is not covered by the model call events,
            # so record its cost in the context to keep it in the token
            # accounting
            if res is not None and res.usage is not None:
                if not self.state.context:
                    # The whole context is compressed, so carry the cost by an
                    # empty message, which is skipped by the formatters
                    self.state.append_context(self.name, [])

                usage_message = (
                    self.state.get_reply_message(self.name)
                    or self.state.context[-1]
                )
                usage_message.append_usage(
                    Usage(
                        input_tokens=res.usage.input_tokens,
                        output_tokens=res.usage.output_tokens,
                        cache_input_tokens=res.usage.cache_input_tokens or 0,
                        cache_creation_input_tokens=(
                            res.usage.cache_creation_input_tokens or 0
                        ),
                    ),
                )

            logger.info(
                "[AGENT %s]: The context compression finished.",
                self.name,
            )

        apply_task = asyncio.create_task(_apply_change())
        cancellation: asyncio.CancelledError | None = None
        with anyio.CancelScope() as scope:
            while True:
                try:
                    await asyncio.shield(apply_task)
                    break
                except asyncio.CancelledError as error:
                    if apply_task.cancelled():
                        raise
                    cancellation = error
                    # An outer cancel scope would cancel every later await.
                    scope.shield = True
        if cancellation is not None:
            raise cancellation

    async def _limit_context_images(self, cfg: ContextConfig) -> None:
        """Limit the number of images in the context according to
        ``cfg.max_image_num``. The oldest images exceeding the limit are
        offloaded to the workspace (if an offloader is provided) and replaced
        by a hint recording the offloaded path; otherwise they are dropped and
        replaced by a hint without path information.

        Image data blocks at the top level of a non-user message are
        replaced by :class:`HintBlock`, while those in user messages or
        nested inside a :class:`ToolResultBlock` / :class:`HintBlock` are
        replaced by :class:`TextBlock` (as required by their type
        constraints).

        Args:
            cfg (`ContextConfig`):
                The context config that provides ``max_image_num``.
        """
        max_image_num = cfg.max_image_num

        def _is_image(block: Any) -> bool:
            """Check whether the given block is an image data block."""
            return isinstance(
                block,
                DataBlock,
            ) and block.source.media_type.startswith("image/")

        # Collect all the image data blocks in chronological order, recorded
        # with their container, replacement position and authorization source.
        images: list[tuple[list, int, DataBlock, bool, str, bool]] = []
        for msg in self.state.context:
            for i, block in enumerate(msg.content):
                if _is_image(block):
                    images.append(
                        (
                            msg.content,
                            i,
                            block,
                            True,
                            msg.role,
                            contains_authorization_media(msg, block),
                        ),
                    )
                elif isinstance(block, ToolResultBlock) and isinstance(
                    block.output,
                    list,
                ):
                    for j, sub in enumerate(block.output):
                        if _is_image(sub):
                            images.append(
                                (block.output, j, sub, False, msg.role, False),
                            )
                elif isinstance(block, HintBlock) and isinstance(
                    block.hint,
                    list,
                ):
                    authority = contains_authorization_media(msg, block)
                    for j, sub in enumerate(block.hint):
                        if _is_image(sub):
                            images.append(
                                (
                                    block.hint,
                                    j,
                                    sub,
                                    False,
                                    msg.role,
                                    authority,
                                ),
                            )

        n_exceed = len(images) - max_image_num
        if n_exceed <= 0:
            return

        logger.info(
            "[AGENT %s]: The number of images in context (%d) exceeds the "
            "limit (%d), removing the oldest %d image(s).",
            self.name,
            len(images),
            max_image_num,
            n_exceed,
        )

        # Offload the images first (which may involve I/O), and then apply
        # the replacements together to avoid partial modification on
        # interruption
        replacements: list[tuple[list, int, HintBlock | TextBlock]] = []
        removed_authority = False
        for container, idx, block, is_top_level, role, authority in images[
            :n_exceed
        ]:
            removed_authority |= authority
            url = ""
            if isinstance(block.source, URLSource):
                url = str(block.source.url)
            elif self.offloader is not None:
                saved = await self.offloader.offload_data_block(block)
                if isinstance(saved.source, URLSource):
                    url = str(saved.source.url)

            name = f"named '{block.name}' " if block.name else ""
            if url:
                text = (
                    f"<system-reminder>The image {name}is offloaded into "
                    f"{url}, you can refer to it when needed."
                    f"</system-reminder>"
                )
            else:
                text = (
                    f"<system-reminder>The image {name}is removed to free "
                    f"up context space.</system-reminder>"
                )

            new_block: HintBlock | TextBlock
            if is_top_level and role != "user":
                new_block = HintBlock(hint=text)
            else:
                # User messages only accept text/data blocks (see the
                # validator in Msg), and a hint block is equivalent to a user
                # text block for the model anyway.
                new_block = TextBlock(type="text", text=text)
            replacements.append((container, idx, new_block))

        if removed_authority:
            self.state.authorization_evidence_complete = False
        for container, idx, new_block in replacements:
            container[idx] = new_block

    # ======================================================================
    # Agent core methods, including _reply, _reasoning, _acting, etc.
    # ======================================================================

    @staticmethod
    def interrupt_reply(
        state: AgentState,
        name: str,
        *,
        started_tool_ids: Collection[str] = (),
    ) -> Iterator[AgentEvent]:
        """Close pending calls, including results already opened by replay."""
        # Commit the entire batch before exposing the first event.
        events = [
            *interrupt_running_results(state, name, resuming=False),
            *close_unfinished_tool_calls(
                state,
                name,
                started_tool_ids=started_tool_ids,
            ),
            ReplyEndEvent(
                session_id=state.session_id,
                reply_id=state.reply_id,
                finished_reason=ReplyFinishedReason.INTERRUPTED,
            ),
        ]
        # Without an assistant message, the interrupted input still looks
        # like a pending request after the session is restored.
        request_ids = state.reply_context.request_ids
        if request_ids and state.get_reply_message(name) is None:
            state.interrupted_input_id = request_ids[-1]
        request_ids.clear()
        yield from events

    async def _reply(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
        structured_schema: Type[BaseModel] | None = None,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Reply entry point (maybe wrapped by middleware). The reply loop
        exits only after its ``ReplyEndEvent`` escapes the middleware chain,
        so an ``on_reply`` middleware can swallow the event (receive it
        without yielding) to force another reasoning-acting round."""

        async def core_reply(
            inputs: Msg
            | list[Msg]
            | UserConfirmResultEvent
            | UserInterruptEvent
            | ExternalExecutionResultEvent
            | None,
            structured_schema: Type[BaseModel] | None,
        ) -> AsyncGenerator[AgentEvent | Msg, None]:
            # Keep text fragments, not a full event per token. Discard them
            # as soon as the tool commits its final result.
            open_tools: dict[str, _ToolProgress] = {}
            # Cover cancellation during both execution and failure cleanup.
            try:
                async with aclosing(
                    self._reply_impl(
                        inputs=inputs,
                        structured_schema=structured_schema,
                        open_tools=open_tools,
                    ),
                ) as stream:
                    async for item in stream:
                        if isinstance(item, ToolResultStartEvent):
                            open_tools[item.tool_call_id] = [item]
                        elif isinstance(item, ToolResultEndEvent):
                            open_tools.pop(item.tool_call_id, None)
                        elif open_tools and isinstance(
                            item,
                            (
                                ToolResultTextDeltaEvent,
                                ToolResultDataDeltaEvent,
                            ),
                        ):
                            if item.tool_call_id in open_tools:
                                if isinstance(item, ToolResultTextDeltaEvent):
                                    open_tools[item.tool_call_id].append(
                                        item.delta,
                                    )
                                else:
                                    open_tools[item.tool_call_id].append(item)
                        elif isinstance(item, Msg):
                            _apply_reply_end(item, self._released_reply_end)
                        yield item
            except asyncio.CancelledError:
                for item in self._interruption_events(open_tools.keys()):
                    if isinstance(item, Msg):
                        _apply_reply_end(item, self._released_reply_end)
                    yield item
                if self.react_config.interruption_raise_cancelled_error:
                    raise

        if not self._reply_middlewares:
            agen = core_reply(inputs, structured_schema)
        else:

            async def execute_chain(
                index: int = 0,
                inputs: Msg
                | list[Msg]
                | UserConfirmResultEvent
                | UserInterruptEvent
                | ExternalExecutionResultEvent
                | None = inputs,
                structured_schema: Type[BaseModel] | None = structured_schema,
            ) -> AsyncGenerator[AgentEvent | Msg, None]:
                if index >= len(self._reply_middlewares):
                    async with aclosing(
                        core_reply(inputs, structured_schema),
                    ) as stream:
                        async for item in stream:
                            yield item
                else:
                    mw = self._reply_middlewares[index]
                    input_kwargs = {
                        "inputs": inputs,
                        "structured_schema": structured_schema,
                    }
                    async with aclosing(
                        _stream_through_middleware(
                            lambda next_handler: mw.on_reply(
                                agent=self,
                                input_kwargs=input_kwargs,
                                next_handler=next_handler,
                            ),
                            lambda **kwargs: execute_chain(
                                index + 1,
                                **kwargs,
                            ),
                            input_kwargs,
                        ),
                    ) as stream:
                        async for item in stream:
                            yield item

            agen = execute_chain()

        self._released_reply_end = None
        async with aclosing(agen):
            async for item in agen:
                # Set before yielding so the suspended loop can observe it.
                if isinstance(item, ReplyEndEvent):
                    self._released_reply_end = item
                    # A rejected tool result ends this attempt, but the
                    # parked reply still needs its inputs for a retry.
                    if (
                        item.finished_reason != ReplyFinishedReason.ERROR
                        or not self.state.has_awaiting_tool_calls(self.name)
                    ):
                        self.state.reply_context.request_ids.clear()
                yield item

    async def _close_failed_tool_calls(
        self,
        open_tools: dict[str, _ToolProgress],
    ) -> list[AgentEvent]:
        """Apply the normal history limit before closing a failed stream."""
        reply = self.state.get_reply_message(self.name)
        if reply is None:
            return []
        # A failure while saving a completed result already left a bounded
        # prefix in history. Never attempt to offload that result again.
        saved = {b.id for b in reply.get_content_blocks("tool_result")}
        for call_id, progress in open_tools.items():
            if call_id in saved or len(progress) <= 1:
                continue
            try:
                partial = AssistantMsg(self.name, [], id=reply.id)
                for kind, parts in groupby(progress, type):
                    if kind is str:
                        partial.append_event(
                            ToolResultTextDeltaEvent(
                                reply_id=reply.id,
                                tool_call_id=call_id,
                                delta="".join(parts),
                            ),
                        )
                    else:
                        for part in parts:
                            assert not isinstance(part, str)
                            partial.append_event(part)
                result = partial.content[0]
                assert isinstance(result, ToolResultBlock)
                await self._save_tool_result(result)
            except Exception:  # pylint: disable=broad-exception-caught
                # The tool failure must remain the error seen by the caller.
                logger.warning(
                    "Failed to save partial output of tool call %s.",
                    call_id,
                    exc_info=True,
                )
        return close_unfinished_tool_calls(
            self.state,
            self.name,
            started_tool_ids=open_tools.keys(),
            reply_failed=True,
        )

    def _interruption_events(
        self,
        started_tool_ids: Collection[str] = (),
    ) -> Iterator[AgentEvent | Msg]:
        """Close the active reply and supply the fallback message."""
        yield from self.interrupt_reply(
            self.state,
            self.name,
            started_tool_ids=started_tool_ids,
        )
        yield AssistantMsg(
            id=self.state.reply_id,
            name=self.name,
            content=self.react_config.interruption_message,
            usage=self._get_reply_usage(),
            finished_reason=ReplyFinishedReason.INTERRUPTED,
        )

    async def _reply_impl(  # pylint: disable=too-many-branches
        # pylint: disable=too-many-statements
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
        structured_schema: Type[BaseModel] | None = None,
        *,
        open_tools: dict[str, _ToolProgress],
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Core reply logic."""

        reply_active = is_awaiting = False
        try:
            if isinstance(
                inputs,
                (
                    UserConfirmResultEvent,
                    UserInterruptEvent,
                    ExternalExecutionResultEvent,
                ),
            ):
                event = inputs
                msgs: Msg | list[Msg] | None = None
            else:
                event = None
                msgs = inputs

            if event and structured_schema:
                logger.warning(
                    "The given structured_schema is ignored when "
                    "resuming with a HITL event; the parked reply's "
                    "schema is used instead.",
                )

            # ===================================================================
            # Step 1: Checking agent input:
            #  - if incoming event and agent is waiting for an event
            #  - if event is None and agent is not waiting for an event
            # ===================================================================
            if event is not None and event.reply_id == self.state.reply_id:
                # Receive cancellation redirected by the service before a
                # continuation can apply a decision or execute a tool.
                await asyncio.sleep(0)
            if isinstance(event, ExternalExecutionResultEvent):
                event = self.state.pending_external_results(self.name, event)
                if event is None:
                    message = self.state.get_reply_message(self.name)
                    if message is not None:
                        yield message
                    return
            pending = await self._parked_reply_updates(event)
            if pending is not None:
                for update in pending:
                    yield update
                return
            if isinstance(inputs, UserInterruptEvent):
                if (
                    inputs.reply_id == self.state.reply_id
                    and self.state.has_awaiting_tool_calls(self.name)
                ):
                    for item in self._interruption_events():
                        yield item
                return

            is_awaiting = await self._check_incoming_event(event)

            # ===================================================================
            # Step 2: Handling agent event if applicable
            #  - yield tool result events for the denied tool calls, or
            #  - update the reply state as a new reply process
            # ===================================================================
            if is_awaiting:
                # Keep the reply parked while applying external results.
                reply_active = not isinstance(
                    event,
                    ExternalExecutionResultEvent,
                )
                async for evt in self._handle_incoming_event(event):
                    yield evt
                reply_active = True
            else:
                self._recover_interrupted_tool_calls()
                await self._handle_incoming_messages(msgs)
                # Update the context with the incoming message and state
                self.state.reply_context = ReplyContext(
                    reply_id=_generate_id(),
                    request_ids=[
                        msg.id for msg in _pending_request(self.state)
                    ],
                    cur_iter=0,
                    structured_schema=structured_schema,
                    structured_output=None,
                )

                start_event = ReplyStartEvent(
                    session_id=self.state.session_id,
                    reply_id=self.state.reply_id,
                    name=self.name,
                )
                reply_active = True
                yield start_event
                # A consumer may re-arm cancellation while registering or
                # publishing REPLY_START. Receive it inside this cleanup scope
                # even when subsequent model/tool awaits complete inline.
                await asyncio.sleep(0)

            # Update the structured output tool for new requirements or
            #  from the previous reply
            await self.toolkit.remove_tool(_GenerateStructuredOutput.name)
            if self.state.reply_context.structured_schema:
                await self.toolkit.add_tool(
                    _GenerateStructuredOutput(
                        schema=self.state.reply_context.structured_schema,
                    ),
                )

            # =================================================================
            # Step 3: Enter the reasoning-acting loop until reaching max_iters
            #  or no more tool calls to execute
            # =================================================================
            final_msg: Msg | None = None
            # Detects middlewares swallowing the ReplyEndEvent repeatedly
            # without any reasoning/acting in between (a busy loop)
            made_progress = True
            while True:
                # =============================================================
                # Step 3.1: Decide the next action based on the current state
                # =============================================================
                next_action = self._next_action(final_msg)

                match next_action:
                    case Exit(exit_msg=exit_msg, exit_events=exit_events):
                        if not exit_events:
                            # Parked on HITL: the reply is not finished, so
                            # the continuation protocol doesn't apply
                            yield exit_msg
                            return

                        for exit_event in exit_events:
                            yield exit_event

                        # Exit unless a middleware swallowed the ReplyEndEvent
                        # to force another reasoning-acting round
                        if self._released_reply_end:
                            yield exit_msg
                            return

                        if not made_progress:
                            raise RuntimeError(
                                "A middleware swallowed the ReplyEndEvent "
                                "twice without any reasoning/acting in "
                                "between. Unblock the next round (e.g. "
                                "adjust 'cur_iter', 'max_iters' or the "
                                "structured output state) before swallowing "
                                "the event again.",
                            )
                        made_progress = False
                        final_msg = None
                        continue

                    case Reasoning(hint=hint, tool_choice=tool_choice):
                        made_progress = True
                        final_msg = None
                        if hint:
                            self.state.append_context(self.name, [hint])

                        # Compressed the memory if needed before reasoning
                        await self.compress_context()

                        # Inject runtime state if needed before reasoning
                        async for evt in self._inject_runtime_state():
                            yield evt

                        # Perform reasoning
                        interrupted = False
                        async for evt in self._reasoning(
                            tool_choice=tool_choice,
                        ):
                            if isinstance(evt, Msg):
                                # Candidate final message; ``_next_action``
                                # decides whether it ends the reply
                                final_msg = evt
                                continue

                            if isinstance(evt, ModelCallEndEvent):
                                interrupted = (
                                    evt.finished_reason
                                    == FinishedReason.INTERRUPTED
                                )

                            yield evt

                        if interrupted:
                            raise asyncio.CancelledError()

                    case Acting(tool_calls=tool_calls):
                        made_progress = True
                        for batch in await self._batch_tool_calls(tool_calls):
                            if batch.type == "sequential":
                                evt_generator = (
                                    self._execute_sequential_tool_calls(
                                        batch.tool_calls,
                                    )
                                )

                            elif batch.type == "concurrent":
                                evt_generator = (
                                    self._execute_concurrent_tool_calls(
                                        batch.tool_calls,
                                    )
                                )

                            else:
                                raise ValueError(
                                    f"Invalid batch type: {batch.type}",
                                )

                            break_execution_for_hitl = False
                            break_execution_for_interruption = False
                            async with aclosing(evt_generator):
                                async for evt in evt_generator:
                                    yield evt
                                    if isinstance(
                                        evt,
                                        (
                                            RequireUserConfirmEvent,
                                            RequireExternalExecutionEvent,
                                        ),
                                    ):
                                        break_execution_for_hitl = True

                                    elif (
                                        isinstance(evt, ToolResultEndEvent)
                                        and evt.state
                                        == ToolResultState.INTERRUPTED
                                    ):
                                        break_execution_for_interruption = True

                            if break_execution_for_interruption:
                                raise asyncio.CancelledError()

                            if break_execution_for_hitl:
                                break

                # One reasoning-acting round is over once every tool call it
                # produced has a result. Reasoning that generated tool calls,
                # or Acting that parked some of them on a user confirmation
                # or an external execution, leaves the round unfinished
                if not self.state.get_unfinished_tool_calls(self.name):
                    self.state.cur_iter += 1

        except Exception as exc:
            if (reply_active or is_awaiting) and not self._released_reply_end:
                if reply_active:
                    for cleanup_event in await self._close_failed_tool_calls(
                        open_tools,
                    ):
                        yield cleanup_event
                yield ReplyEndEvent(
                    session_id=self.state.session_id,
                    reply_id=self.state.reply_id,
                    finished_reason=ReplyFinishedReason.ERROR,
                    error=_classify_error(exc),
                )
            raise

    def _get_repeated_tool_error(self) -> tuple[str, int] | None:
        """Detect the same tool call, i.e. the same tool name and arguments,
        failing in the trailing consecutive tool results.

        Returns:
            `tuple[str, int] | None`:
                The tool name and the number of consecutive failures when it
                reaches ``injection_config.tool_retries_limit``, or ``None``
                when there is no such streak.
        """
        last_msg = self._get_last_msg()
        if last_msg is None:
            return None

        # The agent is only stuck when the latest tool call fails
        results = last_msg.get_content_blocks("tool_result")
        if not results or results[-1].state != ToolResultState.ERROR:
            return None

        # The trailing results that failed on the same tool, latest first
        tool_name = results[-1].name
        streak = []
        for result in reversed(results):
            if (
                result.state != ToolResultState.ERROR
                or result.name != tool_name
            ):
                break
            streak.append(result.id)

        limit = self.injection_config.tool_retries_limit
        if len(streak) < limit:
            return None

        # The same tool isn't enough, the arguments must repeat as well. They
        # live in the tool call blocks, normalized so that the same arguments
        # in a different key order still match, while invalid JSON, e.g.
        # truncated by the model, is compared as-is.
        inputs = {
            _.id: _.input for _ in last_msg.get_content_blocks("tool_call")
        }
        arguments = []
        for block_id in streak:
            raw = inputs.get(block_id, "")
            try:
                arguments.append(json.dumps(json.loads(raw), sort_keys=True))
            except (TypeError, ValueError, RecursionError):
                arguments.append(raw.strip())

        count = 0
        for value in arguments:
            if value != arguments[0]:
                break
            count += 1

        if count < limit:
            return None
        return tool_name, count

    async def _inject_runtime_state(
        self,
    ) -> AsyncGenerator[HintBlockEvent, None]:
        """Inject the current runtime state (time, plan tasks and context
        usage) into the conversation context as a ``HintBlock``, so the agent
        stays aware of the information that changes across turns/replies.

        .. note:: The injection is **not** ephemeral. It is appended to the
            persistent context on purpose, so the agent can perceive how time
            elapses and what it did at each step, building a sense of time.

        .. note:: We attach a ``HintBlock`` instead of mutating the system
            prompt, so that prompt caching still works while the agent remains
            aware of the changing time / tasks / context.

        .. note:: Only information that *changes* within a conversation is
            injected here. Fixed information should live in the system prompt.

        The injection timing is decided per dimension:

        - **Time**: injected when (1) no time is recorded in the context (i.e.
          the first reply or right after a context compression), or (2) the
          elapsed time since the recorded one exceeds
          ``injection_config.time_interval`` hours. The injected time is the
          wall-clock time of ``injection_config.timezone``, and the timezone
          is injected next to it so that the elapsed time is still correct
          when the configured timezone changes within a conversation.
        - **Plan tasks**: injected when there are pending or in-progress tasks
          while the context contains neither task-related tool calls (e.g.
          they have been compressed away) nor a previous tasks injection.
        - **Context**: injected at the first iteration of a reply when the
          current input tokens are within
          ``context_config.context_buffer_ratio`` of the compression
          threshold, letting the agent perceive that a compression is near.
          With the compression tool enabled and no task in progress, the
          agent is also told that it can compress right now. This dimension
          is evaluated independently of the two above.
        - **Tool error**: injected when the same tool call, i.e. the same tool
          name and arguments, has failed in the last
          ``injection_config.tool_retries_limit`` consecutive tool results, so
          that the agent stops retrying a call that keeps failing.

        The user defined ``injection_config.extra_fields`` are attached to
        every injection, but never trigger one by themselves.

        Yields:
            `HintBlockEvent`:
                Emitted when a runtime-state hint is injected and
                ``injection_config.emit_hint_event`` is enabled.
        """
        if not self.injection_config.inject_runtime_state:
            return

        injections: dict = {}

        # The wall-clock time in the configured timezone. It's kept timezone
        # aware for the elapsed time calculation, while ``time_format`` decides
        # whether the timezone is carried in the injected text.
        now = datetime.now(_resolve_timezone(self.injection_config.timezone))

        # A fixed source used to detect existing injection
        injection_source = self.injection_config.injection_source

        # =====================================================================
        # Step 1: Analyze the current context
        #  - The latest injection that records a time (if any)
        #  - If the agent is already aware of the uncompleted tasks
        # =====================================================================
        task_status: dict = collections.defaultdict(int)
        for task in self.state.tasks_context.tasks:
            task_status[task.state] += 1

        has_uncompleted_tasks = (
            task_status["pending"] > 0 or task_status["in_progress"] > 0
        )

        # The text of the newest injection that records a time. An injection
        # only carries the fields triggered at that moment, so the newest one
        # doesn't necessarily record a time.
        last_time_text: str | None = None

        # The agent is aware of the tasks when the context contains the task
        # related tool calls or a previous tasks injection. Without uncompleted
        # tasks the flag is never used, so skip the detection entirely.
        aware_of_tasks = not has_uncompleted_tasks

        for msg in reversed(self.state.context):
            if last_time_text is not None and aware_of_tasks:
                # Both dimensions are settled, no need to scan the older
                # context
                break

            if msg.role != "assistant":
                continue

            for block in reversed(msg.content):
                if (
                    isinstance(block, HintBlock)
                    and block.source == injection_source
                ):
                    if isinstance(block.hint, str):
                        text = block.hint
                    else:
                        text = "".join(
                            _.text
                            for _ in block.hint
                            if isinstance(_, TextBlock)
                        )

                    if last_time_text is None and "<current-time>" in text:
                        last_time_text = text
                    if not aware_of_tasks and "<tasks>" in text:
                        aware_of_tasks = True

                elif (
                    isinstance(block, ToolCallBlock)
                    and block.name in self.injection_config.task_tool_names
                ):
                    aware_of_tasks = True

        # =====================================================================
        # Step 2: Check Time Injection
        # =====================================================================
        # No time recorded in the context, e.g. the first reply or right after
        # a context compression, so inject to be safe
        inject_time = True
        if last_time_text is not None:
            # Extract the recorded time from the injection, e.g.
            # <current-time>2026-07-01T12:00:00</current-time>
            match = re.search(
                r"<current-time>(.*?)</current-time>",
                last_time_text,
            )
            last_time = None
            if match is not None:
                try:
                    last_time = datetime.strptime(
                        match.group(1).strip(),
                        self.injection_config.time_format,
                    )
                except ValueError:
                    # Fail to parse the recorded time, e.g. the time format has
                    # changed, so inject again to be safe
                    last_time = None

            if last_time is not None:
                if last_time.tzinfo is None:
                    # The recorded time is the wall-clock time of the timezone
                    # recorded next to it, e.g.
                    # <timezone>Asia/Shanghai</timezone>. Restore it so that
                    # the comparison holds even if the configured timezone has
                    # changed since then.
                    match_tz = re.search(
                        r"<timezone>(.*?)</timezone>",
                        last_time_text,
                    )
                    last_time = last_time.replace(
                        tzinfo=_resolve_timezone(
                            match_tz.group(1).strip()
                            if match_tz
                            else self.injection_config.timezone,
                        ),
                    )

                elapsed_hours = (now - last_time).total_seconds() / 3600
                # A negative elapsed time means the recorded time is in the
                # future, e.g. the machine clock went backwards, so inject
                # again to be safe
                inject_time = not (
                    0 <= elapsed_hours <= self.injection_config.time_interval
                )

        if inject_time:
            injections["current-time"] = now.strftime(
                self.injection_config.time_format,
            )
            injections["timezone"] = self.injection_config.timezone

        # =====================================================================
        # Step 3: Check Plan Tasks
        # =====================================================================
        # If exists uncompleted tasks and the agent isn't aware of them, e.g.
        # the task related tool calls have been compressed away, so that the
        # same reminder isn't repeated on every iteration
        if has_uncompleted_tasks and not aware_of_tasks:
            injections["tasks"] = (
                f"You have {task_status['in_progress']} in-progress tasks "
                f"and {task_status['pending']} pending tasks. "
                f"Use `TaskList` to view them if you don't know."
            )

        # =====================================================================
        # Step 4: Context Length
        # =====================================================================
        # The context length is checked independently of the dimensions
        # above, and only at the beginning of a reply, where the context has
        # just grown by the new input
        if self.state.cur_iter == 0:
            # Count the current tokens
            kwargs = await self._prepare_model_input()
            input_tokens = await self.model.count_tokens(**kwargs)

            trigger_tokens = int(
                self.context_config.trigger_ratio * self.model.context_size,
            )
            if input_tokens > (
                (
                    self.context_config.trigger_ratio
                    - self.context_config.context_buffer_ratio
                )
                * self.model.context_size
            ):
                # To trigger memory compress
                hint = (
                    f"Your current context contains {input_tokens} "
                    f"tokens. When reaching {trigger_tokens} tokens, "
                    f"your context will be compressed."
                )

                # No task in progress means a boundary where the agent can
                # compress by itself, preserving the completed work in a
                # summary it writes
                if (
                    self.context_config.compression_tool_enabled
                    and task_status["in_progress"] == 0
                ):
                    hint += (
                        " No task is in progress, so judge by yourself "
                        "whether the context should be compressed now by "
                        f"calling `{_COMPRESSION_TOOL_NAME}`."
                    )

                injections["context-length"] = hint

        # =====================================================================
        # Step 5: Check Repeated Tool Errors
        # =====================================================================
        # The agent keeps retrying the same failing call, so remind it to try
        # something else
        repeated_error = self._get_repeated_tool_error()
        if repeated_error is not None:
            tool_name, count = repeated_error
            template = self.injection_config.tool_retries_hint
            injections["tool-error"] = template.replace(
                "{tool_name}",
                tool_name,
            ).replace("{count}", str(count))

        if injections:
            # The user defined fields, which don't trigger an injection by
            # themselves
            injections.update(self.injection_config.extra_fields)

            hint_block = HintBlock(
                source=injection_source,
                # Use replace instead of format, so that the other curly
                # braces in the template are kept as-is
                hint=self.injection_config.template.replace(
                    "{runtime_state}",
                    "\n".join(
                        f"<{k}>{v}</{k}>" for k, v in injections.items()
                    ),
                ),
            )
            self.state.append_context(
                self.name,
                [hint_block],
            )
            if self.injection_config.emit_hint_event:
                yield HintBlockEvent(
                    reply_id=self.state.reply_id,
                    block_id=hint_block.id,
                    source=hint_block.source,
                    hint=hint_block.hint,
                )

    async def _reasoning(
        self,
        tool_choice: ToolChoice | None = None,
    ) -> AsyncGenerator[
        ModelCallStartEvent
        | TextBlockStartEvent
        | TextBlockDeltaEvent
        | TextBlockEndEvent
        | ToolCallBlock
        | ToolCallDeltaEvent
        | ToolCallEndEvent
        | ThinkingBlockStartEvent
        | ThinkingBlockDeltaEvent
        | ThinkingBlockEndEvent
        | DataBlockStartEvent
        | DataBlockDeltaEvent
        | DataBlockEndEvent
        | ModelCallEndEvent
        | Msg,
        None,
    ]:
        """Reasoning entry point (maybe wrapped by middleware)."""
        if not self._reasoning_middlewares:
            async for item in self._reasoning_impl(tool_choice=tool_choice):
                yield item
        else:

            async def execute_chain(
                index: int = 0,
                tool_choice: ToolChoice = tool_choice,
            ) -> AsyncGenerator:
                if index >= len(self._reasoning_middlewares):
                    async for item in self._reasoning_impl(
                        tool_choice=tool_choice,
                    ):
                        yield item
                else:
                    mw = self._reasoning_middlewares[index]
                    input_kwargs = {"tool_choice": tool_choice}

                    async def next_handler(**kwargs: Any) -> AsyncGenerator:
                        async for item in execute_chain(
                            index + 1,
                            **{**input_kwargs, **kwargs},
                        ):
                            yield item

                    async for item in mw.on_reasoning(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    ):
                        yield item

            async for item in execute_chain():
                yield item

    async def _reasoning_impl(
        self,
        tool_choice: ToolChoice | None = None,
    ) -> AsyncGenerator[
        ModelCallStartEvent
        | TextBlockStartEvent
        | TextBlockDeltaEvent
        | TextBlockEndEvent
        | ToolCallBlock
        | ToolCallDeltaEvent
        | ToolCallEndEvent
        | ThinkingBlockStartEvent
        | ThinkingBlockDeltaEvent
        | ThinkingBlockEndEvent
        | DataBlockStartEvent
        | DataBlockDeltaEvent
        | DataBlockEndEvent
        | ModelCallEndEvent
        | Msg,
        None,
    ]:
        """Core reasoning logic. Yields chunks with is_last flag."""

        yield ModelCallStartEvent(
            reply_id=self.state.reply_id,
            model_name=self.model.model,
        )

        # Get the input arguments for the chat model, including messages and
        # tools
        kwargs = await self._prepare_model_input()

        # Call the chat model
        res = await self._call_model(
            tool_choice=tool_choice,
            **kwargs,
        )

        block_ids: dict = {
            "text": {},
            "thinking": {},
            "closed_thinking": {},
            "end_metadata": {},
            "tools": [],
            "data": [],
        }
        completed_response: ChatResponse | None = None

        started_tools: dict[str, str] = {}
        stream_error: Exception | None = None
        if inspect.isasyncgen(res):
            try:
                async for chunk in res:
                    # Save the last chunk with completed response
                    if chunk.is_last:
                        completed_response = chunk

                    else:
                        # Convert the chunk into events
                        async for evt in self._convert_chat_response_to_event(
                            block_ids,
                            chunk,
                        ):
                            if isinstance(evt, ToolCallStartEvent):
                                started_tools[
                                    evt.tool_call_id
                                ] = evt.tool_call_name
                            yield evt
            except Exception as exc:
                # Close emitted blocks before propagating the model error.
                stream_error = exc

        elif isinstance(res, ChatResponse):
            if not res.is_last:
                raise RuntimeError("Missing final model response.")
            completed_response = res
            async for evt in self._convert_chat_response_to_event(
                block_ids,
                res,
            ):
                if isinstance(evt, ToolCallStartEvent):
                    started_tools[evt.tool_call_id] = evt.tool_call_name
                yield evt

        # Commit a completed response before any end event can suspend the
        # generator: a consumer may close the stream on one of those events.
        reason = (
            completed_response.finished_reason
            if completed_response is not None
            else None
        )
        interrupted = reason == FinishedReason.INTERRUPTED
        truncated = reason == FinishedReason.LENGTH
        content: list = []
        calls: list = []
        metadata: dict[str, Any] = {}
        diagnostics: list = []
        if stream_error is None and completed_response is not None:
            if truncated or interrupted:
                content = [
                    b
                    for b in completed_response.content
                    if not isinstance(b, ToolCallBlock)
                ]
                calls = [
                    b
                    for b in completed_response.content
                    if isinstance(b, ToolCallBlock)
                ]
                self._save_to_context(content, completed_response.usage)
                if calls:
                    # Even a tool-only response without usage needs
                    # diagnostics.
                    self.state.append_context(self.name, [])
                    reply = self.state.get_reply_message(self.name)
                    assert reply is not None
                    diagnostics = [
                        call.model_dump(include={"id", "name", "input"})
                        for call in calls
                    ]
                    key = (
                        "interrupted_tool_calls"
                        if interrupted
                        else "truncated_tool_calls"
                    )
                    reply.metadata.setdefault(key, []).extend(diagnostics)
                    metadata[key] = diagnostics
            elif reason in (
                FinishedReason.CONTENT_FILTER,
                FinishedReason.COMPLETED,
            ):
                content = list(completed_response.content)
                if reason == FinishedReason.CONTENT_FILTER:
                    content = [
                        b for b in content if not isinstance(b, ToolCallBlock)
                    ]
                self._save_to_context(content, completed_response.usage)

        # Send the ended events for the remaining active blocks
        for text_id in block_ids["text"].values():
            yield TextBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=text_id,
            )
        for thinking_id in block_ids["thinking"].values():
            yield ThinkingBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=thinking_id,
            )
        for tool_call_id in block_ids["tools"]:
            yield ToolCallEndEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call_id,
            )
        for data_block_id in block_ids["data"]:
            yield DataBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=data_block_id,
            )

        filtered = (
            completed_response is not None
            and completed_response.finished_reason
            == FinishedReason.CONTENT_FILTER
        )
        if filtered or stream_error is not None or completed_response is None:
            detail = (
                "Tool call interrupted by content filtering."
                if filtered
                else "Model stream failed."
            )
            for call_id, name in started_tools.items():
                call = ToolCallBlock(id=call_id, name=name, input="")
                for event in interrupted_tool_events(
                    self.state.reply_id,
                    call,
                    detail,
                ):
                    if filtered and isinstance(event, ToolResultEndEvent):
                        event.metadata["content_filter"] = True
                    yield event
        if stream_error is not None:
            raise stream_error
        if completed_response is None:
            raise RuntimeError(
                "Model returned an empty streaming response: no is_last=True"
                " chunk was received.  The model call may have been "
                "interrupted mid-stream (network dropout, timeout, or model "
                "bug).",
            )

        # Send the model call ended event with usage if available
        usage = completed_response.usage
        yield ModelCallEndEvent(
            reply_id=self.state.reply_id,
            metadata=block_ids["end_metadata"],
            model_name=(
                None
                if completed_response.has_mixed_model_usage
                else completed_response.model_name
            ),
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cache_input_tokens=(usage.cache_input_tokens or 0) if usage else 0,
            cache_creation_input_tokens=(
                (usage.cache_creation_input_tokens or 0) if usage else 0
            ),
            finished_reason=completed_response.finished_reason,
        )

        if truncated or interrupted:
            detail = (
                "Tool call interrupted by the user."
                if interrupted
                else "Tool call truncated at the model output limit."
            )
            for call, diagnostic in zip(calls, diagnostics):
                for event in interrupted_tool_events(
                    self.state.reply_id,
                    call,
                    detail,
                ):
                    if interrupted and isinstance(
                        event,
                        ToolResultEndEvent,
                    ):
                        event.metadata.update(
                            interrupted_tool_call=diagnostic,
                        )
                    yield event
            if interrupted:
                # The outer cancellation handler emits the reply end.
                return
            yield AssistantMsg(
                id=self.state.reply_id,
                name=self.name,
                content=content,
                metadata=metadata,
                usage=self._get_reply_usage(),
                finished_reason=ReplyFinishedReason.LENGTH,
            )
            return

        if not filtered and reason != FinishedReason.COMPLETED:
            raise RuntimeError("Unrecognized model completion status.")

        # A thinking-only response is an intermediate reasoning step rather
        # than a user-visible final answer. Keep the ReAct loop running so the
        # model can produce text, data, or a tool call on the next iteration.
        has_only_thinking_blocks = bool(content) and all(
            isinstance(block, ThinkingBlock) for block in content
        )

        # If no tool call is generated, return the final message directly
        if not any(isinstance(b, ToolCallBlock) for b in content) and (
            not has_only_thinking_blocks or filtered
        ):
            yield AssistantMsg(
                id=self.state.reply_id,
                name=self.name,
                # Text only response message
                content=content,
                usage=self._get_reply_usage(),
                finished_reason=ReplyFinishedReason.COMPLETED,
            )

    async def _parked_reply_updates(
        self,
        event: UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None,
    ) -> list[RequireUserConfirmEvent | Msg] | None:
        """Return parked reply updates, or None to process the input."""
        message = self.state.get_reply_message(self.name)
        if event is not None and event.reply_id != self.state.reply_id:
            return [message] if message else []
        if isinstance(
            event,
            (UserInterruptEvent, ExternalExecutionResultEvent),
        ):
            return None
        if event is not None:
            status = self.state.confirmation_status(self.name, event)
            if status == "stale":
                return [message] if message else []
            if status != "reissue":
                return None
        if message is None:
            return None
        prompts = RequireUserConfirmEvent.reissue_missing(message)
        for prompt in prompts:
            (call,) = prompt.tool_calls
            try:
                tool, _ = await self._resolve_tool_call(call)
            except AgentOrientedException:
                continue
            self.state.reply_context.approval_for(
                call.id,
            ).confirmation_target = tool.confirmation_identity()
        return [*prompts, message] if prompts else None

    async def _check_incoming_event(
        self,
        event: UserConfirmResultEvent | ExternalExecutionResultEvent | None,
    ) -> bool:
        """Check if the agent is waiting for the incoming event, if no, raise
        error.

        Args:
            event (`UserConfirmResultEvent | ExternalExecutionResultEvent \
            | None`):
                The incoming event to be checked.

        Raises:
            `ValueError`:
                If the agent is not waiting for the incoming event, or the
                event is not valid.

        Returns:
            `bool`:
                If the agent is waiting for the incoming event, that means
                this reply calling continues from the previous one. If not,
                the reply id and iteration count should be updated for the new
                reply.
        """
        awaiting_tool_calls = self.state.get_awaiting_tool_calls(self.name)
        awaiting_confirmations = [
            _.id
            for _ in awaiting_tool_calls
            if _.state == ToolCallState.ASKING
        ]
        awaiting_external_executions = [
            _.id
            for _ in awaiting_tool_calls
            if _.state == ToolCallState.SUBMITTED
        ]

        # No incoming event but needed
        if event is None and (
            awaiting_confirmations or awaiting_external_executions
        ):
            raise ValueError(
                f"Agent is waiting for {len(awaiting_confirmations)} tool "
                f"calls and external execution results for "
                f"{len(awaiting_external_executions)} tool calls, "
                f"but received no event.",
            )

        if isinstance(event, UserConfirmResultEvent):
            awaiting_confirmations.extend(
                self.state.reply_context.pending_approval_requests,
            )
            if not awaiting_confirmations:
                raise ValueError(
                    f"Agent is not waiting for user confirmation, "
                    f"but received UserConfirmResultEvent: {event}",
                )

            # Given event, required but not match
            extra_ids = set(
                _.tool_call.id for _ in event.confirm_results
            ) - set(awaiting_confirmations)
            message = self.state.get_reply_message(self.name)
            if message:
                extra_ids.difference_update(
                    call.id
                    for call in message.get_content_blocks("tool_call")
                    if call.state
                    in (
                        ToolCallState.FINISHED,
                        ToolCallState.SUBMITTED,
                    )
                )
            if extra_ids:
                raise ValueError(
                    f"Received UserConfirmResultEvent with tool call ids "
                    f"{extra_ids} that are not waiting for confirmation.",
                )

        return event is not None

    async def _resolve_tool_call(
        self,
        tool_call: ToolCallBlock,
    ) -> tuple[ToolBase, dict]:
        """Resolve and validate the arguments used for execution and grants."""
        # Check if the tool is available
        tool = await self.toolkit.check_tool_available(
            tool_call.name,
            self.state.tool_context.activated_groups,
        )

        # Try to parse the input with the tool schema
        parsed_input = _json_loads_with_repair(
            tool_call.input,
            tool.input_schema,
        )

        # Validate the parsed input with the tool schema
        # TODO: Maybe some logic to mix the validation error in runtime
        try:
            jsonschema.validate(parsed_input, tool.input_schema)
            if isinstance(tool, AskUser):
                # JSON Schema omits the model's uniqueness validators.
                AskUserParams.model_validate(parsed_input)
        except jsonschema.ValidationError as e:
            raise AgentOrientedException(
                f"Input validation failed for tool '{tool_call.name}': "
                f"{e.message} (at {e.json_path})",
            ) from e
        except ValidationError as e:
            raise AgentOrientedException(
                f"Input validation failed for tool '{tool_call.name}': "
                f"{e}",
            ) from e
        except Exception as e:
            raise AgentOrientedException(
                f"Input schema evaluation failed for tool "
                f"'{tool_call.name}': {e}",
            ) from e
        return tool, parsed_input

    async def _confirmed_rule_target(
        self,
        call: ToolCallBlock,
        confirmation_target: str | None,
    ) -> ToolBase | None:
        """Find the current tool if it still matches the card."""
        try:
            target, _ = await self._resolve_tool_call(call)
        except AgentOrientedException:
            return None
        if target.confirmation_identity() == confirmation_target:
            return target
        return None

    async def _check_external_result(self, result: ToolResultBlock) -> None:
        """Apply the dispatched contract or the tool's custom validator."""
        approval = self.state.reply_context.tool_approvals.get(result.id)
        if (
            approval is not None
            and approval.external_result_schema is not None
        ):
            if (
                result.state == ToolResultState.SUCCESS
                and approval.external_result_schema
            ):
                jsonschema.validate(
                    result.metadata,
                    approval.external_result_schema,
                )
            return
        tool = await self.toolkit.get_tool(result.name)
        if tool is None and result.name == AskUser.name:
            tool = AskUser()
        if tool is None or not tool.is_external_tool:
            raise ExternalToolUnavailableError(result.name)
        await tool.check_external_result(result)

    async def prepare_external_results(
        self,
        event: ExternalExecutionResultEvent,
    ) -> None:
        """Validate a pending batch before a service acknowledges it."""
        self._prepared_receipt = None
        # Isolate the checked values from edits by the caller or middleware.
        receipt = event.model_copy(deep=True)
        message = self.state.get_reply_message(self.name)
        if message is not None:
            replayed_results(message, receipt.execution_results)
        for result in receipt.execution_results:
            await self._check_external_result(result)
        self._prepared_receipt = receipt

    async def _handle_incoming_event(
        self,
        event: UserConfirmResultEvent | ExternalExecutionResultEvent | None,
    ) -> AsyncGenerator[
        ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """Handle the incoming event and update the context accordingly.

        Args:
            event (`UserConfirmResultEvent | ExternalExecutionResultEvent \
            | None`):
                The incoming event to be handled.

        Yields:
            `ToolResultStartEvent \
            | ToolResultTextDeltaEvent \
            | ToolResultDataDeltaEvent \
            | ToolResultEndEvent`:
                The events generated during the handling of the incoming event.
        """
        # Return directly if no event
        last_msg = self.state.get_reply_message(self.name)
        if event is None or last_msg is None:
            return

        # Commit the whole batch before a consumer can close at a denial.
        deferred_events = []
        reply = self.state.reply_context
        if isinstance(event, UserConfirmResultEvent):
            approved = reply.pending_approval_requests.copy()
            for tool_call, confirmation in event.matching_results(last_msg):
                if confirmation.confirmed:
                    approval = reply.approval_for(tool_call.id)
                    if confirmation.rules:
                        target = await self._confirmed_rule_target(
                            confirmation.tool_call,
                            approval.confirmation_target,
                        )
                        if last_msg is not self.state.get_reply_message(
                            self.name,
                        ) or not confirmation.answers(
                            tool_call,
                            last_msg.confirmation_request(tool_call.id),
                        ):
                            continue
                        if target is not None:
                            self._engine.add_confirmed_rules(
                                target,
                                confirmation.rules,
                            )
                    approval.user_confirmed = True
                    self._update_tool_call_state(
                        tool_call.id,
                        ToolCallState.ALLOWED,
                        target=confirmation.tool_call,
                    )
                    if confirmation.request_id is not None:
                        approved[tool_call.id] = confirmation.request_id
                else:
                    async for evt in self._handle_error_tool_call(
                        tool_call,
                        message=(
                            "<system-reminder>The execution of tool "
                            f'"{tool_call.name}" is denied by user!'
                            "</system-reminder>"
                        ),
                        state=ToolResultState.DENIED,
                    ):
                        deferred_events.append(evt)
            if deferred_events:
                reply.pending_approval_requests = approved

        elif isinstance(event, ExternalExecutionResultEvent):
            receipt = self._prepared_receipt
            self._prepared_receipt = None
            prepared = receipt is not None and event == receipt
            results = (
                receipt.execution_results
                if prepared
                else event.execution_results
            )
            running, remaining = replayed_results(last_msg, results)
            for tool_result in results:
                if not prepared:
                    await self._check_external_result(tool_result)

                # Correlate requested receipts after validating tool metadata.
                if event.metadata.get(_EXTERNAL_REQUEST_ID) == event.id:
                    tool_result = tool_result.model_copy(
                        update={
                            "metadata": {
                                **tool_result.metadata,
                                _EXTERNAL_REQUEST_ID: event.id,
                            },
                        },
                    )

                # A failed offload must leave the replay prefix untouched.
                (
                    reserved,
                    remainder,
                ) = await self._split_tool_result_for_compression(tool_result)
                await self._offload_tool_result(reserved, remainder)
                async for evt in self._convert_tool_chunk_to_event(
                    tool_result.id,
                    remaining.get(tool_result.id, tool_result.output),
                ):
                    yield evt

                if tool_result.id in running:
                    index, _ = running[tool_result.id]
                    last_msg.content[index] = reserved
                else:
                    self._save_to_context([reserved])
                self._update_tool_call_state(
                    tool_result.id,
                    ToolCallState.FINISHED,
                )
                message = self.state.get_reply_message(self.name)
                if message is not None:
                    message.record_external_receipt(tool_result.id, event.id)
                yield ToolResultEndEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_result.id,
                    state=tool_result.state,
                    metadata=tool_result.metadata,
                    external_request_id=event.id,
                )

        else:
            raise ValueError(f"Invalid event type: {event}")
        deferred_events.extend(
            interrupt_running_results(self.state, self.name, resuming=True),
        )
        if not self.state.get_unfinished_tool_calls(self.name):
            self.state.cur_iter += 1
        for evt in deferred_events:
            yield evt
        # Once dispatch can start, a receipt must never restart the tool.
        reply.pending_approval_requests.clear()

    async def _handle_incoming_messages(
        self,
        msgs: Msg | list[Msg] | None,
    ) -> None:
        """Check and handle the incoming messages before the reasoning-acting
        loop."""
        if msgs:
            copied_msgs = deepcopy([msgs] if isinstance(msgs, Msg) else msgs)
            # Validate the whole batch before offloading any attachments.
            for msg in copied_msgs:
                if (
                    not isinstance(msg, Msg)
                    or msg.role == "system"
                    or msg.has_content_blocks(
                        ["tool_call", "tool_result", "thinking"],
                    )
                ):
                    raise ValueError(
                        f"Invalid message in the input: {msg}. "
                        f"The message should be a Msg object with "
                        f"role 'user' or 'assistant', "
                        f"and should not contain tool calls, "
                        f"tool results or thinking blocks.",
                    )

            removed_authority = False
            for msg in copied_msgs:
                supported = self.model.formatter.supported_input_media_types
                for i, block in enumerate(msg.content):
                    if not isinstance(block, DataBlock) or any(
                        fnmatch(block.source.media_type, pattern)
                        for pattern in supported
                    ):
                        continue

                    # Convert unsupported input data block into a text block,
                    # and offload it into the workspace
                    url = ""
                    if isinstance(block.source, URLSource):
                        url = str(block.source.url)
                    elif self.offloader is not None:
                        saved = await self.offloader.offload_data_block(block)
                        if isinstance(saved.source, URLSource):
                            url = str(saved.source.url)

                    name = f"named '{block.name}' " if block.name else ""
                    if url:
                        text = (
                            f"<system-reminder>An attached file {name}is "
                            f"saved into {url}.</system-reminder>"
                        )
                    else:
                        text = (
                            f"<system-reminder>An unsupported input file "
                            f"{name}is attached with media type "
                            f"'{block.source.media_type}'.</system-reminder>"
                        )
                    if contains_authorization_media(msg, block):
                        removed_authority = True
                    msg.content[i] = TextBlock(type="text", text=text)

            # Commit evidence and messages only after all offloads succeed.
            if removed_authority:
                self.state.authorization_evidence_complete = False
            self.state.context.extend(copied_msgs)

    async def _batch_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
    ) -> list[_ToolCallBatch]:
        """Batch the tool calls into a sequence of batches that should be
        executed **sequentially** or **concurrently** according to the tool
        properties `is_concurrency_safe` and `is_read_only`.
        """

        # Batch the tool calls according to whether they can be executed
        # concurrently or not
        batches: list[_ToolCallBatch] = []
        for tool_call in tool_calls:
            tool = await self.toolkit.get_tool(tool_call.name)

            # Treat unregistered or unavailable tools as concurrent tools since
            # it will not generate side effects and be blocked with acting
            if tool is None or tool.is_concurrency_safe:
                if len(batches) == 0 or batches[-1].type != "concurrent":
                    batches.append(
                        _ToolCallBatch(
                            type="concurrent",
                            tool_calls=[tool_call],
                        ),
                    )
                else:
                    batches[-1].tool_calls.append(tool_call)
            else:
                if len(batches) == 0 or batches[-1].type != "sequential":
                    batches.append(
                        _ToolCallBatch(
                            type="sequential",
                            tool_calls=[tool_call],
                        ),
                    )
                else:
                    batches[-1].tool_calls.append(tool_call)

        return batches

    async def _execute_sequential_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent
        | CustomEvent,
        None,
    ]:
        """Execute the given tool calls sequentially and yield the events.

        If "RequireUserConfirmEvent" or "RequireExternalExecutionEvent" is
        yielded during the execution, the execution will be paused in the
        sequential mode and wait for the outside trigger events.

        Args:
            tool_calls (`list[ToolCallBlock]`):
                The tool calls to be executed sequentially.

        Yields:
            `RequireUserConfirmEvent \
            | RequireExternalExecutionEvent \
            | ToolResultStartEvent \
            | ToolResultTextDeltaEvent \
            | ToolResultDataDeltaEvent \
            | ToolResultEndEvent \
            | CustomEvent`:
                The events generated during the execution of the tool calls.
        """
        for tool_call in tool_calls:
            async with aclosing(self._execute_tool_call(tool_call)) as stream:
                async for evt in stream:
                    yield evt
                    if isinstance(
                        evt,
                        (
                            RequireUserConfirmEvent,
                            RequireExternalExecutionEvent,
                        ),
                    ) or (
                        isinstance(evt, ToolResultEndEvent)
                        and evt.state == ToolResultState.INTERRUPTED
                    ):
                        return

    async def _execute_concurrent_tool_calls(
        self,
        tool_calls: list[ToolCallBlock],
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent
        | CustomEvent,
        None,
    ]:
        """Execute concurrent calls and collect failures after all finish.

        Each worker waits until the consumer advances past its result start.
        Cancelling the batch drains queued interruption events, while closing
        the stream cancels the workers without emitting further events.

        Args:
            tool_calls (`list[ToolCallBlock]`):
                The tool calls to be executed concurrently.

        Yields:
            `RequireUserConfirmEvent \
            | RequireExternalExecutionEvent \
            | ToolResultStartEvent \
            | ToolResultTextDeltaEvent \
            | ToolResultDataDeltaEvent \
            | ToolResultEndEvent \
            | CustomEvent`:
                The events generated during the execution of the tool calls.

        Raises:
            `asyncio.CancelledError`:
                Re-raised after cancelling workers and draining queued events
                when the caller task is cancelled. Also raised if a cancelled
                worker leaves its tool call unfinished and no ordinary worker
                exception takes precedence.
            `ExceptionGroup`:
                Raised after all tool calls finish when one or more of them
                raised an ordinary exception. Each individual exception is
                included in the group.
        """
        sentinel = object()
        queue: Queue = Queue()

        # Batch-shared accumulator for confirmation de-duplication: the
        # suggested rules of every confirmation surfaced by this batch are
        # collected here so a later call already covered by an earlier
        # call's rule is not prompted a second time. Mutated only from
        # synchronous sections of the workers, so no lock is needed on the
        # single-threaded event loop.
        kept_rules: list[PermissionRule] = []

        async def _run_all() -> list[BaseException | None]:
            """Return one outcome per call and signal the end of the queue."""
            # return_exceptions=True keeps all tasks running even when some
            # fail, and returns exceptions as values instead of re-raising.
            results = await asyncio.gather(
                *[
                    self._into_queue(tc, queue, kept_rules)
                    for tc in tool_calls
                ],
                return_exceptions=True,
            )
            # The sentinel is placed AFTER gather returns, which guarantees
            # that every queue.put inside _into_queue has already completed.
            await queue.put((sentinel, None))
            return results  # type: ignore[return-value]

        gather_task = asyncio.create_task(_run_all())

        try:
            # Drain the queue until the sentinel is encountered.
            while True:
                event, resume = await queue.get()
                if event is sentinel:
                    break
                yield event
                if inspect.isasyncgen(resume):
                    # Recheck at delivery, keeping the request next to START.
                    async with aclosing(resume):
                        async for result in resume:
                            yield result
                elif resume is not None:
                    resume.set()
        except BaseException as exc:
            # A failed client handoff must not strand local workers at START.
            gather_task.cancel()
            await asyncio.gather(gather_task, return_exceptions=True)
            if not isinstance(exc, asyncio.CancelledError):
                raise
            while True:
                try:
                    event, _ = queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if event is sentinel:
                    continue
                yield event
            # Calls cancelled before reaching the toolkit emit no interrupted
            # result, so propagate to let the reply loop close them
            raise

        # All tasks are done at this point; collect and re-raise exceptions.
        results = await gather_task
        exceptions = [r for r in results if isinstance(r, Exception)]
        if exceptions:
            raise ExceptionGroup(
                "One or more tool calls raised an exception",
                exceptions,
            )

        # A worker can be cancelled during middleware cleanup after its
        # result was saved. Only unfinished calls are at risk of replay.
        cancelled_ids = {
            call.id
            for call, result in zip(tool_calls, results, strict=True)
            if isinstance(result, asyncio.CancelledError)
        }
        if cancelled_ids and any(
            call.id in cancelled_ids
            for call in self.state.get_unfinished_tool_calls(self.name)
        ):
            raise asyncio.CancelledError()

    async def _into_queue(
        self,
        tool_call: ToolCallBlock,
        queue: Queue,
        kept_rules: list[PermissionRule] | None = None,
    ) -> None:
        """Queue local events and let the consumer dispatch external calls."""
        stream = self._execute_tool_call(tool_call, kept_rules, queue)
        async with aclosing(stream):
            async for evt in stream:
                # A local tool cannot execute until START has been consumed.
                resume = None
                if isinstance(evt, ToolResultStartEvent):
                    resume = asyncio.Event()
                await queue.put((evt, resume))
                if resume is not None:
                    await resume.wait()

    async def _check_permission(
        self,
        tool_call: ToolCallBlock,
        tool: ToolBase,
        tool_input: dict[str, Any],
        dispatch_rechecks: list[ApprovalRecheck] | None = None,
        *,
        at_dispatch: bool = False,
    ) -> PermissionDecision:
        """Run permission checking through the middleware onion.

        The middleware chain receives copies of the tool call and tool input;
        AUTO and final dispatch check the validated invocation even if
        middleware forwards a different preview. Human confirmation still
        traverses middleware and the engine's current hard restrictions.

        Args:
            tool_call (`ToolCallBlock`):
                The validated tool call metadata.
            tool (`ToolBase`):
                The resolved tool instance.
            tool_input (`dict[str, Any]`):
                The parsed and schema-validated tool input.

        Returns:
            `PermissionDecision`:
                The decision that the agent should consume.
        """

        if not self._check_permission_middlewares:
            return await self._check_permission_impl(
                tool_call,
                tool,
                tool_input,
                dispatch_rechecks,
            )

        # Copy so middleware cannot mutate what the agent consumes later.
        validated = (
            tool_call.model_copy(deep=True),
            tool,
            deepcopy(tool_input),
        )

        rechecks: list[ApprovalRecheck] = []
        engine_allowed = False

        def current_policy() -> PermissionContext:
            if self._engine.context_provider:
                return self._engine.context_provider()
            return self.state.effective_permission_context

        policy_before = current_policy().model_copy(deep=True)

        async def execute_chain(
            index: int = 0,
            tool_call: ToolCallBlock = deepcopy(tool_call),
            tool: ToolBase = tool,
            tool_input: dict[str, Any] = deepcopy(tool_input),
        ) -> PermissionDecision:
            """Execute the check_permission middleware chain."""
            nonlocal engine_allowed
            if index >= len(self._check_permission_middlewares):
                if at_dispatch or current_policy().mode == PermissionMode.AUTO:
                    tool_call, tool, tool_input = validated
                result = await self._check_permission_impl(
                    tool_call,
                    tool,
                    tool_input,
                    rechecks,
                )
                engine_allowed = result.behavior == PermissionBehavior.ALLOW
                return result

            mw = self._check_permission_middlewares[index]
            input_kwargs = {
                "tool_call": tool_call,
                "tool": tool,
                "tool_input": tool_input,
            }

            async def next_handler(**kwargs: Any) -> PermissionDecision:
                return await execute_chain(
                    index + 1,
                    **{**input_kwargs, **kwargs},
                )

            return await mw.on_check_permission(
                agent=self,
                input_kwargs=input_kwargs,
                next_handler=next_handler,
            )

        async def recheck_grant(
            grant: PermissionDecision,
        ) -> PermissionDecision:
            """Recheck policy without consuming an application grant twice."""
            if policy_before != current_policy():
                return await self._check_permission(
                    *validated,
                    at_dispatch=True,
                )
            if engine_allowed:
                live = await self._check_permission_impl(*validated)
                if live.behavior != PermissionBehavior.ALLOW:
                    return live
                return grant
            # An application may resolve a soft ASK or skip the engine.
            return await check_hard_limits(grant)

        async def check_hard_limits(
            grant: PermissionDecision,
        ) -> PermissionDecision:
            """An application grant never overrides a hard denial."""
            current = await self._engine.check_permission(
                validated[1],
                validated[2],
                confirmed=True,
            )
            if current.behavior == PermissionBehavior.DENY:
                return current
            return grant

        decision = await execute_chain()
        if not rechecks and decision.behavior == PermissionBehavior.ALLOW:
            if at_dispatch:
                return await check_hard_limits(decision)
            if dispatch_rechecks is not None:
                rechecks.append(ApprovalRecheck(recheck_grant))
        if dispatch_rechecks is not None:
            dispatch_rechecks.extend(rechecks)
            return decision
        if decision.behavior == PermissionBehavior.ALLOW:
            for recheck in rechecks:
                decision = await recheck(decision)
                if decision.behavior != PermissionBehavior.ALLOW:
                    break
        return decision

    async def _check_permission_impl(
        self,
        tool_call: ToolCallBlock,
        tool: ToolBase,
        tool_input: dict[str, Any],
        rechecks: list[ApprovalRecheck] | None = None,
    ) -> PermissionDecision:
        """Core permission resolution, wrapped by ``on_check_permission``.

        User confirmation skips approval, but never current hard policy. See
        :meth:`_check_permission` for the argument and return semantics.
        """
        return await self._engine.check_permission(
            tool,
            tool_input,
            messages=self.state.context,
            instructions=self._get_permission_instructions,
            confirmed=self.state.reply_context.has_user_confirmation(
                tool_call,
            ),
            rechecks=rechecks,
        )

    async def _guard_inputs(
        self,
        decision: PermissionDecision,
        guards: AsyncExitStack,
    ) -> tuple[PermissionDecision, list[Callable[[], bool]]]:
        """Keep the input guards active across the final policy lookup."""
        try:
            async with asyncio.timeout(self._engine.review_timeout):
                checks = [
                    await guards.enter_async_context(
                        mw.tool_dispatch_guard(self),
                    )
                    for mw in self._dispatch_guards
                ]
        except Exception as exc:
            return input_failure(self.state, decision, exc), []
        return decision, checks

    async def _execute_tool_call(
        self,
        tool_call: ToolCallBlock,
        kept_rules: list[PermissionRule] | None = None,
        queue: Queue | None = None,
    ) -> AsyncGenerator[
        RequireUserConfirmEvent
        | RequireExternalExecutionEvent
        | ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent
        | CustomEvent,
        None,
    ]:
        """Approve one call and recheck it after the consumer handles START.

        Concurrent workers share suggested rules for prompt deduplication
        and queue external handoffs for dispatch by the event consumer.
        """
        try:
            tool, parsed_input = await self._resolve_tool_call(tool_call)

        except AgentOrientedException as e:
            async for evt in self._handle_error_tool_call(
                tool_call,
                e.message,
                state=ToolResultState.ERROR,
            ):
                yield evt

            return

        reply = self.state.reply_context
        approval = reply.tool_approvals.get(tool_call.id)
        if (
            approval is not None
            and reply.has_user_confirmation(tool_call)
            and approval.confirmation_target != tool.confirmation_identity()
        ):
            approval.user_confirmed = False
            self._update_tool_call_state(tool_call.id, ToolCallState.PENDING)
        invocation = tool_call.model_copy(
            update={
                "name": tool.name,
                "input": json.dumps(parsed_input, ensure_ascii=False),
            },
        )
        was_confirmed = self.state.reply_context.has_user_confirmation(
            invocation,
        )
        identity = tool.approval_identity()
        rechecks: list[ApprovalRecheck] = []
        decision = await self._check_permission(
            tool_call,
            tool,
            parsed_input,
            rechecks,
        )

        async with AsyncExitStack() as stack:
            rewritten_input = None
            chunks = None
            external = None
            if decision.behavior == PermissionBehavior.ALLOW:
                basis = (
                    None
                    if was_confirmed
                    else self._engine.dispatch_basis(rechecks)
                )
                ready = asyncio.get_running_loop().create_future()
                start = ready.get_loop().create_future()
                dispatched = ready.get_loop().create_future()
                claimed = False

                async def authorize(
                    target: ToolBase,
                    arguments: dict,
                    forwarded: tuple[str, str],
                    cache_index: int | None = None,
                    retry: bool = False,
                ) -> ToolBase | bool:
                    nonlocal claimed, external
                    if not retry and (claimed or ready.done()):
                        return False
                    claimed = True
                    changed = target.name != invocation.name or json.dumps(
                        arguments,
                        sort_keys=True,
                    ) != json.dumps(parsed_input, sort_keys=True)
                    target_identity = target.approval_identity()
                    replaced = target_identity != identity
                    confirmed = was_confirmed and not changed and not replaced
                    current, snapshot = decision, basis
                    approved = self._engine.dispatch_policy(snapshot)
                    if changed or replaced:
                        jsonschema.validate(arguments, target.input_schema)
                        if isinstance(target, AskUser):
                            AskUserParams.model_validate(arguments)
                        if changed:
                            approval = reply.approval_for(tool_call.id)
                            approval.acting_rewrite = ActingRewrite(
                                source=approval.acting_rewrite.source
                                if approval.acting_rewrite
                                else (invocation.name, invocation.input),
                                forwarded=forwarded,
                                cache_index=cache_index,
                                final_input=json.dumps(
                                    arguments,
                                    sort_keys=True,
                                ),
                            )
                            tool_call.name = target.name
                            tool_call.input = json.dumps(
                                arguments,
                                ensure_ascii=False,
                            )
                            approval.user_confirmed = False
                            self._update_tool_call_state(
                                tool_call.id,
                                ToolCallState.PENDING,
                                target=tool_call,
                            )
                        rechecks.clear()
                    if not rechecks:
                        current = await self._check_permission(
                            tool_call
                            if confirmed or not was_confirmed
                            else tool_call.model_copy(
                                update={"state": ToolCallState.PENDING},
                            ),
                            target,
                            deepcopy(arguments),
                            rechecks,
                            at_dispatch=True,
                        )
                        if changed or replaced:
                            snapshot = self._engine.dispatch_basis(
                                rechecks,
                            )
                    if was_confirmed and not confirmed:
                        policy = self.state.effective_permission_context
                        if (
                            policy.mode == PermissionMode.ASK
                            and current.behavior == PermissionBehavior.ALLOW
                        ):
                            current = PermissionDecision(
                                behavior=PermissionBehavior.ASK
                                if policy.interactive
                                else PermissionBehavior.DENY,
                                message="The confirmed tool call changed.",
                            )
                    for recheck in rechecks:
                        if current.behavior != PermissionBehavior.ALLOW:
                            break
                        current = await recheck(current)
                    bound = checks = None
                    async with AsyncExitStack() as guards:
                        if (
                            self._dispatch_guards
                            and current.behavior == PermissionBehavior.ALLOW
                            and not confirmed
                            and self.state.effective_permission_context.mode
                            == PermissionMode.AUTO
                        ):
                            current, checks = await self._guard_inputs(
                                current,
                                guards,
                            )
                        current = await self._engine.check_dispatch(
                            self.state,
                            current,
                            target,
                            target_identity,
                            snapshot,
                            confirmed,
                            approved,
                        )
                        if checks:
                            current = check_dispatch_inputs(
                                self.state,
                                current,
                                checks,
                            )
                        if retry:
                            if current.behavior != PermissionBehavior.ALLOW:
                                raise PermissionError("Tool retry not allowed")
                            return target.bind_for_dispatch()
                        if ready.done():
                            return False
                        if current.behavior == PermissionBehavior.ALLOW:
                            bound = target.bind_for_dispatch()
                            if bound.is_external_tool:
                                tool_call.input = json.dumps(
                                    arguments,
                                    ensure_ascii=False,
                                )
                                external = self._external_execution_events(
                                    tool_call,
                                    (
                                        invocation.id,
                                        bound.name,
                                        tool_call.input,
                                    ),
                                    bound,
                                    arguments,
                                    current,
                                    approved,
                                    confirmed,
                                )
                        ready.set_result(
                            (
                                bound if bound is not None else target,
                                deepcopy(arguments),
                                current,
                                changed,
                            ),
                        )
                    if bound is None or bound.is_external_tool:
                        return False
                    # Release approval guards before waiting for the consumer.
                    await start
                    current = await self._engine.check_execution(
                        self.state,
                        current,
                        bound,
                        arguments,
                        approved,
                        confirmed,
                    )
                    if current.behavior != PermissionBehavior.ALLOW:
                        dispatched.set_result(current.message)
                        return False
                    if bound is target and (
                        target.approval_identity() != target_identity
                    ):
                        raise PermissionError("Approved tool changed")
                    dispatched.set_result(None)
                    return bound

                if tool.is_external_tool:
                    await authorize(
                        tool,
                        parsed_input,
                        (invocation.name, invocation.input),
                    )
                else:
                    try:
                        chunks = await stack.enter_async_context(
                            dispatch_stream(
                                self._acting(
                                    invocation.model_copy(deep=True),
                                    before_call=authorize,
                                ),
                                ready,
                                start,
                                dispatched,
                            ),
                        )
                    except AgentOrientedException as exc:
                        async for evt in self._handle_error_tool_call(
                            tool_call,
                            exc.message,
                            state=ToolResultState.ERROR,
                        ):
                            yield evt
                        return

                if ready.result() is not None:
                    tool, parsed_input, decision, changed = ready.result()
                    if changed:
                        rewritten_input = tool_call.input

            if decision.behavior != PermissionBehavior.ALLOW:
                async for evt in self._permission_events(
                    tool_call,
                    tool,
                    parsed_input,
                    decision,
                    kept_rules,
                    rewritten_input,
                ):
                    yield evt
                return

            async for evt in self._tool_result_events(
                tool_call,
                chunks,
                rewritten_input,
                external,
                queue,
            ):
                yield evt

    async def _permission_events(
        self,
        tool_call: ToolCallBlock,
        tool: ToolBase,
        parsed_input: dict,
        decision: PermissionDecision,
        kept_rules: list[PermissionRule] | None,
        rewritten_input: str | None,
    ) -> AsyncGenerator:
        """Park or finish a call before opening its result stream."""
        # Case 1: Ask for user confirmation if needed
        if decision.behavior in [
            PermissionBehavior.ASK,
            PermissionBehavior.PASSTHROUGH,
        ]:
            # Batch de-duplication (concurrent batches only): if an earlier
            # confirmation in this same batch already suggested an allow rule
            # that matches this invocation, do not surface a second prompt.
            # Leave the call PENDING so the next reply run re-evaluates it
            # against the engine once the user answers the first prompt (and
            # its rule has been added). Safety ASKs (bypass-immune) are never
            # de-duplicated — an allow rule cannot clear them, so each must
            # surface its own prompt.
            is_safety_ask = (
                decision.behavior == PermissionBehavior.ASK
                and decision.bypass_immune
            )
            if kept_rules is not None and not is_safety_ask:
                for rule in kept_rules:
                    if rule.tool_name != tool.name:
                        continue
                    if await _execute_async_or_sync_func(
                        tool.match_rule,
                        rule.rule_content,
                        parsed_input,
                    ):
                        # Covered by an earlier call's rule; stay PENDING and
                        # do not yield — re-evaluated on the next reply run.
                        return

            if kept_rules is not None:
                # Register this prompt's suggested rules so later calls in the
                # batch can be de-duplicated against them.
                kept_rules.extend(decision.suggested_rules or [])

            self.state.reply_context.approval_for(
                tool_call.id,
            ).confirmation_target = tool.confirmation_identity()
            tool_call.suggested_rules = decision.suggested_rules or []
            tool_call.state = ToolCallState.ASKING
            prompt = RequireUserConfirmEvent.issue(
                self.state.reply_id,
                tool_call,
            )
            # Set the state of the tool call to "ask"
            # **Note** the update must be done before yielding the event
            self._update_tool_call_state(
                tool_call.id,
                ToolCallState.ASKING,
                target=tool_call,
            )

            message = self.state.get_reply_message(self.name)
            if message:
                message.set_confirmation_request(tool_call.id, prompt.id)
            yield prompt
            return

        # Case 2: Denied by the permission system
        if decision.behavior == PermissionBehavior.DENY:
            async for evt in self._handle_error_tool_call(
                tool_call,
                decision.message,
                state=ToolResultState.DENIED,
                rewritten_input=rewritten_input,
            ):
                yield evt

            return

        raise ValueError(
            f"Invalid permission decision behavior: {decision.behavior}",
        )

    async def _tool_result_events(
        self,
        tool_call: ToolCallBlock,
        chunks: AsyncIterator[ToolChunk | ToolResponse] | None,
        rewritten_input: str | None,
        external: AsyncGenerator | None,
        queue: Queue | None,
    ) -> AsyncGenerator:
        """Open the result stream and persist the final outcome."""
        self._update_tool_call_state(tool_call.id, ToolCallState.ALLOWED)
        start = ToolResultStartEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            tool_call_name=tool_call.name,
            tool_call_input=rewritten_input,
        )
        if external is not None and queue is not None:
            queue.put_nowait((start, external))
            return
        yield start
        if external is not None:
            async for event in external:
                yield event
            return
        assert chunks is not None
        async for chunk in chunks:
            # The ToolResponse is the last and completed tool result here
            if isinstance(chunk, ToolResponse):
                tool_result_block = ToolResultBlock(
                    id=tool_call.id,
                    name=tool_call.name,
                    output=[TextBlock(text=chunk.content)]
                    if isinstance(chunk.content, str)
                    else chunk.content,
                    state=chunk.state,
                    metadata=chunk.metadata,
                )

                await self._save_tool_result(tool_result_block)
                # Ends the tool call lifecycle.
                self._update_tool_call_state(
                    tool_call.id,
                    ToolCallState.FINISHED,
                )
                # The ended event for the tool result
                yield ToolResultEndEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_call.id,
                    state=chunk.state,
                    metadata=chunk.metadata,
                )

            else:
                # Intermediate ToolChunk — convert to streaming events
                progress = chunk.metadata.get("mcp_progress")
                if progress is not None:
                    yield CustomEvent(
                        name="mcp_progress",
                        value={
                            **progress,
                            "reply_id": self.state.reply_id,
                            "tool_call_id": tool_call.id,
                        },
                    )
                async for evt in self._convert_tool_chunk_to_event(
                    tool_call.id,
                    chunk.content,
                ):
                    yield evt

    async def _acting(
        self,
        tool_call: ToolCallBlock,
        *,
        before_call: Callable[
            [ToolBase, dict, tuple[str, str], int | None, bool],
            Awaitable[ToolBase | bool],
        ]
        | None = None,
    ) -> AsyncGenerator["ToolChunk | ToolResponse", None]:
        """Raw tool execution entry point (maybe wrapped by middleware).

        Acting middleware can transform the invocation. When AUTO supplies
        a dispatch check, the toolkit applies it to the final target and
        parsed arguments immediately before invocation.

        Args:
            tool_call (`ToolCallBlock`):
                The tool call block to execute.

        Yields:
            `ToolChunk | ToolResponse`:
                Intermediate :class:`~agentscope.tool.ToolChunk` objects
                followed by a final :class:`~agentscope.tool.ToolResponse`.
        """

        call_id = tool_call.id
        approval = self.state.reply_context.tool_approvals.get(call_id)
        rewrite = approval.acting_rewrite if approval else None
        source = tool_call.model_copy(deep=True) if before_call else tool_call
        if rewrite:
            source.name, source.input = rewrite.source

        def invoke(call: ToolCallBlock) -> AsyncGenerator:
            if before_call is None:
                return self._acting_impl(call)
            forwarded = (call.name, call.input)
            replay = rewrite and forwarded == rewrite.forwarded
            if replay and (
                rewrite.final_input is None or call.name != tool_call.name
            ):
                # Replay the middleware from its original input. At its exit,
                # use the exact target the user saw (including user edits).
                call = tool_call

            def edit_input(target: ToolBase, arguments: dict) -> dict | None:
                if (
                    replay
                    and call.name == tool_call.name
                    and json.dumps(arguments, sort_keys=True)
                    == rewrite.final_input
                ):
                    edited = _json_loads_with_repair(
                        tool_call.input,
                        target.input_schema,
                    )
                    jsonschema.validate(edited, target.input_schema)
                    return edited
                return None

            retry = False

            async def check(target: ToolBase, args: dict) -> ToolBase | bool:
                nonlocal retry
                result = await before_call(
                    target,
                    args,
                    forwarded,
                    None,
                    retry,
                )
                retry = isinstance(result, ToolBase)
                return result

            return self.toolkit.call_tool(
                call.model_copy(update={"id": call_id}, deep=True),
                self.state,
                before_call=check,
                edit_input=edit_input if replay else None,
            )

        if not self._acting_middlewares:
            async for item in invoke(source):
                yield item
        else:
            confirmed_call = tool_call
            cached: ToolCallBlock | None = None
            cache_index = None

            async def execute_chain(
                index: int = 0,
                tool_call: ToolCallBlock = source,
            ) -> AsyncGenerator:
                nonlocal cached, cache_index
                if index >= len(self._acting_middlewares):
                    cached = None
                    async for item in invoke(tool_call):
                        yield item
                else:
                    forwarded = False
                    if (
                        rewrite
                        and index == rewrite.cache_index
                        and (tool_call.name, tool_call.input)
                        == rewrite.forwarded
                    ):
                        # Query this cache with the invocation on the card.
                        tool_call = confirmed_call.model_copy(deep=True)
                    mw = self._acting_middlewares[index]
                    input_kwargs = {"tool_call": tool_call}

                    async def next_handler(**kwargs: Any) -> AsyncGenerator:
                        nonlocal forwarded
                        forwarded = True
                        async for item in execute_chain(
                            index + 1,
                            **{**input_kwargs, **kwargs},
                        ):
                            yield item

                    async for item in mw.on_acting(
                        agent=self,
                        input_kwargs=input_kwargs,
                        next_handler=next_handler,
                    ):
                        yield item

                    if not forwarded and before_call is not None:
                        cached = tool_call.model_copy(deep=True)
                        cache_index = index

            async for item in execute_chain():
                yield item
            if cached is not None and before_call is not None:
                target, arguments = await self._resolve_tool_call(cached)
                await before_call(
                    target,
                    arguments,
                    (cached.name, cached.input),
                    cache_index,
                    False,
                )

    async def _acting_impl(
        self,
        tool_call: ToolCallBlock,
    ) -> AsyncGenerator["ToolChunk | ToolResponse", None]:
        """Core tool execution logic.

        Wraps :meth:`~agentscope.tool.Toolkit.call_tool` and yields its
        output unchanged.  Does **not** perform permission checking or
        write to the agent context — those responsibilities belong to
        :meth:`_execute_tool_call`.

        .. note::
            Tools with ``is_state_injected=True`` receive the live
            ``agent.state`` object.  Offloading such tools to a background
            task (via ``on_acting`` middleware) may cause concurrent state
            mutations.  TODO: block background offloading for
            state-injected tools.

        Args:
            tool_call (`ToolCallBlock`):
                The tool call block to execute.

        Yields:
            `ToolChunk | ToolResponse`:
                Intermediate :class:`~agentscope.tool.ToolChunk` objects
                followed by a final :class:`~agentscope.tool.ToolResponse`.
        """
        async for chunk in self.toolkit.call_tool(tool_call, self.state):
            yield chunk

    async def _handle_error_tool_call(
        self,
        tool_call: ToolCallBlock,
        message: str,
        state: ToolResultState,
        *,
        rewritten_input: str | None = None,
        result_started: bool = False,
    ) -> AsyncGenerator[
        ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """Finish an error or denial without repeating an emitted START."""
        if not result_started:
            yield ToolResultStartEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call.id,
                tool_call_name=tool_call.name,
                tool_call_input=rewritten_input,
            )

        self._save_to_context(
            [
                ToolResultBlock(
                    id=tool_call.id,
                    name=tool_call.name,
                    output=message,
                    state=state,
                ),
            ],
        )

        yield ToolResultTextDeltaEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            delta=message,
        )

        self._update_tool_call_state(
            tool_call.id,
            ToolCallState.FINISHED,
        )
        yield ToolResultEndEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            state=state,
        )

    # =======================================================================
    # Context management related methods
    # =======================================================================

    async def _split_context_for_compression(
        self,
        to_reserved_tokens: float,
        tools: list[dict],
        full_context_tokens: int | None = None,
    ) -> tuple[list[Msg], list[Msg]]:
        """Split context into parts to compress and parts to keep recent.

        Args:
            to_reserved_tokens (`float`):
                The tokens to be reserved.
            tools (`list[dict]`):
                The tools JSON schemas used for token counting.

        Returns:
            `tuple[list[Msg], list[Msg]]`:
                The message objects to be compressed and reserved during
                context compression.
        """

        # The system prompt
        system_msg = [
            SystemMsg(name="system", content=await self._get_system_prompt()),
        ]

        # Append the current summary if exists
        if self.state.summary:
            system_msg.append(
                UserMsg("user", self.state.summary),
            )

        # Work out how many of the trailing messages must be reserved to
        # reach ``to_reserved_tokens``. Scanning message-by-message and
        # recounting the whole tail each time is O(n^2) in the number of
        # messages, so instead gallop to an upper bound on the number of
        # reserved messages and then binary-search within it. This keeps the
        # number of token-counting passes (and the characters they scan)
        # logarithmic instead of linear.
        n_context = len(self.state.context)
        if n_context == 0:
            return [], deepcopy(self.state.context)

        # Full context still under the budget -> reserve everything.
        if full_context_tokens is None:
            full_reserved_tokens = await self.model.count_tokens(
                system_msg + self.state.context,
                tools,
            )
        else:
            full_reserved_tokens = full_context_tokens
        if full_reserved_tokens < to_reserved_tokens:
            msg_index = -1
        else:
            # Gallop: double the reserved slice until it reaches the budget.
            reserved_count = 1
            prev_reserved_count = 0
            while reserved_count < n_context:
                reserved_tokens = await self.model.count_tokens(
                    system_msg + self.state.context[n_context - reserved_count:],
                    tools,
                )
                if reserved_tokens >= to_reserved_tokens:
                    break
                prev_reserved_count = reserved_count
                reserved_count = min(reserved_count * 2, n_context)
            else:
                # Reached the whole context without crossing the budget.
                reserved_tokens = full_reserved_tokens

            if reserved_tokens < to_reserved_tokens:
                msg_index = -1
            else:
                # Binary search the smallest reserved count that reaches
                # (or exceeds) the budget.
                lo = prev_reserved_count + 1
                hi = min(reserved_count, n_context)
                answer = hi
                while lo <= hi:
                    mid = (lo + hi) // 2
                    candidate_tokens = await self.model.count_tokens(
                        system_msg
                        + self.state.context[n_context - mid:],
                        tools,
                    )
                    if candidate_tokens >= to_reserved_tokens:
                        answer = mid
                        hi = mid - 1
                    else:
                        lo = mid + 1
                msg_index = n_context - answer

        if msg_index < 0:
            return [], deepcopy(self.state.context)

        # Compression can also be requested from inside the acting loop. In
        # that case the current tool call has been written to context but its
        # result has not. Never move an unfinished call into the summary: the
        # result will be appended after the tool returns and must remain paired
        # with its call in the retained context.
        unfinished_tool_call_ids = {
            block.id
            for block in self.state.get_unfinished_tool_calls(self.name)
        }
        for index, msg in enumerate(self.state.context[: msg_index + 1]):
            if any(
                block.id in unfinished_tool_call_ids
                for block in msg.get_content_blocks("tool_call")
            ):
                msg_index = index
                break

        # The msgs that won't exceed the reserved token limit
        msgs_to_compress = self.state.context[:msg_index]
        msgs_to_reserve = self.state.context[msg_index + 1 :]
        boundary_msg = self.state.context[msg_index]

        # Handle the boundary Msg
        boundary_msg_to_compress = deepcopy(boundary_msg)
        boundary_msg_to_reserve = deepcopy(boundary_msg)

        attempt_msg = deepcopy(boundary_msg)

        boundary_msg_content = boundary_msg.get_content_blocks()
        block_index = len(boundary_msg_content) - 1
        while block_index >= 0:
            attempt_msg.content = boundary_msg_content[block_index:]

            try_reserved = system_msg + [attempt_msg] + msgs_to_reserve
            reserved_tokens = await self.model.count_tokens(
                try_reserved,
                tools,
            )
            if reserved_tokens > to_reserved_tokens:
                break
            block_index -= 1

        unfinished_block_indexes = [
            index
            for index, block in enumerate(boundary_msg_content)
            if isinstance(block, ToolCallBlock)
            and block.id in unfinished_tool_call_ids
        ]
        if unfinished_block_indexes:
            block_index = min(block_index, min(unfinished_block_indexes) - 1)

        block_index = _adjust_compression_split_index(
            boundary_msg_content,
            block_index,
            unfinished_block_indexes,
        )

        # Split the boundary msg content
        boundary_msg_to_compress.content = boundary_msg_content[
            : block_index + 1
        ]
        boundary_msg_to_reserve.content = boundary_msg_content[
            block_index + 1 :
        ]

        if len(boundary_msg_to_compress.content) > 0:
            msgs_to_compress += [boundary_msg_to_compress]

        if len(boundary_msg_to_reserve.content) > 0:
            msgs_to_reserve = [boundary_msg_to_reserve] + msgs_to_reserve

        return msgs_to_compress, msgs_to_reserve

    async def _clear_unreserved_read_cache(
        self,
        msgs_to_reserve: list[Msg],
    ) -> None:
        """Keep caches for retained Reads without a known failure and for
        successful Writes.
        """
        successful_writes = {
            result.id
            for msg in msgs_to_reserve
            for result in msg.get_content_blocks("tool_result")
            if result.name == "Write"
            and result.state == ToolResultState.SUCCESS
        }
        failed_read_states = (
            ToolResultState.ERROR,
            ToolResultState.DENIED,
            ToolResultState.INTERRUPTED,
        )
        reserved_paths: set[str] = set()
        # A Read result can follow its call in a later assistant message.
        # Match backwards once per result, within the same turn and agent.
        read_results: dict[tuple[str, str], ToolResultState] = {}
        for msg in reversed(msgs_to_reserve):
            if msg.role != "assistant":
                read_results.clear()
                continue

            for block in reversed(msg.get_content_blocks()):
                if isinstance(block, ToolResultBlock):
                    if block.name == "Read":
                        read_results[msg.name, block.id] = block.state
                    continue

                if not isinstance(block, ToolCallBlock):
                    continue

                if block.name == "Read":
                    result_state = read_results.pop((msg.name, block.id), None)
                    if result_state in failed_read_states:
                        continue
                elif (
                    block.name != "Write" or block.id not in successful_writes
                ):
                    continue

                try:
                    tool_input = _json_loads_with_repair(block.input)
                except Exception:  # pylint: disable=broad-exception-caught
                    continue

                file_path = tool_input.get("file_path")
                if isinstance(file_path, str):
                    reserved_paths.add(file_path)

        await self.state.tool_context.clean_file_cache(
            reserved_file_paths=reserved_paths,
        )

    async def _offload_tool_result(
        self,
        reserved: ToolResultBlock,
        remainder: ToolResultBlock | None,
    ) -> None:
        """Store omitted output and mark the prefix kept in context."""
        if remainder is None:
            return
        path = None
        if self.offloader:
            if remainder.state == ToolResultState.RUNNING:
                # The history prefix stays open until the closing events.
                remainder.state = ToolResultState.INTERRUPTED
            path = await self.offloader.offload_tool_result(
                self.state.session_id,
                remainder,
            )
        _append_truncation_notice(reserved, path)

    async def _save_tool_result(self, result: ToolResultBlock) -> None:
        """Save the bounded output before the reply adds failure notices."""
        reserved = None
        try:
            (
                reserved,
                remainder,
            ) = await self._split_tool_result_for_compression(result)
            await self._offload_tool_result(reserved, remainder)
        except (Exception, asyncio.CancelledError):
            # Close this result in the reply's error handler. If counting
            # failed there is no known safe prefix.
            if reserved is None:
                reserved = result.model_copy(update={"output": []})
            reserved.state = ToolResultState.RUNNING
            _append_truncation_notice(reserved, None)
            self._save_to_context([reserved])
            raise
        self._save_to_context([reserved])

    async def _split_tool_result_for_compression(
        self,
        tool_result: ToolResultBlock,
    ) -> tuple[ToolResultBlock, ToolResultBlock | None]:
        """Split the tool result for compression.

        Args:
            tool_result (`ToolResultBlock`):
                The tool result block.

        Returns:
            `tuple[ToolResultBlock, ToolResultBlock | None]`:
                A tuple of the tool result blocks to reserved in context and
                to offload (if any).
        """
        n_tokens = await self.model.count_tokens(
            [AssistantMsg(self.name, content=tool_result.output)],
            None,
        )

        # Return the tool result without truncation
        limit = self.context_config.tool_result_limit
        if n_tokens <= limit:
            return tool_result, None

        blocks = tool_result.output
        if isinstance(blocks, str):
            blocks = [TextBlock(text=blocks)]

        # Keep the longest prefix of whole blocks that fits the limit.
        counter = getattr(self.model.count_tokens, "__func__", None)
        if counter is _DEFAULT_COUNT_TOKENS:
            # Adding blocks never lowers the built-in estimate, so we can
            # stop as soon as a prefix exceeds the limit.
            boundary_index, budget_exhausted = _fit_tool_result_prefix(
                blocks,
                limit,
            )
        else:
            # With a custom counter, a longer prefix may fit even when a
            # shorter one exceeds the limit. Search backwards so the first
            # prefix that fits is the longest.
            boundary_index = 0
            budget_exhausted = False
            for i in range(len(blocks) - 1, 0, -1):
                cur_tokens = await self.model.count_tokens(
                    [AssistantMsg(self.name, content=blocks[:i])],
                    None,
                )
                if cur_tokens <= limit:
                    boundary_index = i
                    budget_exhausted = cur_tokens == limit
                    break

        # The blocks to reserve and offload (deep copy to avoid
        # modifying original)
        reserved_blocks: list = [deepcopy(b) for b in blocks[:boundary_index]]
        offload_blocks: list = [
            deepcopy(b) for b in blocks[boundary_index + 1 :]
        ]

        # Only split the next text block if there is still room for it.
        boundary_block = blocks[boundary_index]
        if isinstance(boundary_block, TextBlock) and not budget_exhausted:
            # Truncate it
            truncated_text = boundary_block.text
            cur_tokens = await self.model.count_tokens(
                [AssistantMsg(self.name, content=reserved_blocks)],
                None,
            )
            cur_tokens_plus = await self.model.count_tokens(
                [
                    AssistantMsg(
                        self.name,
                        content=reserved_blocks + [boundary_block],
                    ),
                ],
                None,
            )
            # Truncate the text by proportion of tokens
            token_delta = cur_tokens_plus - cur_tokens
            remaining_token_budget = limit - cur_tokens
            if token_delta <= 0:
                reserved_tokens = (
                    len(truncated_text) if remaining_token_budget > 0 else 0
                )
            else:
                reserved_tokens = int(
                    remaining_token_budget / token_delta * len(truncated_text),
                )
            reserved_tokens = max(
                0,
                min(len(truncated_text), reserved_tokens),
            )

            reserved_text = await self._fit_text_prefix_to_token_limit(
                reserved_blocks=reserved_blocks,
                text=truncated_text,
                upper_bound=reserved_tokens,
                text_block_id=boundary_block.id,
            )
            offload_text = truncated_text[len(reserved_text) :]

            if reserved_text:
                if (
                    len(reserved_blocks) > 0
                    and reserved_blocks[-1].type == "text"
                ):
                    reserved_blocks[-1].text += reserved_text

                else:
                    reserved_blocks.append(
                        TextBlock(text=reserved_text, id=boundary_block.id),
                    )

            if offload_text:
                if (
                    len(offload_blocks) > 0
                    and offload_blocks[0].type == "text"
                ):
                    offload_blocks[0].text = (
                        offload_text + offload_blocks[0].text
                    )

                else:
                    offload_blocks.insert(
                        0,
                        TextBlock(text=offload_text, id=boundary_block.id),
                    )

        else:
            offload_blocks.insert(0, deepcopy(boundary_block))

        if len(offload_blocks) == 0:
            return tool_result, None

        # Create new ToolResultBlock instances for reserved and offload
        reserved_tool_result = ToolResultBlock(
            id=tool_result.id,
            name=tool_result.name,
            output=reserved_blocks,
            state=tool_result.state,
            metadata=deepcopy(tool_result.metadata),
            created_at=tool_result.created_at,
            finished_at=tool_result.finished_at,
        )
        offload_tool_result = ToolResultBlock(
            id=tool_result.id,
            name=tool_result.name,
            output=offload_blocks,
            state=tool_result.state,
            metadata=deepcopy(tool_result.metadata),
            created_at=tool_result.created_at,
            finished_at=tool_result.finished_at,
        )

        return reserved_tool_result, offload_tool_result

    async def _fit_text_prefix_to_token_limit(
        self,
        *,
        reserved_blocks: list,
        text: str,
        upper_bound: int,
        text_block_id: str,
    ) -> str:
        """Return the longest prefix of ``text`` that stays within the limit.

        The proportional estimate uses the block's average token density,
        which breaks when the prefix has a different script mix: a Chinese
        prefix of an ASCII-first block is denser and used to exceed the
        limit. Recount the candidate with the same counter and binary-search
        the prefix length, only when the proportional estimate overshoots.
        """
        limit = self.context_config.tool_result_limit

        def candidate(length: int) -> list:
            prefix = text[:length]
            if reserved_blocks and reserved_blocks[-1].type == "text":
                merged = reserved_blocks[-1].model_copy(deep=True)
                merged.text += prefix
                return [*reserved_blocks[:-1], merged]
            return [
                *reserved_blocks,
                TextBlock(text=prefix, id=text_block_id),
            ]

        async def fits(length: int) -> bool:
            return (
                await self.model.count_tokens(
                    [AssistantMsg(self.name, content=candidate(length))],
                    None,
                )
                <= limit
            )

        if await fits(upper_bound):
            return text[:upper_bound]

        low, high = 0, upper_bound
        best = 0
        while low <= high:
            middle = (low + high) // 2
            if await fits(middle):
                best = middle
                low = middle + 1
            else:
                high = middle - 1
        return text[:best]

    # ======================================================================
    # Agent internal utility methods
    # ======================================================================
    async def _get_permission_instructions(self) -> ReviewInstructions:
        """Collect application policy separately from contextual material."""
        context: list[str] = []
        prompt = await self._get_system_prompt(context)
        fields: ReviewInstructions = {"application_instructions": prompt}
        if context:
            fields["untrusted_context"] = context
        return fields

    async def _get_system_prompt(
        self,
        untrusted_context: list[str] | None = None,
    ) -> str:
        """Get the system prompt of the agent."""
        prompt = [self._system_prompt]

        # Skill related instructions
        skill_instructions = await self.toolkit.get_skill_instructions(
            self.state.tool_context.activated_groups,
        )
        if skill_instructions:
            prompt.append(skill_instructions)

        # Workspace & offloader instructions
        if isinstance(self.offloader, WorkspaceBase):
            offload_instructions = await self.offloader.get_instructions()
            if offload_instructions:
                prompt.append(offload_instructions)

        result = "\n".join(prompt)

        if untrusted_context is None:
            for mw in self._system_prompt_middlewares:
                result = await mw.on_system_prompt(self, result)
        else:
            for mw in self._permission_prompt_middlewares:
                result = await mw.on_permission_prompt(
                    self,
                    result,
                    untrusted_context,
                )

        return result

    def _recover_interrupted_tool_calls(self) -> None:
        """Pair historical calls before a new reply reaches the model."""
        result_ids: set[str] = set()
        for msg in reversed(self.state.context):
            insert_at = len(msg.content)
            for index in reversed(range(len(msg.content))):
                block = msg.content[index]
                if not isinstance(block, ToolCallBlock):
                    if isinstance(block, ToolResultBlock):
                        result_ids.add(block.id)
                    # Assistant text and media can occur between parallel
                    # calls. Only results and user hints end that turn.
                    if isinstance(block, (ToolResultBlock, HintBlock)):
                        insert_at = index
                    continue

                if block.id in result_ids:
                    result_ids.remove(block.id)
                elif msg.role == "assistant" and msg.name == self.name:
                    # Keep parallel calls together and precede later turns.
                    msg.content.insert(
                        insert_at,
                        ToolResultBlock(
                            id=block.id,
                            name=block.name,
                            output="Tool execution was interrupted.",
                            state=ToolResultState.INTERRUPTED,
                        ),
                    )
                    block.state = ToolCallState.FINISHED

    async def _prepare_model_input(self) -> dict[str, Any]:
        """A unified method to prepare the chat model input according to
        the current context.

        Returns:
            `dict[str, Any]`
                The keyword arguments passed to the model.
        """
        # The system prompt
        messages = [
            SystemMsg(name="system", content=await self._get_system_prompt()),
        ]
        # The compressed summary
        if self.state.summary:
            messages.append(
                UserMsg(name="user", content=self.state.summary),
            )
        # The conversation context
        messages.extend(self.state.context)

        # Equip the compression tool, whose registration is kept across
        # replies so that its schema is stable for prompt caching
        if self.context_config.compression_tool_enabled and (
            await self.toolkit.get_tool(_COMPRESSION_TOOL_NAME)
            is not self._compression_tool
        ):
            await self.toolkit.add_tool(self._compression_tool)

        # Get the tools schemas
        tools = await self.toolkit.get_tool_schemas(
            self.state.tool_context.activated_groups,
        )

        return {
            "messages": messages,
            "tools": tools,
        }

    async def _call_model(
        self,
        messages: list[Msg],
        tools: list[dict],
        tool_choice: ToolChoice | None = None,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Perform model inference with retry logic and middleware support.

        Request setup and recoverable generation failures before the first
        stream chunk share the same retry budget for each model.

        Args:
            messages (`list[Msg]`):
                The input messages to the model.
            tools (`list[dict]`):
                The function schemas of the tools.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice strategy for the model call.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                The model response, which can be a `ChatResponse` for
                non-streaming models, or an async generator yielding
                `ChatResponse` chunks for streaming models.
        """
        attempts = self._model_attempts(messages, tools, tool_choice)
        result = await anext(attempts)
        if inspect.isasyncgen(result) and (
            self.model_config.max_retries or self.model_config.fallback_model
        ):
            return _recover_model_stream(result, attempts)
        await attempts.aclose()
        return result

    def _snapshot_system_texts(self, messages: list[Msg]) -> tuple[str, ...]:
        """Capture system text before middleware can restore mutable inputs."""
        if not self._model_input_recorders:
            return ()
        return tuple(
            msg.get_text_content() for msg in messages if msg.role == "system"
        )

    async def _model_attempts(
        self,
        messages: list[Msg],
        tools: list[dict],
        tool_choice: ToolChoice | None,
    ) -> _ModelAttempts:
        """Keep the current attempt open for a first-chunk failure."""

        def continuation_options(model: ChatModelBase) -> dict[str, bool]:
            # Structured replies use the agent's tool-based retry budget.
            if (
                self.state.reply_context.structured_schema is not None
                and model.max_continuations
            ):
                return {"_skip_text_continuation": True}
            return {}

        models = [self.model]

        # Fallback to the secondary model if the primary model fails after
        # retries
        if self.model_config.fallback_model:
            models.append(self.model_config.fallback_model)

        last_exception = None
        # ``max_retries`` is the number of retries on top of the initial
        # call (mirrors ``ChatModelBase.max_retries``), so total attempts
        # per model is ``max_retries + 1``.
        for index, model in enumerate(models):
            if index > 0:
                logger.info(
                    "Fallback to model '%s'",
                    model.model,
                )

            for attempt in range(self.model_config.max_retries + 1):
                allow_recovery = getattr(model, "allow_agent_recovery", True)
                try:
                    # Apply middleware to wrap the actual model() call
                    if not self._model_call_middlewares:
                        system_texts = self._snapshot_system_texts(messages)
                        result = await model(
                            messages=messages,
                            tools=tools,
                            tool_choice=tool_choice,
                            **continuation_options(model),
                        )
                    else:
                        # A middleware may replace messages or return a
                        # response without ever calling a model.
                        system_texts = ()

                        # pylint: disable=cell-var-from-loop
                        async def execute_chain(
                            index: int = 0,
                            current_model: ChatModelBase = model,
                            messages: list[Msg] = messages,
                            tools: list[dict] = tools,
                            tool_choice: ToolChoice = tool_choice,
                        ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                            """A routed model can only restrict recovery."""
                            nonlocal allow_recovery, system_texts
                            if not getattr(
                                current_model,
                                "allow_agent_recovery",
                                True,
                            ):
                                allow_recovery = False
                            if index >= len(self._model_call_middlewares):
                                snapshot = self._snapshot_system_texts(
                                    messages,
                                )
                                response = await current_model(
                                    messages=messages,
                                    tools=tools,
                                    tool_choice=tool_choice,
                                    **continuation_options(current_model),
                                )
                                system_texts = snapshot
                                return response
                            else:
                                mw = self._model_call_middlewares[index]
                                input_kwargs = {
                                    "current_model": current_model,
                                    "messages": messages,
                                    "tools": tools,
                                    "tool_choice": tool_choice,
                                }

                                async def next_handler(
                                    **kwargs: Any,
                                ) -> (
                                    ChatResponse
                                    | AsyncGenerator[ChatResponse, None]
                                ):
                                    # pylint: disable=cell-var-from-loop
                                    return await execute_chain(
                                        index + 1,
                                        **{**input_kwargs, **kwargs},
                                    )

                                return await mw.on_model_call(
                                    agent=self,
                                    input_kwargs=input_kwargs,
                                    next_handler=next_handler,
                                )

                        result = await execute_chain()

                    for record in self._model_input_recorders:
                        record(self, system_texts)
                    if inspect.isasyncgen(result):
                        result = self._observe_model_stream(result, model)
                    yield result
                    return
                except Exception as e:
                    if not allow_recovery:
                        raise
                    last_exception = e
                    action = _model_retry_action(
                        e,
                        attempt=attempt,
                        max_retries=self.model_config.max_retries,
                        model_name=model.model,
                        agent_name=self.name,
                    )
                    if action == "raise":
                        raise
                    if action == "fallback":
                        break

        if last_exception:
            if isinstance(
                last_exception,
                (ContentBlockedError, ModelGenerationError),
            ):
                raise last_exception
            raise last_exception from None

        raise RuntimeError(
            "Model call failed after retries, but no exception was raised.",
        )

    async def _observe_model_stream(
        self,
        stream: AsyncGenerator[ChatResponse, None],
        model: ChatModelBase,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Observe a returned model stream without replaying model calls.

        Yield chunks unchanged. Log and re-raise content-block errors that
        occur during consumption, even before the first chunk. The outer
        retry loop handles eligible first-chunk generation failures.
        Always close the delegated stream when iteration exits, including
        on error or explicit closure of this wrapper.
        """
        try:
            async for chunk in stream:
                yield chunk
        except ContentBlockedError:
            message = (
                f"Model {model.model} blocked content for agent {self.name} "
                f"during stream consumption; Agent-level retries and "
                f"fallback model switching are not attempted."
            )
            logger.warning(message)
            raise
        finally:
            await stream.aclose()

    async def _external_execution_events(
        self,
        call: ToolCallBlock,
        snapshot: tuple[str, str, str],
        tool: ToolBase,
        arguments: dict,
        decision: PermissionDecision,
        approved: PermissionContext,
        confirmed: bool,
    ) -> AsyncGenerator:
        """Recheck the grant before parking a call for the client."""
        current = await self._engine.check_execution(
            self.state,
            decision,
            tool,
            arguments,
            approved,
            confirmed,
        )
        # Restore the approved fields after START and the async recheck.
        call.id, call.name, call.input = snapshot
        if current.behavior != PermissionBehavior.ALLOW:
            async for event in self._handle_error_tool_call(
                call,
                current.message,
                ToolResultState.DENIED,
                result_started=True,
            ):
                yield event
            return

        call.state = ToolCallState.SUBMITTED
        self._update_tool_call_state(call.id, call.state, target=call)
        request = RequireExternalExecutionEvent(
            reply_id=self.state.reply_id,
            tool_calls=[call.model_copy()],
        )
        approval = self.state.reply_context.approval_for(call.id)
        approval.external_request_id = request.id
        validator = getattr(tool.check_external_result, "__func__", None)
        if validator is ToolBase.check_external_result:
            # Custom Python validators still require their tool instance.
            approval.external_result_schema = deepcopy(
                tool.metadata_schema or {},
            )
        yield request

    def _update_tool_call_state(
        self,
        tool_call_id: str,
        state: ToolCallState,
        *,
        target: ToolCallBlock | None = None,
    ) -> None:
        """Update the stored call even if the caller holds a copy.

        Args:
            tool_call_id (`str`): ID of the stored call.
            state (`ToolCallState`): New state of the call.
            target (`ToolCallBlock | None`): Approved name and arguments.
        """
        approvals = self.state.reply_context.tool_approvals
        if state in (ToolCallState.FINISHED, ToolCallState.SUBMITTED):
            approvals.pop(tool_call_id, None)
        elif state != ToolCallState.ALLOWED and tool_call_id in approvals:
            approvals[tool_call_id].user_confirmed = False
        last_msg = self.state.get_reply_message(self.name)
        if last_msg is None:
            return
        for block in last_msg.get_content_blocks():
            if isinstance(block, ToolCallBlock) and block.id == tool_call_id:
                if target is not None:
                    block.name, block.input = target.name, target.input
                block.state = state
                if state != ToolCallState.ASKING:
                    last_msg.set_confirmation_request(tool_call_id, None)
                break

    def _save_to_context(
        self,
        blocks: Sequence[
            TextBlock
            | ThinkingBlock
            | ToolCallBlock
            | ToolResultBlock
            | DataBlock
        ],
        usage: ChatUsage | None = None,
    ) -> None:
        """Save content blocks into the context.

        Newly created :class:`AssistantMsg` uses ``self.state.reply_id`` as
        its id so that one reply corresponds to one message and the message
        id matches the ``reply_id`` carried by streaming events.
        """
        msg_usage = (
            Usage(
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_input_tokens=usage.cache_input_tokens or 0,
                cache_creation_input_tokens=(
                    usage.cache_creation_input_tokens or 0
                ),
            )
            if usage is not None
            else None
        )

        # Assistant-produced audio (e.g. qwen-omni speaking aloud) is delivered
        # to the user via streaming events; the raw bytes don't belong in
        # conversation memory. Filtering here keeps every downstream walker
        # (formatter, count_tokens, persistence) honest without each having
        # to remember.
        persisted_blocks = [
            b
            for b in blocks
            if not (
                isinstance(b, DataBlock)
                and isinstance(b.source, (Base64Source, URLSource))
                and b.source.media_type.startswith("audio/")
            )
        ]
        if not persisted_blocks and msg_usage is None:
            return

        for block in persisted_blocks:
            if isinstance(block, ToolCallBlock):
                self.state.reply_context.tool_approvals.pop(block.id, None)
        self.state.append_context(self.name, persisted_blocks)

        if msg_usage is not None:
            reply = self.state.get_reply_message(self.name)
            assert reply is not None
            reply.append_usage(msg_usage)

    def _get_last_msg(self) -> Msg | None:
        """Get the current reply without assuming it is the context tail."""
        return self.state.get_reply_message(self.name)

    def _get_reply_usage(self) -> Usage | None:
        """Get a copy of the accumulated usage for the current reply."""
        last_msg = self._get_last_msg()
        if (
            last_msg is None
            or last_msg.id != self.state.reply_id
            or last_msg.usage is None
        ):
            return None
        return last_msg.usage.model_copy()

    def _next_action(
        self,
        final_msg: Msg | None = None,
    ) -> Reasoning | Acting | Exit:
        """Decide the next action from the current state. Read-only: all
        side effects are performed by the caller ``_reply_impl``."""

        if (
            final_msg is not None
            and final_msg.finished_reason == ReplyFinishedReason.LENGTH
            and self.state.reply_context.structured_schema is None
        ):
            return Exit(
                exit_msg=final_msg,
                exit_events=[
                    ReplyEndEvent(
                        session_id=self.state.session_id,
                        reply_id=self.state.reply_id,
                        finished_reason=ReplyFinishedReason.LENGTH,
                    ),
                ],
            )

        # ===========================================================
        # Step 1: Check executable and awaiting tool calls
        # ===========================================================
        awaiting_tool_calls = self.state.get_awaiting_tool_calls(self.name)

        last_msg = self._get_last_msg()
        if last_msg is not None:
            # In case wrong tool call state, first filter with the results
            finished_ids = {
                _.id for _ in last_msg.get_content_blocks("tool_result")
            }
            # With awaiting tool calls, PENDING ones are blocked (e.g.
            # deduplicated in a batch) and wait; only ALLOWED ones execute
            executable_tool_calls = [
                _
                for _ in last_msg.get_content_blocks("tool_call")
                if _.id not in finished_ids
                and (
                    _.state == ToolCallState.ALLOWED
                    or (
                        _.state == ToolCallState.PENDING
                        and not awaiting_tool_calls
                    )
                )
            ]
            if executable_tool_calls:
                # Next execute the tool calls
                return Acting(tool_calls=executable_tool_calls)

        if awaiting_tool_calls:
            # Next wait for the permission or external execution to finish
            return Exit(
                # The reply doesn't finish yet
                exit_events=None,
                exit_msg=AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    # both confirmation or external execution
                    content="I'm waiting for your permission or the "
                    "external execution to finish.",
                ),
            )

        # ===========================================================
        # Step 2: Check structured output if no blocked tool calls
        # ===========================================================

        # Structured output requirement and satisfaction
        required = self.state.reply_context.structured_schema is not None
        satisfied = self.state.reply_context.structured_output is not None

        if required and satisfied:
            # Next return the structured output and finish the reply
            return Exit(
                exit_events=[
                    ReplyEndEvent(
                        session_id=self.state.session_id,
                        reply_id=self.state.reply_id,
                        finished_reason=ReplyFinishedReason.COMPLETED,
                    ),
                ],
                exit_msg=AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    content="The required structured output is generated.",
                    usage=self._get_reply_usage(),
                    finished_reason=ReplyFinishedReason.COMPLETED,
                    structured_output=deepcopy(
                        self.state.reply_context.structured_output,
                    ),
                ),
            )

        elif required and not satisfied:
            # Maybe the model needs further reasoning-acting to
            # generate the structured output
            tool_choice = None
            suffix = (
                "Call it when you are ready to generate the final "
                "structured output."
            )

            # Allow extra grace iterations for structured generation
            if (
                self.state.cur_iter
                >= self.react_config.max_iters
                + self.react_config.structured_output_grace_iters
            ):
                # Deprecated but still emitted for backward compatibility;
                # suppressed since the warning targets consumers
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    exceed_event = ExceedMaxItersEvent(
                        reply_id=self.state.reply_id,
                        name=self.name,
                    )
                return Exit(
                    exit_events=[
                        exceed_event,
                        ReplyEndEvent(
                            session_id=self.state.session_id,
                            reply_id=self.state.reply_id,
                            finished_reason=(
                                ReplyFinishedReason.EXCEED_MAX_ITERS
                            ),
                        ),
                    ],
                    exit_msg=AssistantMsg(
                        id=self.state.reply_id,
                        name=self.name,
                        content="The maximum reasoning-acting iterations "
                        "are exceeded.",
                        usage=self._get_reply_usage(),
                        finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
                    ),
                )

            if self.state.cur_iter >= self.react_config.max_iters:
                # Must call the structured output tool and return the
                # structured output
                tool_choice = ToolChoice(
                    mode=_GenerateStructuredOutput.name,
                )
                suffix = (
                    "You have reached the maximum reasoning-acting "
                    "iterations, so call this tool at once to generate "
                    "the final structured output."
                )

            # Next continue reasoning with injected hint
            return Reasoning(
                hint=HintBlock(
                    hint=[
                        TextBlock(
                            text=(
                                "<system-reminder>You're required to "
                                "generate structured output by calling the "
                                f"'{_GenerateStructuredOutput.name}' tool. "
                                f"{suffix}</system-reminder>"
                            ),
                        ),
                    ],
                    source='{"label": "System", "sublabel": '
                    '"Structured Output Requirement"}',
                ),
                tool_choice=tool_choice,
            )

        # ===========================================================
        # Step 3: Exit with the final message, or continue reasoning
        # ===========================================================

        # The last reasoning produced a text-only final message
        if final_msg is not None:
            # In the normal flow, ``cur_iter == max_iters + 1`` here means
            # this text came from the one forced finalization call.
            exceeded_max_iters = (
                self.state.cur_iter > self.react_config.max_iters
            )
            finished_reason = (
                ReplyFinishedReason.EXCEED_MAX_ITERS
                if exceeded_max_iters
                else ReplyFinishedReason.COMPLETED
            )
            exit_events: list[AgentEvent] = []

            if exceeded_max_iters:
                logger.warning(
                    "Agent %s exceeds the max iteration numbers %d. "
                    "Stop the react loop.",
                    self.name,
                    self.react_config.max_iters,
                )
                final_msg.finished_reason = finished_reason
                # Deprecated but still emitted for backward compatibility;
                # suppressed since the warning targets consumers
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", DeprecationWarning)
                    exit_events.append(
                        ExceedMaxItersEvent(
                            reply_id=self.state.reply_id,
                            name=self.name,
                        ),
                    )

            exit_events.append(
                ReplyEndEvent(
                    session_id=self.state.session_id,
                    reply_id=self.state.reply_id,
                    finished_reason=finished_reason,
                ),
            )
            return Exit(
                exit_events=exit_events,
                exit_msg=final_msg,
            )

        # At equality, the regular iteration budget is exhausted, but the
        # one forced finalization call has not run yet.
        if self.state.cur_iter == self.react_config.max_iters:
            return Reasoning(
                hint=HintBlock(
                    hint=(
                        f"<system-reminder>You have reached the maximum of "
                        f"{self.react_config.max_iters} reasoning-acting "
                        f"iterations. Summarize the work and findings so far "
                        f"and return the final answer as text. Do not call "
                        f"any tools.</system-reminder>"
                    ),
                    source='{"label": "System", "sublabel": '
                    '"Max Iterations Reached"}',
                ),
                tool_choice=ToolChoice(mode="none"),
            )

        # Equality returned above, so reaching this check means the forced
        # finalization call also failed to produce a final message.
        if self.state.cur_iter >= self.react_config.max_iters:
            logger.warning(
                "Agent %s exceeds the max iteration numbers %d. "
                "Stop the react loop.",
                self.name,
                self.react_config.max_iters,
            )

            # Deprecated but still emitted for backward compatibility;
            # suppressed since the warning targets consumers
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                exceed_event = ExceedMaxItersEvent(
                    reply_id=self.state.reply_id,
                    name=self.name,
                )
            return Exit(
                exit_events=[
                    exceed_event,
                    ReplyEndEvent(
                        session_id=self.state.session_id,
                        reply_id=self.state.reply_id,
                        finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
                    ),
                ],
                exit_msg=AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    content="The maximum reasoning-acting iterations are "
                    "exceeded.",
                    usage=self._get_reply_usage(),
                    finished_reason=ReplyFinishedReason.EXCEED_MAX_ITERS,
                ),
            )

        # By default, continue reasoning
        return Reasoning()

    async def _convert_chat_response_to_event(
        self,
        block_ids: dict,
        chunk: ChatResponse,
    ) -> AsyncGenerator:
        """Convert a ChatResponse chunk into a sequence of agent events. To
        keep the identifiers of the content blocks reasonable, the input
        blocks_ids is used to track the block ids.

        Args:
            block_ids (`dict`):
                The block ids used to track the block generation.
            chunk (`ChatResponse`):
                The chat response chunk to be converted.
        """

        # Classify the content blocks into different types
        text_blocks, thinking_blocks, tool_call_blocks = [], [], []
        data_blocks: list = []
        for block in chunk.content:
            if isinstance(block, TextBlock):
                text_blocks.append(block)
            elif isinstance(block, ThinkingBlock):
                thinking_blocks.append(block)
            elif isinstance(block, ToolCallBlock):
                tool_call_blocks.append(block)
            elif isinstance(block, DataBlock):
                data_blocks.append(block)

        # Process interleaved blocks in their original order.
        fields = chunk.metadata.get("agentscope.thinking_replay_fields")
        if not isinstance(fields, list):
            fields = []
        if thinking_blocks and (
            (fields and len(thinking_blocks) != len(chunk.content))
            or any(b.continues_text for b in text_blocks)
        ):
            for _, group in groupby(chunk.content, key=type):
                part = ChatResponse(
                    content=list(group),
                    is_last=False,
                    metadata=chunk.metadata,
                )
                async for event in self._convert_chat_response_to_event(
                    block_ids,
                    part,
                ):
                    yield event
            return

        for event in _thinking_events(
            self.state.reply_id,
            block_ids,
            thinking_blocks,
            fields,
            has_data=bool(data_blocks),
        ):
            yield event

        # Deltas for a source block can arrive in separate frames.
        # Scope event IDs to this call in case a provider reuses its IDs.
        for block in text_blocks:
            if block.id not in block_ids["text"]:
                block_ids["text"][block.id] = _generate_id()
                yield TextBlockStartEvent(
                    reply_id=self.state.reply_id,
                    block_id=block_ids["text"][block.id],
                    continues_text=block.continues_text,
                )
            yield TextBlockDeltaEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["text"][block.id],
                delta=block.text,
            )

        # Handle the tool calls that exist in the current chunk
        for tool_call in tool_call_blocks:
            # Not in previous chunk, start with a start event
            if tool_call.id not in block_ids["tools"]:
                block_ids["tools"].append(tool_call.id)
                yield ToolCallStartEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_call.id,
                    tool_call_name=tool_call.name,
                )
            yield ToolCallDeltaEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call.id,
                delta=tool_call.input,
            )

        # Audio-only deltas can arrive between tool argument deltas.
        finished_ids = (
            set()
            if data_blocks and len(data_blocks) == len(chunk.content)
            else set(block_ids["tools"]) - set(_.id for _ in tool_call_blocks)
        )
        for finished_id in finished_ids:
            yield ToolCallEndEvent(
                reply_id=self.state.reply_id,
                tool_call_id=finished_id,
            )
            block_ids["tools"].remove(finished_id)

        # Handle the data blocks (streaming binary content, e.g. omni audio).
        # Each DataBlock chunk from the model carries a delta payload with a
        # stable block id; we open a stream the first time we see an id and
        # emit delta events for subsequent chunks with the same id.
        for data_block in data_blocks:
            if not isinstance(data_block.source, Base64Source):
                # Only Base64Source carries inline delta bytes; URLSource is
                # one-shot and not part of the streaming protocol.
                continue
            if data_block.id not in block_ids["data"]:
                block_ids["data"].append(data_block.id)
                yield DataBlockStartEvent(
                    reply_id=self.state.reply_id,
                    block_id=data_block.id,
                    media_type=data_block.source.media_type,
                    **(
                        {"name": data_block.name}
                        if data_block.name is not None
                        else {}
                    ),
                )
            yield DataBlockDeltaEvent(
                reply_id=self.state.reply_id,
                block_id=data_block.id,
                data=data_block.source.data,
                media_type=data_block.source.media_type,
            )

    async def _convert_tool_chunk_to_event(
        self,
        tool_call_id: str,
        output_blocks: str | List[TextBlock | DataBlock],
    ) -> AsyncGenerator:
        """Convert a ToolChunk into a sequence of agent events."""
        if isinstance(output_blocks, str):
            yield ToolResultTextDeltaEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call_id,
                delta=output_blocks,
            )
            return

        for block in output_blocks:
            if isinstance(block, TextBlock):
                yield ToolResultTextDeltaEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_call_id,
                    delta=block.text,
                )

            elif isinstance(block, DataBlock):
                if isinstance(block.source, Base64Source):
                    yield ToolResultDataDeltaEvent(
                        reply_id=self.state.reply_id,
                        tool_call_id=tool_call_id,
                        # Keep the block id so replay groups one payload.
                        block_id=block.id,
                        media_type=block.source.media_type,
                        name=block.name,
                        data=block.source.data,
                    )
                elif isinstance(block.source, URLSource):
                    yield ToolResultDataDeltaEvent(
                        reply_id=self.state.reply_id,
                        tool_call_id=tool_call_id,
                        block_id=block.id,
                        media_type=block.source.media_type,
                        name=block.name,
                        url=str(block.source.url),
                    )
