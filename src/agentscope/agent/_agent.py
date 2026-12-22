# -*- coding: utf-8 -*-
"""The unified agent class in AgentScope library."""
import asyncio
import base64
import collections
import inspect
import json
import re
import warnings

from asyncio import Queue
from collections.abc import Collection
from copy import deepcopy
from contextlib import aclosing, contextmanager
from fnmatch import fnmatch
from datetime import datetime
from itertools import groupby
from typing import (
    Any,
    AsyncGenerator,
    Iterator,
    Sequence,
    List,
    TYPE_CHECKING,
    Type,
)

import anyio
import jsonschema
from pydantic import BaseModel, ValidationError

from ._config import (
    ContextConfig,
    ReActConfig,
    ModelConfig,
    InjectionConfig,
    _validate_context_config_ratios,
)
from ..state import AgentState, ReplyContext
from ._utils import _ToolCallBatch, Acting, Exit, Reasoning, _resolve_timezone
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
from ..exception import (
    AgentOrientedException,
    ContentBlockedError,
    ContentBlockedPhase,
)
from ..exception._classification import _classify_error
from ..model import (
    ChatResponse,
    ChatUsage,
    ChatModelBase,
    FinishedReason,
)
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
    ToolSelection,
    ToolSelectorBase,
)
from ..permission import (
    PermissionBehavior,
    PermissionEngine,
    PermissionDecision,
    PermissionRule,
)
from ._structured_output_tool import _GenerateStructuredOutput
from ..workspace import Offloader, WorkspaceBase

# The name of the tool that the agent uses to compress its own context
_COMPRESSION_TOOL_NAME = "CompressContext"
_EXTERNAL_REQUEST_ID = "_agentscope_external_request_id"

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
        tool_selector: ToolSelectorBase | None = None,
        max_tool_schema_tokens: int | None = None,
        required_tools: Sequence[str] = (),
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
            tool_selector (`ToolSelectorBase | None`, optional):
                Select eligible tool schemas before input accounting and
                inference. None preserves the existing full tool set.
            max_tool_schema_tokens (`int | None`, optional):
                Nonnegative incremental schema budget for the selector.
                Retrieval fallback may exceed it, depending on the selector.
            required_tools (`Sequence[str]`, optional):
                Additional eligible tool names that selection must preserve.
                Built-in control tools are preserved automatically.
        """
        self.name = name
        self._system_prompt = system_prompt
        self.model = model
        self.state = state or AgentState()
        if max_tool_schema_tokens is not None and (
            isinstance(max_tool_schema_tokens, bool)
            or not isinstance(max_tool_schema_tokens, int)
            or max_tool_schema_tokens < 0
        ):
            raise ValueError("max_tool_schema_tokens must be nonnegative.")
        if isinstance(required_tools, str) or any(
            not isinstance(name, str) or not name for name in required_tools
        ):
            raise ValueError("required_tools must contain nonempty names.")
        self.tool_selector = tool_selector
        self.max_tool_schema_tokens = max_tool_schema_tokens
        self.required_tools = tuple(required_tools)
        self.last_tool_selection: ToolSelection | None = None
        # A scoped snapshot is shared by compression and inference for
        # one reasoning step. Dynamic candidate changes invalidate it.
        self._selection_context: dict | None = None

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
        self._engine = PermissionEngine(self.state.permission_context)

        # The offloader/workspace
        self.offloader = offloader

        # ====================================================================
        # The Tool-related logics
        # ====================================================================
        self.toolkit = toolkit or Toolkit()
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
        self._acting_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_acting")
        ]
        self._model_call_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_model_call")
        ]
        self._system_prompt_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_system_prompt")
        ]
        self._compress_context_middlewares = [
            _ for _ in middlewares if _.is_implemented("on_compress_context")
        ]

        # Set when a `ReplyEndEvent` escapes the reply middleware chain; the
        # reply loop only exits after the event is delivered (not swallowed)
        self._receive_reply_end: bool = False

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

        n_msgs = len(self.state.context)
        try:
            await self.compress_context(context_config=context_config)

        except Exception as e:  # pylint: disable=broad-exception-caught
            if isinstance(e, ContentBlockedError) and (
                e.partial_output or e.requires_review
            ):
                raise
            return ToolChunk(
                content=[TextBlock(text=f"Context compression failed: {e}")],
                state=ToolResultState.ERROR,
            )

        if len(self.state.context) == n_msgs:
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
            )

            # The msgs to be compressed cannot be empty here, unless the
            # system prompt and summary (if any) already exceed the context
            # length, which we have handled before.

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
            if isinstance(error, ContentBlockedError) and (
                error.partial_output or error.requires_review
            ):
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
                    if isinstance(retry_error, ContentBlockedError) and (
                        retry_error.partial_output
                        or retry_error.requires_review
                    ):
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
            if self.offloader:
                path = await self.offloader.offload_context(
                    self.state.session_id,
                    msgs=msgs_to_compress,
                )
                offload_reminder = (
                    f"<system-reminder>The compressed context"
                    f" is offloaded to '{path}', you can refer"
                    f" to it when needed.</system-reminder>"
                )
                # Avoid duplicating the reminder when the previous summary
                # is reused after a failed compression
                if isinstance(new_summary, list):
                    if not any(
                        isinstance(block, TextBlock)
                        and block.text == offload_reminder
                        for block in new_summary
                    ):
                        new_summary = [
                            *new_summary,
                            TextBlock(text=offload_reminder),
                        ]
                elif offload_reminder not in new_summary:
                    new_summary += f"\n{offload_reminder}"

            # Clear the read tool cache
            await self._clear_unreserved_read_cache(msgs_to_reserve)

            # The current reply msg may be fully compressed, so keep its usage
            current_reply_usage = self._get_reply_usage()

            # Update the context and summary
            self.state.summary = new_summary
            self.state.context = msgs_to_reserve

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
        # as (container list, index, block, is_top_level, role)
        images: list[tuple[list, int, DataBlock, bool, str]] = []
        for msg in self.state.context:
            for i, block in enumerate(msg.content):
                if _is_image(block):
                    images.append((msg.content, i, block, True, msg.role))
                elif isinstance(block, ToolResultBlock) and isinstance(
                    block.output,
                    list,
                ):
                    for j, sub in enumerate(block.output):
                        if _is_image(sub):
                            images.append(
                                (block.output, j, sub, False, msg.role),
                            )
                elif isinstance(block, HintBlock) and isinstance(
                    block.hint,
                    list,
                ):
                    for j, sub in enumerate(block.hint):
                        if _is_image(sub):
                            images.append(
                                (block.hint, j, sub, False, msg.role),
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
        for container, idx, block, is_top_level, role in images[:n_exceed]:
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

        for container, idx, new_block in replacements:
            container[idx] = new_block

    # ======================================================================
    # Agent core methods, including _reply, _reasoning, _acting, etc.
    # ======================================================================

    @staticmethod
    def interrupt_reply(
        state: AgentState,
        name: str,
        **kwargs: Any,
    ) -> Iterator[AgentEvent]:
        """Close pending calls, including results already opened by replay."""
        # Commit the entire batch before exposing the first event.
        events = [
            *Agent._interrupt_running_results(state, name, resuming=False),
            *Agent._interrupt_pending_reply(state, name, **kwargs),
        ]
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
            started_tool_ids: set[str] = set()
            async with aclosing(
                self._reply_impl(
                    inputs=inputs,
                    structured_schema=structured_schema,
                    started_tool_ids=started_tool_ids,
                ),
            ) as stream:
                async for item in stream:
                    if isinstance(item, ToolResultStartEvent):
                        started_tool_ids.add(item.tool_call_id)
                    elif isinstance(item, ToolResultEndEvent):
                        started_tool_ids.discard(item.tool_call_id)
                    yield item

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

                    async def next_handler(
                        **kwargs: Any,
                    ) -> AsyncGenerator[AgentEvent | Msg, None]:
                        async with aclosing(
                            execute_chain(
                                index + 1,
                                **{**input_kwargs, **kwargs},
                            ),
                        ) as stream:
                            async for item in stream:
                                yield item

                    async with aclosing(
                        mw.on_reply(
                            agent=self,
                            input_kwargs=input_kwargs,
                            next_handler=next_handler,
                        ),
                    ) as stream:
                        async for item in stream:
                            yield item

            agen = execute_chain()

        self._receive_reply_end = False
        async with aclosing(agen):
            async for item in agen:
                # Set before yielding so the suspended loop can observe it.
                if isinstance(item, ReplyEndEvent):
                    self._receive_reply_end = True
                yield item

    @staticmethod
    def _interrupt_running_results(
        state: AgentState,
        name: str,
        *,
        resuming: bool,
    ) -> list[ToolResultTextDeltaEvent | ToolResultEndEvent]:
        """Close replayed results without emitting another START."""
        reply = state.get_reply_message(name)
        if reply is None:
            return []

        running = {
            result.id
            for result in reply.get_content_blocks("tool_result")
            if result.state == ToolResultState.RUNNING
        }
        events: list[ToolResultTextDeltaEvent | ToolResultEndEvent] = []
        for call in state.get_unfinished_tool_calls(name):
            if call.id not in running:
                continue
            # A restored local execution cannot be resumed or safely retried.
            # Other external calls and confirmations are still awaiting input.
            if resuming and call.state not in (
                ToolCallState.PENDING,
                ToolCallState.ALLOWED,
            ):
                continue
            delta = ToolResultTextDeltaEvent(
                reply_id=state.reply_id,
                tool_call_id=call.id,
                delta=(
                    "<system-reminder>Tool execution was interrupted."
                    "</system-reminder>"
                    if resuming
                    else "<system-reminder>The tool call has been interrupted "
                    "by the user.</system-reminder>"
                ),
            )
            end = ToolResultEndEvent(
                reply_id=state.reply_id,
                tool_call_id=call.id,
                state=ToolResultState.INTERRUPTED,
            )
            reply.append_event(delta)
            reply.append_event(end)
            events.extend((delta, end))
        return events

    @staticmethod
    def _interrupt_pending_reply(
        state: AgentState,
        name: str,
        *,
        started_tool_ids: Collection[str] = (),
    ) -> Iterator[AgentEvent]:
        """Close the current reply's unfinished tools and emit its end."""
        reply_id = state.reply_id
        yield from Agent._close_unfinished_tool_calls(
            state,
            name,
            started_tool_ids=started_tool_ids,
        )
        yield ReplyEndEvent(
            session_id=state.session_id,
            reply_id=reply_id,
            finished_reason=ReplyFinishedReason.INTERRUPTED,
        )

    @staticmethod
    def _close_unfinished_tool_calls(
        state: AgentState,
        name: str,
        *,
        started_tool_ids: Collection[str],
        reply_failed: bool = False,
    ) -> list[AgentEvent]:
        """Close the whole batch before a consumer can stop at an event."""
        cause = "a failure" if reply_failed else "the user"
        interruption_message = (
            "<system-reminder>The tool call has been interrupted by "
            f"{cause}.</system-reminder>"
        )
        reply = state.get_reply_message(name)
        if reply is None:
            return []
        pending: dict[str, ToolCallBlock] = {}
        for block in reply.content:
            if isinstance(block, ToolCallBlock):
                pending[block.id] = block
            elif isinstance(block, ToolResultBlock):
                pending.pop(block.id, None)

        events: list[AgentEvent] = []
        for call in pending.values():
            if reply_failed and call.state in (
                ToolCallState.ASKING,
                ToolCallState.SUBMITTED,
            ):
                continue
            events.extend(
                Agent._interrupted_tool_events(
                    state.reply_id,
                    call,
                    interruption_message,
                    result_started=(
                        call.state == ToolCallState.SUBMITTED
                        or call.id in started_tool_ids
                    ),
                ),
            )
            state.append_context(
                name,
                [
                    ToolResultBlock(
                        id=call.id,
                        name=call.name,
                        output=interruption_message,
                        state=ToolResultState.INTERRUPTED,
                    ),
                ],
            )
        return events

    @staticmethod
    def _interrupted_tool_events(
        reply_id: str,
        call: ToolCallBlock,
        interruption_message: str,
        *,
        result_started: bool = False,
    ) -> Iterator[AgentEvent]:
        """Close a tool call in the event stream without executing it."""
        if not result_started:
            yield ToolResultStartEvent(
                reply_id=reply_id,
                tool_call_id=call.id,
                tool_call_name=call.name,
            )
        call.state = ToolCallState.FINISHED
        yield ToolResultTextDeltaEvent(
            reply_id=reply_id,
            tool_call_id=call.id,
            delta=interruption_message,
        )
        yield ToolResultEndEvent(
            reply_id=reply_id,
            tool_call_id=call.id,
            state=ToolResultState.INTERRUPTED,
        )

    async def _reply_impl(  # pylint: disable=too-many-branches
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent
        | None = None,
        structured_schema: Type[BaseModel] | None = None,
        *,
        started_tool_ids: set[str],
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Core reply logic."""

        interrupted = False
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

            if isinstance(inputs, UserInterruptEvent):
                interrupted = (
                    inputs.reply_id == self.state.reply_id
                    and self.state.has_awaiting_tool_calls(self.name)
                )
                return

            # ===================================================================
            # Step 1: Checking agent input:
            #  - if incoming event and agent is waiting for an event
            #  - if event is None and agent is not waiting for an event
            # ===================================================================
            if event is not None:
                # Receive cancellation redirected by the service before a
                # continuation can apply a decision or execute a tool.
                await asyncio.sleep(0)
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
                        if self._receive_reply_end:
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

                        interrupted = False
                        async with aclosing(
                            self._stream_reasoning_step(tool_choice),
                        ) as step:
                            async for evt in step:
                                if isinstance(evt, Msg):
                                    # Candidate final message; the next
                                    # action decides whether it ends reply.
                                    final_msg = evt
                                    continue

                                if isinstance(evt, ModelCallEndEvent):
                                    interrupted = (
                                        evt.finished_reason
                                        == FinishedReason.INTERRUPTED
                                    )

                                yield evt

                        if interrupted:
                            # Handled by the CancelledError branch below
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
                                    # Handle the interruption event
                                    break_execution_for_interruption = True

                            if break_execution_for_interruption:
                                # Handled by the CancelledError branch below
                                raise asyncio.CancelledError()

                            if break_execution_for_hitl:
                                break

                # One reasoning-acting round is over once every tool call it
                # produced has a result. Reasoning that generated tool calls,
                # or Acting that parked some of them on a user confirmation
                # or an external execution, leaves the round unfinished
                if not self.state.get_unfinished_tool_calls(self.name):
                    self.state.cur_iter += 1

        except asyncio.CancelledError:
            # Handle the CancelledError within the _reply_impl for the
            # agent middlewares
            interrupted = True

            if self.react_config.interruption_raise_cancelled_error:
                raise

        except Exception as exc:
            if (reply_active or is_awaiting) and not self._receive_reply_end:
                if reply_active:
                    for cleanup_event in self._close_unfinished_tool_calls(
                        self.state,
                        self.name,
                        started_tool_ids=started_tool_ids,
                        reply_failed=True,
                    ):
                        yield cleanup_event
                yield ReplyEndEvent(
                    session_id=self.state.session_id,
                    reply_id=self.state.reply_id,
                    finished_reason=ReplyFinishedReason.ERROR,
                    error=_classify_error(exc),
                )
            raise

        finally:
            if interrupted:
                for event in self.interrupt_reply(
                    self.state,
                    self.name,
                    started_tool_ids=started_tool_ids,
                ):
                    yield event
                # The fallback message terminates the stream.
                yield AssistantMsg(
                    id=self.state.reply_id,
                    name=self.name,
                    content=self.react_config.interruption_message,
                    usage=self._get_reply_usage(),
                    finished_reason=ReplyFinishedReason.INTERRUPTED,
                )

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
            except (TypeError, ValueError):
                arguments.append(raw.strip())

        count = 0
        for value in arguments:
            if value != arguments[0]:
                break
            count += 1

        if count < limit:
            return None
        return tool_name, count

    async def _stream_reasoning_step(
        self,
        tool_choice: ToolChoice | None,
    ) -> AsyncGenerator[AgentEvent | Msg, None]:
        """Share one selection across compression, hints and inference."""
        with self._tool_selection_step(tool_choice):
            await self.compress_context()
            for stream in (
                self._inject_runtime_state(),
                self._reasoning(tool_choice=tool_choice),
            ):
                async with aclosing(stream):
                    async for event in stream:
                        # A suspended public stream must not expose its cache.
                        selection = self._selection_context
                        self._selection_context = None
                        try:
                            yield event
                        finally:
                            self._selection_context = selection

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
        scope = self._selection_context
        if scope is not None:
            # A reasoning middleware may change the constraint after the
            # initial compression pass. Re-account for its required tools.
            scope["tool_choice"] = tool_choice
        kwargs = await self._prepare_model_input(tool_choice=tool_choice)
        if self.tool_selector is not None and (
            await self.model.count_tokens(**kwargs)
            >= self.context_config.trigger_ratio * self.model.context_size
        ):
            await self.compress_context()
            kwargs = await self._prepare_model_input(tool_choice=tool_choice)

        # Call the chat model
        res = await self._call_model(
            tool_choice=tool_choice,
            **kwargs,
        )

        block_ids: dict = {
            "text": {},
            "thinking": None,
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
            completed_response = res
            async for evt in self._convert_chat_response_to_event(
                block_ids,
                res,
            ):
                yield evt

        # Send the ended events for the remaining active blocks
        for text_id in block_ids["text"].values():
            yield TextBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=text_id,
            )
        if block_ids["thinking"] is not None:
            yield ThinkingBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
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
                for event in self._interrupted_tool_events(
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
            input_tokens=usage.input_tokens if usage else 0,
            output_tokens=usage.output_tokens if usage else 0,
            cache_input_tokens=(usage.cache_input_tokens or 0) if usage else 0,
            cache_creation_input_tokens=(
                (usage.cache_creation_input_tokens or 0) if usage else 0
            ),
            finished_reason=completed_response.finished_reason,
        )

        if completed_response.finished_reason == FinishedReason.LENGTH:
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
            self._save_to_context(content, usage)
            metadata = {}
            if calls:
                # Even a tool-only response without usage needs diagnostics.
                self.state.append_context(self.name, [])
                reply = self.state.get_reply_message(self.name)
                assert reply is not None
                diagnostics = [
                    call.model_dump(include={"id", "name", "input"})
                    for call in calls
                ]
                reply.metadata.setdefault("truncated_tool_calls", []).extend(
                    diagnostics,
                )
                metadata["truncated_tool_calls"] = diagnostics
                for call in calls:
                    for event in self._interrupted_tool_events(
                        self.state.reply_id,
                        call,
                        "Tool call truncated at the model output limit.",
                    ):
                        yield event
            yield AssistantMsg(
                id=self.state.reply_id,
                name=self.name,
                content=content,
                metadata=metadata,
                usage=self._get_reply_usage(),
                finished_reason=ReplyFinishedReason.LENGTH,
            )
            return

        self._save_to_context(list(completed_response.content), usage)

        # A thinking-only response is an intermediate reasoning step rather
        # than a user-visible final answer. Keep the ReAct loop running so the
        # model can produce text, data, or a tool call on the next iteration.
        has_only_thinking_blocks = bool(completed_response.content) and all(
            isinstance(block, ThinkingBlock)
            for block in completed_response.content
        )

        # If no tool call is generated, return the final message directly
        if (
            completed_response.finished_reason != FinishedReason.INTERRUPTED
            and not any(
                isinstance(_, ToolCallBlock)
                for _ in completed_response.content
            )
            and (
                not has_only_thinking_blocks
                or completed_response.finished_reason
                == FinishedReason.CONTENT_FILTER
            )
        ):
            yield AssistantMsg(
                id=self.state.reply_id,
                name=self.name,
                # Text only response message
                content=list(completed_response.content),
                usage=self._get_reply_usage(),
                # The INTERRUPTED case is excluded by the branch condition
                finished_reason=ReplyFinishedReason.COMPLETED,
            )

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
            if not awaiting_confirmations:
                raise ValueError(
                    f"Agent is not waiting for user confirmation, "
                    f"but received UserConfirmResultEvent: {event}",
                )

            # Given event, required but not match
            extra_ids = set(
                _.tool_call.id for _ in event.confirm_results
            ) - set(awaiting_confirmations)
            if extra_ids:
                raise ValueError(
                    f"Received UserConfirmResultEvent with tool call ids "
                    f"{extra_ids} that are not waiting for confirmation.",
                )

        if isinstance(event, ExternalExecutionResultEvent):
            if not awaiting_external_executions:
                raise ValueError(
                    f"Agent is not waiting for external execution result, "
                    f"but received ExternalExecutionResultEvent: {event}",
                )

            extra_ids = set(_.id for _ in event.execution_results) - set(
                awaiting_external_executions,
            )
            if extra_ids:
                raise ValueError(
                    f"Received ExternalExecutionResultEvent with tool call "
                    f"ids {extra_ids} that are not waiting for external "
                    f"execution results.",
                )

        return event is not None

    @staticmethod
    def _remaining_tool_output(
        previous: ToolResultBlock,
        result: ToolResultBlock,
    ) -> list[TextBlock | DataBlock]:
        """Return the part of a full receipt missing from the replay."""

        def blocks(value: ToolResultBlock) -> list[TextBlock | DataBlock]:
            if isinstance(value.output, str):
                return [TextBlock(text=value.output)]
            # Replay joins adjacent text deltas across chunk boundaries.
            chunk = ToolChunk(content=value.output)
            return ToolResponse().append_chunk(chunk).content

        prefix = blocks(previous)
        output = blocks(result)
        remaining: list[TextBlock | DataBlock] = []
        for i, old in enumerate(prefix):
            new = output[i] if i < len(output) else None
            if isinstance(old, TextBlock) and isinstance(new, TextBlock):
                if old.text == new.text:
                    continue
                if i == len(prefix) - 1 and new.text.startswith(old.text):
                    new.text = new.text[len(old.text) :]
                    remaining.append(new)
                    continue
            elif (
                isinstance(old, DataBlock)
                and isinstance(new, DataBlock)
                and old.id == new.id
                and old.name == new.name
            ):
                if old.source == new.source:
                    continue
                if (
                    isinstance(old.source, Base64Source)
                    and isinstance(new.source, Base64Source)
                    and old.source.media_type == new.source.media_type
                ):
                    # Same-ID fragments can have independent Base64 padding.
                    seen = base64.b64decode(old.source.data, validate=True)
                    full = base64.b64decode(new.source.data, validate=True)
                    if full.startswith(seen):
                        if len(full) > len(seen):
                            new.source.data = base64.b64encode(
                                full[len(seen) :],
                            ).decode("ascii")
                            remaining.append(new)
                        continue
            raise ValueError(
                f"Replayed output for {result.id} must be a prefix of "
                "the external execution result.",
            )
        return remaining + output[len(prefix) :]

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

        if isinstance(event, UserConfirmResultEvent):
            # The confirmed tool calls
            confirmed_tool_calls = {
                _.tool_call.id: _ for _ in event.confirm_results
            }

            # Update the state with the confirmed tool calls
            for tool_call in last_msg.get_content_blocks("tool_call"):
                if len(confirmed_tool_calls) == 0:
                    break

                if tool_call.id in confirmed_tool_calls:
                    confirmation = confirmed_tool_calls[tool_call.id]
                    if confirmation.confirmed:
                        # Update state and wait for execution in the next step
                        self._update_tool_call_state(
                            tool_call.id,
                            ToolCallState.ALLOWED,
                        )

                        # Update name and  input in case user modification is
                        # allowed
                        tool_call.name = confirmation.tool_call.name
                        tool_call.input = confirmation.tool_call.input

                        # Update the permission rule if accepted
                        if confirmation.rules:
                            for rule in confirmation.rules:
                                self._engine.add_rule(rule)

                    else:
                        # Update the state to deny and handling
                        async for evt in self._handle_error_tool_call(
                            tool_call,
                            message=(
                                "<system-reminder>The execution of tool "
                                f'"{tool_call.name}" is denied by user!'
                                "</system-reminder>"
                            ),
                            state=ToolResultState.DENIED,
                        ):
                            yield evt

                    # Delete for quick lookup and later processing
                    confirmed_tool_calls.pop(tool_call.id)

        elif isinstance(event, ExternalExecutionResultEvent):
            # Replayed replies already contain a block for each START.
            running = {
                block.id: (index, block)
                for index, block in enumerate(last_msg.content)
                if isinstance(block, ToolResultBlock)
                and block.state == ToolResultState.RUNNING
            }
            # Reject conflicting prefixes before emitting any batch results.
            remaining = {
                result.id: self._remaining_tool_output(
                    running[result.id][1],
                    result,
                )
                for result in event.execution_results
                if result.id in running and running[result.id][1].output
            }
            for tool_result in event.execution_results:
                tool = await self.toolkit.get_tool(tool_result.name)
                if tool is not None:
                    await tool.check_external_result(tool_result)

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

                async for evt in self._convert_tool_chunk_to_event(
                    tool_result.id,
                    remaining.get(tool_result.id, tool_result.output),
                ):
                    yield evt

                yield ToolResultEndEvent(
                    reply_id=self.state.reply_id,
                    tool_call_id=tool_result.id,
                    state=tool_result.state,
                    metadata=tool_result.metadata,
                )

                if tool_result.id not in running:
                    self._save_to_context([tool_result])
                else:
                    index, _ = running[tool_result.id]
                    last_msg.content[index] = tool_result

                # Update the state according to the execution result state
                self._update_tool_call_state(
                    tool_result.id,
                    ToolCallState.FINISHED,
                )

        else:
            raise ValueError(f"Invalid event type: {event}")
        # Close replayed local calls before counting the resumed round.
        for evt in self._interrupt_running_results(
            self.state,
            self.name,
            resuming=True,
        ):
            yield evt

        # Count the round if this event completed its last tool call.
        if not self.state.get_unfinished_tool_calls(self.name):
            self.state.cur_iter += 1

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

            for msg in copied_msgs:
                # Handle the unsupported input data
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
                    msg.content[i] = TextBlock(type="text", text=text)

            # Publish together after all preparation succeeds. Other
            # observations can arrive while the offloader is running.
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
        break_execution = False
        for tool_call in tool_calls:
            async for evt in self._execute_tool_call(tool_call):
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
                    break_execution = True
                    break
            if break_execution:
                break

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
        """Execute the given tool calls concurrently and yield the events.

        All tool calls are executed concurrently. If one or more tool calls
        fail, the remaining ones are **not** cancelled and will run to
        completion. After all tool calls finish, every exception is collected
        and re-raised together as an :py:exc:`ExceptionGroup` so the caller
        can inspect each failure individually.

        The event stream is guaranteed to be complete: the loop exits only
        after a sentinel value placed by the gather task is received, which
        means every ``queue.put`` from every worker has already finished
        before the generator returns.

        If the caller task is cancelled from outside, the concurrent worker
        tasks are cancelled explicitly (to avoid orphan tasks), any events
        already queued by the workers (including interruption chunks emitted
        by ``toolkit.call_tool`` when it catches ``CancelledError``) are
        flushed to the caller before re-raising ``CancelledError``.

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
        # A sentinel object that signals all worker tasks have finished and
        # all events have already been put into the queue.
        sentinel = object()

        # Create a queue to collect events from all concurrent workers.
        queue: Queue = Queue()

        # Batch-shared accumulator for confirmation de-duplication: the
        # suggested rules of every confirmation surfaced by this batch are
        # collected here so a later call already covered by an earlier
        # call's rule is not prompted a second time. Mutated only from
        # synchronous sections of the workers, so no lock is needed on the
        # single-threaded event loop.
        kept_rules: list[PermissionRule] = []

        async def _run_all() -> list[BaseException | None]:
            """Run all tool calls concurrently and push the sentinel when done.

            Returns:
                `list[BaseException | None]`:
                    One entry per tool call. Each entry is either ``None``
                    (success) or the exception raised by that tool call.
            """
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
            await queue.put(sentinel)
            return results  # type: ignore[return-value]

        gather_task = asyncio.create_task(_run_all())

        try:
            # Drain the queue until the sentinel is encountered.
            while True:
                event = await queue.get()
                if event is sentinel:
                    break
                yield event
        except asyncio.CancelledError:
            # Cancel the gather tasks, which will be handled within the toolkit
            gather_task.cancel()
            try:
                await gather_task
            except asyncio.CancelledError:
                pass
            while True:
                try:
                    event = queue.get_nowait()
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
        """Execute a single tool call and forward every event into *queue*.

        Args:
            tool_call (`ToolCallBlock`):
                The tool call to execute.
            queue (`Queue`):
                The shared async queue that collects events from all
                concurrent workers.
            kept_rules (`list[PermissionRule] | None`, defaults to `None`):
                The batch-shared accumulator of already-surfaced suggested
                rules, forwarded to :meth:`_execute_tool_call` for
                confirmation de-duplication within the concurrent batch.
        """
        async for evt in self._execute_tool_call(tool_call, kept_rules):
            await queue.put(evt)

    async def _check_permission(
        self,
        tool_call: ToolCallBlock,
        tool: ToolBase,
        tool_input: dict[str, Any],
    ) -> PermissionDecision:
        """Run permission checking through the middleware onion.

        The middleware chain receives copies of the tool call and tool input;
        changes to these copies do not alter the eventual tool invocation. A
        call already allowed by user confirmation still traverses the
        middleware chain, but skips re-evaluation by the built-in engine.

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
            )

        # Copy so middleware cannot mutate what the agent consumes later.
        tool_call = deepcopy(tool_call)
        tool_input = deepcopy(tool_input)

        async def execute_chain(
            index: int = 0,
            tool_call: ToolCallBlock = tool_call,
            tool: ToolBase = tool,
            tool_input: dict[str, Any] = tool_input,
        ) -> PermissionDecision:
            """Execute the check_permission middleware chain."""
            if index >= len(self._check_permission_middlewares):
                return await self._check_permission_impl(
                    tool_call,
                    tool,
                    tool_input,
                )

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

        return await execute_chain()

    async def _check_permission_impl(
        self,
        tool_call: ToolCallBlock,
        tool: ToolBase,
        tool_input: dict[str, Any],
    ) -> PermissionDecision:
        """Core permission resolution, wrapped by ``on_check_permission``.

        A call already allowed by user confirmation short-circuits to ALLOW;
        otherwise the built-in engine evaluates the tool and its input. See
        :meth:`_check_permission` for the argument and return semantics.
        """
        if tool_call.state == ToolCallState.ALLOWED:
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="Already allowed by user confirmation.",
            )
        return await self._engine.check_permission(tool, tool_input)

    async def _execute_tool_call(
        self,
        tool_call: ToolCallBlock,
        kept_rules: list[PermissionRule] | None = None,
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
        """Execute a single tool call with permission checking and context
        management.

        This method handles the full tool call lifecycle: input validation,
        permission checking, event emission, and context writes.  The raw
        tool execution (``toolkit.call_tool``) is delegated to
        :meth:`_acting`, which is the hook point for ``on_acting``
        middleware.

        Args:
            tool_call (`ToolCallBlock`):
                The tool call block to be executed.
            kept_rules (`list[PermissionRule] | None`, defaults to `None`):
                A batch-scoped, shared accumulator of the suggested rules
                already surfaced by earlier confirmations in the same
                concurrent batch. Passed only by
                :meth:`_execute_concurrent_tool_calls`; when provided, a
                non-safety ASK whose invocation is already covered by an
                accumulated rule is de-duplicated (left ``PENDING`` and
                not surfaced again). ``None`` disables de-duplication
                (e.g. sequential execution, which already parks at the
                first ASK).

        Yields:
            `RequireUserConfirmEvent \
            | RequireExternalExecutionEvent \
            | ToolResultStartEvent \
            | ToolResultTextDeltaEvent \
            | ToolResultDataDeltaEvent \
            | ToolResultEndEvent \
            | CustomEvent`:
                The events generated during the tool call execution.
        """
        # ===================================================================
        # Step 1: Check and parse the tool call input:
        #  - if failed, directly return the error message to the agent
        #  - if success, continue to permission checking and tool execution
        # ===================================================================
        try:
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

        # The exceptions that
        #  - cannot found tool
        #  - tool not available
        #  - input parsing failure
        except AgentOrientedException as e:
            async for evt in self._handle_error_tool_call(
                tool_call,
                e.message,
                state=ToolResultState.ERROR,
            ):
                yield evt

            return

        # ===================================================================
        # Step 2: Check permission by toolkit and permission engine
        # ===================================================================
        decision = await self._check_permission(
            tool_call,
            tool,
            parsed_input,
        )

        # ===================================================================
        # Step 3: Handle the permission and execute the tool call if allowed
        # ===================================================================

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

            # Set the state of the tool call to "ask"
            # **Note** the update must be done before yielding the event
            self._update_tool_call_state(
                tool_call.id,
                ToolCallState.ASKING,
            )

            tool_call.suggested_rules = decision.suggested_rules or []
            yield RequireUserConfirmEvent(
                reply_id=self.state.reply_id,
                tool_calls=[tool_call],
            )
            return

        # Case 2: Denied by the permission system
        if decision.behavior == PermissionBehavior.DENY:
            async for evt in self._handle_error_tool_call(
                tool_call,
                decision.message,
                state=ToolResultState.DENIED,
            ):
                yield evt

            return

        # Case 3: Allowed by the permission system, execute the tool call and
        #  yield the events
        if decision.behavior == PermissionBehavior.ALLOW:
            self._update_tool_call_state(
                tool_call.id,
                ToolCallState.ALLOWED,
            )
            # Send start event
            yield ToolResultStartEvent(
                reply_id=self.state.reply_id,
                tool_call_id=tool_call.id,
                tool_call_name=tool_call.name,
            )
            # Send requiring external execution event if it's an external tool
            if tool.is_external_tool:
                # External clients should receive the same repaired and
                # schema-validated JSON that permission checks consumed.
                tool_call.input = json.dumps(
                    parsed_input,
                    ensure_ascii=False,
                )
                # Update the state to "submitted" BEFORE yielding
                # because the outer loop will break immediately after
                # receiving this event, preventing any code after yield
                # from executing
                self._update_tool_call_state(
                    tool_call.id,
                    ToolCallState.SUBMITTED,
                )
                yield RequireExternalExecutionEvent(
                    reply_id=self.state.reply_id,
                    tool_calls=[tool_call],
                )
                return

            # ================================================================
            # Step 4: Delegate raw execution to _acting (middleware hook point)
            # ================================================================
            async for chunk in self._acting(tool_call):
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

                    # ========================================================
                    # Step 5: Truncate the tool result if exceed
                    # ========================================================
                    (
                        reserved_tool_result_block,
                        offload_tool_result_block,
                    ) = await self._split_tool_result_for_compression(
                        tool_result_block,
                    )

                    # If offload result is not empty, attach reminder to the
                    # reserved context
                    if offload_tool_result_block is not None:
                        reminder = (
                            "\n<<<TRUNCATED>>>\n<system-reminder>The "
                            "remaining content has been omitted for "
                            "limited context.{offload_reminder}"
                            "</system-reminder>"
                        )

                        offload_reminder = ""
                        if self.offloader:
                            path = await self.offloader.offload_tool_result(
                                self.state.session_id,
                                offload_tool_result_block,
                            )

                            offload_reminder = (
                                f" You can refer to the file in '{path}' "
                                f"for the truncated content if needed."
                            )

                        reminder = reminder.format(
                            offload_reminder=offload_reminder,
                        )

                        # Insert the reminder to the tool result output
                        if isinstance(reserved_tool_result_block.output, str):
                            reserved_tool_result_block.output += reminder

                        elif len(
                            reserved_tool_result_block.output,
                        ) > 0 and isinstance(
                            reserved_tool_result_block.output[-1],
                            TextBlock,
                        ):
                            reserved_tool_result_block.output[
                                -1
                            ].text += reminder

                        else:
                            reserved_tool_result_block.output += [
                                TextBlock(text=reminder),
                            ]

                    self._save_to_context([reserved_tool_result_block])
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

            return

        raise ValueError(
            f"Invalid permission decision behavior: {decision.behavior}",
        )

    async def _acting(
        self,
        tool_call: ToolCallBlock,
    ) -> AsyncGenerator["ToolChunk | ToolResponse", None]:
        """Raw tool execution entry point (maybe wrapped by middleware).

        This method is the hook point for ``on_acting`` middleware.  It
        delegates to :meth:`_acting_impl` which wraps
        ``toolkit.call_tool`` directly.  Permission checking and context
        writes are **not** part of this method — they are handled by
        :meth:`_execute_tool_call` before and after this call.

        Args:
            tool_call (`ToolCallBlock`):
                The tool call block to execute.

        Yields:
            `ToolChunk | ToolResponse`:
                Intermediate :class:`~agentscope.tool.ToolChunk` objects
                followed by a final :class:`~agentscope.tool.ToolResponse`.
        """
        if not self._acting_middlewares:
            async for item in self._acting_impl(tool_call):
                yield item
        else:

            async def execute_chain(
                index: int = 0,
                tool_call: ToolCallBlock = tool_call,
            ) -> AsyncGenerator:
                if index >= len(self._acting_middlewares):
                    async for item in self._acting_impl(tool_call):
                        yield item
                else:
                    mw = self._acting_middlewares[index]
                    input_kwargs = {"tool_call": tool_call}

                    async def next_handler(**kwargs: Any) -> AsyncGenerator:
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

            async for item in execute_chain():
                yield item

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
    ) -> AsyncGenerator[
        ToolResultStartEvent
        | ToolResultTextDeltaEvent
        | ToolResultDataDeltaEvent
        | ToolResultEndEvent,
        None,
    ]:
        """A quick handling for the non-streaming tool results, and ends the
        lifecycle of the tool call by updating its state to "finished".

        Args:
            tool_call (`ToolCallBlock`):
                The tool call block that has errors.
            message (`str`):
                The error message to be returned for the tool call.
            state (`ToolResultState`):
                The state of the tool result, such as "error" or "denied".

        Yields:
            `ToolResultStartEvent \
            | ToolResultTextDeltaEvent \
            | ToolResultDataDeltaEvent \
            | ToolResultEndEvent`:
                The events generated for the error tool call.
        """

        yield ToolResultStartEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            tool_call_name=tool_call.name,
        )

        result = ToolChunk(
            content=[TextBlock(text=message)],
            state=state,
        )

        # Return the result directly to the agent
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

        async for evt in self._convert_tool_chunk_to_event(
            tool_call.id,
            result.content,
        ):
            yield evt

        yield ToolResultEndEvent(
            reply_id=self.state.reply_id,
            tool_call_id=tool_call.id,
            state=state,
        )

        self._update_tool_call_state(
            tool_call.id,
            ToolCallState.FINISHED,
        )

    # =======================================================================
    # Context management related methods
    # =======================================================================

    async def _split_context_for_compression(
        self,
        to_reserved_tokens: float,
        tools: list[dict],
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

        msg_index = len(self.state.context) - 1
        while msg_index >= 0:
            # Count the tokens when msgs after msg_index are reserved
            reserved_tokens = await self.model.count_tokens(
                system_msg + self.state.context[msg_index:],
                tools,
            )
            # If reserved tokens exceed the limit
            if reserved_tokens >= to_reserved_tokens:
                break
            msg_index -= 1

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

        # Adjust the block_index to avoid splitting tool call and result pairs.
        # Moving the boundary can bring another tool call into the compressed
        # part while leaving its result reserved, so repeat until it is stable.
        while True:
            # Check if the reserved part has tool results that don't have the
            # corresponding tool calls
            remain_result_ids = {}
            for i in range(
                len(boundary_msg_content) - 1,
                block_index,
                -1,
            ):
                block = boundary_msg_content[i]
                if isinstance(block, ToolResultBlock):
                    remain_result_ids[block.id] = i
                elif isinstance(block, ToolCallBlock):
                    remain_result_ids.pop(block.id, None)

            # All tool result blocks in the reserved part are paired.
            if not remain_result_ids:
                break

            # Move unmatched results into the compressed part and recheck,
            # because this move can split another tool call/result pair.
            new_block_index = max(remain_result_ids.values())

            if unfinished_block_indexes and new_block_index >= min(
                unfinished_block_indexes,
            ):
                # The move would compress an unfinished tool call, so reserve
                # the calls of the unmatched results instead
                block_index = (
                    min(
                        index
                        for index, block in enumerate(boundary_msg_content)
                        if isinstance(block, ToolCallBlock)
                        and block.id in remain_result_ids
                    )
                    - 1
                )
            else:
                block_index = new_block_index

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
        """Keep caches referenced by reserved Reads or successful Writes."""
        successful_writes = {
            result.id
            for msg in msgs_to_reserve
            for result in msg.get_content_blocks("tool_result")
            if result.name == "Write"
            and result.state == ToolResultState.SUCCESS
        }
        reserved_paths: set[str] = set()
        for msg in msgs_to_reserve:
            for block in msg.get_content_blocks("tool_call"):
                if block.name != "Read" and not (
                    block.name == "Write" and block.id in successful_writes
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

        # Use a copied block for token counting
        copied_tool_result = deepcopy(tool_result)

        # Normalized into content blocks
        if isinstance(copied_tool_result.output, str):
            copied_tool_result.output = [
                TextBlock(text=copied_tool_result.output),
            ]

        # Keep the longest prefix of whole blocks that fits the limit.
        boundary_index = 0
        budget_exhausted = False
        for i in range(len(copied_tool_result.output) - 1, 0, -1):
            copied_tool_result.output = tool_result.output[:i]
            cur_tokens = await self.model.count_tokens(
                [
                    AssistantMsg(
                        self.name,
                        content=copied_tool_result.output,
                    ),
                ],
                None,
            )
            if cur_tokens <= limit:
                boundary_index = i
                budget_exhausted = cur_tokens == limit
                break

        # The blocks to reserve and offload (deep copy to avoid
        # modifying original)
        reserved_blocks: list = [
            deepcopy(b) for b in tool_result.output[:boundary_index]
        ]
        offload_blocks: list = [
            deepcopy(b) for b in tool_result.output[boundary_index + 1 :]
        ]

        # Only split the next text block if there is still room for it.
        boundary_block = tool_result.output[boundary_index]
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
    async def _get_system_prompt(self) -> str:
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

        # Apply system_prompt middlewares sequentially (transformer pattern)
        for mw in self._system_prompt_middlewares:
            result = await mw.on_system_prompt(self, result)

        return result

    def _tool_selection_query(self) -> str | None:
        """Use the latest task, or its summary after context compression."""
        parts = []
        found_user = False
        for msg in reversed(self.state.context):
            text = msg.get_text_content()
            if text and (msg.role == "user" or not parts):
                parts.append(text)
            if msg.role == "user":
                found_user = True
                break
        if not found_user and self.state.summary:
            summary = UserMsg("user", self.state.summary).get_text_content()
            if summary:
                parts.append(summary)
        return "\n".join(reversed(parts)) or None

    @contextmanager
    def _tool_selection_step(
        self,
        tool_choice: ToolChoice | None,
    ) -> Iterator[None]:
        """Keep one selection snapshot for a reasoning step."""
        if self.tool_selector is None:
            yield
            return
        previous = self._selection_context
        scope = {
            "query": self._tool_selection_query(),
            "tool_choice": tool_choice,
        }
        self._selection_context = scope
        try:
            yield
        finally:
            if self._selection_context is scope:
                self._selection_context = previous

    async def _select_tool_schemas(
        self,
        messages: list[Msg],
        tools: list[dict],
        tool_choice: ToolChoice | None,
    ) -> list[dict]:
        """Select schemas against frozen input, preserving control tools.

        Model-call middleware can deliberately replace tools or the model
        afterwards; its modifications are outside this selection budget.
        """
        if self.tool_selector is None:
            return tools

        scope = self._selection_context
        if scope is not None and tool_choice is None:
            tool_choice = scope["tool_choice"]
        query = (
            scope["query"]
            if scope is not None
            else self._tool_selection_query()
        )
        names = {tool["function"]["name"] for tool in tools}
        control_names = (
            self.toolkit.builtin_meta_tool.tool.name,
            self.toolkit.builtin_skill_viewer.tool.name,
            _GenerateStructuredOutput.name,
            _COMPRESSION_TOOL_NAME,
        )
        required = list(self.required_tools) + [
            name for name in control_names if name in names
        ]
        key = json.dumps(
            [
                tools,
                tool_choice.model_dump() if tool_choice else None,
                required,
                self.max_tool_schema_tokens,
                id(self.model),
                id(self.tool_selector),
            ],
            sort_keys=True,
        )
        if scope is not None and scope.get("key") == key:
            self.last_tool_selection = deepcopy(scope["selection"])
            return deepcopy(self.last_tool_selection.tools)

        model = self.model
        frozen_messages = deepcopy(messages)
        base_tokens = await model.count_tokens(frozen_messages, [])

        async def count_tokens(schemas: list[dict]) -> int:
            """Count only the incremental cost of the candidate schemas."""
            return max(
                0,
                await model.count_tokens(frozen_messages, schemas)
                - base_tokens,
            )

        selection = await self.tool_selector.select(
            query,
            deepcopy(tools),
            count_tokens=count_tokens,
            max_tokens=self.max_tool_schema_tokens,
            required_tools=required,
            tool_choice=tool_choice,
        )
        self.last_tool_selection = deepcopy(selection)
        if scope is not None:
            scope.update(key=key, selection=deepcopy(selection))
        return deepcopy(selection.tools)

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

    async def _prepare_model_input(
        self,
        tool_choice: ToolChoice | None = None,
    ) -> dict[str, Any]:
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
        tools = await self._select_tool_schemas(messages, tools, tool_choice)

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
                try:
                    # Apply middleware to wrap the actual model() call
                    if not self._model_call_middlewares:
                        result = await model(
                            messages=messages,
                            tools=tools,
                            tool_choice=tool_choice,
                            **continuation_options(model),
                        )
                    else:
                        # pylint: disable=cell-var-from-loop
                        async def execute_chain(
                            index: int = 0,
                            current_model: ChatModelBase = model,
                            messages: list[Msg] = messages,
                            tools: list[dict] = tools,
                            tool_choice: ToolChoice = tool_choice,
                        ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
                            """Execute the model chain."""
                            if index >= len(self._model_call_middlewares):
                                return await current_model(
                                    messages=messages,
                                    tools=tools,
                                    tool_choice=tool_choice,
                                    **continuation_options(current_model),
                                )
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

                    if inspect.isasyncgen(result):
                        return self._observe_model_stream(result, model)
                    return result
                except Exception as e:
                    last_exception = e
                    if isinstance(e, ContentBlockedError):
                        # Custom models or middleware may consume a stream
                        # before returning. Honor any reported output rather
                        # than replaying a partially delivered response.
                        if e.partial_output or e.requires_review:
                            raise
                        if e.phase != ContentBlockedPhase.OUTPUT:
                            message = (
                                f"Model {model.model} blocked content for "
                                f"agent {self.name}; skipping retries with "
                                f"the same payload."
                            )
                            logger.warning(message)
                            break
                    # Only log a "Retrying" message when there's actually a
                    # next attempt left for this model. When ``max_retries=0``
                    # or the last retry has been used, the outer loop either
                    # falls over to the fallback or raises.
                    if attempt < self.model_config.max_retries:
                        logger.warning(
                            "Model %s call failed for agent %s. "
                            "Retrying (%d/%d)...",
                            model.model,
                            self.name,
                            attempt + 1,
                            self.model_config.max_retries,
                        )
                    else:
                        logger.warning(
                            "Model %s exhausted all %d attempt(s) "
                            "for agent %s.",
                            model.model,
                            self.model_config.max_retries + 1,
                            self.name,
                        )

        if last_exception:
            if isinstance(last_exception, ContentBlockedError):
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
        occur during consumption. At this point
        the agent's model-selection loop has returned, so this wrapper does
        not retry or switch fallback models, even before the first chunk.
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

    def _update_tool_call_state(
        self,
        tool_call_id: str,
        state: ToolCallState,
    ) -> None:
        """Update the tool call state. This function is to avoid the update
        not reflected in the context due to the shallow copy of the content
        blocks somewhere in the code.

        Args:
            tool_call_id (`str`):
                The tool call id to be updated.
            state (`ToolCallState`):
                The new state of the tool call.
        """
        last_msg = self.state.get_reply_message(self.name)
        if last_msg is None:
            return
        for block in last_msg.get_content_blocks():
            if isinstance(block, ToolCallBlock) and block.id == tool_call_id:
                block.state = state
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

        # A continued reply can alternate text and thinking in one frame.
        if thinking_blocks and any(b.continues_text for b in text_blocks):
            for _, group in groupby(chunk.content, key=type):
                part = ChatResponse(content=list(group), is_last=False)
                async for event in self._convert_chat_response_to_event(
                    block_ids,
                    part,
                ):
                    yield event
            return

        # Handle the thinking stream: continue/open or close.
        # A data-only chunk can arrive between deltas of the same thought.
        if thinking_blocks:
            # Generate a new thinking block id and start event
            if not block_ids.get("thinking"):
                block_ids["thinking"] = _generate_id()
                yield ThinkingBlockStartEvent(
                    reply_id=self.state.reply_id,
                    block_id=block_ids["thinking"],
                )
            # Generate the thinking delta event with the existing id
            yield ThinkingBlockDeltaEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
                delta="".join([_.thinking for _ in thinking_blocks]),
            )

        elif block_ids.get("thinking") and not data_blocks:
            yield ThinkingBlockEndEvent(
                reply_id=self.state.reply_id,
                block_id=block_ids["thinking"],
            )
            block_ids["thinking"] = None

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
