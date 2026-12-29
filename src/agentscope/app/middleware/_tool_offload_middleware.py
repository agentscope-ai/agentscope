# -*- coding: utf-8 -*-
"""Middleware that offloads long-running tool calls to background tasks.

When a tool times out, this middleware:

- Lets the underlying asyncio task keep running via
  :class:`BackgroundTaskManager` (the task is **never cancelled**).
- Yields a synthetic placeholder :class:`ToolResponse` so the agent
  loop unblocks immediately. The placeholder carries structured
  metadata (``background_task_id`` / ``tool_name`` / ``tool_state`` /
  ``offloaded_at``) so downstream consumers can distinguish it from a
  real tool success without parsing the placeholder text.
- On task completion, pushes the real result as a
  :class:`HintBlock` to the session's inbox via the message bus and
  enqueues a wakeup. From there the result follows the same path as a
  team message: :class:`InboxMiddleware` drains it into context on
  the next reasoning step (same run or a fresh wakeup-driven run),
  and :class:`WakeupDispatcher` ensures an idle session is started by
  some process.

The middleware no longer keeps its own pending-result store or
retrigger callback — both responsibilities now live in the
bus/wakeup infrastructure, which works correctly across processes.
"""
import asyncio
import json
import time
from contextlib import AsyncExitStack, aclosing, nullcontext
from copy import deepcopy
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    TYPE_CHECKING,
    cast,
)

from .._manager import BackgroundTaskManager
from ...middleware import MiddlewareBase
from ...exception import ToolGroupInactiveError, ToolNotFoundError
from ...tool import ToolChunk, ToolResponse
from ...message import (
    DataBlock,
    HintBlock,
    TextBlock,
    ToolResultBlock,
    ToolResultState,
)
from ...agent import Agent
from ...agent._compression import truncate_tool_result
from ...agent._tool_dispatch import wait_for_tool_dispatch
from ..message_bus import MessageBus, MessageBusKeys
from .._bus_ops import deliver_to_inbox
from ..._logging import logger

if TYPE_CHECKING:
    from ..storage import StorageBase


# Sentinel object used to signal end-of-stream in the drain queue.
_QUEUE_SENTINEL = object()

# Keep slow cleanup alive without holding the interrupted reply open.
_CANCEL_GRACE_SECS = 1.0
_CANCELLING_TASKS: set[asyncio.Task] = set()

_DELIVERY_RETRY_DELAYS = (0.25, 1.0)
_SUMMARY_MAX_LEN = 128


async def _collect_foreground(
    task: asyncio.Task[ToolResponse | None],
    queue: asyncio.Queue,
    timeout_secs: float,
) -> list[ToolChunk | ToolResponse] | None:
    """Collect foreground output, returning None only on offload timeout."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_secs
    items: list[ToolChunk | ToolResponse] = []
    while loop.time() < deadline:
        try:
            # On Python 3.11 wait_for can lose cancellation when its
            # inner task finishes on the same loop turn.
            async with asyncio.timeout_at(deadline):
                item = await queue.get()
        except asyncio.TimeoutError:
            return None
        except asyncio.CancelledError:
            task.cancel()
            try:
                await asyncio.wait([task], timeout=_CANCEL_GRACE_SECS)
            finally:
                # A second interrupt can also cut cleanup short.
                if not task.done():
                    _CANCELLING_TASKS.add(task)
                    task.add_done_callback(_CANCELLING_TASKS.discard)

            if not task.done() or task.cancelled():
                raise
            response = task.result()
            if (
                response is None
                or response.state != ToolResultState.INTERRUPTED
            ):
                raise

            # Preserve chunks queued before and during cancellation.
            while not queue.empty():
                item = queue.get_nowait()
                if isinstance(item, (ToolChunk, ToolResponse)):
                    items.append(item)
            return items

        if item is _QUEUE_SENTINEL:
            return items
        if isinstance(item, BaseException):
            task.cancel()
            raise item
        items.append(item)
        if isinstance(item, ToolResponse):
            return items
    return None


def _make_summary(tool_name: str, raw_input: str | None) -> str:
    """Generate a short human-readable summary for frontend display.

    The result is guaranteed to be at most :data:`_SUMMARY_MAX_LEN`
    characters. For dict-shaped JSON inputs, multiple key=value pairs
    are included up to the length budget.

    This truncates inputs without redacting secrets. Argument values,
    nested values, commands, and malformed-input snippets may contain
    sensitive data. The summary is stored in shared task snapshots and
    returned by the user-scoped background-task REST endpoints. Redis
    stores this field as plaintext; persistence to disk and backups depends
    on the deployment configuration.

    Args:
        tool_name (`str`):
            The tool name (always included as prefix).
        raw_input (`str | None`):
            The raw JSON-encoded tool input string.

    Returns:
        `str`:
            A concise summary such as ``Bash(command=ls -la, ...)``.
    """
    if not raw_input:
        return tool_name[:_SUMMARY_MAX_LEN]

    try:
        parsed: Any = json.loads(raw_input)
    except (json.JSONDecodeError, TypeError):
        snippet = raw_input[:64]
        suffix = "..." if len(raw_input) > 64 else ""
        result = f"{tool_name}({snippet}{suffix})"
        return result[:_SUMMARY_MAX_LEN]

    if not isinstance(parsed, dict) or not parsed:
        return tool_name[:_SUMMARY_MAX_LEN]

    prefix = f"{tool_name}("
    suffix = ")"
    budget = _SUMMARY_MAX_LEN - len(prefix) - len(suffix)
    if budget <= 0:
        return tool_name[:_SUMMARY_MAX_LEN]

    parts: list[str] = []
    used = 0
    for key, val in parsed.items():
        val_str = str(val)
        if len(val_str) > 40:
            val_str = val_str[:37] + "..."
        part = f"{key}={val_str}"
        separator_len = 2 if parts else 0
        if used + len(part) + separator_len > budget:
            parts.append("...")
            break
        parts.append(part)
        used += len(part) + separator_len

    return (prefix + ", ".join(parts) + suffix)[:_SUMMARY_MAX_LEN]


class ToolOffloadMiddleware(MiddlewareBase):  # pylint: disable=abstract-method
    """Middleware that offloads timed-out tool calls to background tasks.

    .. note::
        Tools with ``is_state_injected=True`` receive the live
        ``agent.state`` object. Offloading them could race on shared
        state, so they are always executed synchronously instead.

    Args:
        bg_manager (`BackgroundTaskManager`):
            Application-level background task manager. Used to register
            the running asyncio task so :class:`ToolStop` can target it.
        message_bus (`MessageBus`):
            Application message bus. The completion callback uses it to
            push the result HintBlock to the session's inbox and to
            enqueue a wakeup so an idle session is woken on any process.
        user_id (`str`):
            User id of the current request — included in the wakeup
            payload so the dispatcher can re-invoke ``ChatService.run``.
        agent_id (`str`):
            Agent record id (not the display name) — same purpose as
            ``user_id``.
        timeout_secs (`float`, defaults to ``10.0``):
            Maximum seconds to wait for a tool execution before
            offloading it to the background.
        tool_timeouts (`dict[str, float | None] | None`, optional):
            Override ``timeout_secs`` by tool name. A ``None`` entry keeps
            the tool in the foreground. A timeout cannot override a tool's
            ``is_offloadable=False`` setting.
        storage (`StorageBase | None`, optional):
            Session storage used to discard results after deletion.
        session_generation (`str | None`, optional):
            Generation of the session that started the tool.
    """

    def __init__(
        self,
        bg_manager: BackgroundTaskManager,
        message_bus: MessageBus,
        user_id: str,
        agent_id: str,
        timeout_secs: float = 10.0,
        *,
        tool_timeouts: dict[str, float | None] | None = None,
        storage: "StorageBase | None" = None,
        session_generation: str | None = None,
    ) -> None:
        """Bind dependencies.

        Args:
            bg_manager (`BackgroundTaskManager`):
                Application background task manager.
            message_bus (`MessageBus`):
                Application message bus.
            user_id (`str`):
                User id of the current request.
            agent_id (`str`):
                Agent record id (not the display name).
            timeout_secs (`float`, defaults to ``10.0``):
                Tool execution timeout before offloading to background.
            tool_timeouts (`dict[str, float | None] | None`, optional):
                Seconds to wait by tool name. A ``None`` entry disables
                offloading for that name.
            storage (`StorageBase | None`, optional):
                Session storage used to discard results after deletion.
            session_generation (`str | None`, optional):
                Reject results if a new session reuses the original ID.
        """
        self._bg_manager = bg_manager
        self._message_bus = message_bus
        self._user_id = user_id
        self._agent_id = agent_id
        self._timeout_secs = timeout_secs
        self._tool_timeouts = tool_timeouts or {}
        self._storage = storage
        self._session_generation = session_generation

    async def _deliver_result(
        self,
        session_id: str,
        build_hint: Callable[[], Awaitable[HintBlock]],
    ) -> None:
        """Retry only while the inbox append is known not to have started."""
        payload: dict | None = None

        async def _get_payload() -> dict:
            """Build the hint once, as building it may save a file."""
            nonlocal payload
            if payload is None:
                payload = (await build_hint()).model_dump(mode="json")
            return payload

        push_started = asyncio.Event()
        for delay in (*_DELIVERY_RETRY_DELAYS, None):
            try:
                await self._deliver_once(
                    session_id,
                    _get_payload,
                    push_started,
                )
                return
            except Exception:  # pylint: disable=broad-except
                if push_started.is_set() or delay is None:
                    raise
                logger.warning(
                    "Retrying background tool delivery before inbox write: "
                    "session_id=%s",
                    session_id,
                    exc_info=True,
                )
            # Release both locks before waiting and recheck the session.
            await asyncio.sleep(delay)

    async def _deliver_once(
        self,
        session_id: str,
        get_payload: Callable[[], Awaitable[dict]],
        push_started: asyncio.Event,
    ) -> None:
        """Serialize the session check and inbox write with deletion.

        Only the session's deletion cleans up a file saved for the payload,
        so the payload is built after the check.
        """
        async with (
            self._message_bus.acquire_lock(
                MessageBusKeys.session_config_lock(session_id),
            )
            if self._storage is not None
            else nullcontext()
        ):
            if self._storage is not None:
                session = await self._storage.get_session(
                    self._user_id,
                    self._agent_id,
                    session_id,
                )
                if session is None or (
                    self._session_generation is not None
                    and session.generation != self._session_generation
                ):
                    return
            await deliver_to_inbox(
                self._message_bus,
                user_id=self._user_id,
                session_id=session_id,
                agent_id=self._agent_id,
                payload=await get_payload(),
                session_generation=self._session_generation,
                push_started=push_started,
            )

    # ------------------------------------------------------------------
    # Middleware hooks
    # ------------------------------------------------------------------

    async def on_acting(  # type:ignore[override]
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Execute a tool with timeout; offload to background on expiry.

        The inner ``next_handler`` generator is wrapped in an
        :mod:`asyncio` task whose output is fed through a
        :class:`asyncio.Queue`.  Items are consumed with a rolling
        deadline.  If the deadline fires before the tool finishes:

        - The running task is **not** cancelled.
        - It is registered with :attr:`_bg_manager` so that
          :class:`ToolStop` can target it and shutdown can cancel it.
        - A separate watcher coroutine is spawned to await the task's
          completion and then push the result as a
          :class:`HintBlock` to the session inbox + enqueue a wakeup.
        - A synthetic :class:`~agentscope.tool.ToolResponse` notifying
          the agent of the background task id is yielded instead.

        Interrupting the reply requests cancellation of the foreground
        task. Forward the toolkit's ``INTERRUPTED`` result if it arrives
        within the cleanup grace period, otherwise propagate cancellation.

        .. note::
            State-injected tools, external tools and tools with
            ``is_offloadable=False`` always stay in the foreground.

        Args:
            agent (`Agent`):
                The executing agent.
            input_kwargs (`dict`):
                Acting input kwargs (contains ``tool_call``).
            next_handler (`Callable[..., AsyncGenerator]`):
                The downstream middleware or ``_acting_impl``.

        Yields:
            `ToolChunk | ToolResponse`:
                Normal results when the tool finishes in time, or a
                synthetic ``ToolResponse`` when offloaded.
        """
        tool_call = input_kwargs["tool_call"]

        # ----------------------------------------------------------------
        # Tool constraints take precedence over application timeouts.
        # - is_state_injected: the tool receives the live agent.state object;
        #   running it concurrently in a background task could cause race
        #   conditions on agent.state. For now, we fall back to synchronous
        #   execution. Once background tasks can be given an isolated state
        #   snapshot this guard should become a hard RuntimeError instead.
        # - is_external_tool: external tools wait for a human/external system
        #   to push a result back; offloading them makes no sense because the
        #   agent would lose track of the pending confirmation.
        # Match dispatch even when an inactive group has a namesake.
        try:
            tool = await agent.toolkit.check_tool_available(
                tool_call.name,
                agent.state.tool_context.activated_groups,
            )
        except (ToolGroupInactiveError, ToolNotFoundError):
            # Let the toolkit report unavailable tools in the foreground.
            tool = None
        timeout_secs = self._tool_timeouts.get(
            tool_call.name,
            self._timeout_secs,
        )
        if (
            timeout_secs is None
            or tool is None
            or tool.is_state_injected
            or tool.is_external_tool
            or not tool.is_offloadable
        ):
            async for item in next_handler(**input_kwargs):
                yield item
            return

        async with AsyncExitStack() as foreground:
            stream = self._offload(
                agent,
                input_kwargs,
                next_handler,
                foreground,
                timeout_secs,
            )
            async with aclosing(stream):
                async for item in stream:
                    yield item

    async def _offload(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
        foreground: AsyncExitStack,
        timeout_secs: float,
    ) -> AsyncGenerator:
        """Keep the foreground responsible until registration succeeds."""
        tool_call = input_kwargs["tool_call"]
        # ----------------------------------------------------------------
        # Wrap next_handler in a Task, draining output into a Queue
        # ----------------------------------------------------------------
        queue: asyncio.Queue | None

        async def _drain_to_queue() -> ToolResponse | None:
            """Drain output and return the terminal tool outcome."""
            response = None
            try:
                async for item in next_handler(**input_kwargs):
                    if isinstance(item, ToolResponse):
                        response = item
                    if queue is not None:
                        queue.put_nowait(item)
                    del item
            except Exception as exc:  # pylint: disable=broad-except
                if queue is not None:
                    queue.put_nowait(exc)
                response = ToolResponse(
                    id=tool_call.id,
                    state=ToolResultState.ERROR,
                    content=[TextBlock(text=str(exc))],
                )
            finally:
                if queue is not None:
                    queue.put_nowait(_QUEUE_SENTINEL)
            return response

        queue = asyncio.Queue()
        execution_started_at = time.time()
        drain_task: asyncio.Task = asyncio.create_task(_drain_to_queue())

        async def cancel_and_join() -> None:
            # Slow cleanup already outlived the foreground grace period.
            if drain_task in _CANCELLING_TASKS:
                return
            drain_task.cancel()
            await asyncio.gather(drain_task, return_exceptions=True)

        foreground.push_async_callback(cancel_and_join)
        await wait_for_tool_dispatch(drain_task)

        # ----------------------------------------------------------------
        # Consume items until the deadline or normal completion
        # ----------------------------------------------------------------
        try:
            items = await _collect_foreground(
                drain_task,
                queue,
                timeout_secs,
            )
        finally:
            # Offloaded tools and slow cancellation cleanup have no queue
            # consumer. Drop the queue before yielding or propagating.
            queue = None

        if items is not None:
            for item in items:
                yield item
            return

        # ----------------------------------------------------------------
        # Timeout path: register drain_task, spawn deliverer, yield synthetic
        # ----------------------------------------------------------------
        session_id = agent.state.session_id
        offloader = agent.offloader
        tool_name = tool_call.name

        logger.info(
            "Tool '%s' timed out after %s seconds, offloading to background: "
            "session_id=%s, agent_id=%s",
            tool_name,
            timeout_secs,
            session_id,
            agent.name,
        )

        # Fall back to the tool call id if no placeholder can be yielded.
        notification_id = tool_call.id

        async def _deliver_when_done() -> None:
            """Report delivery failures separately from tool execution."""
            try:
                response: ToolResponse | None = await drain_task
            except asyncio.CancelledError:
                logger.info(
                    "Background tool '%s' cancelled, skipping delivery: "
                    "session_id=%s",
                    tool_name,
                    session_id,
                )
                return
            except Exception:  # pylint: disable=broad-except
                logger.warning(
                    "Background tool '%s' failed, skipping delivery: "
                    "session_id=%s",
                    tool_name,
                    session_id,
                    exc_info=True,
                )
                return

            try:
                await _push_completion_to_inbox(response)
            except Exception:  # pylint: disable=broad-except
                logger.warning(
                    "Failed to deliver the completion of background tool "
                    "'%s': session_id=%s, task_id=%s",
                    tool_name,
                    session_id,
                    notification_id,
                    exc_info=True,
                )

        async def _push_completion_to_inbox(
            response: ToolResponse | None,
        ) -> None:
            """Build and deliver the completion hint."""
            outcome = "completed"
            if response is not None:
                if response.state in (
                    ToolResultState.ERROR,
                    ToolResultState.DENIED,
                ):
                    outcome = "failed"
                elif response.state == ToolResultState.INTERRUPTED:
                    outcome = "been cancelled"

            tool_call_id = tool_call.id

            hint_source = json.dumps(
                {
                    "label": "tool_output",
                    "sublabel": f"{tool_name} · {tool_call_id}",
                },
                ensure_ascii=False,
            )

            async def _build_hint() -> HintBlock:
                """Describe the outcome with the result within the limit."""
                if response is None or len(response.content) == 0:
                    return HintBlock(
                        hint=(
                            f"<system-notification>"
                            f"Tool '{tool_name}' running in background "
                            f"(id={notification_id}) has {outcome} "
                            f"with no output."
                            f"</system-notification>"
                        ),
                        source=hint_source,
                    )

                # The hint only needs content. Tool metadata can have keys
                # that are invalid for ToolResultBlock.
                result = await truncate_tool_result(
                    agent,
                    ToolResultBlock(
                        id=tool_call_id,
                        name=tool_name,
                        output=response.content,
                        state=response.state,
                    ),
                    session_id=session_id,
                    offloader=offloader,
                )
                # A list stays a list when it is truncated.
                content_blocks = cast(
                    list[TextBlock | DataBlock],
                    deepcopy(result.output),
                )

                prefix = (
                    f"<system-notification>"
                    f"Tool '{tool_name}' running in background "
                    f"(id={notification_id}) has {outcome}.\n\n"
                    f"Result:\n\n"
                )

                if isinstance(content_blocks[0], TextBlock):
                    content_blocks[0].text = prefix + content_blocks[0].text

                else:
                    content_blocks.insert(0, TextBlock(text=prefix))

                suffix = "</system-notification>"

                if isinstance(content_blocks[-1], TextBlock):
                    content_blocks[-1].text += suffix
                else:
                    content_blocks.append(
                        TextBlock(text=suffix),
                    )

                return HintBlock(
                    hint=content_blocks,
                    source=hint_source,
                )

            logger.info(
                "Background tool '%s' has %s: session_id=%s",
                tool_name,
                outcome,
                session_id,
            )
            await self._deliver_result(session_id, _build_hint)

        def _start_delivery() -> None:
            self._bg_manager.track_completion(
                asyncio.create_task(_deliver_when_done()),
            )

        try:
            task_id = await self._bg_manager.register_task(
                asyncio_task=drain_task,
                session_id=session_id,
                agent_id=self._agent_id,
                user_id=self._user_id,
                tool_name=tool_name,
                summary=_make_summary(tool_name, tool_call.input),
                execution_started_at=execution_started_at,
            )
        except BaseException:
            # A tool may already have finished while registration was pending.
            if drain_task.done():
                _start_delivery()
            raise
        notification_id = task_id
        foreground.pop_all()
        _start_delivery()

        logger.info(
            "Synthetic ToolResponse yielded for offloaded tool '%s': "
            "task_id=%s, session_id=%s, agent_id=%s",
            tool_name,
            task_id,
            session_id,
            agent.name,
        )

        placeholder_text = f"""<system-reminder>Tool '{tool_name}' is \
running in background (id={task_id}) for over {timeout_secs}s. \
You will be notified automatically when it finishes, so **DO NOT** poll, \
query, or wait for the result yourself. **DO NOT** call any waiting tool \
such as `bash sleep`. You have exactly two valid options:
1. Continue with other independent tasks and ignore this tool for now; or
2. If there is nothing else to do, simply give a text reply without calling \
any tool, which ends the current reasoning loop — just do nothing and end \
this run.
</system-reminder>"""

        # Identify background placeholders without parsing their text.
        offload_metadata = {
            "background_task_id": task_id,
            "tool_name": tool_name,
            "tool_state": "running",
            "offloaded_at": time.time(),
        }

        yield ToolChunk(
            content=[TextBlock(text=placeholder_text)],
            state=ToolResultState.SUCCESS,
            metadata=dict(offload_metadata),
        )

        yield ToolResponse(
            content=[TextBlock(text=placeholder_text)],
            state=ToolResultState.SUCCESS,
            id=tool_call.id,
            metadata=dict(offload_metadata),
        )
