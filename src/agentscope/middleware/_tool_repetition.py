# -*- coding: utf-8 -*-
"""Advisory hints for repeated successful tool observations."""
import hashlib
import json
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Literal,
    NoReturn,
    Sequence,
    TYPE_CHECKING,
)

from pydantic import BaseModel, Field, ValidationError

from ._base import MiddlewareBase
from ..event import HintBlockEvent, ReplyStartEvent, ToolResultEndEvent
from ..message import HintBlock, TextBlock, ToolResultState

if TYPE_CHECKING:
    from ..agent import Agent


_HINT_SOURCE = '{"label": "Tool observations", "sublabel": "Repeated text"}'
_HINT = (
    "Recent reasoning rounds repeated the same recorded tool request and "
    "received identical text. Review the recent results and consider "
    "changing the query, trying another approach, or summarizing the "
    "available evidence. This observation does not prove that the overall "
    "task has made no progress."
)


class _Observation(BaseModel):
    """One completed call, retaining fingerprints rather than payloads."""

    call: str
    step: int = Field(ge=0)
    action: str | None = None
    outcome: str | None = None


class _ReplyObservations(BaseModel):
    """Bounded, serializable observations for one logical reply."""

    version: Literal[1] = 1
    reply_id: str
    step: int = Field(default=0, ge=0)
    hinted: bool = False
    window: list[_Observation] = Field(default_factory=list)


def _fingerprint(value: Any) -> str:
    """Compare JSON content without retaining its original text."""
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def _reject_constant(value: str) -> NoReturn:
    """Reject NaN and infinity rather than normalizing invalid inputs."""
    raise ValueError(f"Non-finite JSON number: {value}")


def _request_key(name: str, arguments: str) -> str | None:
    """Match strict JSON objects while retaining value and array order."""
    try:
        parsed = json.loads(arguments, parse_constant=_reject_constant)
        return (
            _fingerprint([name, parsed]) if isinstance(parsed, dict) else None
        )
    except (TypeError, ValueError):
        return None


def _text_key(output: str | list) -> str | None:
    """Ignore generated block identities, but preserve textual structure."""
    if isinstance(output, str):
        return _fingerprint([[output, False]])
    if all(isinstance(block, TextBlock) for block in output):
        return _fingerprint(
            [[block.text, block.continues_text] for block in output],
        )
    return None


def _is_repeated(window: list[_Observation], threshold: int) -> bool:
    """Count distinct passes since the latest change for each request."""
    outcomes: dict[str, str] = {}
    steps: dict[str, set[int]] = {}
    closed: set[str] = set()
    for observation in reversed(window):
        action = observation.action
        if action is None or action in closed:
            continue
        if action not in outcomes:
            if observation.outcome is None:
                closed.add(action)
                continue
            outcomes[action] = observation.outcome
            steps[action] = set()
        if observation.outcome != outcomes[action]:
            closed.add(action)
            continue
        steps[action].add(observation.step)
        if len(steps[action]) >= threshold:
            return True
    return False


def _retire_hints(agent: "Agent") -> None:
    """Retire only this middleware's marked blocks, preserving real content."""
    kept = []
    for message in agent.state.context:
        if isinstance(message.content, list):
            remaining = [
                block
                for block in message.content
                if not (
                    isinstance(block, HintBlock)
                    and block.source == _HINT_SOURCE
                )
            ]
            if len(remaining) != len(message.content):
                if not remaining:
                    continue
                message.content = remaining
        kept.append(message)
    agent.state.context[:] = kept


class ToolRepetitionHintMiddleware(MiddlewareBase):
    """Hint once when selected requests keep returning the same text.

    Observes completed tool results in delivery order. Matching requests
    have the same recorded tool name and equivalent JSON object arguments;
    matching observations have identical text and block structure. Only
    successful, text-only results count. Matches must span distinct
    reasoning passes, so one parallel batch cannot trigger the hint alone.

    State lives in ``AgentState.middle_context``, isolated by agent and
    logical reply, and survives HITL resume, serialization and compression.
    Install at most one instance of this class per agent. An instance may
    be shared by different agents because it holds configuration only.

    This is an advisory observation, not a progress oracle or an execution
    limit. It neither blocks tools nor changes ``tool_choice``. Metadata,
    omitted output and actual invocation rewrites are not compared; only
    the recorded requests and bounded text in context are observed. Inner
    middleware that hides completion events can reduce coverage.
    """

    def __init__(
        self,
        tool_names: Sequence[str],
        *,
        window_size: int = 6,
        repeat_threshold: int = 4,
    ) -> None:
        """Configure explicitly selected query tools and the window.

        Args:
            tool_names: Non-empty sequence of names to observe. The caller
                selects suitable query tools; this grants no permissions.
            window_size: Maximum number of completed results to remember,
                including non-matching results. Must be at least two.
            repeat_threshold: Number of distinct reasoning passes with the
                same successful observation, between two and window_size.

        Raises:
            TypeError: Names or window parameters have invalid types.
            ValueError: Names are empty or window bounds are invalid.
        """
        if isinstance(tool_names, (str, bytes)) or not isinstance(
            tool_names,
            Sequence,
        ):
            raise TypeError("tool_names must be a sequence of strings")
        if any(not isinstance(name, str) for name in tool_names):
            raise TypeError("tool_names must contain only strings")
        if not tool_names or any(not name.strip() for name in tool_names):
            raise ValueError("tool_names must contain non-empty names")
        if any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in (window_size, repeat_threshold)
        ):
            raise TypeError(
                "window_size and repeat_threshold must be integers",
            )
        if not 2 <= repeat_threshold <= window_size:
            raise ValueError("require 2 <= repeat_threshold <= window_size")
        self._tool_names = frozenset(tool_names)
        self._window_size = window_size
        self._repeat_threshold = repeat_threshold

    def _state(self, agent: "Agent", key: str) -> _ReplyObservations:
        """Restore this reply or start cold when no compatible state exists."""
        try:
            state = _ReplyObservations.model_validate(
                agent.state.middle_context.get(key),
            )
            if state.reply_id == agent.state.reply_id:
                state.window = state.window[-self._window_size :]
                return state
        except ValidationError:
            pass
        _retire_hints(agent)
        return _ReplyObservations(reply_id=agent.state.reply_id)

    def _observe(
        self,
        agent: "Agent",
        state: _ReplyObservations,
        event: ToolResultEndEvent,
    ) -> None:
        """Read committed blocks without rediscovering tools or calling MCP."""
        call_key = _fingerprint(event.tool_call_id)
        if any(item.call == call_key for item in state.window):
            return
        observation = _Observation(call=call_key, step=state.step)
        message = agent.state.get_reply_message(agent.name)
        if message is not None:
            call = next(
                (
                    item
                    for item in message.get_content_blocks("tool_call")
                    if item.id == event.tool_call_id
                ),
                None,
            )
            result = next(
                (
                    item
                    for item in message.get_content_blocks("tool_result")
                    if item.id == event.tool_call_id
                ),
                None,
            )
            if call is not None and call.name in self._tool_names:
                observation.action = _request_key(call.name, call.input)
                if (
                    result is not None
                    and event.state == ToolResultState.SUCCESS
                    and result.state == ToolResultState.SUCCESS
                ):
                    observation.outcome = _text_key(result.output)
        state.window = (state.window + [observation])[-self._window_size :]

    async def on_reply(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Observe committed results and retain state until a new reply."""
        key = await self.get_middleware_key()
        async for event in next_handler(**input_kwargs):
            if (
                isinstance(event, ReplyStartEvent)
                and event.reply_id == agent.state.reply_id
            ):
                _retire_hints(agent)
                state = _ReplyObservations(reply_id=event.reply_id)
                agent.state.middle_context[key] = state.model_dump(mode="json")
            elif (
                isinstance(event, ToolResultEndEvent)
                and event.reply_id == agent.state.reply_id
            ):
                state = self._state(agent, key)
                self._observe(agent, state, event)
                agent.state.middle_context[key] = state.model_dump(mode="json")
            yield event

    async def on_reasoning(
        self,
        agent: "Agent",
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Append one hint before reasoning without changing tool selection."""
        key = await self.get_middleware_key()
        state = self._state(agent, key)
        hint = None
        if not state.hinted and _is_repeated(
            state.window,
            self._repeat_threshold,
        ):
            hint = HintBlock(hint=_HINT, source=_HINT_SOURCE)
            agent.state.append_context(agent.name, [hint])
            state.hinted = True
        state.step += 1
        agent.state.middle_context[key] = state.model_dump(mode="json")
        if hint is not None:
            yield HintBlockEvent(
                reply_id=agent.state.reply_id,
                block_id=hint.id,
                source=hint.source,
                hint=hint.hint,
            )
        async for event in next_handler(**input_kwargs):
            yield event
