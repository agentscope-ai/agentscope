# -*- coding: utf-8 -*-
"""Live hard restrictions survive approval waits and scheduled execution."""
# pylint: disable=protected-access,cell-var-from-loop
import asyncio
from contextlib import AsyncExitStack
from dataclasses import replace
from itertools import product
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from permission_review_test import _review, _tool
from realtime_agent_test import ScriptedModel
from realtime_delegation_test import _create_live_agent
from service_scheduler_test import _SchedulerFireTestBase, _make_record
from schedule_router_test import _Scheduler
from utils import MockModel

from agentscope.agent import Agent, InjectionConfig, ReActConfig, RealtimeAgent
from agentscope.app._client_external_tool import (
    ClientExternalTool,
    ClientExternalToolDefinition,
)
from agentscope.app._manager._scheduler._tools._schedule_create import (
    ScheduleCreate,
)
from agentscope.app._service._session_permissions import (
    refresh_session_permissions,
)
from agentscope.app.message_bus import MessageBusKeys
from agentscope.app.middleware import InboxMiddleware
from agentscope.app.storage import ScheduleRecord, TeamData, TeamRecord
from agentscope.app._router._schedule import update_schedule
from agentscope.app._router._schema._schedule import UpdateScheduleRequest
from agentscope.event import (
    HintBlockEvent,
    ReplyEndEvent,
    ReplyStartEvent,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
)
from agentscope.message import (
    AssistantMsg,
    HintBlock,
    TextBlock,
    ToolCallBlock,
    ToolResultState,
)
from agentscope.model import ChatResponse
from agentscope.permission import (
    AdditionalWorkingDirectory,
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
    PermissionRule,
)
from agentscope.state import AgentState
from agentscope.tool import Bash, FunctionTool, Read, Toolkit


def _deny(name: str) -> PermissionRule:
    """Build an explicit whole-tool prohibition from the parent session."""
    return PermissionRule(
        tool_name=name,
        rule_content=None,
        behavior=PermissionBehavior.DENY,
        source="session",
    )


class LiveApprovalLimitsTest(IsolatedAsyncioTestCase):
    """A review result never overrides restrictions added while waiting."""

    async def test_directory_removal_invalidates_review(self) -> None:
        """Directory changes invalidate a pending review."""
        for remove, interactive in product((False, True), repeat=2):
            policy = PermissionContext(
                mode=PermissionMode.AUTO,
                interactive=interactive,
            )
            dirs = policy.working_directories
            for path in ("first", "second"):
                dirs[path] = AdditionalWorkingDirectory(
                    path=path,
                    source="session",
                )

            async def review(request: dict) -> object:
                self.assertEqual(
                    request["working_directories"],
                    ["first", "second"],
                )
                first = dirs.pop("first")
                if not remove:
                    dirs["first"] = first
                return _review()

            engine = PermissionEngine(policy, reviewer=review)
            result = await engine.check_permission(_tool(), {})
            expected = PermissionBehavior.ALLOW
            if remove:
                expected = (
                    PermissionBehavior.ASK
                    if interactive
                    else PermissionBehavior.DENY
                )
            self.assertEqual(result.behavior, expected)

    async def test_mode_changes_discard_stale_auto_results(self) -> None:
        """Current modes handle approval, denial, and failed old reviews."""
        for mode, interactive, replaced, outcome, policy in product(
            (PermissionMode.ASK, PermissionMode.BYPASS),
            (True, False),
            (True, False),
            ("allow", "deny", "error"),
            ("pending", "allow", "deny"),
        ):
            with self.subTest(
                mode=mode,
                interactive=interactive,
                replaced=replaced,
                outcome=outcome,
                policy=policy,
            ):
                started = asyncio.Event()
                release = asyncio.Event()

                async def review(_request: dict) -> object:
                    started.set()
                    await release.wait()
                    if outcome == "error":
                        raise ValueError("Review failed")
                    return _review(policy_violation=outcome == "deny")

                reviewer = AsyncMock(side_effect=review)
                engine = PermissionEngine(
                    PermissionContext(mode=PermissionMode.AUTO),
                    reviewer=reviewer,
                )
                tool = _tool()
                task = asyncio.create_task(engine.check_permission(tool, {}))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    if replaced:
                        engine.context = engine.context.model_copy(deep=True)
                    engine.context.mode = mode
                    engine.context.interactive = interactive
                    engine.context.read_only = policy == "deny"
                    if policy == "allow":
                        tool.check_permissions.return_value = (
                            PermissionDecision(
                                behavior=PermissionBehavior.ALLOW,
                                message="Granted by current policy",
                            )
                        )
                finally:
                    release.set()
                decision = await asyncio.wait_for(task, timeout=2)
                expected = await PermissionEngine(
                    engine.context,
                ).check_permission(tool, {})
                self.assertEqual(
                    (decision, reviewer.await_count, decision.review),
                    (expected, 1, None),
                )

    async def test_changed_approval_basis_invalidates_old_allow(self) -> None:
        """Mutable safety checks and rules cannot reuse an earlier review."""
        for interactive, masked, change in product(
            (True, False),
            (True, False),
            (
                "safety_ask",
                "message",
                "reason",
                "safety_flag",
                "ask_rule",
                "mutated_rule",
                "unchanged",
                "suggestions",
                "other_tool_rule",
            ),
        ):
            with self.subTest(
                interactive=interactive,
                masked=masked,
                change=change,
            ):
                started = asyncio.Event()
                release = asyncio.Event()

                async def review(_request: dict) -> object:
                    started.set()
                    await release.wait()
                    return _review()

                reviewer = AsyncMock(side_effect=review)
                engine = PermissionEngine(
                    PermissionContext(
                        mode=PermissionMode.AUTO,
                        interactive=interactive,
                    ),
                    reviewer=reviewer,
                )
                tool = _tool()
                original = tool.check_permissions.return_value
                if change in ("message", "reason", "safety_flag"):
                    original.behavior = PermissionBehavior.ASK
                rule = PermissionRule(
                    tool_name=tool.name,
                    rule_content=None,
                    behavior=PermissionBehavior.ASK,
                    source="session",
                )
                if masked or change == "mutated_rule":
                    engine.add_rule(rule)
                task = asyncio.create_task(engine.check_permission(tool, {}))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    if change == "safety_ask":
                        original.behavior = PermissionBehavior.ASK
                        original.bypass_immune = True
                        original.message = "Destination now requires approval"
                    elif change == "message":
                        original.message = "New sensitive destination"
                    elif change == "reason":
                        original.decision_reason = "New disclosure risk"
                    elif change == "safety_flag":
                        original.bypass_immune = True
                    elif change == "ask_rule":
                        engine.add_rule(
                            rule.model_copy(
                                update={"rule_content": "new destination"},
                            ),
                        )
                    elif change == "mutated_rule":
                        rule.source = "updated policy"
                    elif change == "suggestions":
                        original.suggested_rules = [rule]
                        tool.generate_suggestions.return_value = [rule]
                    elif change == "other_tool_rule":
                        engine.add_rule(
                            rule.model_copy(update={"tool_name": "Other"}),
                        )
                finally:
                    release.set()
                decision = await asyncio.wait_for(task, timeout=2)
                changed = change not in (
                    "unchanged",
                    "suggestions",
                    "other_tool_rule",
                )
                self.assertEqual(
                    (decision.behavior, decision.review, reviewer.await_count),
                    (
                        PermissionBehavior.ASK
                        if interactive and changed
                        else PermissionBehavior.DENY
                        if changed
                        else PermissionBehavior.ALLOW,
                        None if changed else _review(),
                        1,
                    ),
                )
                if changed:
                    current, _ = await engine._evaluate(tool, {})
                    expected = replace(
                        current,
                        suggested_rules=tool.generate_suggestions.return_value,
                        decision_reason=(
                            "Approval requirements changed during automatic "
                            "review; user approval is required. "
                            f"{current.decision_reason or ''}"
                        ).strip(),
                        review=None,
                    )
                    if not interactive:
                        expected = replace(
                            expected,
                            behavior=PermissionBehavior.DENY,
                            message=(
                                f"Permission denied for {tool.name}: "
                                "no user is available to approve "
                                "this operation"
                            ),
                            decision_reason=(
                                "Unattended approval denied. "
                                f"{expected.decision_reason}"
                            ),
                        )
                    self.assertEqual(decision, expected)

    async def test_engine_rechecks_after_review(self) -> None:
        """Check mutated and replaced contexts, including tool hard denials."""
        for replace_context, restriction in product(
            (False, True),
            ("read_only", "deny_rule", "tool_deny", "unchanged"),
        ):
            with self.subTest(
                replacement=replace_context,
                restriction=restriction,
            ):
                started = asyncio.Event()
                release = asyncio.Event()

                async def review(_request: dict) -> object:
                    started.set()
                    await release.wait()
                    return _review()

                reviewer = AsyncMock(side_effect=review)
                engine = PermissionEngine(
                    PermissionContext(mode=PermissionMode.AUTO),
                    reviewer=reviewer,
                )
                tool = _tool()
                task = asyncio.create_task(engine.check_permission(tool, {}))
                try:
                    await asyncio.wait_for(started.wait(), timeout=2)
                    if replace_context:
                        engine.context = engine.context.model_copy(deep=True)
                    if restriction == "read_only":
                        engine.context.read_only = True
                    elif restriction == "deny_rule":
                        engine.context.deny_rules = {
                            tool.name: [_deny(tool.name)],
                        }
                    elif restriction == "tool_deny":
                        tool.check_permissions.return_value = (
                            PermissionDecision(
                                behavior=PermissionBehavior.DENY,
                                message="Tool became unavailable",
                            )
                        )
                finally:
                    release.set()
                decision = await asyncio.wait_for(task, timeout=2)
                self.assertEqual(
                    (decision.behavior, reviewer.await_count),
                    (
                        PermissionBehavior.ALLOW
                        if restriction == "unchanged"
                        else PermissionBehavior.DENY,
                        1,
                    ),
                )
                if restriction != "unchanged":
                    expected, _ = await engine._evaluate(tool, {})
                    self.assertEqual(decision, expected)
                else:
                    self.assertEqual(decision.review, _review())

    async def test_auto_grant_invalidated_during_dispatch_guard(self) -> None:
        """Check both mode changes and live parent limits after the guard."""
        for delegated, mode, limit in (
            (False, PermissionMode.ASK, None),
            (False, PermissionMode.ASK, "read_only"),
            (False, PermissionMode.BYPASS, "read_only"),
            (True, PermissionMode.AUTO, "read_only"),
            (True, PermissionMode.AUTO, "deny"),
        ):
            with self.subTest(delegated=delegated, mode=mode, limit=limit):
                executed = []

                def write() -> str:
                    executed.append(True)
                    return "written"

                toolkit = Toolkit(tools=[FunctionTool(write)])
                if delegated:
                    live = _create_live_agent(MockModel(), toolkit)
                    self.addAsyncCleanup(live.close)
                    state = live.state
                    state.permission_context.mode = PermissionMode.AUTO
                    with patch.object(live, "_schedule_client_delegation"):
                        live._start_client_delegation("task")
                    agent = live._delegations["task"].agent
                    assert agent is not None
                else:
                    agent = Agent(
                        "agent",
                        "Help",
                        MockModel(),
                        toolkit=toolkit,
                    )
                    state = agent.state
                    state.permission_context.mode = PermissionMode.AUTO

                async def guard(_trigger: str | None) -> bool:
                    state.permission_context = PermissionContext(
                        mode=mode,
                        read_only=limit == "read_only",
                        deny_rules={"write": [_deny("write")]}
                        if limit == "deny"
                        else {},
                    )
                    return True

                state._permission_guard = guard
                reviewer = AsyncMock(return_value=_review())
                agent._engine.reviewer = reviewer
                call = ToolCallBlock(id="one", name="write", input="{}")
                agent.state.append_context(agent.name, [call])
                events = [
                    type(e) async for e in agent._execute_tool_call(call)
                ]
                self.assertEqual(
                    (events, executed, reviewer.await_count),
                    ([RequireUserConfirmEvent], [], 1),
                )

    async def test_policy_changes_during_final_rule_match(self) -> None:
        """A suspended allow rule cannot override a new hard restriction."""
        for realtime, mode in product(
            (False, True),
            (PermissionMode.ASK, PermissionMode.BYPASS),
        ):
            with self.subTest(realtime=realtime, mode=mode):
                executed = []

                def write() -> str:
                    executed.append(True)
                    return "written"

                tool = FunctionTool(write)
                agent_class = RealtimeAgent if realtime else Agent
                agent = agent_class(
                    "agent",
                    "Help",
                    ScriptedModel([[]]) if realtime else MockModel(),
                    toolkit=Toolkit(tools=[tool]),
                )
                policy = agent.state.permission_context
                policy.mode = mode
                policy.interactive = False
                agent._engine.add_rule(
                    PermissionRule(
                        tool_name=tool.name,
                        rule_content="match",
                        behavior=PermissionBehavior.ALLOW,
                        source="session",
                    ),
                )

                async def match(*_args: object) -> bool:
                    if matcher.await_count == 2:
                        await asyncio.sleep(0)
                        if mode == PermissionMode.ASK:
                            agent.state.permission_context = PermissionContext(
                                read_only=True,
                                interactive=False,
                            )
                        else:
                            agent._engine.add_rule(_deny(tool.name))
                    return True

                matcher = AsyncMock(side_effect=match)
                tool.match_rule = matcher
                call = ToolCallBlock(id="call", name=tool.name, input="{}")
                agent.state.append_context(agent.name, [call])
                if realtime:
                    async with agent:
                        agent._reply_id = agent.state.context[-1].id
                        await agent._run_tool(agent._reply_id, call)
                else:
                    async for _ in agent._execute_tool_call(call):
                        pass
                (result,) = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
                self.assertEqual(
                    (matcher.await_count, executed, result.state),
                    (2, [], "denied"),
                )

    async def test_agents_rebind_before_execution(self) -> None:
        """Replacing live state during review blocks actual tool execution."""
        for realtime, restriction in product(
            (False, True),
            (
                "read_only",
                "deny_rule",
                "ask",
                "ask_unattended",
                "bypass",
                "safety_ask",
                "safety_ask_unattended",
                "new_ask_rule",
                "new_ask_rule_unattended",
            ),
        ):
            with self.subTest(realtime=realtime, restriction=restriction):
                executed = []
                started = asyncio.Event()
                release = asyncio.Event()

                def write() -> str:
                    executed.append(True)
                    return "written"

                async def review(_request: dict) -> object:
                    started.set()
                    await release.wait()
                    return _review()

                reviewer = AsyncMock(side_effect=review)
                tool = FunctionTool(write, is_read_only=False)
                cached = PermissionDecision(
                    behavior=PermissionBehavior.PASSTHROUGH,
                    message="Initial tool check",
                )
                if restriction.startswith("safety_ask"):
                    tool.check_permissions = AsyncMock(return_value=cached)
                agent_class = RealtimeAgent if realtime else Agent
                agent = agent_class(
                    "agent",
                    "Help",
                    ScriptedModel([[]]) if realtime else MockModel(),
                    toolkit=Toolkit(tools=[tool]),
                    state=AgentState(
                        permission_context=PermissionContext(
                            mode=PermissionMode.AUTO,
                        ),
                    ),
                    permission_reviewer=reviewer,
                )
                call = ToolCallBlock(id="call", name=tool.name, input="{}")
                results = []

                async def execute() -> None:
                    if realtime:
                        message = AssistantMsg(name=agent.name, content=[call])
                        agent.state.context.append(message)
                        agent._reply_id = message.id
                        await agent._run_tool(message.id, call)
                    else:
                        async for event in agent._execute_tool_call(call):
                            if isinstance(event, ToolResultEndEvent):
                                results.append(event.state)
                            elif isinstance(event, RequireUserConfirmEvent):
                                results.append("asking")

                ask = AsyncMock(return_value=False)
                async with AsyncExitStack() as stack:
                    if realtime:
                        await stack.enter_async_context(agent)
                        stack.enter_context(
                            patch.object(agent, "_ask_user", ask),
                        )
                    task = asyncio.create_task(execute())
                    try:
                        await asyncio.wait_for(started.wait(), timeout=2)
                        if restriction.startswith("safety_ask"):
                            cached.behavior = PermissionBehavior.ASK
                            cached.bypass_immune = True
                            cached.message = (
                                "Confirm the sensitive destination"
                            )
                        agent.state.permission_context = PermissionContext(
                            mode=PermissionMode.ASK
                            if restriction.startswith("ask")
                            else PermissionMode.BYPASS
                            if restriction == "bypass"
                            else PermissionMode.AUTO,
                            interactive=not restriction.endswith("unattended"),
                            read_only=restriction == "read_only",
                            deny_rules={tool.name: [_deny(tool.name)]}
                            if restriction == "deny_rule"
                            else {},
                            ask_rules={
                                tool.name: [
                                    PermissionRule(
                                        tool_name=tool.name,
                                        rule_content=None,
                                        behavior=PermissionBehavior.ASK,
                                        source="session",
                                    ),
                                ],
                            }
                            if restriction.startswith("new_ask_rule")
                            else {},
                        )
                    finally:
                        release.set()
                    await asyncio.wait_for(task, timeout=2)
                self.assertEqual(
                    (executed, reviewer.await_count),
                    ([True] if restriction == "bypass" else [], 1),
                )
                if realtime:
                    self.assertEqual(
                        ask.await_count,
                        int(
                            restriction
                            in ("ask", "safety_ask", "new_ask_rule"),
                        ),
                    )
                else:
                    self.assertEqual(
                        results,
                        ["asking"]
                        if restriction in ("ask", "safety_ask", "new_ask_rule")
                        else [ToolResultState.SUCCESS]
                        if restriction == "bypass"
                        else [ToolResultState.DENIED],
                    )


class ScheduledDenyInheritanceTest(_SchedulerFireTestBase):
    """Inherited rules survive storage and fresh or reused schedule runs."""

    async def test_stale_callback_cannot_create_a_session(self) -> None:
        """Reject a superseded callback before selecting a workspace."""
        for change in (
            {"cron_expression": "30 8 * * *"},
            {"timezone": "Asia/Shanghai"},
            {"stateful": False},
            {"enabled": False},
            {"description": "New task"},
        ):
            with self.subTest(change=change):
                record = _make_record(stateful=True)
                record.data.timezone = "UTC"
                await self.storage.upsert_schedule("u", record)
                old = self.manager._build_trigger(record)
                await update_schedule(
                    record.id,
                    UpdateScheduleRequest.model_validate(change),
                    "u",
                    self.storage,
                    _Scheduler(),
                    self.bus,
                )
                await old()
                self.assertEqual(
                    (
                        await self.storage.list_sessions_by_schedule(
                            "u",
                            record.id,
                        ),
                        await self.bus.dequeue_wakeups(max_count=10),
                    ),
                    ([], []),
                )

    async def test_schedule_changes_before_inbox_delivery(self) -> None:
        """Old work cannot borrow a new task or a more permissive mode."""
        for stateful, change in product(
            (False, True),
            (
                "description",
                "permission",
                "rename",
                "cron",
                "timezone",
                "stateful",
            ),
        ):
            with self.subTest(stateful=stateful, change=change):
                record = _make_record(stateful=stateful, description="A")
                record.data.permission_mode = PermissionMode.ASK
                record.data.timezone = "UTC"
                await self.storage.upsert_schedule("u", record)
                await self.manager._build_trigger(record)()
                patch_body = {
                    "cron": {"cron_expression": "30 8 * * *"},
                    "timezone": {"timezone": "Asia/Shanghai"},
                    "stateful": {"stateful": not stateful},
                    "description": {"description": "B"},
                    "permission": {"permission_mode": "bypass"},
                    "rename": {"name": "New name"},
                }[change]
                await update_schedule(
                    record.id,
                    UpdateScheduleRequest(**patch_body),
                    "u",
                    self.storage,
                    _Scheduler(),
                    self.bus,
                )
                self.assertEqual(
                    await self._consume_fires(record),
                    (["<scheduled-task>\nA\n</scheduled-task>"], 1)
                    if change == "rename"
                    else ([], 0),
                )

    async def test_schedule_backlog_preserves_current_fires(self) -> None:
        """Each fire in the same session carries its own approval basis."""
        record = _make_record(stateful=True, description="Old")
        await self.storage.upsert_schedule("u", record)
        old = self.manager._build_trigger(record)
        await old()
        (session,) = await self.storage.list_sessions_by_schedule(
            "u",
            record.id,
        )
        await refresh_session_permissions(self.storage, "u", session)
        session.state.session_id = session.id
        updated = await update_schedule(
            record.id,
            UpdateScheduleRequest(description="New", permission_mode="bypass"),
            "u",
            self.storage,
            _Scheduler(),
            self.bus,
        )
        new = self.manager._build_trigger(updated)
        await new()
        await old()
        await new()
        for text in ("<scheduled-task>\nLegacy\n</scheduled-task>", "Note"):
            await self.bus.queue_push(
                MessageBusKeys.inbox(session.id),
                HintBlock(hint=text).model_dump(mode="json"),
            )

        # The old consumer must hand the queue back to the next run.
        inbox = InboxMiddleware(self.bus)
        agent = Agent(
            "agent",
            "Help",
            MockModel(),
            state=session.state,
            middlewares=[inbox],
        )
        self.assertEqual(
            ([e async for e in agent.reply_stream(None)], inbox.needs_refresh),
            ([], True),
        )
        self.assertEqual(
            await self._consume_fires(record),
            (["<scheduled-task>\nNew\n</scheduled-task>"] * 2 + ["Note"], 1),
        )

    async def test_reschedule_after_reply_start(self) -> None:
        """Leave a fresh fire queued when the old consumer is stale."""
        record = _make_record(stateful=True)
        await self.storage.upsert_schedule("u", record)
        await self.manager._build_trigger(record)()
        agent, model, inbox = await self._schedule_agent(record)
        async for event in agent.reply_stream(None):
            if isinstance(event, ReplyStartEvent):
                updated = await update_schedule(
                    record.id,
                    UpdateScheduleRequest(cron_expression="30 8 * * *"),
                    "u",
                    self.storage,
                    _Scheduler(),
                    self.bus,
                )
                await self.manager._build_trigger(updated)()
        self.assertEqual((model.cnt, inbox.needs_refresh), (0, True))
        hints, calls = await self._consume_fires(record)
        self.assertEqual((len(hints), calls), (1, 1))

    async def test_schedule_changes_after_reply_start(self) -> None:
        """A stale wakeup must not send prior history to the model."""
        for propagate, refire in product((False, True), repeat=2):
            with self.subTest(propagate=propagate, refire=refire):
                await self._change_after_reply_start(propagate, refire)

    async def _change_after_reply_start(
        self,
        propagate: bool,
        refire: bool,
    ) -> None:
        record = _make_record(stateful=True, description="A")
        await self.storage.upsert_schedule("u", record)
        await self.manager._build_trigger(record)()
        agent, model, inbox = await self._schedule_agent(record, propagate)
        agent.state.context.append(AssistantMsg("agent", "prior reply"))
        history = [msg.model_dump() for msg in agent.state.context]
        events = []
        async for event in agent.reply_stream(None):
            events.append(event)
            if isinstance(event, ReplyStartEvent):
                updated = await update_schedule(
                    record.id,
                    UpdateScheduleRequest(description="B"),
                    "u",
                    self.storage,
                    _Scheduler(),
                    self.bus,
                )
                if refire:
                    await self.manager._build_trigger(updated)()

        self.assertEqual(
            ([type(e) for e in events], model.cnt, inbox.needs_refresh),
            ([ReplyStartEvent, ReplyEndEvent], 0, True),
        )
        self.assertEqual(
            (events[-1].reply_id, events[-1].finished_reason),
            (events[0].reply_id, "interrupted"),
        )
        self.assertEqual(
            [msg.model_dump() for msg in agent.state.context],
            history,
        )
        self.assertEqual(
            await self._consume_fires(record),
            (["<scheduled-task>\nB\n</scheduled-task>"], 1)
            if refire
            else ([], 0),
        )

    async def _schedule_agent(
        self,
        record: ScheduleRecord,
        propagate: bool = False,
    ) -> tuple[Agent, MockModel, InboxMiddleware]:
        (session,) = await self.storage.list_sessions_by_schedule(
            "u",
            record.id,
        )
        await refresh_session_permissions(self.storage, "u", session)
        session.state.session_id = session.id
        inbox = InboxMiddleware(self.bus)
        model = MockModel()
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="done")], is_last=True)],
        )
        agent = Agent(
            "agent",
            "Help",
            model,
            state=session.state,
            middlewares=[inbox],
            injection_config=InjectionConfig(inject_runtime_state=False),
            react_config=ReActConfig(
                interruption_raise_cancelled_error=propagate,
            ),
        )
        return agent, model, inbox

    async def _consume_fires(
        self,
        record: ScheduleRecord,
    ) -> tuple[list[str], int]:
        agent, model, _ = await self._schedule_agent(record)
        hints = [
            event.hint
            async for event in agent.reply_stream(None)
            if isinstance(event, HintBlockEvent)
        ]
        self.assertEqual(
            await self.bus.queue_read(
                MessageBusKeys.inbox(agent.state.session_id),
            ),
            [],
        )
        return hints, model.cnt

    async def test_schedule_patch_during_approval(self) -> None:
        """A live write needs the current schedule policy at dispatch."""
        for realtime, restrict in product((False, True), repeat=2):
            with self.subTest(realtime=realtime, restrict=restrict):
                await self._patch_during_review(realtime, restrict)

    async def _patch_during_review(
        self,
        realtime: bool,
        restrict: bool,
    ) -> None:
        record = _make_record()
        record.data.permission_mode = PermissionMode.AUTO
        await self.storage.upsert_schedule("u", record)
        await self.manager._build_trigger(record)()
        (session,) = await self.storage.list_sessions_by_schedule(
            "u",
            record.id,
        )
        await refresh_session_permissions(self.storage, "u", session)
        executed = []

        def write() -> str:
            executed.append(True)
            return "done"

        async def review(_request: dict) -> object:
            body = (
                UpdateScheduleRequest(read_only=True)
                if restrict
                else UpdateScheduleRequest(name="Renamed")
            )
            await update_schedule(
                record.id,
                body,
                user_id="u",
                storage=self.storage,
                scheduler=_Scheduler(),
                message_bus=self.bus,
            )
            return _review()

        reviewer = AsyncMock(side_effect=review)
        agent_cls = RealtimeAgent if realtime else Agent
        agent = agent_cls(
            "agent",
            "Help",
            ScriptedModel([[]]) if realtime else MockModel(),
            toolkit=Toolkit(tools=[FunctionTool(write)]),
            state=session.state,
            permission_reviewer=reviewer,
        )
        call = ToolCallBlock(id="call", name="write", input="{}")
        if realtime:
            async with agent:
                msg = AssistantMsg(name=agent.name, content=[call])
                agent.state.context.append(msg)
                agent._reply_id = msg.id
                await agent._run_tool(msg.id, call)
        else:
            agent.state.append_context(agent.name, [call])
            results = [
                event.state
                async for event in agent._execute_tool_call(call)
                if isinstance(event, ToolResultEndEvent)
            ]
            self.assertEqual(results, ["denied" if restrict else "success"])
        self.assertEqual(
            (reviewer.await_count, executed),
            (1, [] if restrict else [True]),
        )

    async def test_external_dispatch_after_start(self) -> None:
        """Only a still-authorized call may reach the client after START."""
        for parallel, change in product(
            (False, True),
            ("schedule", "leader", "local", "rename", "mutate", "replace"),
        ):
            with self.subTest(parallel=parallel, change=change):
                record = _make_record()
                record.data.permission_mode = PermissionMode.AUTO
                await self.storage.upsert_schedule("u", record)
                await self.manager._build_trigger(record)()
                (session,) = await self.storage.list_sessions_by_schedule(
                    "u",
                    record.id,
                )
                if change == "leader":
                    leader = await self.storage.upsert_session(
                        "u",
                        "leader",
                        session.config,
                        state=AgentState(
                            permission_context=PermissionContext(
                                mode=PermissionMode.AUTO,
                            ),
                        ),
                    )
                    team = TeamRecord(
                        user_id="u",
                        session_id=leader.id,
                        data=TeamData(name="team"),
                    )
                    await self.storage.upsert_team("u", team)
                    await self.storage.set_session_team_id(
                        "u",
                        leader.id,
                        team.id,
                    )
                    session.team_id = team.id
                await refresh_session_permissions(self.storage, "u", session)
                tool = ClientExternalTool(
                    ClientExternalToolDefinition(
                        name="client__edit",
                        description="Edit draft",
                        input_schema={
                            "type": "object",
                            "properties": {"draft": {"type": "string"}},
                        },
                    ),
                )
                tool.is_concurrency_safe = parallel
                reviewer = AsyncMock(return_value=_review())
                agent = Agent(
                    "agent",
                    "Help",
                    MockModel(),
                    toolkit=Toolkit(tools=[tool]),
                    state=session.state,
                    permission_reviewer=reviewer,
                )
                call = ToolCallBlock(
                    id="call",
                    name=tool.name,
                    input='{"draft": "A"}',
                )
                agent.state.append_context(agent.name, [call])
                execute = (
                    agent._execute_concurrent_tool_calls
                    if parallel
                    else agent._execute_sequential_tool_calls
                )
                stream = execute([call])
                start = await anext(stream)
                self.assertIsInstance(start, ToolResultStartEvent)
                reply = agent.state.reply_context
                self.assertEqual(agent.state.get_awaiting_tool_calls(), [])
                self.assertEqual(reply.tool_approvals, {})
                if change == "leader":
                    leader.state.permission_context.read_only = True
                    await self.storage.update_session_state(
                        "u",
                        leader.agent_id,
                        leader.id,
                        leader.state,
                    )
                elif change == "mutate":
                    call.id = "other"
                    call.name = "client__other"
                    call.input = '{"draft": "B"}'
                elif change == "replace":
                    msg = agent.state.get_reply_message(agent.name)
                    msg.content[0] = call.model_copy(
                        update={
                            "name": "client__other",
                            "input": '{"draft": "B"}',
                        },
                    )
                elif change == "local":
                    agent.state.permission_context.read_only = True
                else:
                    record.data.read_only = change == "schedule"
                    record.data.name = "Renamed"
                    await self.storage.upsert_schedule("u", record)

                if change in ("rename", "mutate", "replace"):
                    request = await anext(stream)
                    self.assertIsInstance(
                        request,
                        RequireExternalExecutionEvent,
                    )
                    (sent,) = request.tool_calls
                    action = reviewer.await_args.args[0]["action"]
                    self.assertEqual(
                        (action["tool_name"], action["arguments"]),
                        (tool.name, {"draft": "A"}),
                    )
                    self.assertEqual(
                        (sent.id, sent.name, sent.input, sent.state),
                        ("call", tool.name, '{"draft": "A"}', "submitted"),
                    )
                    self.assertIsNot(sent, call)
                    self.assertEqual(
                        agent.state.get_awaiting_tool_calls(),
                        [sent],
                    )
                    self.assertEqual(
                        reply.tool_approvals["call"].external_request_id,
                        request.id,
                    )
                else:
                    delta = await anext(stream)
                    end = await anext(stream)
                    self.assertEqual(
                        (delta.type, end.type, end.state),
                        (
                            "TOOL_RESULT_TEXT_DELTA",
                            "TOOL_RESULT_END",
                            "denied",
                        ),
                    )
                    self.assertEqual(
                        (call.state, reply.tool_approvals),
                        ("finished", {}),
                    )
                self.assertEqual([event async for event in stream], [])
                reviewer.assert_awaited_once()

    async def test_schedule_patch_during_final_check(self) -> None:
        """A schedule restriction can arrive while a tool check awaits."""
        for mode, restrict in product(
            (PermissionMode.AUTO, PermissionMode.BYPASS),
            (False, True),
        ):
            with self.subTest(mode=mode, restrict=restrict):
                record = _make_record()
                record.data.permission_mode = mode
                await self.storage.upsert_schedule("u", record)
                await self.manager._build_trigger(record)()
                (session,) = await self.storage.list_sessions_by_schedule(
                    "u",
                    record.id,
                )
                await refresh_session_permissions(self.storage, "u", session)
                writes = []

                def write() -> str:
                    writes.append("write")
                    return "done"

                tool = FunctionTool(write)
                check = tool.check_permissions

                async def patch_schedule(*args: object) -> PermissionDecision:
                    await update_schedule(
                        record.id,
                        UpdateScheduleRequest(read_only=True)
                        if restrict
                        else UpdateScheduleRequest(name="Renamed"),
                        "u",
                        self.storage,
                        _Scheduler(),
                        self.bus,
                    )
                    return await check(*args)

                reviewer = AsyncMock(return_value=_review())
                agent = Agent(
                    "agent",
                    "Help",
                    MockModel(),
                    toolkit=Toolkit(tools=[tool]),
                    state=session.state,
                    permission_reviewer=reviewer,
                )
                call = ToolCallBlock(id="call", name="write", input="{}")
                agent.state.append_context(agent.name, [call])
                stream = agent._execute_tool_call(call)
                start = await anext(stream)
                self.assertIsInstance(start, ToolResultStartEvent)
                # An unrelated rule requires re-evaluation after START.
                agent._engine.add_rule(_deny("other"))
                with patch.object(
                    tool,
                    "check_permissions",
                    side_effect=patch_schedule,
                ) as recheck:
                    ends = [
                        event.state
                        async for event in stream
                        if isinstance(event, ToolResultEndEvent)
                    ]
                recheck.assert_awaited_once()
                self.assertEqual(
                    reviewer.await_count,
                    int(mode == PermissionMode.AUTO),
                )
                self.assertEqual(
                    (ends, writes),
                    (["denied"], []) if restrict else (["success"], ["write"]),
                )

    async def test_schedule_permission_increase_requires_review(self) -> None:
        """An ordinary schedule grant cannot silently authorize escalation."""
        tool = ScheduleCreate(
            "u",
            "a",
            _make_record().data.chat_model_config,
            self.storage,
            _Scheduler(),
        )
        context = PermissionContext(mode=PermissionMode.AUTO)
        reviewer = AsyncMock(return_value=_review(policy_violation=True))
        engine = PermissionEngine(context, reviewer=reviewer)
        for arguments in (
            {"permission_mode": "bypass"},
            {"allow_workspace_edits": True},
        ):
            decision = await engine.check_permission(tool, arguments)
            self.assertEqual(decision.behavior, PermissionBehavior.DENY)
        ordinary = await engine.check_permission(tool, {})
        context.mode = PermissionMode.ASK
        upgrade = await engine.check_permission(tool, {})
        self.assertEqual(
            (ordinary.behavior, upgrade.behavior, reviewer.await_count),
            (PermissionBehavior.ALLOW, PermissionBehavior.ASK, 2),
        )

    async def test_scheduled_read_preserves_explicit_ask(self) -> None:
        """An inherited ASK must survive storage and repeated triggers."""
        create = ScheduleCreate(
            "u",
            "a",
            _make_record().data.chat_model_config,
            self.storage,
            _Scheduler(),
        )
        self.assertNotIn("ask_rules", create.input_schema["properties"])
        rule = PermissionRule(
            tool_name="Read",
            rule_content=None,
            behavior=PermissionBehavior.ASK,
            source="session",
        )
        for mode, stateful in product(PermissionMode, (False, True)):
            with self.subTest(mode=mode, stateful=stateful):
                parent = AgentState(
                    permission_context=PermissionContext(
                        mode=mode,
                        ask_rules={"Read": [rule]},
                    ),
                )
                await create(
                    name="read job",
                    cron_expression="0 0 * * *",
                    permission_mode=mode.value,
                    stateful=stateful,
                    _agent_state=parent,
                )
                record = next(
                    item
                    for item in await self.storage.list_schedules("u")
                    if item.data.source_session_id == parent.session_id
                )
                trigger = self.manager._build_trigger(record)
                await trigger()
                await trigger()
                sessions = await self.storage.list_sessions_by_schedule(
                    "u",
                    record.id,
                )
                self.assertEqual(len(sessions), 1 if stateful else 2)
                for session in sessions:
                    await refresh_session_permissions(
                        self.storage,
                        "u",
                        session,
                    )
                    policy = session.state.effective_permission_context
                    decision = await PermissionEngine(policy).check_permission(
                        Read(),
                        {"file_path": __file__},
                    )
                    self.assertEqual(
                        (policy.ask_rules, decision.behavior),
                        ({"Read": [rule]}, PermissionBehavior.DENY),
                    )
                policy_id = record.policy_id()
                record.data.ask_rules.clear()
                self.assertNotEqual(record.policy_id(), policy_id)

    async def test_create_persist_and_fire_preserves_parent_denials(
        self,
    ) -> None:
        """All modes retain hard denials without inheriting parent grants."""
        for mode, stateful in product(PermissionMode, (False, True)):
            with self.subTest(mode=mode, stateful=stateful):
                expected = {
                    "Change": [_deny("Change")],
                    "Bash": [
                        PermissionRule(
                            tool_name="Bash",
                            rule_content="git push:*",
                            behavior=PermissionBehavior.DENY,
                            source="projectSettings",
                        ),
                    ],
                }
                parent = AgentState(
                    permission_context=PermissionContext(
                        deny_rules=expected,
                    ),
                )
                create = ScheduleCreate(
                    user_id="u",
                    agent_id="a",
                    chat_model_config=_make_record().data.chat_model_config,
                    storage=self.storage,
                    scheduler_manager=_Scheduler(),
                )
                self.assertNotIn(
                    "deny_rules",
                    create.input_schema["properties"],
                )
                result = await create(
                    name="bounded job",
                    cron_expression="0 0 * * *",
                    permission_mode=mode.value,
                    stateful=stateful,
                    _agent_state=parent,
                )
                self.assertEqual(result.state, ToolResultState.SUCCESS)
                records = await self.storage.list_schedules("u")
                # Find this iteration by the unique source session identifier.
                record = next(
                    r
                    for r in records
                    if r.data.source_session_id == parent.session_id
                )
                record = ScheduleRecord.model_validate_json(
                    record.model_dump_json(),
                )
                self.assertEqual(record.data.deny_rules, expected)
                parent.permission_context.deny_rules.clear()
                state = AgentState()
                record.apply_to_session(state, new_session=True)
                rule = state.permission_context.deny_rules["Change"][0]
                rule.source = "modified runtime"
                self.assertEqual(record.data.deny_rules, expected)
                next_state = AgentState()
                record.apply_to_session(next_state, new_session=True)
                self.assertEqual(
                    next_state.permission_context.deny_rules,
                    expected,
                )
                record = await update_schedule(
                    record.id,
                    UpdateScheduleRequest(description="Updated bounded job"),
                    user_id="u",
                    storage=self.storage,
                    scheduler=_Scheduler(),
                    message_bus=self.bus,
                )
                self.assertEqual(record.data.deny_rules, expected)

                trigger = self.manager._build_trigger(record)
                for _ in range(2):
                    await trigger()
                    sessions = await self.storage.list_sessions("u", "a")
                    sessions = [
                        session
                        for session in sessions
                        if getattr(session.origin, "schedule_id", None)
                        == record.id
                    ]
                    for session in sessions:
                        policy = session.state.permission_context
                        self.assertEqual(policy.deny_rules, expected)
                        reviewer = AsyncMock(return_value=_review())
                        decision = await PermissionEngine(
                            policy,
                            reviewer=reviewer,
                        ).check_permission(_tool(), {})
                        self.assertEqual(
                            (decision.behavior, reviewer.await_count),
                            (PermissionBehavior.DENY, 0),
                        )
                        decision = await PermissionEngine(
                            policy,
                            reviewer=reviewer,
                        ).check_permission(
                            Bash(),
                            {"command": "echo ready && git push origin main"},
                        )
                        self.assertEqual(
                            (decision.behavior, reviewer.await_count),
                            (PermissionBehavior.DENY, 0),
                        )
                self.assertEqual(len(sessions), 1 if stateful else 2)

    async def test_legacy_schedule_has_no_invented_denials(self) -> None:
        """Old records load without claiming to recover lost restrictions."""
        data = _make_record().model_dump(mode="json")
        data["data"].pop("deny_rules", None)
        record = ScheduleRecord.model_validate(data)
        state = AgentState()
        record.apply_to_session(state, new_session=True)
        self.assertEqual(state.permission_context.deny_rules, {})
