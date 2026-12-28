# -*- coding: utf-8 -*-
"""Shared SDK journal and tool fixtures."""
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from unittest import IsolatedAsyncioTestCase

from hitl_external_execution_test import (
    MockExternalConcurrentTool,
    MockExternalSequentialTool,
)
from pydantic import BaseModel, computed_field
from utils import MockModel

from agentscope.agent import Agent, InMemoryJournal, InjectionConfig
from agentscope.event import ExternalExecutionResultEvent
from agentscope.message import (
    TextBlock,
    ToolCallBlock,
    ToolResultBlock,
    UserMsg,
)
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse
from agentscope.permission import PermissionMode
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, Toolkit


def _view(state: AgentState) -> dict:
    return state.model_dump(mode="json", include={"summary", "context"})


class _JournalTestCase(IsolatedAsyncioTestCase):
    """Exercise SDK calls against isolated, in-memory history."""

    def setUp(self) -> None:
        self.maxDiff = None
        self.journal = InMemoryJournal()
        self.model = MockModel()
        self.tools = Toolkit(
            tools=[MockExternalConcurrentTool(), MockExternalSequentialTool()],
        )

    def _agent(
        self,
        state: AgentState | None = None,
        middleware: MiddlewareBase | None = None,
    ) -> Agent:
        return Agent(
            "assistant",
            "test",
            self.model,
            toolkit=self.tools,
            journal=self.journal,
            state=state,
            middlewares=[middleware] if middleware else None,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    def _kinds(self, revision: int) -> list[str]:
        commit = self.journal.read_commits(revision - 1)[0]
        return [entry.kind for entry in commit.entries]

    def _local_tool(
        self,
        lookup: Callable,
        *,
        concurrent: bool = True,
    ) -> Agent:
        """Run one tool call and then complete the reply."""
        tool = FunctionTool(lookup, is_concurrency_safe=concurrent)
        self.tools = Toolkit(tools=[tool])
        agent = self._agent()
        agent.state.permission_context.mode = PermissionMode.BYPASS
        call = ToolCallBlock(id="a", name="lookup", input="{}")
        self.model.set_responses(
            [
                ChatResponse([call], True),
                ChatResponse([TextBlock(text="done")], True),
            ],
        )
        return agent


class _JournalToolTest(_JournalTestCase):
    """Prepare serial and parallel external tool calls."""

    def _external_agent(self, concurrent: bool) -> Agent:
        agent = self._agent()
        name = (
            MockExternalConcurrentTool.name
            if concurrent
            else MockExternalSequentialTool.name
        )
        self.model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=key,
                            name=name,
                            input='{"input":"test"}',
                        )
                        for key in ("a", "b")
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        return agent

    async def _park(self, concurrent: bool) -> Agent:
        agent = self._external_agent(concurrent)
        await agent.reply(UserMsg("u", "start"))
        return agent

    @staticmethod
    def _result(
        agent: Agent,
        key: str,
        name: str,
    ) -> ExternalExecutionResultEvent:
        return ExternalExecutionResultEvent(
            reply_id=agent.state.reply_id,
            execution_results=[
                ToolResultBlock(
                    id=key,
                    name=name,
                    output=key,
                    state="success",
                ),
            ],
        )


@dataclass
class _Tags:
    """Mutable business data supplied by a tool."""

    tags: list[str]


class _ComputedTags(BaseModel):
    """A public computed field that can be cached before or after copying."""

    name: str = "ok"

    @computed_field  # type: ignore[misc]
    @cached_property
    def tags(self) -> list[str]:
        """Derive the initial value only once per instance."""
        return [self.name]


class _ReadOnlyDict(dict):
    """Reconstruct from entries, disallow assignment after construction."""

    def __reduce__(self) -> tuple:
        return type(self), (dict(self),)

    def __setitem__(self, key: object, value: object) -> None:
        raise TypeError("read-only mapping")


class _ReadOnlyList(list):
    """Allow reconstruction but reject indexed replacement."""

    def __reduce__(self) -> tuple:
        return type(self), (list(self),)

    def __setitem__(self, key: object, value: object) -> None:
        raise TypeError("read-only sequence")
