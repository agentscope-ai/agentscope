# -*- coding: utf-8 -*-
# pylint: disable=abstract-method,protected-access
"""Closing a reply stream must reach every middleware layer of the chain."""
from contextlib import aclosing
from unittest.async_case import IsolatedAsyncioTestCase
from typing import AsyncGenerator, Callable

from utils import MockModel
from agentscope.agent import Agent, InjectionConfig
from agentscope.event import ReplyStartEvent
from agentscope.message import TextBlock, UserMsg
from agentscope.middleware import MiddlewareBase
from agentscope.model import ChatResponse


class _Passthrough(MiddlewareBase):
    """Forwards the chain with a bare ``async for``, like most middleware."""

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Forward the reply stream."""
        async for item in next_handler():
            yield item


class _Recording(MiddlewareBase):
    """Records when the ``finally`` block of its reply hook runs."""

    def __init__(self, name: str, log: list[str]) -> None:
        """Initialize the recording middleware."""
        self.name = name
        self.log = log

    async def on_reply(
        self,
        agent: Agent,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        """Record the cleanup of the reply hook."""
        try:
            async for item in next_handler():
                yield item
        finally:
            self.log.append(self.name)


class MiddlewareCloseTest(IsolatedAsyncioTestCase):
    """Test the cleanup of inner middleware on an early close."""

    def _agent(self, middlewares: list[MiddlewareBase]) -> Agent:
        model = MockModel()
        model.set_responses(
            [ChatResponse(content=[TextBlock(text="hello")], is_last=True)],
        )
        return Agent(
            name="agent",
            system_prompt="prompt",
            model=model,
            middlewares=middlewares,
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_closing_a_reply_runs_inner_middleware_cleanup(
        self,
    ) -> None:
        """An outer middleware that drains ``next_handler`` with a bare
        ``async for`` must not keep the inner middleware suspended."""
        log: list[str] = []
        agent = self._agent([_Passthrough(), _Recording("inner", log)])

        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            event = await anext(stream)
            self.assertIsInstance(event, ReplyStartEvent)
            self.assertEqual(log, [])

        self.assertEqual(log, ["inner"])

    async def test_closing_a_reply_unwinds_from_the_inside_out(self) -> None:
        """Each layer is cleaned up exactly once, innermost first."""
        log: list[str] = []
        agent = self._agent(
            [
                _Recording("outer", log),
                _Passthrough(),
                _Recording("middle", log),
                _Passthrough(),
                _Recording("inner", log),
            ],
        )

        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            await anext(stream)

        self.assertEqual(log, ["inner", "middle", "outer"])

    async def test_a_completed_reply_runs_every_cleanup_once(self) -> None:
        """Draining the stream must not run a cleanup twice."""
        log: list[str] = []
        agent = self._agent([_Passthrough(), _Recording("inner", log)])

        await agent.reply(UserMsg("user", "hi"))

        self.assertEqual(log, ["inner"])
