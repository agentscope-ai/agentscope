# -*- coding: utf-8 -*-
"""Tests for the in-process cooperative steering source."""
from contextlib import aclosing
from unittest import IsolatedAsyncioTestCase

from utils import MockModel
from agentscope.agent import Agent, InjectionConfig
from agentscope.event import ReplyStartEvent
from agentscope.message import UserMsg
from agentscope.middleware import (
    SteeringMiddleware,
    SteeringQueue,
    TracingMiddleware,
)


class SteeringQueueTest(IsolatedAsyncioTestCase):
    """Test acknowledgement and cleanup of pending steering inputs."""

    async def test_duplicate_acknowledgement_raises_without_committing(
        self,
    ) -> None:
        """A repeated input is rejected before any receipt is settled."""
        queue = SteeringQueue()
        await queue.start_reply("session", "reply")
        receipt = queue.submit(
            UserMsg(name="user", content="guide"),
            session_id="session",
            reply_id="reply",
        )
        item = (await queue.read("session", "reply"))[0]

        with self.assertRaises(LookupError):
            await queue.acknowledge("session", "reply", [item, item])

        self.assertEqual(receipt.status, "pending")
        self.assertEqual(await queue.read("session", "reply"), [item])

    async def test_close_settles_steering_under_tracing(self) -> None:
        """Release pending steering inputs on early close."""
        queue = SteeringQueue()
        agent = Agent(
            name="agent",
            system_prompt="prompt",
            model=MockModel(),
            middlewares=[TracingMiddleware(), SteeringMiddleware(queue)],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        async with aclosing(
            agent.reply_stream(UserMsg("user", "hi")),
        ) as stream:
            event = await anext(stream)
            self.assertIsInstance(event, ReplyStartEvent)
            receipt = queue.submit(
                UserMsg("user", "guide"),
                session_id=event.session_id,
                reply_id=event.reply_id,
            )
            self.assertEqual(receipt.status, "pending")
        self.assertEqual(receipt.status, "unconsumed")
        # pylint: disable-next=protected-access
        self.assertEqual(queue._pending, {})
