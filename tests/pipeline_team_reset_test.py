# -*- coding: utf-8 -*-
"""Regression coverage for member history reset when a team stream closes."""
from unittest.async_case import IsolatedAsyncioTestCase

from pipeline_team_test import _agent, _text

from agentscope.event import ReplyEndEvent
from agentscope.message import UserMsg
from agentscope.pipeline import TeamMember, TeamPipeline


class TeamResetOnCloseTest(IsolatedAsyncioTestCase):
    """The configured member reset runs before the leader's final event is
    delivered, so closing the stream on that event cannot skip it."""

    async def test_member_history_reset_before_completed_event(self) -> None:
        """A client that stops at the completed leader reply still gets a
        reset member history for the next assignment."""
        member = _agent("worker")
        member.state.context.append(UserMsg(name="user", content="old task"))
        member.state.summary = "old summary"
        leader = _agent("leader")
        leader.model.set_responses([_text("done")])
        pipeline = TeamPipeline(
            leader=leader,
            members=[TeamMember(agent=member, description="worker")],
            reset_members=True,
        )

        stream = pipeline.reply_stream(UserMsg(name="user", content="go"))
        observed = False
        try:
            async for evt in stream:
                if (
                    isinstance(evt, ReplyEndEvent)
                    and evt.reply_id == leader.state.reply_id
                ):
                    observed = True
                    self.assertEqual([], member.state.context)
                    self.assertEqual("", member.state.summary)
                    await stream.aclose()
                    break
        finally:
            self.assertTrue(observed)
            self.assertEqual([], member.state.context)
            self.assertEqual("", member.state.summary)
