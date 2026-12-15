# -*- coding: utf-8 -*-
"""Run a planning team with parallel delegation in a team pipeline."""

import asyncio
import os
from collections.abc import AsyncGenerator
from dataclasses import dataclass

from agentscope.agent import Agent
from agentscope.console import launch_console
from agentscope.credential import DashScopeCredential
from agentscope.event import (
    AgentEvent,
    ExternalExecutionResultEvent,
    ReplyStartEvent,
    ToolResultStartEvent,
    UserConfirmResultEvent,
    UserInterruptEvent,
)
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.pipeline import TeamMember, TeamPipeline


@dataclass
class TeamConsole:
    """Stream the leader and one member while both members work."""

    team: TeamPipeline

    async def reply_stream(
        self,
        inputs: Msg
        | list[Msg]
        | UserConfirmResultEvent
        | UserInterruptEvent
        | ExternalExecutionResultEvent,
    ) -> AsyncGenerator[AgentEvent, None]:
        """Forward events for the replies selected for display."""
        # Both members run concurrently, so streaming both would mix their
        # text in the terminal. Swap the comments to watch Reviewer instead.
        visible_names = (
            self.team.leader.name,
            "Planner",
            # "Reviewer",
        )
        visible_ids: set[str] = set()
        hidden_results: set[tuple[str, str]] = set()
        async for event in self.team.reply_stream(inputs):
            if (
                isinstance(event, ReplyStartEvent)
                and event.name in visible_names
            ):
                visible_ids.add(event.reply_id)
            reply_id = getattr(event, "reply_id", None)
            if reply_id not in visible_ids:
                continue

            # TeamAssign results repeat member replies. Only the start
            # event names the tool, so match the rest by reply and call ID.
            if (
                isinstance(event, ToolResultStartEvent)
                and event.tool_call_name == "TeamAssign"
            ):
                hidden_results.add((event.reply_id, event.tool_call_id))
            call_id = getattr(event, "tool_call_id", None)
            if (reply_id, call_id) not in hidden_results:
                yield event


async def main() -> None:
    """Create the team and start an interactive console."""
    credential = DashScopeCredential(
        api_key=os.getenv("DASHSCOPE_API_KEY"),
    )
    leader = Agent(
        name="Leader",
        system_prompt=(
            "You coordinate a planning team. For a planning request, "
            "call TeamAssign for Planner and Reviewer in the same response "
            "so they can work concurrently. Ask Planner for an actionable "
            "plan and Reviewer for an independent analysis of constraints, "
            "risks, and recommendations based on the user's requirements. "
            "Wait for both results before giving your final answer. "
            "Members cannot see your conversation, so include all necessary "
            "context in each assignment. Combine their findings into a "
            "practical plan, state any assumptions, and answer in the "
            "user's language."
        ),
        model=DashScopeChatModel(
            credential=credential,
            model="qwen3.8-max",
        ),
    )
    planner = Agent(
        name="Planner",
        system_prompt=(
            "You create actionable plans from the supplied requirements. "
            "Return concrete steps, priorities, and explicit assumptions. "
            "You have no browsing or execution tools; do not claim to have "
            "researched current facts or performed actions."
        ),
        model=DashScopeChatModel(
            credential=credential,
            model="qwen3.8-max",
        ),
    )
    reviewer = Agent(
        name="Reviewer",
        system_prompt=(
            "You independently analyze the supplied requirements for "
            "constraints, risks, and missing information. Return practical "
            "recommendations without waiting for Planner's output. "
            "You have no browsing or execution tools; do not claim to have "
            "verified external facts or performed actions."
        ),
        model=DashScopeChatModel(
            credential=credential,
            model="qwen3.8-max",
        ),
    )
    pipeline = TeamPipeline(
        leader=leader,
        members=[
            TeamMember(
                agent=planner,
                description=(
                    "Proposes an actionable plan based on the user's "
                    "requirements."
                ),
            ),
            TeamMember(
                agent=reviewer,
                description=(
                    "Independently analyzes requirements for constraints, "
                    "risks, and recommendations."
                ),
            ),
        ],
        reset_members=True,
    )
    await launch_console(agent=TeamConsole(pipeline))


if __name__ == "__main__":
    asyncio.run(main())
