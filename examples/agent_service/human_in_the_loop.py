# -*- coding: utf-8 -*-
"""Confirm a plan and interrupt a turn through the Agent Service API."""
import argparse
import asyncio
from collections.abc import AsyncIterator
from typing import Any

import httpx
from httpx_sse import ServerSentEvent, aconnect_sse

from agentscope.event import ExternalExecutionResultEvent
from agentscope.message import Msg, ToolResultBlock, UserMsg
from agentscope.tool import AskUserAnswer, AskUserMetadata, AskUserParams


async def next_reply_event(
    events: AsyncIterator[ServerSentEvent],
    reply_id: str,
) -> dict[str, Any]:
    """Show text and wait for this reply to park or finish."""
    async with asyncio.timeout(90):
        async for frame in events:
            event = frame.json()
            if event.get("reply_id") != reply_id:
                continue
            if event["type"] == "TEXT_BLOCK_DELTA":
                print(event["delta"], end="", flush=True)
            if event["type"] == "TEXT_BLOCK_END":
                print()
            if event["type"] in (
                "REQUIRE_EXTERNAL_EXECUTION",
                "REQUIRE_USER_CONFIRM",
                "REPLY_END",
            ):
                return event
    raise RuntimeError("The session event stream closed.")


def answer_ask_user(call: dict[str, Any]) -> ToolResultBlock:
    """Collect answers for one AskUser call and keep its original ID."""
    if call["name"] != "AskUser":
        raise RuntimeError(f"Unexpected external tool: {call['name']}")

    params = AskUserParams.model_validate_json(call["input"])
    answers = []
    for question in params.questions:
        if question.context:
            print(question.context)
        print(question.question)
        for option in question.options:
            print(f"  {option.label} - {option.description}")
        answer = input("Enter an option label or your own answer: ").strip()
        while not answer:
            answer = input("Please enter an answer: ").strip()
        labels = [option.label for option in question.options]
        answers.append(
            AskUserAnswer(
                question=question.question,
                selected=[answer] if answer in labels else [],
                other=None if answer in labels else answer,
            ),
        )

    return ToolResultBlock(
        id=call["id"],
        name=call["name"],
        state="success",
        output="\n\n".join(
            f"{answer.question}\n{answer.other or ', '.join(answer.selected)}"
            for answer in answers
        ),
        metadata=AskUserMetadata(answers=answers).model_dump(mode="json"),
    )


async def run_demo(
    client: httpx.AsyncClient,
    agent_id: str,
    session_id: str,
) -> None:
    """Approve a plan, interrupt a parked turn, and send a follow-up."""
    session = {"agent_id": agent_id, "session_id": session_id}
    session_url = f"/sessions/{session_id}"

    async def send_chat(
        payload: Msg | ExternalExecutionResultEvent,
    ) -> dict[str, Any]:
        response = await client.post(
            "/chat/",
            json={
                **session,
                "input": payload.model_dump(mode="json"),
                "client_builtin_tools": ["AskUser"],
            },
        )
        response.raise_for_status()
        return response.json()

    async with aconnect_sse(
        client,
        "GET",
        f"{session_url}/stream",
        params={"agent_id": agent_id},
    ) as source:
        source.response.raise_for_status()
        events = source.aiter_sse()

        async def start_turn(prompt: str) -> str:
            receipt = await send_chat(UserMsg(name="user", content=prompt))
            queue_item_id = receipt["queue_item_id"]
            # An open stream may replay events from a previous turn. Match
            # our queue item before taking the next assistant reply ID.
            started = False
            async with asyncio.timeout(90):
                async for frame in events:
                    event = frame.json()
                    name = event.get("name")
                    if name in ("chat_input_started", "chat_input_failed"):
                        if event["value"]["queue_item_id"] != queue_item_id:
                            continue
                        if name == "chat_input_failed":
                            raise RuntimeError(event["value"]["message"])
                        started = True
                    if started and event["type"] == "REPLY_START":
                        return event["reply_id"]
            raise RuntimeError("The session event stream closed.")

        async def wait_for_question(reply_id: str) -> dict[str, Any]:
            event = await next_reply_event(events, reply_id)
            if event["type"] != "REQUIRE_EXTERNAL_EXECUTION" or any(
                call["name"] != "AskUser" for call in event["tool_calls"]
            ):
                raise RuntimeError(f"Expected an AskUser prompt, got {event}")
            return event

        reply_id = await start_turn(
            "Propose a short plan for a Saturday picnic. Use AskUser once "
            "for a single-choice question asking whether I approve the plan. "
            "After I answer, acknowledge my decision in one sentence and "
            "finish. Do not take actions.",
        )
        pending = await wait_for_question(reply_id)
        await send_chat(
            ExternalExecutionResultEvent(
                reply_id=reply_id,
                execution_results=[
                    answer_ask_user(call) for call in pending["tool_calls"]
                ],
            ),
        )
        event = await next_reply_event(events, reply_id)
        if event.get("finished_reason") != "completed":
            raise RuntimeError(
                f"Expected the original reply to finish: {event}",
            )

        reply_id = await start_turn(
            "Use AskUser to ask me once which drinks to add to our plan.",
        )
        await wait_for_question(reply_id)
        # Wait for the service to persist the parked turn before interrupting.
        async with asyncio.timeout(15):
            while True:
                response = await client.get(
                    f"{session_url}/status",
                    params={"agent_id": agent_id},
                )
                response.raise_for_status()
                if response.json()["status"] == "awaiting_external_result":
                    break
                await asyncio.sleep(0.2)
        response = await client.post(
            f"{session_url}/interrupt",
            params={"agent_id": agent_id, "reply_id": reply_id},
        )
        response.raise_for_status()
        event = await next_reply_event(events, reply_id)
        if event.get("finished_reason") != "interrupted":
            raise RuntimeError(f"Expected an interrupted reply: {event}")
        print("Interrupted the pending question.")

        reply_id = await start_turn(
            "New information: heavy rain is expected on Saturday. "
            "Adapt our earlier picnic plan to move indoors. Respond with "
            "the revised plan in text and finish without asking a question.",
        )
        event = await next_reply_event(events, reply_id)
        if event.get("finished_reason") != "completed":
            raise RuntimeError(f"Expected a completed follow-up: {event}")


async def main() -> None:
    """Connect to an existing Agent Service session."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--user-id", required=True)
    parser.add_argument("--agent-id", required=True)
    parser.add_argument("--session-id", required=True)
    args = parser.parse_args()
    async with httpx.AsyncClient(
        base_url=args.base_url,
        headers={"X-User-ID": args.user_id},
        timeout=httpx.Timeout(40.0, connect=10.0),
    ) as client:
        await run_demo(client, args.agent_id, args.session_id)


if __name__ == "__main__":
    asyncio.run(main())
