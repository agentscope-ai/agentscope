# -*- coding: utf-8 -*-
"""Use a local ChatGPT plan with an AgentScope tool."""
import argparse
import asyncio
from datetime import datetime, timezone

from agentscope.agent import Agent
from agentscope.credential import OpenAIOAuthCredential
from agentscope.message import UserMsg
from agentscope.model import OpenAIResponseModel
from agentscope.tool import FunctionTool, Toolkit


async def utc_time() -> str:
    """Return the current UTC time in ISO 8601 format."""
    return datetime.now(timezone.utc).isoformat()


async def main() -> None:
    """Keep browser login, discovery and billable inference separate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", default="default")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("login", "status", "models", "logout"):
        commands.add_parser(name)
    ask = commands.add_parser("ask", help="Use your ChatGPT plan or credits")
    ask.add_argument("model", help="A model slug from the models command")
    ask.add_argument("prompt")
    args = parser.parse_args()
    credential = OpenAIOAuthCredential(profile=args.profile)
    print(f"ChatGPT profile: {credential.profile}")
    if args.command == "logout":
        if await credential.logout():
            print("Signed out.")
        else:
            print("Signed out locally. Check access in ChatGPT settings.")
        return

    print("Manage usage at https://chatgpt.com/settings/usage")
    if args.command == "login":
        print("Continue with ChatGPT to use your plan or available credits.")
        credential = await OpenAIOAuthCredential.login(args.profile)
    state = await credential.status()
    if args.command in {"login", "status"}:
        print(state)
        return
    if not state["plan_enabled"]:
        parser.error("Run login and authorize ChatGPT plan usage first.")
    if args.command == "models":
        for entry in await credential.fetch_models():
            print(f"{entry.name}  {entry.label}")
        return

    print("Using your ChatGPT plan or available credits.")
    model = OpenAIResponseModel(credential=credential, model=args.model)
    try:
        clock = FunctionTool(
            utc_time,
            is_read_only=True,
            is_concurrency_safe=True,
        )
        agent = Agent(
            name="assistant",
            system_prompt="Use utc_time for current UTC time questions.",
            model=model,
            toolkit=Toolkit(tools=[clock]),
        )
        answer = await agent.reply(UserMsg("user", args.prompt))
        print(answer.get_text_content())
    finally:
        await model.client.close()


if __name__ == "__main__":
    asyncio.run(main())
