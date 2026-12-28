# -*- coding: utf-8 -*-
"""The utility module for unit tests in agentscope."""
import json
from typing import Any, AsyncGenerator, Type

from pydantic import BaseModel

from agentscope.app.workspace_manager import WorkspaceManagerBase
from agentscope.credential import CredentialBase
from agentscope.event import AgentEvent
from agentscope.formatter import FormatterBase, OpenAIChatFormatter
from agentscope.message import AssistantMsg, Msg, ToolCallBlock
from agentscope.model import ChatModelBase, ChatResponse, StructuredResponse
from agentscope.state import AgentState
from agentscope.tool import ToolBase, Toolkit
from agentscope.workspace import WorkspaceBase


class AnyString(str):
    """A helper class for asserting any string value in unit tests."""

    def __eq__(self, other: object) -> bool:
        """Override equality check to match any string."""
        return isinstance(other, str)

    def __repr__(self) -> str:
        """Return a string representation for debugging purposes."""
        return "<AnyString>"


class AnyValue:
    """A helper class for asserting any value (str, int, float, etc.)
    in unit tests.  Useful for dynamic fields like timestamps, tokens,
    or durations where the exact value is unpredictable."""

    def __eq__(self, other: object) -> bool:
        """Override equality check to match any value."""
        return True

    def __repr__(self) -> str:
        """Return a string representation for debugging purposes."""
        return "<AnyValue>"


def replay_reply(name: str, reply_id: str, events: list[AgentEvent]) -> Msg:
    """Rebuild one assistant message from its recorded events."""
    reply = AssistantMsg(name, [], id=reply_id)
    for event in events:
        reply.append_event(event)
    return reply


async def tool_results(tool: ToolBase, /, **kwargs: Any) -> list[dict]:
    """Collect every chunk and the final response from a JSON tool call."""
    call = ToolCallBlock(id="1", name=tool.name, input=json.dumps(kwargs))
    toolkit = Toolkit(tools=[tool])
    return [
        item.model_dump()
        async for item in toolkit.call_tool(call, AgentState())
    ]


def expected_tool_chunk(text: str) -> dict:
    """Return the full dump of a single text chunk."""
    return {
        "content": [
            {
                "type": "text",
                "text": text,
                "id": AnyString(),
                "created_at": AnyString(),
                "finished_at": None,
            },
        ],
        "state": "running",
        "is_last": True,
        "metadata": {},
        "id": AnyString(),
    }


def expected_tool_results(
    call_id: str,
    text: str,
    *,
    error: bool = False,
) -> list[dict]:
    """Expect one text chunk followed by the completed tool response."""
    chunk = expected_tool_chunk(text)
    if error:
        chunk["state"] = "error"
    return [
        chunk,
        {
            "content": chunk["content"],
            "state": "error" if error else "success",
            "metadata": {},
            "id": call_id,
        },
    ]


class MockCredential(CredentialBase):
    """The mock credential class."""

    @classmethod
    def get_chat_model_class(cls) -> Type["ChatModelBase"]:
        """Return the mock model class."""
        return MockModel


class MockModel(ChatModelBase):
    """A mock model for testing."""

    class Parameters(BaseModel):
        """The parameters."""

    def __init__(
        self,
        model: str = "mock-model",
        stream: bool = True,
        context_size: int = 1000,
        mock_chat_responses: list | None = None,
        mock_structured_response: Any = None,
        formatter: FormatterBase | None = None,
        max_retries: int = 3,
    ) -> None:
        """Initialize the mock model."""
        super().__init__(
            credential=MockCredential(),
            model=model,
            stream=stream,
            parameters=MockModel.Parameters(),
            context_size=context_size,
            max_retries=max_retries,
        )
        # Mirror real models, which each expose a formatter; the agent reads
        # ``formatter.supported_input_media_types`` on every incoming message.
        self.formatter = formatter or OpenAIChatFormatter()
        self.mock_chat_responses = mock_chat_responses or []
        self.mock_structured_response = mock_structured_response
        self.cnt = 0

    def set_responses(
        self,
        mock_responses: list[
            ChatResponse | BaseException | list[ChatResponse | BaseException]
        ],
    ) -> None:
        """Set the mock responses.

        Each item in ``mock_responses`` may be:

        - ``ChatResponse`` — returned directly by the next non-stream call.
        - ``BaseException`` — raised from inside the next non-stream call
          (use e.g. ``asyncio.CancelledError()`` to simulate an
          interrupted API call).
        - ``list[ChatResponse | BaseException]`` — returned as an async
          generator by the next stream call, where each element is
          either yielded (``ChatResponse``) or raised (``BaseException``)
          at that position in the stream.
        """
        self.mock_chat_responses = mock_responses
        if all(
            isinstance(_, (ChatResponse, BaseException))
            for _ in mock_responses
        ):
            self.stream = False
        else:
            self.stream = True
        self.cnt = 0

    async def _call_api(
        self,  # pylint: disable=unused-argument
        *args: Any,
        **kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Mock the API call."""
        mock_responses = self.mock_chat_responses[self.cnt]
        self.cnt += 1

        if isinstance(mock_responses, BaseException):
            raise mock_responses

        if isinstance(mock_responses, list):

            async def _stream() -> AsyncGenerator[ChatResponse, None]:
                for response in mock_responses:
                    if isinstance(response, BaseException):
                        raise response
                    yield response

            return _stream()

        if isinstance(mock_responses, ChatResponse):
            return mock_responses

        raise AssertionError

    def set_structured_response(
        self,
        mock_response: StructuredResponse,
    ) -> None:
        """Set the mock structured responses."""
        self.mock_structured_response = mock_response

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: list[Msg],
        structured_model: Type[BaseModel] | dict,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Mock the API call with structured output."""
        return self.mock_structured_response


def compare_by_printing(a: Any, b: Any) -> None:
    """Compare the expected output with the actual output by printing them."""
    print(json.dumps(a, indent=4))
    print(json.dumps(b, indent=4))


class FakeWorkspaceManager(WorkspaceManagerBase):
    """Minimal :class:`WorkspaceManagerBase` for tests.

    Inherits the real :meth:`assign_workspace_id` (drives the
    isolation policy under test) and stubs the abstract async
    methods with no-ops. Not backed by any real workspace.
    """

    async def get_workspace(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
        workspace_id: str | None = None,
    ) -> WorkspaceBase:
        """Not implemented — team-tool tests never touch this."""
        raise NotImplementedError

    async def create_workspace(
        self,
        user_id: str,
        agent_id: str,
        session_id: str,
    ) -> WorkspaceBase:
        """Not implemented — team-tool tests never touch this."""
        raise NotImplementedError

    async def close(self, workspace_id: str) -> None:
        """No-op."""

    async def close_all(self) -> None:
        """No-op."""


def expected_hitl_messages(base: dict, messages: list[dict]) -> list[dict]:
    """Include the outstanding prompt IDs in the expected reply metadata."""
    result = []
    for message in messages:
        item = {**base, **message}
        pending = {
            call["id"]: AnyString()
            for call in item["content"]
            if call.get("type") == "tool_call" and call["state"] == "asking"
        }
        if pending:
            item["metadata"] = {
                **item["metadata"],
                "pending_confirmations": pending,
            }
        result.append(item)
    return result
