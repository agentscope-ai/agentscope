# -*- coding: utf-8 -*-
"""Unit tests for AgenticMemoryMiddleware with real Agent execution."""
import asyncio
import gc
import os
import shutil
import tempfile
from typing import Any, AsyncGenerator, Callable, Type
from unittest import TestCase
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, call, patch

from pydantic import BaseModel
from utils import AnyString, AnyValue, MockModel

from agentscope.agent import Agent, InjectionConfig, ModelConfig
from agentscope.exception import ModelGenerationError
from agentscope.message import (
    DataBlock,
    HintBlock,
    Msg,
    TextBlock,
    ToolCallBlock,
    UserMsg,
    URLSource,
)
from agentscope.middleware import AgenticMemoryMiddleware, MiddlewareBase
from agentscope.model import ChatResponse, StructuredResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import (
    BackendBase,
    Edit,
    ExecResult,
    LocalBackend,
    ToolBase,
    ToolChunk,
    Toolkit,
    Write,
)
from agentscope.workspace import SandboxLeaseLost


class _RecordingMockModel(MockModel):
    """A ``MockModel`` that records chat and structured-output calls."""

    def __init__(self, **kwargs: Any) -> None:
        """Initialize the recording mock model.

        Args:
            **kwargs (`Any`):
                Keyword arguments forwarded to :class:`MockModel`.
        """
        kwargs.setdefault("context_size", 100_000)
        super().__init__(**kwargs)
        self.chat_messages: list[list[Msg]] = []
        self.structured_messages: list[list[Msg]] = []

    async def _call_api(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ChatResponse:
        """Record the chat messages and delegate to ``MockModel``.

        Args:
            *args (`Any`):
                Positional arguments forwarded to ``MockModel``.
            **kwargs (`Any`):
                Keyword arguments forwarded to ``MockModel``.

        Returns:
            `ChatResponse`:
                The configured mock chat response.
        """
        self.chat_messages.append(kwargs["messages"])
        return await super()._call_api(*args, **kwargs)

    async def _call_api_with_structured_output(
        self,
        model_name: str,
        messages: list[Msg],
        structured_model: Type[BaseModel] | dict,
        **kwargs: Any,
    ) -> StructuredResponse:
        """Record structured-output messages and delegate to ``MockModel``.

        Args:
            model_name (`str`):
                The model name.
            messages (`list[Msg]`):
                The structured-output prompt messages.
            structured_model (`Type[BaseModel] | dict`):
                The expected structured-output schema.
            **kwargs (`Any`):
                Extra keyword arguments forwarded to ``MockModel``.

        Returns:
            `StructuredResponse`:
                The configured mock structured response.
        """
        self.structured_messages.append(messages)
        return await super()._call_api_with_structured_output(
            model_name,
            messages,
            structured_model,
            **kwargs,
        )


class _DummyTool(ToolBase):
    """A minimal tool that forces a second Agent reasoning iteration."""

    name: str = "dummy"
    description: str = "A dummy tool for middleware tests."
    input_schema: dict[str, Any] = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_external_tool: bool = False
    is_mcp: bool = False

    def __init__(self, memory: AgenticMemoryMiddleware) -> None:
        """Keep the middleware whose retrieval the call waits for."""
        super().__init__()
        self.memory = memory

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Allow every dummy tool call.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input.
            context (`PermissionContext`):
                The permission context.

        Returns:
            `PermissionDecision`:
                The allow decision.
        """
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            decision_reason="Dummy tool always allows.",
            message="Dummy tool always allows.",
        )

    async def __call__(self, **kwargs: Any) -> ToolChunk:
        """Return a fixed tool result.

        Args:
            **kwargs (`Any`):
                Ignored tool arguments.

        Returns:
            `ToolChunk`:
                The fixed tool output.
        """
        # Let retrieval land before the next reasoning step polls it.
        tasks = list(  # pylint: disable=protected-access
            self.memory._retrieval_tasks.values(),
        )
        if tasks:
            await asyncio.wait_for(
                asyncio.gather(*tasks),
                timeout=10,
            )
        return ToolChunk(content=[TextBlock(text="tool result")])


class _UnreachableBackend(BackendBase):
    """An E2B transport failure reported as a failed shell result."""

    async def exec_shell(
        self,
        command: list[str],
        *,
        cwd: str | None = None,
        timeout: float | None = None,
    ) -> ExecResult:
        """Report the failure as a normal, non-raising result.

        Args:
            command (`list[str]`):
                Ignored; every call reports the backend as unreachable.
            cwd (`str | None`, optional):
                Ignored.
            timeout (`float | None`, optional):
                Ignored.

        Returns:
            `ExecResult`:
                ``exit_code=-1``, matching a transport failure.
        """
        return ExecResult(exit_code=-1, stdout=b"", stderr=b"gone")

    async def read_file(self, path: str) -> bytes:
        """Raise the raw transport failure.

        Args:
            path (`str`):
                Ignored.
        """
        raise TimeoutError("the sandbox was not found: timed out")

    async def write_file(self, path: str, data: bytes) -> None:
        """Raise the raw transport failure.

        Args:
            path (`str`):
                Ignored.
            data (`bytes`):
                Ignored.
        """
        raise TimeoutError("the sandbox was not found: timed out")


def _text_response(text: str) -> ChatResponse:
    """Build a text-only chat response.

    Args:
        text (`str`):
            The response text.

    Returns:
        `ChatResponse`:
            A complete chat response with one text block.
    """
    return ChatResponse(content=[TextBlock(text=text)], is_last=True)


def _tool_response() -> ChatResponse:
    """Build a chat response that calls the dummy tool.

    Returns:
        `ChatResponse`:
            A complete chat response with one tool call block.
    """
    return ChatResponse(
        content=[
            ToolCallBlock(
                id="call_dummy",
                name="dummy",
                input="{}",
            ),
        ],
        is_last=True,
    )


def _structured_response(selected_files: list[str]) -> StructuredResponse:
    """Build a structured memory-selection response.

    Args:
        selected_files (`list[str]`):
            The selected memory filenames.

    Returns:
        `StructuredResponse`:
            The structured response consumed by the middleware.
    """
    return StructuredResponse(content={"selected_files": selected_files})


def _block_to_dict(block: Any) -> dict:
    """Convert a message block into a stable assertion dictionary.

    Args:
        block (`Any`):
            The message block to convert.

    Returns:
        `dict`:
            The stable block representation.
    """
    if isinstance(block, TextBlock):
        return {
            "type": "text",
            "text": block.text,
            "id": AnyString(),
        }
    if isinstance(block, HintBlock):
        return {
            "type": "hint",
            "hint": block.hint,
            "id": AnyString(),
            "source": block.source,
        }
    if isinstance(block, ToolCallBlock):
        return {
            "type": "tool_call",
            "id": AnyString(),
            "name": block.name,
            "input": block.input,
            "state": block.state,
            "suggested_rules": block.suggested_rules,
        }
    return block.model_dump()


def _message_to_dict(msg: Msg) -> dict:
    """Convert a message into a stable assertion dictionary.

    Args:
        msg (`Msg`):
            The message to convert.

    Returns:
        `dict`:
            The stable message representation.
    """
    return {
        "id": AnyString(),
        "name": msg.name,
        "role": msg.role,
        "content": [_block_to_dict(block) for block in msg.content],
        "metadata": msg.metadata,
    }


def _hint_texts(agent: Agent) -> list[str]:
    """Collect hint texts from an agent context.

    Args:
        agent (`Agent`):
            The agent whose context is inspected.

    Returns:
        `list[str]`:
            The hint texts in context order.
    """
    return [
        block.hint
        for msg in agent.state.context
        for block in msg.content
        if isinstance(block, HintBlock)
    ]


def _write_memory_file(
    memory_dir: str,
    filename: str,
    description: str,
    memory_type: str,
    body: str,
) -> None:
    """Write one Markdown memory file with frontmatter.

    Args:
        memory_dir (`str`):
            The memory directory.
        filename (`str`):
            The memory filename relative to ``memory_dir``.
        description (`str`):
            The frontmatter description.
        memory_type (`str`):
            The frontmatter memory type.
        body (`str`):
            The Markdown body.
    """
    path = os.path.join(memory_dir, filename)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "---\n"
            f"name: {filename}\n"
            f"description: {description}\n"
            f"type: {memory_type}\n"
            "---\n\n"
            f"{body}\n",
        )


class AgenticMemoryMiddlewareTest(IsolatedAsyncioTestCase):
    """Agent-level tests for :class:`AgenticMemoryMiddleware`."""

    async def asyncSetUp(self) -> None:
        """Create a temporary workspace for each test."""
        self.temp_dir = tempfile.mkdtemp()

    async def asyncTearDown(self) -> None:
        """Remove the temporary workspace after each test."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    async def test_discovery_caps_metadata_after_parsing(self) -> None:
        """Recover complete fields before sharing the manifest byte budget."""
        euro = "\u20ac"
        mixed = f"{euro}a"
        cases = [
            (256, "user", "x" * 2000, "user", "x" * 1020),
            (4, "user", euro * 1000, "user", euro * 4),
            (5, "user", euro * 1000, "user", euro * 5),
            (4, "user", mixed * 1000, "user", mixed * 3),
            (4, "user", euro * 3 + "abcde", "user", euro * 3 + "abc"),
            (4, "user", "Tea", "user", "Tea"),
            (4, "project", "", "project", None),
            (4, "", "x" * 2000, None, "x" * 16),
            (1, "user", "x" * 2000, "user", None),
            (0, "user", "x" * 2000, None, None),
            (4, "x" * 2000, "Tea", "x" * 16, None),
        ]
        for cap, kind, desc, expected_kind, expected_desc in cases:
            with self.subTest(cap=cap, kind=kind[:10], desc=desc[:10]):
                middleware = AgenticMemoryMiddleware(
                    workdir=self.temp_dir,
                    parameters=AgenticMemoryMiddleware.Parameters(
                        retrieval_max_tokens_per_frontmatter=cap,
                    ),
                )
                memory_dir = os.path.join(self.temp_dir, "Memory")
                _write_memory_file(memory_dir, "tea.md", desc, kind, "Body")
                # pylint: disable-next=protected-access
                headers = await middleware._list_md_files()
                self.assertEqual(
                    [(h.filename, h.description, h.type) for h in headers],
                    [("tea.md", expected_desc, expected_kind)],
                )
                headers[0].mtime = None
                tag = f"[{expected_kind}] " if expected_kind else ""
                detail = f": {expected_desc}" if expected_desc else ""
                # pylint: disable-next=protected-access
                manifest = middleware._format_manifest(headers)
                self.assertEqual(manifest, f"- {tag}tea.md (unknown){detail}")

    async def test_discovery_resolves_entries_under_a_relative_workdir(
        self,
    ) -> None:
        """A relative workdir finds the memory files just like an absolute
        one does."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        _write_memory_file(memory_dir, "tea.md", "desc", "user", "Body")
        _write_memory_file(memory_dir, "sub/deep.md", "deep", "project", "B")

        previous = os.getcwd()
        os.chdir(self.temp_dir)
        try:
            middleware = AgenticMemoryMiddleware(workdir=".")
            # pylint: disable-next=protected-access
            headers = await middleware._list_md_files()
        finally:
            os.chdir(previous)

        self.assertEqual(
            sorted((h.filename, h.description, h.type) for h in headers),
            [
                (os.path.join("sub", "deep.md"), "deep", "project"),
                ("tea.md", "desc", "user"),
            ],
        )

    async def test_list_md_files_handles_utf8_bom(self) -> None:
        """Topic files with a UTF-8 BOM expose the same manifest fields."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        _write_memory_file(
            memory_dir,
            "plain.md",
            "User likes tea",
            "user",
            "Body.",
        )
        _write_memory_file(
            memory_dir,
            "bom.md",
            "User likes tea",
            "user",
            "Body.",
        )
        bom_path = os.path.join(memory_dir, "bom.md")
        with open(bom_path, "rb") as f:
            content = f.read()
        with open(bom_path, "wb") as f:
            f.write(b"\xef\xbb\xbf" + content)

        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        # pylint: disable-next=protected-access
        headers = await middleware._list_md_files()
        self.assertDictEqual(
            {h.filename: (h.description, h.type) for h in headers},
            {
                "plain.md": ("User likes tea", "user"),
                "bom.md": ("User likes tea", "user"),
            },
        )

    async def test_retrieval_input_skips_messages_without_text_blocks(
        self,
    ) -> None:
        """Keep text-block presence distinct from empty text content."""
        textless = [
            UserMsg(name="empty", content=[]),
            UserMsg(
                name="image",
                content=[
                    DataBlock(
                        source=URLSource(
                            url="https://example.com/image.png",
                            media_type="image/png",
                        ),
                    ),
                ],
            ),
        ]
        cases = [
            (textless, []),
            (
                [
                    *textless,
                    UserMsg(name="blank", content=""),
                    UserMsg(name="user", content="hello"),
                ],
                ["blank: \nuser: hello"],
            ),
        ]
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(_RecordingMockModel(), middleware)

        async def next_handler(**_kwargs: Any) -> AsyncGenerator:
            await asyncio.sleep(0)
            yield "done"

        for inputs, expected in cases:
            with self.subTest(inputs=inputs), patch.object(
                middleware,
                "_retrieve_relevant_files",
                new_callable=AsyncMock,
            ) as retrieve:
                actual = [
                    item
                    async for item in middleware.on_reply(
                        agent,
                        {"inputs": inputs},
                        next_handler,
                    )
                ]
                self.assertEqual(actual, ["done"])
                self.assertEqual(
                    retrieve.await_args_list,
                    [call(agent, text) for text in expected],
                )

    async def test_reply_observes_failed_retrieval(self) -> None:
        """A lookup can fail after the last reasoning step has started."""
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(_RecordingMockModel(), middleware)
        failed = asyncio.Event()

        async def retrieve(_agent: Agent, _query: str) -> str:
            failed.set()
            raise RuntimeError("memory lookup failed")

        async def reply(**_kwargs: Any) -> AsyncGenerator:
            await asyncio.wait_for(failed.wait(), timeout=2)
            yield "done"

        loop = asyncio.get_running_loop()
        with patch.object(
            middleware,
            "_retrieve_relevant_files",
            retrieve,
        ), patch.object(loop, "call_exception_handler") as handler:
            events = [
                event
                async for event in middleware.on_reply(
                    agent,
                    {"inputs": UserMsg("user", "hello")},
                    reply,
                )
            ]
            self.assertEqual(events, ["done"])
            gc.collect()
            handler.assert_not_called()

    async def test_shared_retrieval_is_isolated_per_agent(self) -> None:
        """A shared middleware must not give one agent another's retrieval."""
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent_a = self._make_agent(_RecordingMockModel(), middleware)
        agent_b = self._make_agent(_RecordingMockModel(), middleware)
        agent_a.name = "agent-a"
        agent_b.name = "agent-b"
        gates = {
            "query a": asyncio.Event(),
            "query b": asyncio.Event(),
        }
        finished = {
            "query a": asyncio.Event(),
            "query b": asyncio.Event(),
        }

        async def retrieve(_agent: Agent, query: str) -> str:
            key = query.rsplit(": ", 1)[-1]
            await gates[key].wait()
            finished[key].set()
            return f"memory for {key}"

        async def empty_reasoning(**_kwargs: Any) -> AsyncGenerator:
            for item in ():
                yield item

        async def collect(stream: AsyncGenerator) -> list[Any]:
            return [item async for item in stream]

        release_reply = asyncio.Event()

        async def hold_reply(**_kwargs: Any) -> AsyncGenerator:
            await release_reply.wait()
            yield "done"

        with patch.object(
            middleware,
            "_retrieve_relevant_files",
            new=retrieve,
        ):
            reply_a = asyncio.create_task(
                collect(
                    middleware.on_reply(
                        agent_a,
                        {"inputs": UserMsg("user", "query a")},
                        hold_reply,
                    ),
                ),
            )
            await asyncio.sleep(0)
            reply_b = asyncio.create_task(
                collect(
                    middleware.on_reply(
                        agent_b,
                        {"inputs": UserMsg("user", "query b")},
                        hold_reply,
                    ),
                ),
            )
            await asyncio.sleep(0)

            gates["query b"].set()
            await finished["query b"].wait()
            await collect(
                middleware.on_reasoning(
                    agent_a,
                    {},
                    empty_reasoning,
                ),
            )
            self.assertEqual(_hint_texts(agent_a), [])

            gates["query a"].set()
            await finished["query a"].wait()
            await collect(
                middleware.on_reasoning(
                    agent_a,
                    {},
                    empty_reasoning,
                ),
            )
            await collect(
                middleware.on_reasoning(
                    agent_b,
                    {},
                    empty_reasoning,
                ),
            )
            self.assertEqual(
                _hint_texts(agent_a),
                ["memory for query a"],
            )
            self.assertEqual(
                _hint_texts(agent_b),
                ["memory for query b"],
            )

            release_reply.set()
            self.assertEqual(await reply_a, ["done"])
            self.assertEqual(await reply_b, ["done"])

    async def test_overlapping_replies_only_cancel_their_own_lookup(
        self,
    ) -> None:
        """An older reply ending must leave the newer lookup available."""
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(_RecordingMockModel(), middleware)
        pending: dict[str, asyncio.Future] = {}

        async def retrieve(_agent: Agent, query: str) -> str:
            lookup = asyncio.get_running_loop().create_future()
            pending[query] = lookup
            return await lookup

        async def pause(**_kwargs: Any) -> AsyncGenerator:
            await asyncio.sleep(0)
            yield "paused"

        def reply(text: str) -> AsyncGenerator:
            return middleware.on_reply(
                agent,
                {"inputs": UserMsg("user", text)},
                pause,
            )

        with patch.object(middleware, "_retrieve_relevant_files", retrieve):
            first, second = reply("a"), reply("b")
            try:
                await anext(first)
                await anext(second)
                await first.aclose()
                self.assertFalse(pending["user: b"].cancelled())
                self.assertTrue(pending["user: a"].cancelled())
                pending["user: b"].set_result("memory for b")
                await asyncio.sleep(0)
                async for _ in middleware.on_reasoning(agent, {}, pause):
                    pass
                self.assertEqual(_hint_texts(agent), ["memory for b"])
            finally:
                await first.aclose()
                await second.aclose()
                for lookup in pending.values():
                    lookup.cancel()

    def _make_agent(
        self,
        model: _RecordingMockModel,
        middleware: AgenticMemoryMiddleware,
        toolkit: Toolkit | None = None,
    ) -> Agent:
        """Build an Agent with the filesystem memory middleware attached.

        Args:
            model (`_RecordingMockModel`):
                The mock model used by the agent.
            middleware (`AgenticMemoryMiddleware`):
                The middleware under test.
            toolkit (`Toolkit | None`, optional):
                The toolkit for the agent. Defaults to an empty toolkit.

        Returns:
            `Agent`:
                The configured agent.
        """
        return Agent(
            name="assistant",
            system_prompt="You are helpful.",
            model=model,
            toolkit=toolkit or Toolkit(),
            middlewares=[middleware],
            # The runtime state injection is covered by
            # agent_injection_test, turn it off to keep the assertions
            # focused.
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

    async def test_agent_reply_creates_layout_and_injects_memory_prompt(
        self,
    ) -> None:
        """Agent reply should create layout and inject memory instructions."""
        model = _RecordingMockModel()
        model.set_responses([_text_response("done")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(model, middleware)

        reply = await agent.reply(UserMsg("user", "hello"))
        memory_dir = os.path.join(self.temp_dir, "Memory")
        system_prompt = model.chat_messages[0][0].get_text_content()

        self.assertDictEqual(
            {
                "reply": _message_to_dict(reply),
                "memory_dir_exists": os.path.isdir(memory_dir),
                "memory_md_exists": os.path.isfile(
                    os.path.join(memory_dir, "MEMORY.md"),
                ),
                "system_prompt": {
                    "has_memory_dir": memory_dir in system_prompt,
                    "has_placeholder": "{memory_dir}" in system_prompt,
                    "has_memory_header": "## MEMORY.md" in system_prompt,
                    "has_empty_memory_text": (
                        "Your MEMORY.md is currently empty" in system_prompt
                    ),
                },
            },
            {
                "reply": {
                    "id": AnyString(),
                    "name": "assistant",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "done",
                            "id": AnyString(),
                        },
                    ],
                    "metadata": {},
                },
                "memory_dir_exists": True,
                "memory_md_exists": True,
                "system_prompt": {
                    "has_memory_dir": True,
                    "has_placeholder": False,
                    "has_memory_header": True,
                    "has_empty_memory_text": True,
                },
            },
        )

    async def test_agent_reply_survives_unreachable_backend(self) -> None:
        """A failed index write must not advertise an empty memory store."""
        model = _RecordingMockModel()
        model.set_responses([_text_response("done")])
        backend = _UnreachableBackend()
        middleware = AgenticMemoryMiddleware(
            workdir=self.temp_dir,
            backend=backend,
        )
        agent = self._make_agent(model, middleware)

        with patch.object(backend, "list_dir") as list_dir:
            reply = await agent.reply(UserMsg("user", "hello"))
            list_dir.assert_not_awaited()

        self.assertEqual(
            (
                reply.get_text_content(),
                model.chat_messages[0][0].get_text_content(),
            ),
            ("done", "You are helpful."),
        )

    async def test_memory_prompts_recover_after_backend_failure(self) -> None:
        """Preserve saved memory across failed probes and reads."""
        backend = LocalBackend()
        middleware = AgenticMemoryMiddleware(
            workdir=self.temp_dir,
            backend=backend,
        )
        agent = self._make_agent(_RecordingMockModel(), middleware)
        path = os.path.join(self.temp_dir, "Memory", "MEMORY.md")
        await backend.write_file(path, b"saved memory")
        # Only the shell probe times out. File I/O still works.
        with (
            self.subTest(method="exec_shell"),
            patch.object(LocalBackend, "file_exists", BackendBase.file_exists),
            patch.object(
                backend,
                "exec_shell",
                return_value=ExecResult(-1, b"", b"timeout"),
            ),
        ):
            prompt = await middleware.on_system_prompt(agent, "base")
            self.assertEqual(
                (await backend.read_file(path), "saved memory" in prompt),
                (b"saved memory", True),
            )

        for method, error in (
            ("file_exists", SandboxLeaseLost("sandbox gone")),
            ("read_file", PermissionError("cannot read index")),
        ):
            with self.subTest(method=method):
                context = ["previous context"]
                with patch.object(backend, method, side_effect=error):
                    system = await middleware.on_system_prompt(agent, "base")
                    policy = await middleware.on_permission_prompt(
                        agent,
                        "policy",
                        context,
                    )
                self.assertEqual(
                    (system, policy, context),
                    ("base", "policy", ["previous context"]),
                )
                self.assertIn(
                    "saved memory",
                    await middleware.on_system_prompt(agent, "base"),
                )

    async def test_agent_reasoning_injects_selected_memory_hint(
        self,
    ) -> None:
        """Agent reasoning should inject content selected by structured
        output."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("- [User profile](user_profile.md) — User profile.\n")
        _write_memory_file(
            memory_dir,
            "user_profile.md",
            "User profile details",
            "user",
            "The user prefers concise Chinese answers.",
        )

        model = _RecordingMockModel()
        model.set_structured_response(
            _structured_response(["user_profile.md"]),
        )
        model.set_responses([_tool_response(), _text_response("final answer")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        reply = await agent.reply(UserMsg("user", "what do you remember?"))
        hint_texts = _hint_texts(agent)

        self.assertDictEqual(
            {
                "reply": _message_to_dict(reply),
                "hints": [
                    {
                        "has_selected_content": (
                            "The user prefers concise Chinese answers." in hint
                        ),
                        "has_selected_path": "user_profile.md" in hint,
                    }
                    for hint in hint_texts
                ],
                "context": [
                    _message_to_dict(msg) for msg in agent.state.context
                ],
                "structured_call_count": len(model.structured_messages),
            },
            {
                "reply": {
                    "id": AnyString(),
                    "name": "assistant",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "final answer",
                            "id": AnyString(),
                        },
                    ],
                    "metadata": {},
                },
                "hints": [
                    {
                        "has_selected_content": True,
                        "has_selected_path": True,
                    },
                ],
                "context": [
                    {
                        "id": AnyString(),
                        "name": "user",
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": "what do you remember?",
                                "id": AnyString(),
                            },
                        ],
                        "metadata": {},
                    },
                    {
                        "id": AnyString(),
                        "name": "assistant",
                        "role": "assistant",
                        "content": [
                            {
                                "type": "tool_call",
                                "id": AnyString(),
                                "name": "dummy",
                                "input": "{}",
                                "state": "finished",
                                "suggested_rules": [],
                            },
                            AnyValue(),
                            {
                                "type": "hint",
                                "hint": AnyString(),
                                "id": AnyString(),
                                "source": None,
                            },
                            {
                                "type": "text",
                                "text": "final answer",
                                "id": AnyString(),
                            },
                        ],
                        "metadata": {},
                    },
                ],
                "structured_call_count": 1,
            },
        )

    async def test_agent_filters_hallucinated_memory_filenames(self) -> None:
        """Agent retrieval should ignore filenames not present in memory."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("- [User profile](user_profile.md) — User profile.\n")
        _write_memory_file(
            memory_dir,
            "user_profile.md",
            "User profile details",
            "user",
            "Only this real memory should be injected.",
        )

        model = _RecordingMockModel()
        model.set_structured_response(
            _structured_response(["user_profile.md", "missing.md"]),
        )
        model.set_responses([_tool_response(), _text_response("filtered")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        await agent.reply(UserMsg("user", "recall memory"))
        hint_texts = _hint_texts(agent)

        self.assertListEqual(
            [
                {
                    "has_real_memory": (
                        "Only this real memory should be injected." in hint
                    ),
                    "has_missing_memory": "missing.md" in hint,
                }
                for hint in hint_texts
            ],
            [
                {
                    "has_real_memory": True,
                    "has_missing_memory": False,
                },
            ],
        )

    async def test_agent_deduplicates_selected_memory_filenames(self) -> None:
        """Duplicate selections should not consume the retrieval budget."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        for name in ["a", "b"]:
            _write_memory_file(
                memory_dir,
                f"{name}.md",
                f"Memory {name}",
                "project",
                f"Fact {name}.",
            )

        model = _RecordingMockModel()
        model.set_structured_response(
            _structured_response(["a.md"] * 5 + ["b.md"]),
        )
        model.set_responses([_tool_response(), _text_response("done")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        await agent.reply(UserMsg("user", "recall my project"))
        a_path, b_path = (
            os.path.join(memory_dir, _) for _ in ["a.md", "b.md"]
        )
        self.assertListEqual(
            _hint_texts(agent),
            [
                f"Memory (saved today): {a_path}:\n\n"
                "---\nname: a.md\ndescription: Memory a\ntype: project\n"
                "---\n\nFact a.\n\n\n---\n\n"
                f"Memory (saved today): {b_path}:\n\n"
                "---\nname: b.md\ndescription: Memory b\ntype: project\n"
                "---\n\nFact b.\n",
            ],
        )

    async def test_agent_strips_utf8_bom_from_recalled_memory(self) -> None:
        """Recall drops a leading UTF-8 BOM and keeps manifest metadata."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        _write_memory_file(
            memory_dir,
            "user_profile.md",
            "User profile details",
            "user",
            "The user prefers concise Chinese answers.",
        )
        memory_path = os.path.join(memory_dir, "user_profile.md")
        with open(memory_path, "rb") as f:
            content = f.read()
        with open(memory_path, "wb") as f:
            f.write(b"\xef\xbb\xbf" + content)

        model = _RecordingMockModel()
        model.set_structured_response(
            _structured_response(["user_profile.md"]),
        )
        model.set_responses([_tool_response(), _text_response("recalled")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        await agent.reply(UserMsg("user", "what do you remember?"))

        self.assertEqual(
            _hint_texts(agent),
            [
                f"Memory (saved today): {memory_path}:\n\n"
                "---\nname: user_profile.md\n"
                "description: User profile details\n"
                "type: user\n"
                "---\n\n"
                "The user prefers concise Chinese answers.\n",
            ],
        )
        manifest = model.structured_messages[0][1].get_text_content()
        self.assertIn("[user] user_profile.md (", manifest)
        self.assertIn("): User profile details", manifest)

    async def test_agent_does_not_inject_hint_when_no_file_selected(
        self,
    ) -> None:
        """Agent retrieval should inject no hint when selection is empty."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("- [User profile](user_profile.md) — User profile.\n")
        _write_memory_file(
            memory_dir,
            "user_profile.md",
            "User profile details",
            "user",
            "This memory is available but not selected.",
        )

        model = _RecordingMockModel()
        model.set_structured_response(_structured_response([]))
        model.set_responses([_tool_response(), _text_response("no hint")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        reply = await agent.reply(UserMsg("user", "ignore memories"))

        self.assertDictEqual(
            {
                "reply": _message_to_dict(reply),
                "hints": _hint_texts(agent),
                "structured_call_count": len(model.structured_messages),
            },
            {
                "reply": {
                    "id": AnyString(),
                    "name": "assistant",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "no hint",
                            "id": AnyString(),
                        },
                    ],
                    "metadata": {},
                },
                "hints": [],
                "structured_call_count": 1,
            },
        )

    async def test_agent_does_not_retrieve_when_only_memory_index_exists(
        self,
    ) -> None:
        """Agent retrieval should skip structured output without topic
        files."""
        model = _RecordingMockModel()
        model.set_structured_response(_structured_response(["missing.md"]))
        model.set_responses([_tool_response(), _text_response("index only")])
        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        reply = await agent.reply(UserMsg("user", "hello"))

        self.assertDictEqual(
            {
                "reply": _message_to_dict(reply),
                "hints": _hint_texts(agent),
                "structured_call_count": len(model.structured_messages),
                "memory_md_exists": os.path.isfile(
                    os.path.join(self.temp_dir, "Memory", "MEMORY.md"),
                ),
            },
            {
                "reply": {
                    "id": AnyString(),
                    "name": "assistant",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "index only",
                            "id": AnyString(),
                        },
                    ],
                    "metadata": {},
                },
                "hints": [],
                "structured_call_count": 0,
                "memory_md_exists": True,
            },
        )

    async def test_agent_system_prompt_contains_truncation_reminder(
        self,
    ) -> None:
        """Agent system prompt should contain reminder for truncated index."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("0123456789" * 80)

        model = _RecordingMockModel()
        model.set_responses([_text_response("truncated")])
        middleware = AgenticMemoryMiddleware(
            workdir=self.temp_dir,
            parameters=AgenticMemoryMiddleware.Parameters(
                memory_max_tokens=10,
                retrieval_async=False,
            ),
        )
        agent = self._make_agent(model, middleware)

        await agent.reply(UserMsg("user", "hello"))
        system_prompt = model.chat_messages[0][0].get_text_content()

        self.assertDictEqual(
            {
                "has_truncated_marker": "<<<TRUNCATED>>>" in system_prompt,
                "has_offset_reminder": "Use the `Read` tool with offset"
                in system_prompt,
                "has_memory_path": os.path.join(memory_dir, "MEMORY.md")
                in system_prompt,
            },
            {
                "has_truncated_marker": True,
                "has_offset_reminder": True,
                "has_memory_path": True,
            },
        )

    async def test_get_memory_md_content_strips_utf8_bom(self) -> None:
        """Read ``MEMORY.md`` without a leading UTF-8 BOM."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        expected = "- [User profile](user_profile.md) — User profile.\n"
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8-sig",
            newline="\n",
        ) as f:
            f.write(expected)

        middleware = AgenticMemoryMiddleware(workdir=self.temp_dir)
        # pylint: disable-next=protected-access
        content = await middleware._get_memory_md_content()
        self.assertEqual(content, expected)
        self.assertNotIn("\ufeff", content)

    async def test_agent_skips_retrieval_when_async_retrieval_disabled(
        self,
    ) -> None:
        """Agent should not run retrieval when ``retrieval_async`` is false."""
        memory_dir = os.path.join(self.temp_dir, "Memory")
        os.makedirs(memory_dir)
        with open(
            os.path.join(memory_dir, "MEMORY.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write("- [User profile](user_profile.md) — User profile.\n")
        _write_memory_file(
            memory_dir,
            "user_profile.md",
            "User profile details",
            "user",
            "This memory should not be retrieved.",
        )

        model = _RecordingMockModel()
        model.set_structured_response(
            _structured_response(["user_profile.md"]),
        )
        model.set_responses([_tool_response(), _text_response("disabled")])
        middleware = AgenticMemoryMiddleware(
            workdir=self.temp_dir,
            parameters=AgenticMemoryMiddleware.Parameters(
                retrieval_async=False,
            ),
        )
        agent = self._make_agent(
            model,
            middleware,
            toolkit=Toolkit(tools=[_DummyTool(middleware)]),
        )

        reply = await agent.reply(UserMsg("user", "remember?"))

        self.assertDictEqual(
            {
                "reply": _message_to_dict(reply),
                "hints": _hint_texts(agent),
                "structured_call_count": len(model.structured_messages),
            },
            {
                "reply": {
                    "id": AnyString(),
                    "name": "assistant",
                    "role": "assistant",
                    "content": [
                        {
                            "type": "text",
                            "text": "disabled",
                            "id": AnyString(),
                        },
                    ],
                    "metadata": {},
                },
                "hints": [],
                "structured_call_count": 0,
            },
        )


class MemoryIndexReadCacheTest(IsolatedAsyncioTestCase):
    """The ``MEMORY.md`` shown in the prompt counts as read."""

    async def asyncSetUp(self) -> None:
        """Create a workspace whose index already has one entry."""
        self.temp_dir = tempfile.mkdtemp()
        self.index = os.path.join(self.temp_dir, "Memory", "MEMORY.md")
        self._write_index(b"- [Pet](pet.md) - cat\n", mtime=1000)

    async def asyncTearDown(self) -> None:
        """Remove the workspace."""
        shutil.rmtree(self.temp_dir, ignore_errors=True)

    def _write_index(self, content: bytes, mtime: int) -> None:
        """Write the index outside of the agent, with a fixed mtime."""
        os.makedirs(os.path.dirname(self.index), exist_ok=True)
        with open(self.index, "wb") as f:
            f.write(content)
        os.utime(self.index, (mtime, mtime))

    def _read_index(self) -> bytes:
        """Return the raw bytes of the index."""
        with open(self.index, "rb") as f:
            return f.read()

    async def _start_session(
        self,
        *extra: MiddlewareBase,
        workdir: str | None = None,
        backend: BackendBase | None = None,
        model: MockModel | None = None,
        model_config: ModelConfig | None = None,
        **parameters: Any,
    ) -> Agent:
        """Run one reply in a new session, so the prompt shows the index."""
        if model is None:
            model = _RecordingMockModel()
            model.set_responses([_text_response("ok"), _text_response("ok")])
        agent = Agent(
            name="assistant",
            system_prompt="You are helpful.",
            model=model,
            model_config=model_config,
            toolkit=Toolkit(tools=[Write(), Edit()]),
            middlewares=[
                AgenticMemoryMiddleware(
                    workdir=workdir or self.temp_dir,
                    backend=backend,
                    parameters=AgenticMemoryMiddleware.Parameters(
                        retrieval_async=False,
                        **parameters,
                    ),
                ),
                *extra,
            ],
            injection_config=InjectionConfig(inject_runtime_state=False),
        )
        await agent.reply(UserMsg("user", "hello"))
        return agent

    async def _write(self, agent: Agent) -> str:
        """Overwrite the index with the ``Write`` tool."""
        chunk = await Write()(
            file_path=self.index,
            content="new\n",
            _agent_state=agent.state,
        )
        return chunk.content[0].text

    async def test_first_save_in_empty_workdir(self) -> None:
        """The index created by the middleware can be written directly."""
        shutil.rmtree(os.path.dirname(self.index))
        agent = await self._start_session()

        self.assertIn("written successfully", await self._write(agent))
        self.assertEqual(self._read_index(), b"new\n")

    async def test_write_existing_index_in_new_session(self) -> None:
        """An index from an earlier session can be written directly."""
        agent = await self._start_session()

        self.assertIn("written successfully", await self._write(agent))
        self.assertEqual(self._read_index(), b"new\n")

    async def test_relative_workdir_uses_absolute_cache_path(self) -> None:
        """The file tools require absolute paths even for relative roots."""
        agent = await self._start_session(
            workdir=".",
            backend=LocalBackend(workdir=self.temp_dir),
        )
        entries = agent.state.tool_context.read_file_cache
        self.assertEqual(
            [(entry.file_path, entry.lines) for entry in entries],
            [(self.index, ["- [Pet](pet.md) - cat\n"])],
        )
        self.assertIn("written successfully", await self._write(agent))
        self.assertEqual(self._read_index(), b"new\n")

    async def test_failed_stat_does_not_interrupt_reply(self) -> None:
        """Unavailable file metadata prevents caching but not reasoning."""
        with patch.object(
            LocalBackend,
            "stat_mtime",
            side_effect=SandboxLeaseLost("sandbox gone"),
        ):
            agent = await self._start_session()

        self.assertEqual(agent.state.tool_context.read_file_cache, [])
        self.assertIn("has not been read", await self._write(agent))

    async def test_removed_index_is_not_cached(self) -> None:
        """A later prompt transform can remove the entire memory section."""

        class ClipMemory(MiddlewareBase):
            """Remove the index before the model sees the prompt."""

            async def on_system_prompt(
                self,
                agent: Agent,
                current_prompt: str,
            ) -> str:
                return current_prompt.partition("## MEMORY.md")[0]

        agent = await self._start_session(ClipMemory())
        self.assertEqual(agent.state.tool_context.read_file_cache, [])
        self.assertIn("has not been read", await self._write(agent))
        self.assertEqual(self._read_index(), b"- [Pet](pet.md) - cat\n")

    async def test_model_call_replacing_messages_skips_index(self) -> None:
        """A model middleware can replace the assembled system prompt."""

        class DropSystem(MiddlewareBase):
            """Send only the conversation to the model."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> ChatResponse:
                """Replace the messages without mutating the input list."""
                messages = input_kwargs["messages"][1:]
                return await next_handler(messages=messages)

        agent = await self._start_session(DropSystem())
        self.assertEqual(agent.state.tool_context.read_file_cache, [])
        self.assertIn("has not been read", await self._write(agent))

    async def test_restoring_messages_does_not_mark_index_read(self) -> None:
        """Restoring the list or its text cannot change what was sent."""

        class RestorePrompt(MiddlewareBase):
            """Temporarily hide memory from the model."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> ChatResponse:
                """Undo the transformation as the middleware unwinds."""
                messages = input_kwargs["messages"]
                if edit_text:
                    block = messages[0].content[0]
                    original = block.text
                    block.text = "Base"
                    try:
                        return await next_handler()
                    finally:
                        block.text = original
                system = messages.pop(0)
                try:
                    return await next_handler()
                finally:
                    messages.insert(0, system)

        for edit_text in (False, True):
            with self.subTest(edit_text=edit_text):
                agent = await self._start_session(RestorePrompt())
                self.assertEqual(agent.state.tool_context.read_file_cache, [])
                self.assertIn("has not been read", await self._write(agent))

    async def test_failed_stream_does_not_grant_retry_a_read(self) -> None:
        """Only the request that completed can establish an index read."""

        class DropOnRecovery(MiddlewareBase):
            """Omit the system message on a retry or fallback."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> ChatResponse | AsyncGenerator:
                """Keep the full prompt only for the first attempt."""
                if agent.model.cnt:
                    return await next_handler(
                        messages=input_kwargs["messages"][1:],
                    )
                return await next_handler()

        for fallback in (False, True):
            with self.subTest(fallback=fallback):
                error = ModelGenerationError(
                    "Failed before first chunk",
                    provider="mock",
                    reason="server_error",
                    retryable=True,
                )
                primary = _RecordingMockModel()
                if fallback:
                    primary.set_responses([[error]])
                    backup = _RecordingMockModel()
                    backup.set_responses([_text_response("ok")])
                    config = ModelConfig(fallback_model=backup)
                else:
                    primary.set_responses([[error], [_text_response("ok")]])
                    config = ModelConfig(max_retries=1)
                agent = await self._start_session(
                    DropOnRecovery(),
                    model=primary,
                    model_config=config,
                )
                calls = primary.chat_messages.copy()
                if fallback:
                    calls.extend(backup.chat_messages)
                self.assertEqual(
                    [[msg.role for msg in call] for call in calls],
                    [["system", "user"], ["user"]],
                )
                self.assertEqual(agent.state.tool_context.read_file_cache, [])
                self.assertIn("has not been read", await self._write(agent))

    async def test_successful_stream_records_index(self) -> None:
        """A complete streamed reply still permits a direct update."""
        model = _RecordingMockModel()
        model.set_responses([[_text_response("ok")]])
        agent = await self._start_session(model=model)
        self.assertIn("written successfully", await self._write(agent))
        self.assertEqual(self._read_index(), b"new\n")

    async def test_short_circuited_call_skips_index(self) -> None:
        """A synthetic response never sent the prompt to the model."""

        class CachedReply(MiddlewareBase):
            """Answer without invoking the model."""

            async def on_model_call(
                self,
                agent: Agent,
                input_kwargs: dict,
                next_handler: Callable[..., Any],
            ) -> ChatResponse:
                """Return a previously generated response."""
                return _text_response("cached")

        agent = await self._start_session(CachedReply())
        self.assertEqual(agent.state.tool_context.read_file_cache, [])
        self.assertIn("has not been read", await self._write(agent))

    async def test_edit_keeps_the_rest_of_the_index(self) -> None:
        """``Edit`` rebuilds the file from the recorded lines, so everything
        but the edited text must survive, including a BOM."""
        self._write_index(
            b"\xef\xbb\xbf- [Pet](pet.md) - cat\n\n- [Job](job.md) - work",
            mtime=1000,
        )
        agent = await self._start_session()

        await Edit()(
            file_path=self.index,
            old_string="cat",
            new_string="dog",
            _agent_state=agent.state,
        )
        self.assertEqual(
            self._read_index(),
            b"\xef\xbb\xbf- [Pet](pet.md) - dog\n\n- [Job](job.md) - work",
        )

    async def test_edit_matches_across_crlf_lines(self) -> None:
        """Line endings are normalized as in ``Read``, so a multi-line edit
        matches an index written on Windows."""
        self._write_index(b"- cat\r\n- work\r\n", mtime=1000)
        agent = await self._start_session()

        chunk = await Edit()(
            file_path=self.index,
            old_string="- cat\n- work",
            new_string="- dog\n- job",
            _agent_state=agent.state,
        )
        self.assertNotIn("Error", chunk.content[0].text)
        self.assertEqual(self._read_index().split(), b"- dog - job".split())

    async def test_index_changed_after_the_prompt_is_rejected(self) -> None:
        """A change the model has not seen must not be overwritten."""
        agent = await self._start_session()
        self._write_index(b"other session\n", mtime=2000)

        self.assertIn("has not been read", await self._write(agent))
        self.assertEqual(self._read_index(), b"other session\n")

    async def test_compression_does_not_mark_a_change_as_read(self) -> None:
        """Compression also builds the system prompt, but not for the model
        to act on. ``Write`` can follow it in the same reasoning step."""
        agent = await self._start_session()
        self._write_index(b"other session\n", mtime=2000)
        await agent.compress_context()

        self.assertIn("has not been read", await self._write(agent))
        self.assertEqual(self._read_index(), b"other session\n")

    async def test_next_step_shows_and_records_the_change(self) -> None:
        """Once the prompt shows the change, the index can be written."""
        agent = await self._start_session()
        self._write_index(b"other session\n", mtime=2000)
        await agent.reply(UserMsg("user", "hello again"))

        self.assertIn("written successfully", await self._write(agent))

    async def test_truncated_index_is_rejected(self) -> None:
        """The model has only seen a part of the index."""
        agent = await self._start_session(memory_max_tokens=1)

        self.assertIn("has not been read", await self._write(agent))

    async def test_lossy_decoded_index_is_rejected(self) -> None:
        """Invalid UTF-8 is shown with replacement characters."""
        self._write_index(b"- \xff\n", mtime=1000)
        agent = await self._start_session()

        self.assertIn("has not been read", await self._write(agent))


class FrontmatterParseTest(TestCase):
    """Parsing of memory-file frontmatter."""

    def test_overlong_frontmatter_with_leading_whitespace(self) -> None:
        """Find the closing fence after the actual opening fence."""
        description = "Tea " * 400
        for prefix in ("", "\n", "\n\n", "\r\n", " \n"):
            for newline in ("\n", "\r\n"):
                for ending in ("", newline):
                    with self.subTest(
                        prefix=prefix,
                        newline=newline,
                        ending=ending,
                    ):
                        content = (
                            prefix
                            + newline.join(
                                [
                                    "---",
                                    f"description: {description}",
                                    "type: user",
                                    "---",
                                ],
                            )
                            + ending
                        )
                        # pylint: disable-next=protected-access
                        snippet = AgenticMemoryMiddleware._frontmatter_snippet(
                            content.encode(),
                            1024,
                        )
                        fields = (
                            # pylint: disable-next=protected-access
                            AgenticMemoryMiddleware._parse_frontmatter_fields(
                                snippet,
                            )
                        )
                        self.assertEqual(
                            fields,
                            {
                                "description": description.strip(),
                                "type": "user",
                            },
                        )

    def test_fence_prefix_is_not_a_closing_fence(self) -> None:
        """Skip lines that only start with the fence marker."""
        raw = (
            b"---\n---not-a-fence\ndescription: "
            + b"x" * 2000
            + b"\ntype: user\n---\n"
        )
        # pylint: disable-next=protected-access
        snippet = AgenticMemoryMiddleware._frontmatter_snippet(raw, 1024)
        # pylint: disable-next=protected-access
        fields = AgenticMemoryMiddleware._parse_frontmatter_fields(snippet)
        self.assertEqual(fields, {"description": "x" * 2000, "type": "user"})

    def test_non_frontmatter_fences_keep_capped_prefix(self) -> None:
        """Do not extend for body fences or incomplete frontmatter."""
        cases = [
            b"# Body\n" + b"x" * 2000 + b"\n---\n",
            b"---\ndescription: " + b"x" * 2000 + b"\n---invalid\n",
        ]
        for raw in cases:
            with self.subTest(start=raw[:20]):
                # pylint: disable-next=protected-access
                snippet = AgenticMemoryMiddleware._frontmatter_snippet(
                    raw,
                    1024,
                )
                self.assertEqual(snippet, raw[:1024].decode())

    def test_closing_fence_at_end_of_text_keeps_fields(self) -> None:
        """Keep fields when the closing fence is the last line.

        Discovery reads a byte-capped prefix, and that prefix often ends
        on the closing ``---``. A file can end there too. Both must still
        expose ``description`` and ``type``.
        """
        fields = {
            "name": "tea.md",
            "description": "User likes tea",
            "type": "user",
        }
        ending_on_fence = (
            "---\n"
            "name: tea.md\n"
            "description: User likes tea\n"
            "type: user\n"
            "---"
        )
        # pylint: disable-next=protected-access
        parse = AgenticMemoryMiddleware._parse_frontmatter_fields
        self.assertDictEqual(parse(ending_on_fence), fields)
        self.assertDictEqual(
            parse(ending_on_fence + "\n\nThey drink tea daily.\n"),
            fields,
        )

    def test_overlong_frontmatter_extends_read_to_closing_fence(self) -> None:
        """Recover fields when the frontmatter outgrows the byte cap and
        the closing fence sits beyond it."""
        description = "Cumulative notes about the billing migration. " * 40
        raw = (
            "---\n"
            f"description: {description}\n"
            "type: procedure\n"
            "---\n"
            "\n# Body\n\nirrelevant"
        ).encode()
        cap = 256 * 4  # default retrieval_max_tokens_per_frontmatter
        # pylint: disable-next=protected-access
        snippet = AgenticMemoryMiddleware._frontmatter_snippet(raw, cap)
        self.assertIn("\n---", snippet)
        # pylint: disable-next=protected-access
        fields = AgenticMemoryMiddleware._parse_frontmatter_fields(snippet)
        self.assertEqual(
            fields,
            {"description": description.strip(), "type": "procedure"},
        )

    def test_unclosed_frontmatter_keeps_capped_prefix(self) -> None:
        """A file without a closing fence keeps today's capped prefix."""
        raw = b"---\ndescription: " + b"x" * 2000
        # pylint: disable-next=protected-access
        snippet = AgenticMemoryMiddleware._frontmatter_snippet(raw, 1024)
        self.assertEqual(snippet, raw[:1024].decode("utf-8", errors="replace"))

    def test_short_frontmatter_unchanged(self) -> None:
        """A frontmatter inside the cap is passed through verbatim."""
        raw = b"---\nname: tea.md\ntype: user\n---\n\n# Body\n"
        # pylint: disable-next=protected-access
        snippet = AgenticMemoryMiddleware._frontmatter_snippet(raw, 1024)
        self.assertEqual(snippet, raw.decode())

    def test_overlong_frontmatter_with_utf8_bom(self) -> None:
        """Recover fields from BOM-prefixed frontmatter past the byte cap."""
        description = "Cumulative notes about the billing migration. " * 40
        raw = (
            "\ufeff---\n"
            f"description: {description}\n"
            "type: project\n"
            "---\n"
            "\n# Body\n\nirrelevant"
        ).encode("utf-8")
        cap = 256 * 4  # default retrieval_max_tokens_per_frontmatter
        # pylint: disable-next=protected-access
        snippet = AgenticMemoryMiddleware._frontmatter_snippet(raw, cap)
        self.assertNotIn("\ufeff", snippet)
        self.assertIn("\n---", snippet)
        # pylint: disable-next=protected-access
        fields = AgenticMemoryMiddleware._parse_frontmatter_fields(snippet)
        self.assertEqual(
            fields,
            {"description": description.strip(), "type": "project"},
        )

    def test_parse_frontmatter_fields_strips_utf8_bom(self) -> None:
        """Direct parsing accepts a frontmatter string with a UTF-8 BOM."""
        content = (
            "\ufeff---\n"
            "name: tea.md\n"
            "description: User likes tea\n"
            "type: user\n"
            "---\n"
            "\nThey drink tea daily.\n"
        )
        # pylint: disable-next=protected-access
        fields = AgenticMemoryMiddleware._parse_frontmatter_fields(content)
        self.assertDictEqual(
            fields,
            {
                "name": "tea.md",
                "description": "User likes tea",
                "type": "user",
            },
        )
