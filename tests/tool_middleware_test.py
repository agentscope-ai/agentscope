# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""Test cases for the tool-level onion middleware mechanism."""
import asyncio
import sys
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from uuid import UUID

from mcp import Client, StdioServerParameters, stdio_client
from pydantic import (
    AfterValidator,
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError
from utils import expected_tool_results, tool_results
from utils import expected_tool_chunk as _expected_chunk

from agentscope.tool import (
    FunctionTool,
    MCPTool,
    ToolBase,
    ToolMiddlewareBase,
    ToolChunk,
)
from agentscope.message import TextBlock
from agentscope.state import AgentState
from agentscope.permission import (
    PermissionDecision,
    PermissionBehavior,
)


class _NonStreamingTool(ToolBase):
    """A tool whose ``call`` returns a single ToolChunk (coroutine)."""

    name: str = "non_streaming_tool"
    description: str = "A tool that returns a single chunk."
    input_schema: dict = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        """Run the tool, echoing back the received kwargs."""
        return ToolChunk(
            content=[TextBlock(text=f"call() kwargs={kwargs}")],
        )


class _StreamingTool(ToolBase):
    """A tool whose ``call`` is an async generator function."""

    name: str = "streaming_tool"
    description: str = "A tool that yields several chunks."
    input_schema: dict = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = False

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def call(
        self,
        n: int = 2,
        **kwargs: Any,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Yield ``n`` chunks."""
        for i in range(n):
            yield ToolChunk(content=[TextBlock(text=f"chunk-{i}")])


class _NoSuperInitTool(ToolBase):
    """A tool that overrides ``__init__`` without calling ``super().__init__``.

    Used to verify the no-middleware path still works (via the ``getattr``
    fallback for ``_middlewares``).
    """

    name: str = "no_super_init_tool"
    description: str = "A tool that skips super().__init__()."
    input_schema: dict = {"type": "object", "properties": {}}
    is_concurrency_safe: bool = True
    is_read_only: bool = True
    is_mcp: bool = False

    def __init__(self) -> None:  # pylint: disable=super-init-not-called
        """Intentionally does not call ``super().__init__()``."""
        self.marker = "initialized"

    async def check_permissions(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool."""
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="allowed",
        )

    async def call(self, **kwargs: Any) -> ToolChunk:
        """Run the tool."""
        return ToolChunk(content=[TextBlock(text="no super init")])


def _make_recording_middleware(
    label: str,
    execution_order: list[str],
) -> ToolMiddlewareBase:
    """Build a middleware that records pre/post markers in ``execution_order``
    and transparently forwards the chunks."""

    class _Middleware(ToolMiddlewareBase):
        async def on_tool_call(
            self,
            tool: Any,
            input_kwargs: dict,
            next_handler: Any,
        ) -> AsyncGenerator:
            execution_order.append(f"{label}-pre")
            async for chunk in next_handler(**input_kwargs):
                yield chunk
            execution_order.append(f"{label}-post")

    return _Middleware()


class _Inject(ToolMiddlewareBase):
    """Supply Python arguments after the model call has been decoded."""

    def __init__(self, **values: Any) -> None:
        self.values = values

    async def on_tool_call(
        self,
        tool: ToolBase,
        input_kwargs: dict,
        next_handler: Any,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Forward the request with additional arguments."""
        input_kwargs.update(self.values)
        async for chunk in next_handler(**input_kwargs):
            yield chunk


class ToolInputTest(IsolatedAsyncioTestCase):
    """Check binding and validation across the middleware boundary."""

    async def _assert_tool_call(
        self,
        tool: ToolBase,
        arguments: dict[str, Any],
        expected: str,
        *,
        error: bool = False,
    ) -> None:
        """Check the complete stream for the given arguments."""
        self.assertEqual(
            await tool_results(tool, **arguments),
            expected_tool_results("1", expected, error=error),
        )

    async def test_alias_ownership(self) -> None:
        """Explicit aliases own their keys even across parameter names."""

        def lookup(
            old: Annotated[int, Field(alias="current")],
            current: Annotated[int, Field(alias="next")] = 99,
        ) -> list:
            return [old, current]

        tool = FunctionTool(lookup)
        await self._assert_tool_call(tool, {"current": 1}, "[1, 99]")
        await self._assert_tool_call(
            tool,
            {"current": 1, "next": 2},
            "[1, 2]",
        )

        def conflict(
            a: Annotated[int, Field(alias="value")],
            b: Annotated[int, Field(alias="value")],
        ) -> int:
            return a + b

        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            FunctionTool(conflict)

    async def test_shared_alias_parent(self) -> None:
        """Different paths can share a parent without consuming it early."""

        def lookup(
            pair: Annotated[int, Field(validation_alias=AliasPath("pair", 0))],
            b: Annotated[int, Field(validation_alias=AliasPath("pair", 1))],
        ) -> list:
            return [pair, b]

        tool = FunctionTool(lookup)
        await self._assert_tool_call(tool, {"pair": 1, "b": 2}, "[1, 2]")
        await self._assert_tool_call(
            tool,
            {"pair": [1, 2]},
            "[1, 2]",
        )

    async def test_python_mutations_are_visible(self) -> None:
        """Keep mutable Python inputs shared with their caller."""
        cache: dict[str, int] = {}

        def save(query: str, cache: SkipJsonSchema[dict[str, int]]) -> str:
            cache[query] = 1
            return query

        tool = FunctionTool(save, middlewares=[_Inject(cache=cache)])
        await self._assert_tool_call(tool, {"query": "ok"}, "ok")
        self.assertEqual(cache, {"ok": 1})

        def change(values: list[int]) -> str:
            values.append(3)
            return "done"

        values = [1, 2]
        direct = FunctionTool(change)
        for entry in (direct.call, direct):
            result = await entry(values=values)
            self.assertEqual(result.model_dump(), _expected_chunk("done"))
        self.assertEqual(values, [1, 2, 3, 3])

    async def test_middleware_replacements(self) -> None:
        """Added and replaced values keep identity or convert as needed."""

        class Address(BaseModel):
            """A structured argument supplied by middleware."""

            city: str

        def store(
            address: Address = None,
            cache: dict[str, int] = None,
            items: SkipJsonSchema[list[int]] = None,
            flags: list[bool] = None,
        ) -> str:
            self.assertIs(cache, shared)
            self.assertEqual(items, [1, 2, 3])
            self.assertIs(flags[0], True)
            self.assertEqual(address, Address(city="Kyoto"))
            cache[address.city] = sum(items)
            return address.city

        for supplied in (False, True):
            with self.subTest(supplied=supplied):
                shared = {"existing": 1000}
                inject = _Inject(
                    address={"city": "Kyoto"},
                    cache=shared,
                    items=iter([1, 2, 3]),
                    flags=[1],
                )
                await self._assert_tool_call(
                    FunctionTool(store, middlewares=[inject]),
                    {"address": {"city": "Paris"}, "cache": {}, "flags": []}
                    if supplied
                    else {},
                    "Kyoto",
                )
                self.assertEqual(shared, {"existing": 1000, "Kyoto": 6})

    async def test_alias_rewrite_and_retry(self) -> None:
        """Convert once after a rename, before the first call attempt."""
        attempts = []

        class Rename(ToolMiddlewareBase):
            """Normalize a public alias to its Python parameter name."""

            async def on_tool_call(
                self,
                tool: ToolBase,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                """Forward the original string under the new name."""
                input_kwargs["key"] = input_kwargs.pop("id")
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        class Retry(FunctionTool):
            """Retry the wrapped function after a single timeout."""

            async def call(self, **kwargs: Any) -> Any:
                try:
                    return await super().call(**kwargs)
                except TimeoutError:
                    return await super().call(**kwargs)

        def lookup(
            key: Annotated[UUID, Field(alias="id", strict=True)],
        ) -> str:
            attempts.append(key)
            if len(attempts) == 1:
                raise TimeoutError
            return key.hex

        key = UUID(int=1)
        for middlewares in ([], [Rename()]):
            with self.subTest(middlewares=middlewares):
                attempts.clear()
                await self._assert_tool_call(
                    Retry(lookup, middlewares=middlewares),
                    {"id": str(key)},
                    key.hex,
                )
                self.assertEqual(attempts, [key, key])
                self.assertIs(attempts[0], attempts[1])

    async def test_hidden_dataclass_with_custom_client(self) -> None:
        """An injected dataclass may contain a Python-only client."""

        class CustomClient:
            """A client with no Pydantic schema."""

        @dataclass
        class Context:
            """A Python context holding the original client."""

            client: CustomClient

        context = Context(CustomClient())

        def search(
            query: str,
            ctx: SkipJsonSchema[Context] = None,
        ) -> str:
            self.assertIs(ctx, context)
            return query

        tool = FunctionTool(search, middlewares=[_Inject(ctx=context)])
        self.assertEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        await self._assert_tool_call(tool, {"query": "ok"}, "ok")
        await self._assert_tool_call(
            FunctionTool(search, middlewares=[_Inject(ctx={"client": "bad"})]),
            {"query": "ok"},
            "Invalid argument 'ctx' [type=is_instance_of]",
            error=True,
        )

    async def test_hidden_custom_context(self) -> None:
        """Middleware can inject a checked type omitted from the schema."""

        class Context:
            """A Python-only search context."""

        context = Context()

        def search(
            query: str,
            ctx: SkipJsonSchema[Context] = None,
        ) -> str:
            self.assertIs(ctx, context)
            return query

        tool = FunctionTool(search, middlewares=[_Inject(ctx=context)])
        self.assertEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        await self._assert_tool_call(tool, {"query": "ok"}, "ok")
        await self._assert_tool_call(
            FunctionTool(search, middlewares=[_Inject(ctx=object())]),
            {"query": "ok"},
            "Invalid argument 'ctx' [type=is_instance_of]",
            error=True,
        )

    async def test_injected_credentials_are_hidden_on_error(self) -> None:
        """Both the error chunk and response must omit injected values."""

        class Credentials(BaseModel):
            """Credentials supplied outside the model's tool input."""

            model_config = ConfigDict(hide_input_in_errors=True)
            token: int

        secret = "middleware-only-test-value"

        def search(
            query: str,
            creds: SkipJsonSchema[Credentials] = None,
        ) -> str:
            self.fail("Invalid credentials reached the function")

        def check(
            query: str,
            creds: SkipJsonSchema[dict[str, int]] = None,
        ) -> str:
            self.fail("Invalid dictionary reached the function")

        for func, creds in (
            (search, {"token": secret}),
            (check, {secret: "invalid"}),
        ):
            with self.subTest(func=func):
                await self._assert_tool_call(
                    FunctionTool(func, middlewares=[_Inject(creds=creds)]),
                    {"query": "ok"},
                    "Invalid argument 'creds' [type=int_parsing]",
                    error=True,
                )

    async def test_custom_error_is_private(self) -> None:
        """Custom error codes, messages and context can contain secrets."""

        def reject(value: str) -> str:
            raise PydanticCustomError(value, "Bad {key}", {"key": value})

        def search(
            query: str,
            key: Annotated[str, AfterValidator(reject)] = "",
        ) -> str:
            self.fail("Invalid key reached the function")

        await self._assert_tool_call(
            FunctionTool(search, middlewares=[_Inject(key="private-token")]),
            {"query": "ok"},
            "Invalid argument 'key' [type=validation_error]",
            error=True,
        )

    async def test_hidden_argument_is_reserved(self) -> None:
        """Only Python code can supply hidden parameters, even by alias."""
        received = []

        def lookup(
            query: str,
            tenant: Annotated[
                SkipJsonSchema[str],
                Field(alias="account"),
            ] = "",
        ) -> str:
            received.append(tenant)
            return query

        tool = FunctionTool(lookup, middlewares=[_Inject(tenant="trusted")])
        for key in ("tenant", "account"):
            with self.subTest(key=key):
                await self._assert_tool_call(
                    tool,
                    {"query": "ok", key: "untrusted"},
                    "Cannot supply a hidden tool argument",
                    error=True,
                )
        self.assertEqual(received, [])
        await self._assert_tool_call(tool, {"query": "ok"}, "ok")
        self.assertEqual(received, ["trusted"])

    async def test_conflicting_argument_paths(self) -> None:
        """Reject conflicts both before and after middleware injection."""
        received = []

        def lookup(
            tenant: Annotated[
                str,
                Field(
                    validation_alias=AliasChoices(
                        "account",
                        "legacy",
                        AliasPath("meta", "tenant"),
                    ),
                ),
            ],
        ) -> str:
            received.append(tenant)
            return tenant

        tool = FunctionTool(lookup)
        injected = FunctionTool(lookup, middlewares=[_Inject(tenant="ok")])
        aliases: list[dict[str, Any]] = [
            {"account": "a"},
            {"legacy": "b"},
            {"meta": {"tenant": "c"}},
        ]
        for args in aliases:
            with self.subTest(args=args):
                for target, inputs in (
                    (tool, {**args, "tenant": "ok"}),
                    (injected, args),
                ):
                    await self._assert_tool_call(
                        target,
                        inputs,
                        "Multiple values for argument 'tenant'",
                        error=True,
                    )
        await self._assert_tool_call(
            tool,
            {"account": "a", "legacy": "b"},
            "Multiple values for argument 'tenant'",
            error=True,
        )
        self.assertEqual(received, [])
        await self._assert_tool_call(tool, {"meta": {"tenant": "ok"}}, "ok")
        self.assertEqual(received, ["ok"])

    async def test_injected_string_requires_python_validation(self) -> None:
        """New arguments stay in Python mode even with empty model input."""

        def lookup(key: Annotated[UUID, Field(strict=True)]) -> str:
            self.fail("An injected string is not a strict Python UUID")

        await self._assert_tool_call(
            FunctionTool(lookup, middlewares=[_Inject(key=str(UUID(int=1)))]),
            {},
            "Invalid argument 'key' [type=is_instance_of]",
            error=True,
        )

    async def test_serializable_python_context(self) -> None:
        """A dict subclass keeps its identity next to strict JSON input."""

        class Context(dict):
            """A JSON-serializable context with a Python identity."""

        context = Context()

        def search(
            key: Annotated[UUID, Field(strict=True)],
            ctx: SkipJsonSchema[Context] = None,
        ) -> str:
            self.assertIs(ctx, context)
            return key.hex

        key = UUID(int=1)
        await self._assert_tool_call(
            FunctionTool(search, middlewares=[_Inject(ctx=context)]),
            {"key": str(key)},
            key.hex,
        )

    async def test_mixed_python_and_json_arguments(self) -> None:
        """Injected Python values must not change strict JSON validation."""

        class Trip(BaseModel):
            """A strict date represented as a string in JSON."""

            model_config = ConfigDict(strict=True)
            start: date

        class Context(BaseModel):
            """A Python object supplied by middleware."""

            user: str

        ctx = Context(user="Alice")
        opaque = object()
        received = []

        class Inject(ToolMiddlewareBase):
            """Add typed and opaque objects alongside the JSON argument."""

            async def on_tool_call(
                self,
                tool: ToolBase,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                """Pass context objects through without serialization."""
                async for chunk in next_handler(
                    **input_kwargs,
                    ctx=ctx,
                    extra=opaque,
                ):
                    yield chunk

        def book(
            trip: Trip,
            ctx: Context | None = None,
            extra: Any = None,
        ) -> str:
            received.append((trip.start, ctx, extra))
            return str(trip.start)

        await self._assert_tool_call(
            FunctionTool(book, middlewares=[Inject()]),
            {"trip": {"start": "2026-12-15"}},
            "2026-12-15",
        )
        self.assertEqual(received, [(date(2026, 12, 15), ctx, opaque)])
        self.assertIs(received[0][1], ctx)

    async def test_subclass_dispatch(self) -> None:
        """Call overrides see typed inputs, legacy entries keep raw ones."""

        class ForwardCall(FunctionTool):
            """Delegate the inner call."""

            async def call(self, **kwargs: Any) -> Any:
                return await super().call(**kwargs)

        class ForwardEntry(FunctionTool):
            """Delegate the outer call."""

            async def __call__(self, **kwargs: Any) -> Any:
                return await super().__call__(**kwargs)

        class StreamCall(FunctionTool):
            """Defer the inner call until the first iteration."""

            async def call(
                self,
                **kwargs: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                yield await super().call(**kwargs)

        class StreamEntry(FunctionTool):
            """Defer the outer call until the first iteration."""

            async def __call__(
                self,
                **kwargs: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                yield await super().__call__(**kwargs)

        def lookup(key: Annotated[UUID, Field(strict=True)]) -> str:
            return type(key).__name__

        for cls, expected in (
            (ForwardCall, "UUID"),
            (StreamCall, "UUID"),
            (ForwardEntry, "str"),
            (StreamEntry, "str"),
        ):
            with self.subTest(cls=cls):
                await self._assert_tool_call(
                    cls(lookup),
                    {"key": str(UUID(int=1))},
                    expected,
                )

    async def test_nested_and_concurrent_python_calls(self) -> None:
        """A JSON call must not leak its mode into another invocation."""
        key = UUID(int=1)
        entered = asyncio.Event()
        resume = asyncio.Event()

        async def lookup(
            key: Annotated[UUID, Field(strict=True)],
            nested: bool = False,
        ) -> str:
            if nested:
                entered.set()
                await resume.wait()
                result = await tool.call(key=str(key))
                self.assertEqual(result.model_dump(), _expected_chunk("str"))
                return key.hex
            return type(key).__name__

        tool = FunctionTool(lookup)
        async with asyncio.timeout(5):
            task = asyncio.create_task(
                self._assert_tool_call(
                    tool,
                    {"key": str(key), "nested": True},
                    key.hex,
                ),
            )
            await entered.wait()
            try:
                result = await tool(key=str(key))
                self.assertEqual(result.model_dump(), _expected_chunk("str"))
            finally:
                resume.set()
                await task

    async def test_strict_json_after_middleware_rewrite(self) -> None:
        """Validate the rewritten JSON while keeping state out of the model."""
        key = UUID(int=1)
        received = []

        class Context(dict):
            """An opaque Python object nested in a rewritten argument."""

        context = Context()

        class RewriteKey(ToolMiddlewareBase):
            """Replace the incoming key with a valid UUID string."""

            async def on_tool_call(
                self,
                tool: ToolBase,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                """Forward the rewritten arguments."""
                received.append(input_kwargs["key"])
                input_kwargs["key"] = str(key)
                input_kwargs["items"].append({"ctx": context})
                input_kwargs["cycle"].append(input_kwargs["cycle"])
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        def lookup(
            key: Annotated[UUID, Field(strict=True)],
            items: list[dict[str, Any]],
            cycle: list[Any],
            _agent_state: AgentState,
        ) -> str:
            self.assertEqual(items, [{"ctx": context}])
            self.assertIs(items[0]["ctx"], context)
            self.assertIs(cycle[0][0], cycle[0])
            received.append((key, isinstance(_agent_state, AgentState)))
            return key.hex

        tool = FunctionTool(
            lookup,
            middlewares=[RewriteKey()],
            is_state_injected=True,
        )
        await self._assert_tool_call(
            tool,
            {"key": "pending", "items": [], "cycle": []},
            key.hex,
        )
        self.assertEqual(received, ["pending", (key, True)])

    async def test_function_index_through_middleware(self) -> None:
        """Both layers see the forwarded index, including an outer rewrite."""
        events: list[tuple[str, dict]] = []

        def lookup(index: int) -> str:
            """Return the requested index."""
            return str(index)

        class RecordIndex(ToolMiddlewareBase):
            """Capture each layer's inputs before optionally changing index."""

            def __init__(self, name: str, rewrite: bool = False) -> None:
                self.name = name
                self.rewrite = rewrite

            async def on_tool_call(
                self,
                tool: ToolBase,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                """Record the incoming arguments and forward them."""
                events.append((self.name, input_kwargs.copy()))
                if self.rewrite:
                    input_kwargs["index"] = 7
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        for rewrite, expected in ((False, 1), (True, 7)):
            with self.subTest(rewrite=rewrite):
                events.clear()
                tool = FunctionTool(
                    lookup,
                    middlewares=[
                        RecordIndex("outer", rewrite),
                        RecordIndex("inner"),
                    ],
                )
                await self._assert_tool_call(tool, {"index": 1}, str(expected))
                self.assertEqual(
                    events,
                    [("outer", {"index": 1}), ("inner", {"index": expected})],
                )

    async def test_stdio_mcp_index_through_middleware(self) -> None:
        """The remote tool receives its string index through middleware."""
        server = """
from mcp.server import MCPServer

server = MCPServer("lookup")

@server.tool()
def lookup(index: str) -> str:
    return index

server.run(transport="stdio")
"""
        params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-c", server],
        )
        order: list[str] = []
        async with asyncio.timeout(30):
            async with Client(stdio_client(params), mode="auto") as session:
                catalog = await session.list_tools()
                tool = MCPTool(
                    mcp_name="lookup",
                    tool=catalog.tools[0],
                    session=session,
                    middlewares=[_make_recording_middleware("mcp", order)],
                )
                await self._assert_tool_call(
                    tool,
                    {"index": "catalog"},
                    "catalog",
                )
        self.assertEqual(order, ["mcp-pre", "mcp-post"])

    async def test_stdio_mcp_forwards_self_argument(self) -> None:
        """A server-defined self parameter survives the tool adapter."""
        server = """
from mcp.server import MCPServer

server = MCPServer("lookup")

@server.tool()
def lookup(self: str) -> str:
    return self

server.run(transport="stdio")
"""
        params = StdioServerParameters(
            command=sys.executable,
            args=["-u", "-c", server],
        )
        async with asyncio.timeout(30):
            async with Client(stdio_client(params), mode="auto") as session:
                catalog = await session.list_tools()
                self.assertEqual(
                    catalog.tools[0].input_schema["required"],
                    ["self"],
                )
                for wrapped in (False, True):
                    with self.subTest(wrapped=wrapped):
                        order: list[str] = []
                        tool = MCPTool(
                            mcp_name="lookup",
                            tool=catalog.tools[0],
                            session=session,
                            middlewares=[
                                _make_recording_middleware("mcp", order),
                            ]
                            if wrapped
                            else None,
                        )
                        await self._assert_tool_call(
                            tool,
                            {"self": "catalog"},
                            "catalog",
                        )
                        self.assertEqual(
                            order,
                            ["mcp-pre", "mcp-post"] if wrapped else [],
                        )


class ToolMiddlewareTest(IsolatedAsyncioTestCase):
    """Tests for the tool-level onion middleware mechanism."""

    async def test_existing_invoke_method(self) -> None:
        """A tool may already use _invoke for its own implementation."""

        class Echo(_NonStreamingTool):
            """Delegate the call to a private helper."""

            async def _invoke(self, text: str) -> str:
                return text.upper()

            async def call(self, **kwargs: Any) -> ToolChunk:
                text = await self._invoke(kwargs["text"])
                return ToolChunk(content=[TextBlock(text=text)])

        tool = Echo()
        result = await tool(text="ok")
        self.assertEqual(result.model_dump(), _expected_chunk("OK"))
        self.assertEqual(
            await tool_results(tool, text="ok"),
            expected_tool_results("1", "OK"),
        )

    async def _drain(self, result: Any) -> list[dict]:
        """Collect all chunks from a middleware-wrapped ``__call__`` result,
        returning their full ``model_dump()`` dicts for whole-object asserts.
        """
        chunks = []
        async for chunk in result:
            chunks.append(chunk.model_dump())
        return chunks

    async def test_no_middleware_non_streaming(self) -> None:
        """A non-streaming tool with no middleware returns a single chunk."""
        tool = _NonStreamingTool()
        result = await tool()
        self.assertIsInstance(result, ToolChunk)
        self.assertEqual(
            result.model_dump(),
            _expected_chunk("call() kwargs={}"),
        )

    async def test_no_middleware_streaming(self) -> None:
        """A streaming tool with no middleware yields its chunks directly."""
        tool = _StreamingTool()
        result = await tool(n=3)
        chunks = await self._drain(result)
        self.assertEqual(
            chunks,
            [
                _expected_chunk("chunk-0"),
                _expected_chunk("chunk-1"),
                _expected_chunk("chunk-2"),
            ],
        )

    async def test_middleware_wraps_call_in_onion_order(self) -> None:
        """Two middlewares wrap call() in the correct onion order.

        Execution order must be:
        outer-pre -> inner-pre -> call() -> inner-post -> outer-post.
        """
        execution_order: list[str] = []
        tool = _NonStreamingTool(
            middlewares=[
                _make_recording_middleware("outer", execution_order),
                _make_recording_middleware("inner", execution_order),
            ],
        )

        chunks = await self._drain(await tool())

        self.assertEqual(chunks, [_expected_chunk("call() kwargs={}")])
        self.assertEqual(
            execution_order,
            ["outer-pre", "inner-pre", "inner-post", "outer-post"],
        )

    async def test_single_middleware(self) -> None:
        """A single middleware fires pre and post around call()."""
        execution_order: list[str] = []
        tool = _NonStreamingTool(
            middlewares=[_make_recording_middleware("only", execution_order)],
        )

        chunks = await self._drain(await tool())

        self.assertEqual(chunks, [_expected_chunk("call() kwargs={}")])
        self.assertEqual(execution_order, ["only-pre", "only-post"])

    async def test_middleware_with_streaming_tool(self) -> None:
        """Middleware transparently forwards each chunk of a streaming tool."""
        execution_order: list[str] = []
        tool = _StreamingTool(
            middlewares=[_make_recording_middleware("mw", execution_order)],
        )

        chunks = await self._drain(await tool(n=3))

        self.assertEqual(
            chunks,
            [
                _expected_chunk("chunk-0"),
                _expected_chunk("chunk-1"),
                _expected_chunk("chunk-2"),
            ],
        )
        self.assertEqual(execution_order, ["mw-pre", "mw-post"])

    async def test_middleware_can_rewrite_input_kwargs(self) -> None:
        """A middleware can mutate input_kwargs so the tool sees new args."""

        class _RewriteMiddleware(ToolMiddlewareBase):
            async def on_tool_call(
                self,
                tool: Any,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator:
                input_kwargs["injected"] = "value"
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        tool = _NonStreamingTool(middlewares=[_RewriteMiddleware()])
        chunks = await self._drain(await tool(original="x"))

        self.assertEqual(
            chunks,
            [
                _expected_chunk(
                    "call() kwargs={'original': 'x', 'injected': 'value'}",
                ),
            ],
        )

    async def test_middleware_can_transform_chunks(self) -> None:
        """A middleware can transform the chunks yielded by the tool."""

        class _UppercaseMiddleware(ToolMiddlewareBase):
            async def on_tool_call(
                self,
                tool: Any,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator:
                async for chunk in next_handler(**input_kwargs):
                    yield ToolChunk(
                        content=[
                            TextBlock(text=chunk.content[0].text.upper()),
                        ],
                    )

        tool = _StreamingTool(middlewares=[_UppercaseMiddleware()])
        chunks = await self._drain(await tool(n=2))

        self.assertEqual(
            chunks,
            [_expected_chunk("CHUNK-0"), _expected_chunk("CHUNK-1")],
        )

    async def test_middleware_can_short_circuit(self) -> None:
        """A middleware that never calls next_handler skips the tool."""
        called = {"value": False}

        class _ShortCircuitTool(_NonStreamingTool):
            async def call(self, **kwargs: Any) -> ToolChunk:
                called["value"] = True
                return await super().call(**kwargs)

        class _ShortCircuitMiddleware(ToolMiddlewareBase):
            async def on_tool_call(
                self,
                tool: Any,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator:
                yield ToolChunk(content=[TextBlock(text="short-circuited")])

        tool = _ShortCircuitTool(middlewares=[_ShortCircuitMiddleware()])
        chunks = await self._drain(await tool())

        self.assertFalse(called["value"])
        self.assertEqual(chunks, [_expected_chunk("short-circuited")])

    async def test_middleware_exception_propagates(self) -> None:
        """An exception raised in a middleware propagates to the caller."""

        class _BoomMiddleware(ToolMiddlewareBase):
            async def on_tool_call(
                self,
                tool: Any,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator:
                raise ValueError("boom")
                yield  # pylint: disable=unreachable

        tool = _NonStreamingTool(middlewares=[_BoomMiddleware()])

        with self.assertRaises(ValueError):
            await self._drain(await tool())

    async def test_positional_args_rejected(self) -> None:
        """Calling a tool with positional args raises TypeError instead of
        silently dropping them."""
        tool = _NonStreamingTool()
        with self.assertRaises(TypeError):
            await tool("positional")  # type: ignore[call-arg]

    async def test_missing_super_init_no_middleware(self) -> None:
        """A tool that skips super().__init__() still works on the
        no-middleware path via the getattr fallback for _middlewares."""
        tool = _NoSuperInitTool()
        self.assertFalse(hasattr(tool, "_middlewares"))
        result = await tool()
        self.assertIsInstance(result, ToolChunk)
        self.assertEqual(result.model_dump(), _expected_chunk("no super init"))
