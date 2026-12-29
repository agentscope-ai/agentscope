# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""Test cases for the tool-level onion middleware mechanism."""
import asyncio
import builtins
import json
import sys
from dataclasses import dataclass
from datetime import date
from typing import Annotated, Any, AsyncGenerator, Iterable
from unittest.async_case import IsolatedAsyncioTestCase
from uuid import UUID

from mcp import Client, StdioServerParameters, stdio_client
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    ValidationError,
    WithJsonSchema,
    field_serializer,
    field_validator,
)
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticCustomError
from typing_extensions import TypeAliasType
from utils import MockModel, expected_tool_results, tool_results
from utils import expected_tool_chunk as _expected_chunk

from agentscope.agent import Agent
from agentscope.event import (
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
)
from agentscope.model import ChatResponse
from agentscope.tool import (
    Toolkit,
    FunctionTool,
    MCPTool,
    ToolBase,
    ToolMiddlewareBase,
    ToolChunk,
)
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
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


class AgentMiddlewareTest(IsolatedAsyncioTestCase):
    """Exercise middleware through the agent's final dispatch check."""

    async def _run_tool(
        self,
        tool: FunctionTool,
        arguments: dict,
    ) -> tuple:
        model = MockModel(stream=False, context_size=32768)
        call = ToolCallBlock(
            id="one",
            name=tool.name,
            input=json.dumps(arguments),
        )
        model.set_responses(
            [
                ChatResponse(content=[call], is_last=True),
                ChatResponse(content=[TextBlock(text="done")], is_last=True),
            ],
        )
        agent = Agent("agent", "Help", model, toolkit=Toolkit(tools=[tool]))
        events = [e async for e in agent.reply_stream(UserMsg("user", "Go"))]
        self.assertEqual(
            [
                e.tool_call_id
                for e in events
                if isinstance(e, ToolResultStartEvent)
            ],
            ["one"],
        )
        self.assertNotIn("private-value", agent.state.model_dump_json())
        for event in events:
            self.assertNotIn("private-value", event.model_dump_json())
        return (
            [e.state for e in events if isinstance(e, ToolResultEndEvent)],
            [
                e.delta
                for e in events
                if isinstance(e, ToolResultTextDeltaEvent)
            ],
        )

    async def test_injected_arguments_stay_private(self) -> None:
        """Keep injected objects out of JSON and preserve their identity."""
        received = []

        def search(query: str, ctx: SkipJsonSchema[Any] = None) -> str:
            received.append(ctx)
            return query

        for value in ("private-value", object(), {"key": "private-value"}):
            with self.subTest(kind=type(value)):
                received.clear()
                tool = FunctionTool(
                    search,
                    is_read_only=True,
                    middlewares=[_Inject(ctx=value), _Inject()],
                )
                result = await self._run_tool(tool, {"query": "ok"})
                self.assertEqual(result, (["success"], ["ok"]))
                self.assertIs(received[0], value)
                states, _ = await self._run_tool(
                    tool,
                    {"query": "ok", "ctx": 1},
                )
                self.assertEqual((states, len(received)), (["error"], 1))

    async def test_public_alias_after_rename(self) -> None:
        """Recheck a middleware rename using the public schema."""

        class Rename(ToolMiddlewareBase):
            """Forward the public ID under the Python name."""

            async def on_tool_call(
                self,
                tool: ToolBase,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                async for chunk in next_handler(key=input_kwargs["id"]):
                    yield chunk

        def lookup(
            key: Annotated[UUID, Field(alias="id", strict=True)],
        ) -> str:
            return key.hex

        tool = FunctionTool(lookup, is_read_only=True, middlewares=[Rename()])
        key = UUID(int=1)
        self.assertEqual(
            await self._run_tool(tool, {"id": str(key)}),
            (["success"], [key.hex]),
        )

    async def test_typed_public_argument(self) -> None:
        """Approve the effective JSON value and execute with a UUID."""
        checked = []
        received = []

        def lookup(key: Annotated[UUID, Field(strict=True)]) -> str:
            received.append(key)
            return key.hex

        async def check(tool: ToolBase, arguments: dict) -> bool:
            checked.append(arguments)
            return True

        effective = UUID(int=2)
        tool = FunctionTool(
            lookup,
            is_read_only=True,
            middlewares=[_Inject(key=effective)],
        )
        arguments = {"key": str(UUID(int=1))}
        call = ToolCallBlock(
            id="one",
            name=tool.name,
            input=json.dumps(arguments),
        )
        edited = UUID(int=3)

        def edit(tool: ToolBase, arguments: dict) -> dict:
            self.assertEqual(arguments, {"key": str(effective)})
            return {"key": str(edited)}

        toolkit = Toolkit(tools=[tool])
        for callback in (None, edit):
            stream = toolkit.call_tool(
                call,
                AgentState(),
                before_call=check,
                edit_input=callback,
            )
            results = [item async for item in stream]
            self.assertEqual(results[-1].state, "success")
        self.assertEqual(
            checked,
            [{"key": str(effective)}, {"key": str(edited)}],
        )
        self.assertEqual(
            await self._run_tool(tool, arguments),
            (["success"], [effective.hex]),
        )
        self.assertEqual(received, [effective, edited, effective])

    async def test_lossy_public_argument(self) -> None:
        """Never execute values omitted or changed by serialization."""

        class Options(BaseModel):
            """Both settings are part of the public input schema."""

            precision: int = Field(default=1, exclude=True)
            scale: int = 1

            @field_serializer("scale")
            def serialize_scale(self, value: int) -> int:
                """Simulate a serializer that clips the input."""
                return min(value, 2)

        calls = []

        def calculate(options: Options) -> str:
            calls.append((options.precision, options.scale))
            return "done"

        for value in (Options(precision=3), Options(scale=3)):
            with self.subTest(options=value):
                calls.clear()
                tool = FunctionTool(
                    calculate,
                    is_read_only=True,
                    middlewares=[_Inject(options=value)],
                )
                states, _ = await self._run_tool(tool, {"options": {}})
                self.assertEqual((states, calls), (["error"], []))

    async def test_untyped_json_coercion(self) -> None:
        """Reject implicit JSON conversions without a declared inverse."""
        calls = []

        def lookup(value: Any) -> str:
            calls.append(value)
            return "done"

        for value in (
            {1: "preview"},
            (1, 2),
            [{"nested": {1: "preview"}}],
            {1: "preview", "1": "other"},
            float("nan"),
        ):
            with self.subTest(value=value):
                calls.clear()
                tool = FunctionTool(
                    lookup,
                    is_read_only=True,
                    middlewares=[_Inject(value=value)],
                )
                states, _ = await self._run_tool(tool, {"value": {}})
                self.assertEqual((states, calls), (["error"], []))

    async def test_declared_integer_keys(self) -> None:
        """Approve string keys and rebuild integer keys from the schema."""
        checked = []
        calls = []

        def lookup(value: dict[int, str]) -> str:
            calls.append(value)
            return value[1]

        async def check(tool: ToolBase, arguments: dict) -> bool:
            checked.append(arguments)
            return True

        tool = FunctionTool(lookup, middlewares=[_Inject(value={1: "ok"})])
        call = ToolCallBlock(id="one", name=tool.name, input='{"value": {}}')
        stream = Toolkit(tools=[tool]).call_tool(
            call,
            AgentState(),
            before_call=check,
        )
        results = [item async for item in stream]
        self.assertEqual(results[-1].state, "success")
        self.assertEqual(checked, [{"value": {"1": "ok"}}])
        self.assertEqual(calls, [{1: "ok"}])

    async def test_lossless_public_argument(self) -> None:
        """Rebuild typed inputs from approved JSON with public aliases."""

        validations = []

        class Options(BaseModel):
            """Public input with a strict date."""

            day: date = Field(alias="when", strict=True)

            @field_validator("day")
            @classmethod
            def record_day(cls, value: date) -> date:
                """Record each conversion of the approved value."""
                validations.append(value)
                return value

        calls = []

        def lookup(options: Options) -> str:
            calls.append(options)
            return options.day.isoformat()

        original = Options(when=date(2026, 1, 2))
        validations.clear()
        tool = FunctionTool(
            lookup,
            is_read_only=True,
            middlewares=[_Inject(options=original)],
        )
        result = await self._run_tool(
            tool,
            {"options": {"when": "2026-01-01"}},
        )
        self.assertEqual(result, (["success"], ["2026-01-02"]))
        self.assertEqual(calls, [original])
        self.assertEqual(validations, [original.day])

    async def test_retry_after_timeout(self) -> None:
        """Retry a failed call only while the same operation is allowed."""

        class Retry(ToolMiddlewareBase):
            """Try once more after a transient failure."""

            async def on_tool_call(
                self,
                tool: FunctionTool,
                input_kwargs: dict,
                next_handler: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                try:
                    async for chunk in next_handler(**input_kwargs):
                        yield chunk
                except TimeoutError:
                    if change == "middleware":
                        yield ToolChunk(content=[TextBlock(text="progress")])
                    if change == "input":
                        input_kwargs["query"] = "other"
                    if change == "policy":
                        # pylint: disable-next=protected-access
                        tool._permission = PermissionDecision(
                            PermissionBehavior.DENY,
                            "Revoked",
                        )
                    if change == "target":
                        tool.name = "replacement"
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        async def lookup(query: str) -> AsyncGenerator[str, None]:
            calls.append(query)
            if len(calls) == 1 and change != "success":
                if change == "partial":
                    yield "started"
                raise TimeoutError("transient")
            yield query

        cases = (
            "none",
            "input",
            "policy",
            "target",
            "partial",
            "middleware",
            "success",
        )
        for change in cases:
            with self.subTest(change=change):
                calls = []
                tool = FunctionTool(
                    lookup,
                    is_read_only=True,
                    middlewares=[Retry()],
                )
                result = await self._run_tool(tool, {"query": "ok"})
                if change == "none":
                    self.assertEqual(result, (["success"], ["ok"]))
                    self.assertEqual(calls, ["ok", "ok"])
                else:
                    self.assertEqual((result[0], calls), (["error"], ["ok"]))
                    if change == "middleware":
                        self.assertEqual(result[1][0], "progress")


class _ToolInputTestCase(IsolatedAsyncioTestCase):
    """Compare the full tool stream and final response."""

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


class ToolValidationTest(_ToolInputTestCase):
    """Exercise custom and lazy validators through toolkit dispatch."""

    async def test_iterable_is_checked_before_call(self) -> None:
        """Validate every JSON item before the tool can have side effects."""
        received = []

        def consume(values: Iterable[int]) -> list[int]:
            received.append("called")
            return list(values)

        tool = FunctionTool(
            consume,
            middlewares=[_Inject(values=[1, "middleware-private"])],
        )
        await self._assert_tool_call(
            tool,
            {"values": [1]},
            "Invalid argument 'values' [type=int_parsing]",
            error=True,
        )
        self.assertEqual(received, [])
        await self._assert_tool_call(
            FunctionTool(consume),
            {"values": [1, "2"]},
            "[1, 2]",
        )
        self.assertEqual(received, ["called"])

    async def test_validator_created_iterator_stays_lazy(self) -> None:
        """A validator can produce an unbounded stream from a finite input."""

        def numbers(items: list[int]) -> Iterable[int]:
            yield from items
            self.fail("The tool only requested the first item")

        def first(
            values: Annotated[Iterable[int], BeforeValidator(numbers)],
        ) -> int:
            return next(iter(values))

        await self._assert_tool_call(
            FunctionTool(first),
            {"values": [2]},
            "2",
        )

    async def test_nested_iterable_error_is_private(self) -> None:
        """Late item errors stay private even after the first chunk."""

        class Batch(BaseModel):
            """A model with a lazy collection."""

            items: Iterable[int]

        def consume(batch: Batch) -> list[int]:
            return list(batch.items)

        def grouped(batch: Batch) -> list[int]:
            try:
                return consume(batch)
            except ValidationError as exc:
                raise builtins.ExceptionGroup("items", [exc]) from exc

        async def stream(batch: Batch) -> AsyncGenerator[str, None]:
            yield "ready"
            yield str(list(batch.items))

        inject = _Inject(batch={"items": ["middleware-private"]})
        inputs = {"batch": {"items": [1]}}
        message = "Invalid iterable argument"
        for func in (consume, grouped):
            with self.subTest(func=func):
                await self._assert_tool_call(
                    FunctionTool(func, middlewares=[inject]),
                    inputs,
                    message,
                    error=True,
                )
        expected = expected_tool_results("1", message, error=True)
        expected[-1]["content"] = _expected_chunk(f"ready{message}")["content"]
        self.assertEqual(
            await tool_results(
                FunctionTool(stream, middlewares=[inject]),
                **inputs,
            ),
            [_expected_chunk("ready"), *expected],
        )

    async def test_custom_type_with_json_schema(self) -> None:
        """The adapter supports the same custom types as the schema."""

        class Token:
            """A Python token constructed from a JSON string."""

            def __init__(self, value: str) -> None:
                self.value = value

        token_type = Annotated[
            Token,
            BeforeValidator(Token),
            WithJsonSchema({"type": "string"}),
        ]

        @dataclass
        class Request:
            """A dataclass with a custom field."""

            token: token_type

        class Options(BaseModel):
            """A model with its own configuration."""

            model_config = ConfigDict(str_to_upper=True)
            label: str

        def custom(x: token_type) -> str:
            return x.value

        def nested(request: Request, options: Options) -> str:
            return f"{options.label} {request.token.value}"

        tool = FunctionTool(custom)
        self.assertEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
        )
        await self._assert_tool_call(tool, {"x": "test"}, "test")
        await self._assert_tool_call(
            FunctionTool(nested),
            {"request": {"token": "test"}, "options": {"label": "key"}},
            "KEY test",
        )


class ToolInputTest(_ToolInputTestCase):
    """Check binding and validation across the middleware boundary."""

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

    async def test_aliased_parameter_by_python_name(self) -> None:
        """Both spellings must convert values and enforce constraints."""

        def lookup(
            tenant: Annotated[int, Field(alias="account", gt=0)] = 1,
        ) -> str:
            return str(tenant + 1)

        tool = FunctionTool(lookup)
        for key in ("account", "tenant"):
            with self.subTest(key=key):
                await self._assert_tool_call(
                    tool,
                    {key: -5},
                    "Invalid argument 'account' [type=greater_than]",
                    error=True,
                )
                await self._assert_tool_call(tool, {key: "2"}, "3")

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

    async def test_middleware_additions_are_python_inputs(self) -> None:
        """Middleware owns new values, including one-shot iterators."""
        original = iter([1, 2, 3])
        supplied = [1]

        def store(
            items: SkipJsonSchema[list[int]] = None,
            flags: list[bool] = None,
        ) -> str:
            self.assertIs(items, original)
            self.assertIs(flags, supplied)
            self.assertIs(type(flags[0]), int)
            return str(list(items))

        inject = _Inject(items=original, flags=supplied)
        tool = FunctionTool(store, middlewares=[inject])
        await self._assert_tool_call(tool, {}, "[1, 2, 3]")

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

    async def test_hidden_custom_context(self) -> None:
        """Middleware can inject a Python type omitted from the schema."""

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

    async def test_rewritten_input_error_is_private(self) -> None:
        """Never include a private dictionary key in validation errors."""

        def check(data: dict[str, int]) -> str:
            self.fail("Invalid data reached the function")

        for value, code in (
            ("invalid", "int_parsing"),
            (object(), "int_type"),
        ):
            with self.subTest(code=code):
                inject = _Inject(data={"middleware-only-test-value": value})
                await self._assert_tool_call(
                    FunctionTool(check, middlewares=[inject]),
                    {"data": {}},
                    f"Invalid argument 'data' [type={code}]",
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
            {"query": "ok", "key": "pending"},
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

    async def test_named_alias_is_hidden(self) -> None:
        """Field visibility follows the schema even through named aliases."""
        tenant_type = TypeAliasType("Tenant", SkipJsonSchema[str])
        seen = []

        def search(
            query: str,
            tenant: tenant_type = "trusted",  # type: ignore[valid-type]
        ) -> str:
            seen.append(tenant)
            return query

        tool = FunctionTool(search)
        self.assertEqual(
            tool.input_schema,
            {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        )
        await self._assert_tool_call(
            tool,
            {"query": "ok", "tenant": "untrusted"},
            "Cannot supply a hidden tool argument",
            error=True,
        )
        self.assertEqual(seen, [])
        await self._assert_tool_call(tool, {"query": "ok"}, "ok")
        self.assertEqual(seen, ["trusted"])

    async def test_conflicting_argument_names(self) -> None:
        """A public alias must never replace a second binding."""

        def lookup(tenant: Annotated[str, Field(alias="account")]) -> str:
            self.fail("Ambiguous input reached the function")

        for target, inputs in (
            (FunctionTool(lookup), {"account": "a", "tenant": "b"}),
            (
                FunctionTool(lookup, middlewares=[_Inject(tenant="ok")]),
                {"account": "a"},
            ),
        ):
            await self._assert_tool_call(
                target,
                inputs,
                "Multiple values for argument 'tenant'",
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

        def book(
            trip: Trip,
            ctx: Context | None = None,
            extra: Any = None,
        ) -> str:
            received.append((trip.start, ctx, extra))
            return str(trip.start)

        tool = FunctionTool(book, middlewares=[_Inject(ctx=ctx, extra=opaque)])
        trip = {"start": "2026-12-15"}
        for inputs in (
            {"trip": trip},
            {"trip": trip, "ctx": {"user": "Bob"}},
        ):
            with self.subTest(inputs=inputs):
                received.clear()
                await self._assert_tool_call(tool, inputs, "2026-12-15")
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
                async for chunk in next_handler(**input_kwargs):
                    yield chunk

        def lookup(
            key: Annotated[UUID, Field(strict=True)],
            _agent_state: AgentState,
        ) -> str:
            received.append((key, isinstance(_agent_state, AgentState)))
            return key.hex

        tool = FunctionTool(
            lookup,
            middlewares=[RewriteKey()],
            is_state_injected=True,
        )
        await self._assert_tool_call(
            tool,
            {"key": "pending"},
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

    async def _assert_catalog_result(
        self,
        tool: MCPTool,
        arguments: dict[str, str],
    ) -> None:
        """Check both MCP items and their combined toolkit response."""
        payload = '\n{"result": "catalog"}'
        expected = expected_tool_results("1", "catalog" + payload)
        expected[0]["content"] = (
            _expected_chunk("catalog")["content"]
            + _expected_chunk(payload)["content"]
        )
        self.assertEqual(await tool_results(tool, **arguments), expected)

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
                await self._assert_catalog_result(tool, {"index": "catalog"})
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
                        await self._assert_catalog_result(
                            tool,
                            {"self": "catalog"},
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
