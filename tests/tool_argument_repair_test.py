# -*- coding: utf-8 -*-
"""Unittests for the schema-guided repair of the tool call arguments."""

import json
import unittest
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyString, MockModel

from agentscope._utils._common import _json_loads_with_repair
from agentscope.agent import Agent, InjectionConfig
from agentscope.exception import ToolJSONDecodeError
from agentscope.formatter._formatter_base import _parse_tool_call_dict
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatResponse
from agentscope.permission import (
    PermissionBehavior,
    PermissionContext,
    PermissionDecision,
)
from agentscope.tool import ToolBase, ToolChunk, Toolkit


class _RecordTool(ToolBase):
    """A tool that records the arguments reaching the permission checking
    and the execution. It overrides ``__call__`` on purpose, so that the
    arguments are only repaired by ``Toolkit.call_tool``."""

    name = "record"
    description = "Record the given value."
    is_concurrency_safe = True
    is_read_only = False

    def __init__(self, value_schema: dict[str, Any]) -> None:
        """Initialize the tool with the schema of the ``value`` argument."""
        super().__init__()
        self.input_schema = {
            "type": "object",
            "properties": {"value": value_schema},
            "required": ["value"],
        }
        self.permission_inputs: list[dict[str, Any]] = []
        self.executed: list[Any] = []

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Record and allow the tool input."""
        self.permission_inputs.append(tool_input)
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message="Allowed",
        )

    async def __call__(self, value: Any) -> ToolChunk:
        """Record the executed value."""
        self.executed.append(value)
        return ToolChunk(content=[TextBlock(text="Recorded")])


class JsonLoadsWithRepairTest(unittest.TestCase):
    """Unittest for the `_json_loads_with_repair` function."""

    def test_repair_argument_types(self) -> None:
        """Test repairing the argument types with the given schema."""
        schema = {
            "type": "object",
            "properties": {
                "count": {"type": "integer"},
                "verbose": {"type": "boolean"},
                "tags": {"type": "array", "items": {"type": "string"}},
            },
        }
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"count": "42", "verbose": "true", "tags": "a"}',
                schema,
            ),
            {"count": 42, "verbose": True, "tags": ["a"]},
        )
        # A malformed JSON string is repaired in both syntax and types
        self.assertDictEqual(
            _json_loads_with_repair("{count: '42', verbose: 'true',", schema),
            {"count": 42, "verbose": True},
        )
        # Without a schema, the arguments are kept as they are
        self.assertDictEqual(
            _json_loads_with_repair('{"count": "42"}'),
            {"count": "42"},
        )

    def test_reject_bare_values_that_absorb_separators(self) -> None:
        """Reject a separator captured as part of an unquoted value."""
        for raw in (
            '{"enabled": tru, "count": 3}',
            '{"unit": celsius, "count": 3}',
            '{"a": {"b": nul}}',
        ):
            for schema in (None, {"type": "object"}):
                with self.subTest(raw=raw, schema=schema):
                    with self.assertRaises(ToolJSONDecodeError):
                        _json_loads_with_repair(raw, schema)

    def test_reference_errors_fall_back_to_repair(self) -> None:
        """A failed reference parse must not interrupt argument repair."""
        loads = json.loads

        def parse(text: str) -> Any:
            if text == '{"value": "celsius"}':
                raise error
            return loads(text)

        with patch("json.loads", side_effect=parse):
            for error in (ValueError, RecursionError):
                with self.subTest(error=error):
                    self.assertDictEqual(
                        _json_loads_with_repair('{"value": celsius}'),
                        {"value": "celsius"},
                    )

    def test_keep_faithful_repairs(self) -> None:
        """Allow quoted punctuation, truncation and schema coercion."""
        cases: list[tuple[str, dict[str, Any]]] = [
            (
                '{"quoted":"tru, ","items":[tru,2]}',
                {"quoted": "tru, ", "items": ["tru", 2]},
            ),
            ('{"enabled": False, "n": 3}', {"enabled": False, "n": 3}),
            ('{"value": None, "count": 3}', {"value": None, "count": 3}),
            ('{"value": "None", "count": 3}', {"value": "None", "count": 3}),
            ('{"value": tru', {"value": "tru"}),
            ('{"a": 1, "b": [1, 2', {"a": 1, "b": [1, 2]}),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertDictEqual(_json_loads_with_repair(raw), expected)

        self.assertDictEqual(
            _json_loads_with_repair(
                '{"count": "7", "unit": celsius}',
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                },
            ),
            {"count": 7, "unit": "celsius"},
        )

    def test_keep_unrepairable_arguments(self) -> None:
        """Test that unrepairable arguments are left to the validation."""
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"count": "many"}',
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                },
            ),
            {"count": "many"},
        )
        # Dropping an argument is a rewrite rather than a type repair
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"count": "42", "verbse": true}',
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "additionalProperties": False,
                },
            ),
            {"count": "42", "verbse": True},
        )
        # ...also when the dropped argument sits in a nested object
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"opts": {"unit": "C", "verbse": true}}',
                {
                    "type": "object",
                    "properties": {
                        "opts": {
                            "type": "object",
                            "properties": {"unit": {"type": "string"}},
                            "additionalProperties": False,
                        },
                    },
                },
            ),
            {"opts": {"unit": "C", "verbse": True}},
        )
        # ...or in an object inside an array
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"items": [{"unit": "C", "verbse": true}]}',
                {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"unit": {"type": "string"}},
                                "additionalProperties": False,
                            },
                        },
                    },
                },
            ),
            {"items": [{"unit": "C", "verbse": True}]},
        )
        # ...and when the repair truncates an array itself
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"items": [1, 2, 3], "name": "x"}',
                {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "prefixItems": [{"type": "integer"}],
                            "items": False,
                        },
                    },
                },
            ),
            {"items": [1, 2, 3], "name": "x"},
        )
        # Type repairs inside a nested object still happen
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"opts": {"unit": 123}}',
                {
                    "type": "object",
                    "properties": {
                        "opts": {
                            "type": "object",
                            "properties": {"unit": {"type": "string"}},
                        },
                    },
                },
            ),
            {"opts": {"unit": "123"}},
        )

    def test_keep_arguments_when_repair_truncates_arrays(self) -> None:
        """Preserve arguments when repair drops array elements."""
        cases: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
            (
                "truncated",
                {"items": [1, 2, 3], "name": "x"},
                {"items": [1], "name": "x"},
            ),
            (
                "emptied",
                {"items": [1]},
                {"items": []},
            ),
            (
                "nested",
                {"groups": [{"items": [1, 2]}]},
                {"groups": [{"items": [1]}]},
            ),
        ]
        for case_name, original, repaired in cases:
            with self.subTest(case_name=case_name):
                # Schema repair behavior varies across dependency versions.
                with patch("json_repair.repair_json", return_value=repaired):
                    self.assertDictEqual(
                        _json_loads_with_repair(
                            json.dumps(original),
                            {"type": "object"},
                        ),
                        original,
                    )

    def test_empty_arguments_are_an_empty_object(self) -> None:
        """Test that an empty argument payload is parsed as no arguments."""
        for json_str in ["", "   "]:
            with self.subTest(json_str=json_str):
                self.assertDictEqual(_json_loads_with_repair(json_str), {})

    def test_reject_invalid_arguments(self) -> None:
        """Test the arguments that cannot be loaded into a valid dict."""
        for json_str in ['"hello"', "[1, 2]", '{"a": 1}{"b": 2}']:
            with self.subTest(json_str=json_str):
                with self.assertRaises(ToolJSONDecodeError):
                    _json_loads_with_repair(json_str)

        # NaN and Infinity pass jsonschema as numbers, but silently bypass
        # the minimum/maximum constraints
        for json_str in ['{"ratio": NaN}', '{"ratio": "1e400"}']:
            with self.subTest(json_str=json_str):
                with self.assertRaises(ToolJSONDecodeError):
                    _json_loads_with_repair(
                        json_str,
                        {
                            "type": "object",
                            "properties": {"ratio": {"type": "number"}},
                        },
                    )

        # The same guard applies on the schema-less path: its early return
        # used to bypass it, letting NaN reserialize into invalid JSON
        for json_str in ['{"ratio": NaN}', '{"ratio": Infinity}']:
            with self.subTest(json_str=json_str, schema=None):
                with self.assertRaises(ToolJSONDecodeError):
                    _json_loads_with_repair(json_str)

    def test_reject_concatenated_objects(self) -> None:
        """Reject several objects instead of silently keeping the last one."""
        first, second = '{"sql": "SELECT 1"}', '{"sql": "SELECT 2"}'
        schema = {
            "type": "object",
            "properties": {"sql": {"type": "string"}},
            "required": ["sql"],
        }
        for raw in (
            first + second,
            f"{first}\n{second}",
            f"{first} {second}",
            f"{first};{second}",
            first + second + '{"sql": "SELECT 3"}',
            # The dropped object is neither the first nor the last one
            first + second + first,
            # The second object is truncated or malformed
            first + '{"sql": "SELE',
            first + "{'sql': 'SELECT 2'}",
        ):
            for tool_schema in (None, schema):
                with self.subTest(raw=raw, schema=tool_schema):
                    with self.assertRaises(ToolJSONDecodeError) as caught:
                        _json_loads_with_repair(raw, tool_schema)
                    self.assertIn(
                        "Each tool call accepts exactly one JSON object.",
                        str(caught.exception),
                    )

    def test_keep_repairs_with_extra_data(self) -> None:
        """Extra data that is not another object must not block the repair."""
        cases: list[tuple[str, dict[str, Any]]] = [
            ('{"sql": "SELECT 1"}}', {"sql": "SELECT 1"}),
            ('{"sql": "SELECT 1"} That is all.', {"sql": "SELECT 1"}),
            ('{"sql": "SELECT 1"}{"sql": "SELECT 1"}', {"sql": "SELECT 1"}),
            ('{"sql": "SELECT 1"}{}', {"sql": "SELECT 1"}),
            ('{}{"sql": "SELECT 1"}', {"sql": "SELECT 1"}),
            ('{"sql": "a}{b"}', {"sql": "a}{b"}),
            ('{"sql": "a}{b"}}', {"sql": "a}{b"}),
            ('{"sql": "say "hi" }{ x"}', {"sql": 'say "hi" }{ x'}),
            # A premature closing brace splits one object, not two
            (
                '{"a": {"b": 1}}, "c": {"d": 2}}',
                {"a": {"b": 1}, "c": {"d": 2}},
            ),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertDictEqual(_json_loads_with_repair(raw), expected)

    def test_formatter_falls_back_for_excessively_nested_arguments(
        self,
    ) -> None:
        """Keep the formatter fallback when JSON exceeds decoder capacity."""
        raw = '{"value":' * 50_000 + "0" + "}" * 50_000
        self.assertDictEqual(_parse_tool_call_dict(raw), {})

    def test_reject_excessively_nested_arguments(self) -> None:
        """Report decoder recursion failures as bounded tool errors."""
        for raw in (
            '{"value":' * 50_000 + "0" + "}" * 50_000,
            '{"value":' + "[" * 50_000 + "0" + "]" * 50_000 + "}",
        ):
            for schema in (None, {"type": "object"}):
                with self.subTest(schema=schema):
                    with self.assertRaises(ToolJSONDecodeError) as caught:
                        _json_loads_with_repair(raw, schema)
                    self.assertIn("RecursionError", str(caught.exception))
                    self.assertIn("[TRUNCATE]", str(caught.exception))
                    self.assertNotIn(raw, str(caught.exception))

        self.assertDictEqual(
            _json_loads_with_repair('{"value":{"items":[1,2]}}'),
            {"value": {"items": [1, 2]}},
        )


class ToolCallArgumentRepairTest(IsolatedAsyncioTestCase):
    """Unittest for repairing the arguments within an agent reply."""

    async def test_excessively_nested_arguments_do_not_dispatch(self) -> None:
        """Reject deep inputs and continue through repeated tool failures."""
        raw = '{"value":' * 50_000 + "0" + "}" * 50_000
        tool = _RecordTool({"type": "object"})
        model = MockModel(context_size=1_000_000)
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id=f"call_{index}",
                            name="record",
                            input=raw,
                        ),
                    ],
                    is_last=True,
                )
                for index in range(3)
            ]
            + [ChatResponse(content=[TextBlock(text="Done")], is_last=True)],
        )
        agent = Agent(
            name="Friday",
            system_prompt="Record the value.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
        )

        await agent.reply(UserMsg(name="user", content="Record"))

        results = agent.state.context[-1].get_content_blocks("tool_result")
        self.assertEqual(len(results), 3)
        for result in results:
            self.assertEqual(result.state, "error")
            self.assertIn("RecursionError", str(result.output))
            self.assertIn("[TRUNCATE]", str(result.output))
        self.assertListEqual(tool.permission_inputs, [])
        self.assertListEqual(tool.executed, [])
        self.assertEqual(model.cnt, 4)

    async def test_syntax_errors_do_not_dispatch_partial_values(self) -> None:
        """Validate or repair the whole input before dispatching the tool."""
        cases: list[tuple[str, dict[str, Any], list[Any]]] = [
            ('{"value":{"b":nul}}', {"type": "object"}, []),
            ('{"value":truee}', {"type": "boolean"}, []),
            ('{"value":None}', {"type": "null"}, [None]),
            ('{"value":[1 2, 3]}', {"type": "array"}, [[1, 2, 3]]),
            (
                r'{"value":{"content":"line\n","items":[1 2,3]}}',
                {"type": "object"},
                [{"content": "line\n", "items": [1, 2, 3]}],
            ),
            (r'{"value":"line\n",}', {"type": "string"}, ["line\n"]),
        ]
        for raw, schema, expected in cases:
            with self.subTest(raw=raw):
                tool = _RecordTool(schema)
                call = ToolCallBlock(id="call_0", name="record", input=raw)
                model = MockModel()
                model.set_responses(
                    [
                        ChatResponse(content=[call], is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="Done")],
                            is_last=True,
                        ),
                    ],
                )
                agent = Agent(
                    name="Friday",
                    system_prompt="Record the value.",
                    model=model,
                    toolkit=Toolkit(tools=[tool]),
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )
                await agent.reply(UserMsg(name="user", content="Record"))
                result = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )[0]
                self.assertEqual(
                    result.state,
                    "success" if expected else "error",
                )
                self.assertListEqual(tool.executed, expected)
                self.assertListEqual(
                    tool.permission_inputs,
                    [{"value": value} for value in expected] * 2,
                )

    async def test_repaired_arguments_reach_permission_and_execution(
        self,
    ) -> None:
        """Test that the repaired arguments are used consistently, while the
        tool call input keeps what the model generated."""
        tool = _RecordTool({"type": "integer"})
        tool_call = ToolCallBlock(
            id="record_call_0",
            name="record",
            input='{"value": "42"}',
        )
        model = MockModel()
        model.set_responses(
            [
                [ChatResponse(content=[tool_call], is_last=True)],
                [
                    ChatResponse(
                        content=[TextBlock(text="Done")],
                        is_last=True,
                    ),
                ],
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You're a helpful assistant.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        await agent.reply(UserMsg(name="user", content="Record 42"))

        # Both the initial check and the dispatch check see the repair.
        self.assertListEqual(tool.permission_inputs, [{"value": 42}] * 2)
        self.assertListEqual(tool.executed, [42])
        self.assertEqual(tool_call.input, '{"value": "42"}')
        self.assertListEqual(
            [
                block.model_dump()
                for block in agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
            ],
            [
                {
                    "type": "tool_result",
                    "id": "record_call_0",
                    "name": "record",
                    "output": [
                        {
                            "type": "text",
                            "text": "Recorded",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    async def test_concatenated_arguments_are_resent(self) -> None:
        """Replay valid JSON with the error and run the corrected calls."""
        tool = _RecordTool({"type": "string"})
        raw = '{"value": "order"}{"value": "seller"}'
        model = MockModel()
        model.set_responses(
            [
                ChatResponse(
                    content=[
                        ToolCallBlock(id="call_0", name="record", input=raw),
                    ],
                    is_last=True,
                ),
                ChatResponse(
                    content=[
                        ToolCallBlock(
                            id="call_1",
                            name="record",
                            input='{"value": "order"}',
                        ),
                        ToolCallBlock(
                            id="call_2",
                            name="record",
                            input='{"value": "seller"}',
                        ),
                    ],
                    is_last=True,
                ),
                ChatResponse(content=[TextBlock(text="Done")], is_last=True),
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You're a helpful assistant.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        executed_before_request: list[list[Any]] = []
        requests: list[list[dict[str, Any]]] = []
        call_api = model._call_api  # pylint: disable=protected-access

        async def capture(*args: Any, **kwargs: Any) -> Any:
            executed_before_request.append(list(tool.executed))
            requests.append(await model.formatter.format(kwargs["messages"]))
            return await call_api(*args, **kwargs)

        with patch.object(model, "_call_api", capture):
            await agent.reply(UserMsg(name="user", content="Record both"))

        # Nothing runs until the model has seen the error
        self.assertListEqual(executed_before_request[:2], [[], []])
        call_message, result_message = requests[1][-2:]
        self.assertListEqual(
            call_message["tool_calls"],
            [
                {
                    "id": "call_0",
                    "type": "function",
                    "function": {"name": "record", "arguments": "{}"},
                },
            ],
        )
        # The model still sees both objects in the error
        self.assertEqual(result_message["tool_call_id"], "call_0")
        self.assertIn(raw, result_message["content"])

        self.assertCountEqual(tool.executed, ["order", "seller"])
        self.assertCountEqual(
            tool.permission_inputs,
            [{"value": "order"}, {"value": "seller"}] * 2,
        )
        message = agent.state.context[-1]
        self.assertListEqual(
            [
                (block.id, block.input)
                for block in message.get_content_blocks("tool_call")
            ],
            [
                ("call_0", raw),
                ("call_1", '{"value": "order"}'),
                ("call_2", '{"value": "seller"}'),
            ],
        )
        self.assertListEqual(
            [
                block.model_dump()
                for block in message.get_content_blocks("tool_result")
            ],
            [
                {
                    "type": "tool_result",
                    "id": "call_0",
                    "name": "record",
                    "output": AnyString(),
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ]
            + [
                {
                    "type": "tool_result",
                    "id": call_id,
                    "name": "record",
                    "output": [
                        {
                            "type": "text",
                            "text": "Recorded",
                            "id": AnyString(),
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "state": "success",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                }
                for call_id in ("call_1", "call_2")
            ],
        )
        self.assertIn(
            "Each tool call accepts exactly one JSON object.",
            message.get_content_blocks("tool_result")[0].output,
        )

    async def test_unrepairable_arguments_are_rejected(self) -> None:
        """Test that unrepairable arguments are reported by the validation,
        without reaching the permission checking or the execution."""
        tool = _RecordTool({"type": "integer"})
        tool_call = ToolCallBlock(
            id="record_call_0",
            name="record",
            input='{"value": "many"}',
        )
        model = MockModel()
        model.set_responses(
            [
                [ChatResponse(content=[tool_call], is_last=True)],
                [
                    ChatResponse(
                        content=[TextBlock(text="Done")],
                        is_last=True,
                    ),
                ],
            ],
        )
        agent = Agent(
            name="Friday",
            system_prompt="You're a helpful assistant.",
            model=model,
            toolkit=Toolkit(tools=[tool]),
            injection_config=InjectionConfig(inject_runtime_state=False),
        )

        await agent.reply(UserMsg(name="user", content="Record many"))

        self.assertListEqual(tool.permission_inputs, [])
        self.assertListEqual(tool.executed, [])
        self.assertEqual(tool_call.input, '{"value": "many"}')
        self.assertListEqual(
            [
                block.model_dump()
                for block in agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )
            ],
            [
                {
                    "type": "tool_result",
                    "id": "record_call_0",
                    "name": "record",
                    "output": "Input validation failed for tool 'record': "
                    "'many' is not of type 'integer' (at $.value)",
                    "state": "error",
                    "metadata": {},
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    async def test_nested_validation_errors_include_instance_paths(
        self,
    ) -> None:
        """Test that nested validation errors identify their instance paths."""
        cases = [
            (
                "nested_type",
                {
                    "type": "object",
                    "properties": {"city": {"type": "integer"}},
                    "required": ["city"],
                },
                '{"value": {"city": "many"}}',
                "'many' is not of type 'integer' (at $.value.city)",
            ),
            (
                "array_item",
                {"type": "array", "items": {"type": "integer"}},
                '{"value": ["many"]}',
                "'many' is not of type 'integer' (at $.value[0])",
            ),
            (
                "nested_array_object",
                {
                    "type": "object",
                    "properties": {
                        "locations": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "city": {"type": "integer"},
                                },
                                "required": ["city"],
                            },
                        },
                    },
                    "required": ["locations"],
                },
                '{"value": {"locations": [{"city": 1}, '
                + '{"city": "many"}]}}',
                "'many' is not of type 'integer' "
                "(at $.value.locations[1].city)",
            ),
            (
                "missing_nested",
                {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
                '{"value": {}}',
                "'city' is a required property (at $.value)",
            ),
        ]

        for case_name, value_schema, raw_input, expected_error in cases:
            with self.subTest(case_name):
                tool = _RecordTool(value_schema)
                tool_call = ToolCallBlock(
                    id=f"record_call_{case_name}",
                    name="record",
                    input=raw_input,
                )
                model = MockModel()
                model.set_responses(
                    [
                        ChatResponse(content=[tool_call], is_last=True),
                        ChatResponse(
                            content=[TextBlock(text="Done")],
                            is_last=True,
                        ),
                    ],
                )
                agent = Agent(
                    name="Friday",
                    system_prompt="You're a helpful assistant.",
                    model=model,
                    toolkit=Toolkit(tools=[tool]),
                    injection_config=InjectionConfig(
                        inject_runtime_state=False,
                    ),
                )

                await agent.reply(
                    UserMsg(name="user", content="Record nested value"),
                )

                result = agent.state.context[-1].get_content_blocks(
                    "tool_result",
                )[0]
                self.assertEqual(
                    result.output,
                    "Input validation failed for tool 'record': "
                    + expected_error,
                )
                self.assertListEqual(tool.permission_inputs, [])
                self.assertListEqual(tool.executed, [])


if __name__ == "__main__":
    unittest.main()
