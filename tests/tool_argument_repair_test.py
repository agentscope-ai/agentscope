# -*- coding: utf-8 -*-
"""Unittests for the schema-guided repair of the tool call arguments."""

import json
import unittest
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from json_repair import repair_json
from utils import AnyString, MockModel

from agentscope._utils._common import _json_loads_with_repair
from agentscope.agent import Agent, InjectionConfig
from agentscope.exception import ToolJSONDecodeError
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

    def test_reject_stream_stable_substitutions(self) -> None:
        """A stream repair must not absorb syntax into string values."""
        for raw in (
            '{"enabled": tru, "count": 3}',
            '{"unit": celsius, "count": 3}',
            '{"a": {"b": nul}}',
            '{"ratio": NaN, "text": "hello, ',
            r'{"keep":["line\n",],"value":tru,"count":3}',
            r'{"quoted":"tru, ","items":[tru,2],"bad":tru,"count":3}',
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolJSONDecodeError):
                    _json_loads_with_repair(raw)

    def test_reject_stream_stable_substitutions_of_numbers(self) -> None:
        """Reject non-finite tokens that absorb separators during repair."""
        for raw in (
            '{"a": NaN, "b": [1,',
            '{"a": Infinity, "b": [1,',
            '{"a": -Infinity, "b": [1,',
            '{"x": NaN, "y": NaN, "z": [1,',
            '{"a": {"b": NaN}, "c": [1,',
        ):
            with self.subTest(raw=raw):
                with self.assertRaises(ToolJSONDecodeError):
                    _json_loads_with_repair(raw)

    def test_stream_stable_still_completes_truncated_arguments(self) -> None:
        """Syntax completion keeps working; only rewrites are rejected."""
        self.assertDictEqual(
            _json_loads_with_repair('{"a": "ok'),
            {"a": "ok"},
        )
        self.assertDictEqual(
            _json_loads_with_repair('{"a": 1, "b": [1, 2'),
            {"a": 1, "b": [1, 2]},
        )
        self.assertDictEqual(
            _json_loads_with_repair('{"a": NaN'),
            {"a": "NaN"},
        )

    def test_truncated_strings_preserve_their_contents(self) -> None:
        """Keep punctuation and whitespace inside the last quoted value."""
        schema = {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        }
        for value in ("hello,", "hello ", 'say "hello", ', "line\n"):
            raw = '{"id": "7", "text": [' + json.dumps(value)[:-1]
            for hint, expected_id in ((None, "7"), (schema, 7)):
                with self.subTest(value=value, schema=hint):
                    self.assertDictEqual(
                        _json_loads_with_repair(raw, hint),
                        {"id": expected_id, "text": [value]},
                    )

    def test_json_prefixes_preserve_complete_values(self) -> None:
        """Keep completed fields at every cut through the next member."""
        schema = {
            "type": "object",
            "properties": {"id": {"type": "integer"}},
        }
        prefix = r'{"id":"7","content":"line\n"'
        tail = ', "items": [true, null]}'
        expected: dict[str, Any] = {"id": 7, "content": "line\n"}
        for end in range(len(tail) + 1):
            suffix = tail[:end]
            if suffix.endswith("["):
                expected["items"] = []
            elif suffix.endswith("true"):
                expected["items"] = [True]
            elif suffix.endswith("null"):
                expected["items"] = [True, None]
            with self.subTest(suffix=suffix):
                self.assertDictEqual(
                    _json_loads_with_repair(prefix + suffix, schema),
                    expected,
                )

    def test_trailing_commas_preserve_quoted_delimiters(self) -> None:
        """Keep quoted punctuation when removing nested trailing commas."""
        raw = r'{"id":"7","values":["say \",} and ,]\n", ],"ok":true, }'
        schema = {"type": "object", "properties": {"id": {"type": "integer"}}}
        self.assertDictEqual(
            _json_loads_with_repair(raw, schema),
            {"id": 7, "values": ['say ",} and ,]\n'], "ok": True},
        )

    def test_truncated_unicode_escape_requires_hex_digits(self) -> None:
        """Only an unfinished valid escape can be dropped from a string."""
        for raw, expected in (
            (r'{"value":"line\u00', "line"),
            (r'{"value":"line\u0X', r"line\u0X"),
        ):
            with self.subTest(raw=raw):
                self.assertDictEqual(
                    _json_loads_with_repair(raw),
                    {"value": expected},
                )

    def test_quoted_text_is_not_a_bare_value(self) -> None:
        """Attribute an absorbed separator to the field containing it."""
        self.assertDictEqual(
            _json_loads_with_repair(
                r'{"quoted":"tru, ","items":[tru,2],"note":"say \":nul,"}',
            ),
            {"quoted": "tru, ", "items": ["tru", 2], "note": 'say ":nul,'},
        )
        raw = r'{"items":[1,],"text":"a \"b\" :tru, c'
        with patch("json_repair.repair_json", wraps=repair_json) as repair:
            self.assertDictEqual(
                _json_loads_with_repair(raw),
                {"items": [1], "text": 'a "b" :tru, c'},
            )
        repair.assert_called_once_with(
            raw,
            stream_stable=True,
            return_objects=True,
        )

    def test_keep_unrepairable_arguments(self) -> None:
        """Test that unrepairable arguments are left to the validation."""
        self.assertDictEqual(
            _json_loads_with_repair(
                '{"count":"7","note":"ok",}',
                {
                    "type": "object",
                    "properties": {"count": {"type": "integer"}},
                    "additionalProperties": False,
                },
            ),
            {"count": "7", "note": "ok"},
        )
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


class ToolCallArgumentRepairTest(IsolatedAsyncioTestCase):
    """Unittest for repairing the arguments within an agent reply."""

    async def test_syntax_errors_do_not_dispatch_partial_values(self) -> None:
        """Validate or repair the whole input before dispatching the tool."""
        cases: list[tuple[str, dict[str, Any], list[Any]]] = [
            ('{"value":truee}', {"type": "boolean"}, []),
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
                    [{"value": value} for value in expected],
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

        self.assertListEqual(tool.permission_inputs, [{"value": 42}])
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
