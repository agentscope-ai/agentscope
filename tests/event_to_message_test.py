# -*- coding: utf-8 -*-
"""Unit tests for Msg.append_event – event-stream-to-Msg accumulation.

The test drives a single Msg object through a full, realistic streaming
sequence and asserts the complete model_dump() after every individual event.

Coverage
--------
* TextBlock  : start / delta (×2) / end
* ThinkingBlock : start / delta (×2) / end
* DataBlock (base-64) : start / delta (×2) / end
* ToolCallBlock streaming : start / delta (×2) / end
* RequireUserConfirmEvent  → ASKING state
* UserConfirmResultEvent (confirmed=True)  → ALLOWED state
* UserConfirmResultEvent (confirmed=False) → FINISHED state
* ToolResultBlock text output : start / text-delta (×2) / end (SUCCESS)
* RequireExternalExecutionEvent → SUBMITTED state
* ExternalExecutionResultEvent  → ToolResultBlock appended, call finished
* ToolResultBlock data output   : base-64 delta + URL delta / end (ERROR)
* ModelCallEndEvent (×2) → usage initialized then accumulated
* ReplyEndEvent → finished_at stamped
* Wrong reply_id → event silently skipped
* Missing block  → warning, no crash
"""
import base64
import io
import pickle
import wave
from typing import Any
from unittest import TestCase
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyString

from agentscope._utils._audio import _build_streaming_wav_header
from agentscope.event import (
    ConfirmResult,
    CustomEvent,
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
    ExternalExecutionResultEvent,
    HintBlockEvent,
    ModelCallEndEvent,
    ReplyEndEvent,
    ReplyFinishedReason,
    RequireExternalExecutionEvent,
    RequireUserConfirmEvent,
    TextBlockDeltaEvent,
    TextBlockEndEvent,
    TextBlockStartEvent,
    ThinkingBlockDeltaEvent,
    ThinkingBlockEndEvent,
    ThinkingBlockStartEvent,
    ToolCallDeltaEvent,
    ToolCallEndEvent,
    ToolCallStartEvent,
    ToolResultDataDeltaEvent,
    ToolResultEndEvent,
    ToolResultStartEvent,
    ToolResultTextDeltaEvent,
    UserConfirmResultEvent,
)
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    HintBlock,
    Msg,
    ToolCallBlock,
    ToolResultBlock,
    ToolResultState,
)
from agentscope.model import FinishedReason

# ---------------------------------------------------------------------------
# Fixed IDs used throughout – hard-coded so ground-truth dicts are readable.
# ---------------------------------------------------------------------------
_REPLY_ID = "reply_001"
_SESSION_ID = "session_001"

_B_TEXT = "b_text_001"  # TextBlock id
_B_THINK = "b_think_001"  # ThinkingBlock id
_B_DATA = "b_data_001"  # DataBlock id

_TC_ALLOW = "tc_allow_001"  # tool call that gets confirmed → allowed
_TC_DENY = "tc_deny_001"  # tool call that gets denied  → finished
_TC_EXT = "tc_ext_001"  # tool call for external execution
_TC_IMG = "tc_img_001"  # tool call whose result has data blocks

_RES_DATA_B = "res_data_001"  # DataBlock inside tool-result (base-64)
_RES_URL_B = "res_url_001"  # DataBlock inside tool-result (URL)

_FIXED_END_TS = "2026-01-01T12:00:00"  # deterministic finished_at


# ---------------------------------------------------------------------------
# Block-dict helpers – each call returns a fresh dict to avoid aliasing.
# ---------------------------------------------------------------------------


def _tb(block_id: str, text: str, finished_at: Any = None) -> dict:
    """Text block dict."""
    return {
        "type": "text",
        "id": block_id,
        "text": text,
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


def _thb(block_id: str, thinking: str, finished_at: Any = None) -> dict:
    """Thinking block dict."""
    return {
        "type": "thinking",
        "id": block_id,
        "thinking": thinking,
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


def _db_b64(
    block_id: str,
    data: str,
    media_type: str,
    finished_at: Any = None,
) -> dict:
    """DataBlock (base-64 source) dict."""
    return {
        "type": "data",
        "id": block_id,
        "source": {"type": "base64", "data": data, "media_type": media_type},
        "name": None,
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


def _db_url(
    block_id: str,
    url: str,
    media_type: str,
    name: str,
    finished_at: Any = None,
) -> dict:
    """DataBlock (URL source) dict."""
    return {
        "type": "data",
        "id": block_id,
        "source": {"type": "url", "url": url, "media_type": media_type},
        "name": name,
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


def _tcb(
    tc_id: str,
    name: str,
    inp: str,
    state: str,
    finished_at: Any = None,
) -> dict:
    """ToolCallBlock dict."""
    return {
        "type": "tool_call",
        "id": tc_id,
        "name": name,
        "input": inp,
        "state": state,
        "suggested_rules": [],
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


def _trb(
    tc_id: str,
    name: str,
    output: Any,
    state: str,
    finished_at: Any = None,
) -> dict:
    """ToolResultBlock dict."""
    return {
        "type": "tool_result",
        "id": tc_id,
        "name": name,
        "output": output,
        "state": state,
        "metadata": {},
        "created_at": AnyString(),
        "finished_at": finished_at,
    }


class EventToMessageTest(IsolatedAsyncioTestCase):
    """Test Msg.append_event across a full streaming event sequence."""

    # ------------------------------------------------------------------
    # asyncSetUp: build self.events and self.ground_truths in lock-step.
    # ------------------------------------------------------------------

    async def asyncSetUp(self) -> None:
        """Build the Msg, the event list, and the ground-truth list."""
        self.msg = Msg(
            id=_REPLY_ID,
            name="TestAgent",
            role="assistant",
            content=[],
        )
        _created_at = self.msg.created_at

        def _base(
            content: list,
            finished_at: str | None = None,
            finished_reason: str | None = None,
            usage: dict | None = None,
            metadata: dict | None = None,
        ) -> dict:
            """Return the expected model_dump() of self.msg."""
            return {
                "name": "TestAgent",
                "role": "assistant",
                "id": _REPLY_ID,
                "metadata": metadata or {},
                "created_at": _created_at,
                "finished_at": finished_at,
                "finished_reason": finished_reason,
                "structured_output": None,
                "error": None,
                "content": content,
                "usage": usage,
            }

        # ================================================================
        # Stage 1 – Text block streaming
        # ================================================================
        ev_text_start = TextBlockStartEvent(
            reply_id=_REPLY_ID,
            block_id=_B_TEXT,
        )
        gt_text_start = _base([_tb(_B_TEXT, "")])

        ev_text_delta1 = TextBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_TEXT,
            delta="Hello",
        )
        gt_text_delta1 = _base([_tb(_B_TEXT, "Hello")])

        ev_text_delta2 = TextBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_TEXT,
            delta=" World",
        )
        gt_text_delta2 = _base([_tb(_B_TEXT, "Hello World")])

        ev_text_end = TextBlockEndEvent(reply_id=_REPLY_ID, block_id=_B_TEXT)
        gt_text_end = _base(
            [_tb(_B_TEXT, "Hello World", AnyString())],
        )  # unchanged

        # ================================================================
        # Stage 2 – Thinking block streaming
        # ================================================================
        ev_think_start = ThinkingBlockStartEvent(
            reply_id=_REPLY_ID,
            block_id=_B_THINK,
        )
        gt_think_start = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, ""),
            ],
        )

        ev_think_delta1 = ThinkingBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_THINK,
            delta="Let me",
        )
        gt_think_delta1 = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me"),
            ],
        )

        ev_think_delta2 = ThinkingBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_THINK,
            delta=" think",
        )
        gt_think_delta2 = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think"),
            ],
        )

        ev_think_end = ThinkingBlockEndEvent(
            reply_id=_REPLY_ID,
            block_id=_B_THINK,
        )
        gt_think_end = _base(
            [  # unchanged
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think", AnyString()),
            ],
        )

        # ================================================================
        # Stage 3 – Data block streaming (base-64)
        # ================================================================
        ev_data_start = DataBlockStartEvent(
            reply_id=_REPLY_ID,
            block_id=_B_DATA,
            media_type="image/png",
        )
        gt_data_start = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think", AnyString()),
                _db_b64(_B_DATA, "", "image/png"),
            ],
        )

        # Each delta carries an independently base64-encoded chunk (with its
        # own padding); ``append_event`` decodes -> concats bytes -> re-encodes
        # so the message reflects the concatenated underlying bytes, not a
        # string-concat of the chunks. Here: b"abc" + b"def" -> "YWJjZGVm".
        ev_data_delta1 = DataBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_DATA,
            data="YWJj",  # base64(b"abc")
            media_type="image/png",
        )
        gt_data_delta1 = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think", AnyString()),
                _db_b64(_B_DATA, "YWJj", "image/png"),
            ],
        )

        ev_data_delta2 = DataBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_DATA,
            data="ZGVm",  # base64(b"def")
            media_type="image/png",
        )
        gt_data_delta2 = _base(
            [
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think", AnyString()),
                _db_b64(_B_DATA, "YWJjZGVm", "image/png"),
            ],
        )

        ev_data_end = DataBlockEndEvent(reply_id=_REPLY_ID, block_id=_B_DATA)
        gt_data_end = _base(
            [  # unchanged
                _tb(_B_TEXT, "Hello World", AnyString()),
                _thb(_B_THINK, "Let me think", AnyString()),
                _db_b64(_B_DATA, "YWJjZGVm", "image/png", AnyString()),
            ],
        )

        # ================================================================
        # Stage 4 – ToolCall (TC_ALLOW): stream → confirm → allowed
        #           + text tool-result (SUCCESS)
        # ================================================================
        ev_tc_allow_start = ToolCallStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            tool_call_name="search",
        )
        _s4_prefix = [
            _tb(_B_TEXT, "Hello World", AnyString()),
            _thb(_B_THINK, "Let me think", AnyString()),
            _db_b64(_B_DATA, "YWJjZGVm", "image/png", AnyString()),
        ]
        gt_tc_allow_start = _base(
            _s4_prefix + [_tcb(_TC_ALLOW, "search", "", "pending")],
        )

        ev_tc_allow_delta1 = ToolCallDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            delta='{"q"',
        )
        gt_tc_allow_delta1 = _base(
            _s4_prefix + [_tcb(_TC_ALLOW, "search", '{"q"', "pending")],
        )

        ev_tc_allow_delta2 = ToolCallDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            delta=': "hi"}',
        )
        gt_tc_allow_delta2 = _base(
            _s4_prefix + [_tcb(_TC_ALLOW, "search", '{"q": "hi"}', "pending")],
        )

        ev_tc_allow_end = ToolCallEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
        )
        gt_tc_allow_end = _base(  # unchanged
            _s4_prefix
            + [
                _tcb(
                    _TC_ALLOW,
                    "search",
                    '{"q": "hi"}',
                    "pending",
                    AnyString(),
                ),
            ],
        )

        # RequireUserConfirmEvent  → state: pending → asking
        _tc_allow_block = ToolCallBlock(
            id=_TC_ALLOW,
            name="search",
            input='{"q": "hi"}',
        )
        ev_require_confirm = RequireUserConfirmEvent.issue(
            _REPLY_ID,
            _tc_allow_block,
        )
        gt_require_confirm = _base(
            _s4_prefix
            + [
                _tcb(
                    _TC_ALLOW,
                    "search",
                    '{"q": "hi"}',
                    "asking",
                    AnyString(),
                ),
            ],
            metadata={
                "pending_confirmations": {_TC_ALLOW: ev_require_confirm.id},
            },
        )

        # A misdirected external receipt must leave approval pending.
        ev_result_before_approval = ExternalExecutionResultEvent(
            reply_id=_REPLY_ID,
            execution_results=[
                ToolResultBlock(
                    id=_TC_ALLOW,
                    name="search",
                    output="unexpected",
                    state=ToolResultState.SUCCESS,
                ),
            ],
        )

        # UserConfirmResultEvent (confirmed=True)  → state: asking → allowed
        ev_user_confirmed = UserConfirmResultEvent(
            reply_id=_REPLY_ID,
            confirm_results=[
                ConfirmResult(
                    request_id=ev_require_confirm.id,
                    confirmed=True,
                    tool_call=_tc_allow_block,
                ),
            ],
        )
        confirmed_call = _tcb(
            _TC_ALLOW,
            "search",
            '{"q": "hi"}',
            "allowed",
            AnyString(),
        )
        gt_user_confirmed = _base(_s4_prefix + [confirmed_call])

        # ToolResult for _TC_ALLOW – text output
        ev_result_start = ToolResultStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            tool_call_name="search",
        )
        _s4b_prefix = _s4_prefix + [confirmed_call]
        gt_result_start = _base(
            _s4b_prefix + [_trb(_TC_ALLOW, "search", [], "running")],
        )

        # First text-delta creates a new TextBlock with auto-generated ID.
        ev_result_text1 = ToolResultTextDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            delta="Found:",
        )
        gt_result_text1 = _base(
            _s4b_prefix
            + [
                _trb(
                    _TC_ALLOW,
                    "search",
                    [
                        {
                            "type": "text",
                            "id": AnyString(),
                            "text": "Found:",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "running",
                ),
            ],
        )

        # Second text-delta appends to the SAME TextBlock.
        ev_result_text2 = ToolResultTextDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            delta=" 3 items",
        )
        gt_result_text2 = _base(
            _s4b_prefix
            + [
                _trb(
                    _TC_ALLOW,
                    "search",
                    [
                        {
                            "type": "text",
                            "id": AnyString(),
                            "text": "Found: 3 items",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "running",
                ),
            ],
        )

        ev_result_end_ok = ToolResultEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_ALLOW,
            state=ToolResultState.SUCCESS,
        )
        # TOOL_RESULT_END flips the paired ToolCallBlock to FINISHED, so the
        # tool_call state in the prefix changes from "allowed" to "finished"
        # from this point onward.
        _s4b_done_prefix = _s4_prefix + [
            _tcb(_TC_ALLOW, "search", '{"q": "hi"}', "finished", AnyString()),
        ]
        gt_result_end_ok = _base(
            _s4b_done_prefix
            + [
                _trb(
                    _TC_ALLOW,
                    "search",
                    [
                        {
                            "type": "text",
                            "id": AnyString(),
                            "text": "Found: 3 items",
                            "created_at": AnyString(),
                            "finished_at": None,
                        },
                    ],
                    "success",
                    AnyString(),
                ),
            ],
        )

        # ================================================================
        # Stage 5 – ToolCall (TC_DENY): stream → confirm → denied (finished)
        # ================================================================
        _s5_prefix = _s4b_done_prefix + [
            _trb(
                _TC_ALLOW,
                "search",
                [
                    {
                        "type": "text",
                        "id": AnyString(),
                        "text": "Found: 3 items",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "success",
                AnyString(),
            ),
        ]

        ev_tc_deny_start = ToolCallStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_DENY,
            tool_call_name="delete",
        )
        gt_tc_deny_start = _base(
            _s5_prefix + [_tcb(_TC_DENY, "delete", "", "pending")],
        )

        ev_tc_deny_end = ToolCallEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_DENY,
        )
        gt_tc_deny_end = _base(  # unchanged
            _s5_prefix
            + [_tcb(_TC_DENY, "delete", "", "pending", AnyString())],
        )

        _tc_deny_block = ToolCallBlock(id=_TC_DENY, name="delete", input="")
        ev_require_confirm_deny = RequireUserConfirmEvent.issue(
            _REPLY_ID,
            _tc_deny_block,
        )
        gt_require_confirm_deny = _base(
            _s5_prefix
            + [
                _tcb(
                    _TC_DENY,
                    "delete",
                    "",
                    "asking",
                    AnyString(),
                ),
            ],
            metadata={
                "pending_confirmations": {
                    _TC_DENY: ev_require_confirm_deny.id,
                },
            },
        )

        # UserConfirmResultEvent (confirmed=False)  → state: asking → finished
        ev_user_denied = UserConfirmResultEvent(
            reply_id=_REPLY_ID,
            confirm_results=[
                ConfirmResult(
                    request_id=ev_require_confirm_deny.id,
                    confirmed=False,
                    tool_call=_tc_deny_block,
                ),
            ],
        )
        gt_user_denied = _base(
            _s5_prefix
            + [_tcb(_TC_DENY, "delete", "", "finished", AnyString())],
        )

        # ================================================================
        # Stage 6 – ToolCall (TC_EXT): external execution flow
        # ================================================================
        _s6_prefix = _s5_prefix + [
            _tcb(_TC_DENY, "delete", "", "finished", AnyString()),
        ]

        ev_tc_ext_start = ToolCallStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_EXT,
            tool_call_name="run_code",
        )
        gt_tc_ext_start = _base(
            _s6_prefix + [_tcb(_TC_EXT, "run_code", "", "pending")],
        )

        ev_tc_ext_end = ToolCallEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_EXT,
        )
        gt_tc_ext_end = _base(  # unchanged
            _s6_prefix
            + [_tcb(_TC_EXT, "run_code", "", "pending", AnyString())],
        )

        _tc_ext_block = ToolCallBlock(id=_TC_EXT, name="run_code", input="")
        ev_require_ext = RequireExternalExecutionEvent(
            reply_id=_REPLY_ID,
            tool_calls=[_tc_ext_block],
        )
        gt_require_ext = _base(
            _s6_prefix
            + [_tcb(_TC_EXT, "run_code", "", "submitted", AnyString())],
        )

        # ExternalExecutionResultEvent – appends a ToolResultBlock directly.
        _ext_result_block = ToolResultBlock(
            id=_TC_EXT,
            name="run_code",
            output="output: hello",
            state=ToolResultState.SUCCESS,
        )
        ev_ext_result = ExternalExecutionResultEvent(
            reply_id=_REPLY_ID,
            execution_results=[_ext_result_block],
        )
        _s6b_prefix = _s6_prefix + [
            _tcb(_TC_EXT, "run_code", "", "finished", AnyString()),
        ]
        gt_ext_result = _base(
            _s6b_prefix
            + [
                _trb(
                    _TC_EXT,
                    "run_code",
                    "output: hello",
                    "success",
                    AnyString(),
                ),
            ],
        )

        # ================================================================
        # Stage 7 – ToolResult with data output: base-64 + URL blocks
        # ================================================================
        _s7_prefix = _s6b_prefix + [
            _trb(_TC_EXT, "run_code", "output: hello", "success", AnyString()),
        ]

        ev_tc_img_start = ToolCallStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
            tool_call_name="screenshot",
        )
        gt_tc_img_start = _base(
            _s7_prefix + [_tcb(_TC_IMG, "screenshot", "", "pending")],
        )

        ev_tc_img_end = ToolCallEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
        )
        gt_tc_img_end = _base(  # unchanged
            _s7_prefix
            + [_tcb(_TC_IMG, "screenshot", "", "pending", AnyString())],
        )

        ev_res_img_start = ToolResultStartEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
            tool_call_name="screenshot",
        )
        _s7b_prefix = _s7_prefix + [
            _tcb(_TC_IMG, "screenshot", "", "pending", AnyString()),
        ]
        gt_res_img_start = _base(
            _s7b_prefix + [_trb(_TC_IMG, "screenshot", [], "running")],
        )

        # Base-64 data delta → DataBlock(base64) appended to output
        ev_res_img_b64 = ToolResultDataDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
            block_id=_RES_DATA_B,
            media_type="image/png",
            data="iVBOR==",
        )
        gt_res_img_b64 = _base(
            _s7b_prefix
            + [
                _trb(
                    _TC_IMG,
                    "screenshot",
                    [_db_b64(_RES_DATA_B, "iVBOR==", "image/png")],
                    "running",
                ),
            ],
        )

        # URL data delta → DataBlock(url) appended to output
        ev_res_img_url = ToolResultDataDeltaEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
            block_id=_RES_URL_B,
            media_type="image/jpeg",
            url="https://example.com/img.jpg",
            name="preview.jpg",
        )
        gt_res_img_url = _base(
            _s7b_prefix
            + [
                _trb(
                    _TC_IMG,
                    "screenshot",
                    [
                        _db_b64(_RES_DATA_B, "iVBOR==", "image/png"),
                        _db_url(
                            _RES_URL_B,
                            "https://example.com/img.jpg",
                            "image/jpeg",
                            "preview.jpg",
                        ),
                    ],
                    "running",
                ),
            ],
        )

        ev_res_img_end = ToolResultEndEvent(
            reply_id=_REPLY_ID,
            tool_call_id=_TC_IMG,
            state=ToolResultState.ERROR,
        )
        # TOOL_RESULT_END flips the paired ToolCallBlock to FINISHED.
        _s7b_done_prefix = _s7_prefix + [
            _tcb(_TC_IMG, "screenshot", "", "finished", AnyString()),
        ]
        gt_res_img_end = _base(
            _s7b_done_prefix
            + [
                _trb(
                    _TC_IMG,
                    "screenshot",
                    [
                        _db_b64(_RES_DATA_B, "iVBOR==", "image/png"),
                        _db_url(
                            _RES_URL_B,
                            "https://example.com/img.jpg",
                            "image/jpeg",
                            "preview.jpg",
                        ),
                    ],
                    "error",
                    AnyString(),
                ),
            ],
        )

        # ================================================================
        # Stage 8 – ModelCallEndEvent (first call: usage initialized;
        #          second call: usage accumulated)
        # ================================================================
        _final_content = _s7b_done_prefix + [
            _trb(
                _TC_IMG,
                "screenshot",
                [
                    _db_b64(_RES_DATA_B, "iVBOR==", "image/png"),
                    _db_url(
                        _RES_URL_B,
                        "https://example.com/img.jpg",
                        "image/jpeg",
                        "preview.jpg",
                    ),
                ],
                "error",
                AnyString(),
            ),
        ]
        ev_model_call_end_1 = ModelCallEndEvent(
            reply_id=_REPLY_ID,
            input_tokens=10,
            output_tokens=20,
            cache_input_tokens=60,
            cache_creation_input_tokens=40,
            finished_reason=FinishedReason.COMPLETED,
        )
        gt_model_call_end_1 = _base(
            _final_content,
            usage={
                "input_tokens": 10,
                "output_tokens": 20,
                "cache_input_tokens": 60,
                "cache_creation_input_tokens": 40,
            },
        )

        ev_model_call_end_2 = ModelCallEndEvent(
            reply_id=_REPLY_ID,
            input_tokens=5,
            output_tokens=8,
            cache_input_tokens=12,
            cache_creation_input_tokens=7,
            finished_reason=FinishedReason.COMPLETED,
        )
        gt_model_call_end_2 = _base(
            _final_content,
            usage={
                "input_tokens": 15,
                "output_tokens": 28,
                "cache_input_tokens": 72,
                "cache_creation_input_tokens": 47,
            },
        )

        # ================================================================
        # Stage 9 – ReplyEndEvent
        # ================================================================
        ev_reply_end = ReplyEndEvent(
            reply_id=_REPLY_ID,
            session_id=_SESSION_ID,
            created_at=_FIXED_END_TS,
            finished_reason=ReplyFinishedReason.COMPLETED,
        )
        gt_reply_end = _base(
            _final_content,
            finished_at=_FIXED_END_TS,
            finished_reason="completed",
            usage={
                "input_tokens": 15,
                "output_tokens": 28,
                "cache_input_tokens": 72,
                "cache_creation_input_tokens": 47,
            },
        )

        # ================================================================
        # Assemble the two parallel lists
        # ================================================================
        self.events = [
            # Stage 1: Text
            ev_text_start,
            ev_text_delta1,
            ev_text_delta2,
            ev_text_end,
            # Stage 2: Thinking
            ev_think_start,
            ev_think_delta1,
            ev_think_delta2,
            ev_think_end,
            # Stage 3: Data (base-64)
            ev_data_start,
            ev_data_delta1,
            ev_data_delta2,
            ev_data_end,
            # Stage 4: ToolCall → confirm (allowed) + text result (success)
            ev_tc_allow_start,
            ev_tc_allow_delta1,
            ev_tc_allow_delta2,
            ev_tc_allow_end,
            ev_require_confirm,
            ev_result_before_approval,
            ev_user_confirmed,
            ev_result_start,
            ev_result_text1,
            ev_result_text2,
            ev_result_end_ok,
            # Stage 5: ToolCall → confirm (denied)
            ev_tc_deny_start,
            ev_tc_deny_end,
            ev_require_confirm_deny,
            ev_user_denied,
            # Stage 6: ToolCall → external execution
            ev_tc_ext_start,
            ev_tc_ext_end,
            ev_require_ext,
            ev_ext_result,
            # Stage 7: ToolResult with data output (base-64 + URL)
            ev_tc_img_start,
            ev_tc_img_end,
            ev_res_img_start,
            ev_res_img_b64,
            ev_res_img_url,
            ev_res_img_end,
            # Stage 8: MODEL_CALL_END (init + accumulate)
            ev_model_call_end_1,
            ev_model_call_end_2,
            # Stage 9: REPLY_END
            ev_reply_end,
        ]
        self.ground_truths = [
            # Stage 1
            gt_text_start,
            gt_text_delta1,
            gt_text_delta2,
            gt_text_end,
            # Stage 2
            gt_think_start,
            gt_think_delta1,
            gt_think_delta2,
            gt_think_end,
            # Stage 3
            gt_data_start,
            gt_data_delta1,
            gt_data_delta2,
            gt_data_end,
            # Stage 4
            gt_tc_allow_start,
            gt_tc_allow_delta1,
            gt_tc_allow_delta2,
            gt_tc_allow_end,
            gt_require_confirm,
            gt_require_confirm,  # The external receipt is ignored.
            gt_user_confirmed,
            gt_result_start,
            gt_result_text1,
            gt_result_text2,
            gt_result_end_ok,
            # Stage 5
            gt_tc_deny_start,
            gt_tc_deny_end,
            gt_require_confirm_deny,
            gt_user_denied,
            # Stage 6
            gt_tc_ext_start,
            gt_tc_ext_end,
            gt_require_ext,
            gt_ext_result,
            # Stage 7
            gt_tc_img_start,
            gt_tc_img_end,
            gt_res_img_start,
            gt_res_img_b64,
            gt_res_img_url,
            gt_res_img_end,
            # Stage 8
            gt_model_call_end_1,
            gt_model_call_end_2,
            # Stage 9
            gt_reply_end,
        ]

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    async def test_append_event_stream(self) -> None:
        """Apply every event in order and assert the full Msg state after each.

        Uses a zip loop over self.events / self.ground_truths so that the
        event index is clear from the assertion failure message.
        """
        self.assertEqual(
            len(self.events),
            len(self.ground_truths),
            "events and ground_truths must have equal length",
        )
        for idx, (event, expected) in enumerate(
            zip(self.events, self.ground_truths),
        ):
            self.msg.append_event(event)
            self.assertDictEqual(
                self.msg.model_dump(),
                expected,
                msg=f"Mismatch after event[{idx}] ({event.type})",
            )

    async def test_custom_events_are_skipped(self) -> None:
        """Custom notifications must not modify the accumulated message."""
        original_dump = self.msg.model_dump()
        events = [
            CustomEvent(name="state_updated"),
            CustomEvent(
                name="mcp_progress",
                value={
                    "reply_id": _REPLY_ID,
                    "tool_call_id": _TC_ALLOW,
                    "progress": 1,
                    "total": 2,
                    "message": "Processing",
                },
            ),
        ]
        for event in events:
            with self.subTest(name=event.name):
                self.assertIs(self.msg.append_event(event), self.msg)
                self.assertDictEqual(self.msg.model_dump(), original_dump)

    async def test_wrong_reply_id_is_skipped(self) -> None:
        """An event whose reply_id does not match msg.id must be ignored."""
        original_dump = self.msg.model_dump()
        wrong_event = TextBlockStartEvent(
            reply_id="totally_wrong_id",
            block_id="should_not_appear",
        )
        self.msg.append_event(wrong_event)
        self.assertDictEqual(
            self.msg.model_dump(),
            original_dump,
            msg="Msg must not change when event.reply_id does not match",
        )

    async def test_missing_block_does_not_crash(self) -> None:
        """Sending a delta for a non-existent block must log a warning only."""
        original_dump = self.msg.model_dump()

        # Delta events for blocks that were never started
        ghost_events = [
            TextBlockDeltaEvent(
                reply_id=_REPLY_ID,
                block_id="ghost_text",
                delta="x",
            ),
            ThinkingBlockDeltaEvent(
                reply_id=_REPLY_ID,
                block_id="ghost_think",
                delta="x",
            ),
            DataBlockDeltaEvent(
                reply_id=_REPLY_ID,
                block_id="ghost_data",
                data="x",
                media_type="image/png",
            ),
            ToolCallDeltaEvent(
                reply_id=_REPLY_ID,
                tool_call_id="ghost_tc",
                delta="x",
            ),
            ToolResultTextDeltaEvent(
                reply_id=_REPLY_ID,
                tool_call_id="ghost_tr",
                delta="x",
            ),
            ToolResultDataDeltaEvent(
                reply_id=_REPLY_ID,
                tool_call_id="ghost_tr",
                media_type="image/png",
                data="x",
            ),
            ToolResultEndEvent(
                reply_id=_REPLY_ID,
                tool_call_id="ghost_tr",
                state=ToolResultState.SUCCESS,
            ),
        ]
        for ev in ghost_events:
            self.msg.append_event(ev)  # must not raise

        self.assertDictEqual(
            self.msg.model_dump(),
            original_dump,
            msg="Msg must not change when delta targets a missing block",
        )

    async def asyncTearDown(self) -> None:
        """No teardown needed."""


class ThinkingBlockReplayTest(TestCase):
    """Restore adapter metadata without changing the thinking event schema."""

    def test_legacy_delta_pickle(self) -> None:
        """Old deltas still replay without adding null metadata."""
        delta = ThinkingBlockDeltaEvent(
            reply_id=_REPLY_ID,
            block_id=_B_THINK,
            delta="Check order",
        )
        self.assertEqual(
            set(delta.model_dump()),
            {
                "id",
                "created_at",
                "metadata",
                "type",
                "reply_id",
                "block_id",
                "delta",
            },
        )
        msg = AssistantMsg("assistant", [], id=_REPLY_ID)
        msg.append_event(
            ThinkingBlockStartEvent(reply_id=_REPLY_ID, block_id=_B_THINK),
        )
        msg.append_event(pickle.loads(pickle.dumps(delta)))
        self.assertEqual(
            [block.model_dump() for block in msg.content],
            [_thb(_B_THINK, "Check order")],
        )

    def test_reasoning_item_json_roundtrip(self) -> None:
        """Late metadata must not replace text or block attributes."""
        raw = {"id": "rs_1", "type": "reasoning", "summary": []}
        start = ThinkingBlockStartEvent(reply_id=_REPLY_ID, block_id=_B_THINK)
        end = ModelCallEndEvent(
            reply_id=_REPLY_ID,
            input_tokens=1,
            output_tokens=1,
            metadata={
                "agentscope.thinking_replay": {
                    _B_THINK: {
                        "id": "unrelated",
                        "thinking": "unrelated",
                        "finished_at": "unrelated",
                        "reasoning_item_id": "rs_1",
                        "reasoning_item_raw": raw,
                    },
                },
            },
        )
        msg = AssistantMsg("assistant", [], id=_REPLY_ID)
        msg.append_event(start)
        msg.append_event(
            ThinkingBlockDeltaEvent(
                reply_id=_REPLY_ID,
                block_id=_B_THINK,
                delta="Check order",
            ),
        )
        msg.append_event(
            ModelCallEndEvent.model_validate_json(end.model_dump_json()),
        )
        self.assertEqual(
            [block.model_dump() for block in msg.content],
            [
                {
                    **_thb(_B_THINK, "Check order"),
                    "created_at": start.created_at,
                    "reasoning_item_id": "rs_1",
                    "reasoning_item_raw": raw,
                },
            ],
        )


class DataBlockReplayTest(TestCase):
    """Tests for reconstructing streamed audio from events."""

    def test_wav_sizes_are_finalized_at_block_end(self) -> None:
        """Keep the live header until the last PCM chunk has arrived."""
        msg = AssistantMsg("agent", [], id=_REPLY_ID)
        msg.append_event(
            DataBlockStartEvent(
                reply_id=msg.id,
                block_id=_B_DATA,
                media_type="audio/wav",
            ),
        )
        header = _build_streaming_wav_header(sample_rate=16000)
        pcm = bytes(range(8))
        for chunk in (header + pcm[:2], pcm[2:]):
            msg.append_event(
                DataBlockDeltaEvent(
                    reply_id=msg.id,
                    block_id=_B_DATA,
                    media_type="audio/wav",
                    data=base64.b64encode(chunk).decode("ascii"),
                ),
            )
        block = msg.content[0]
        self.assertIsInstance(block, DataBlock)
        self.assertEqual(base64.b64decode(block.source.data), header + pcm)

        msg.append_event(DataBlockEndEvent(reply_id=msg.id, block_id=_B_DATA))
        audio = base64.b64decode(block.source.data)
        with wave.open(io.BytesIO(audio), "rb") as wav:
            self.assertEqual(wav.getnframes(), len(pcm) // 2)
            self.assertEqual(wav.getframerate(), 16000)
            self.assertEqual(wav.readframes(wav.getnframes()), pcm)
        self.assertEqual(int.from_bytes(audio[4:8], "little"), len(audio) - 8)

    def test_media_type_change_replaces_source(self) -> None:
        """A media-type switch starts a new payload like the live stream."""
        for first_type, second_type in (
            ("audio/pcm", "audio/wav"),
            ("image/png", "image/jpeg"),
        ):
            with self.subTest(first_type=first_type, second_type=second_type):
                msg = AssistantMsg("agent", [], id=_REPLY_ID)
                msg.append_event(
                    DataBlockStartEvent(
                        reply_id=msg.id,
                        block_id=_B_DATA,
                        media_type=first_type,
                    ),
                )
                for chunk, media_type in (
                    (b"head", first_type),
                    (b"body", second_type),
                ):
                    msg.append_event(
                        DataBlockDeltaEvent(
                            reply_id=msg.id,
                            block_id=_B_DATA,
                            media_type=media_type,
                            data=base64.b64encode(chunk).decode("ascii"),
                        ),
                    )
                msg.append_event(
                    DataBlockEndEvent(reply_id=msg.id, block_id=_B_DATA),
                )
                block = msg.content[0]
                self.assertIsInstance(block, DataBlock)
                self.assertIsInstance(block.source, Base64Source)
                self.assertEqual(block.source.media_type, second_type)
                self.assertEqual(base64.b64decode(block.source.data), b"body")

    def test_data_delta_after_url_source_replaces_source(self) -> None:
        """A base64 delta replaces a URL source instead of crashing."""
        msg = AssistantMsg("agent", [], id=_REPLY_ID)
        msg.append_event(
            DataBlockStartEvent(
                reply_id=msg.id,
                block_id=_B_DATA,
                media_type="image/png",
            ),
        )
        msg.append_event(
            DataBlockDeltaEvent(
                reply_id=msg.id,
                block_id=_B_DATA,
                media_type="image/png",
                url="https://example.com/a.png",
            ),
        )
        msg.append_event(
            DataBlockDeltaEvent(
                reply_id=msg.id,
                block_id=_B_DATA,
                media_type="image/png",
                data=base64.b64encode(b"replacement").decode("ascii"),
            ),
        )
        block = msg.content[0]
        self.assertIsInstance(block, DataBlock)
        self.assertIsInstance(block.source, Base64Source)
        self.assertEqual(block.source.media_type, "image/png")
        self.assertEqual(
            base64.b64decode(block.source.data),
            b"replacement",
        )


class HintBlockReplayTest(TestCase):
    """Tests for reconstructing one-shot hint blocks."""

    def test_replay_preserves_recorded_hint_timestamp(self) -> None:
        """Preserve the recorded time when replaying a hint twice."""
        recorded_at = "2026-11-30T10:00:00+00:00"
        event = HintBlockEvent(
            reply_id=_REPLY_ID,
            block_id="hint-1",
            source="system",
            hint="Saved hint",
            created_at=recorded_at,
        )
        expected = HintBlock(
            id=event.block_id,
            source=event.source,
            hint=event.hint,
            created_at=recorded_at,
            finished_at=recorded_at,
        )
        for playback_at in (
            "2026-11-30T10:05:00+00:00",
            "2026-11-30T11:00:00+00:00",
        ):
            with self.subTest(playback_at=playback_at), patch(
                "agentscope._utils._common._timestamp_factory",
                return_value=playback_at,
            ):
                msg = AssistantMsg("agent", [], id=_REPLY_ID)
                msg.append_event(event)
                self.assertEqual(msg.content, [expected])


class ToolResultDataDeltaMergeTest(TestCase):
    """Msg.append_event groups same-id Base64 deltas into one DataBlock."""

    def test_same_block_id_deltas_merge_into_one_block(self) -> None:
        """Same-ID deltas concatenate bytes and keep the latest name."""
        msg = AssistantMsg(name="assistant", content=[])
        msg.append_event(
            ToolResultStartEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                tool_call_name="audio",
            ),
        )
        for payload, name in (
            (b"hello", "draft.wav"),
            (b"wor", "final.wav"),
            (b"ld", None),
        ):
            event = ToolResultDataDeltaEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                block_id="audio-1",
                media_type="audio/wav",
                data=base64.b64encode(payload).decode("ascii"),
                name=name,
            )
            wire = event.model_dump(exclude_none=True)
            if name is None:
                self.assertNotIn("name", wire)
            msg.append_event(ToolResultDataDeltaEvent.model_validate(wire))
            self.assertEqual(
                msg.content[0].output[0].name,
                name or "final.wav",
            )
        msg.append_event(
            ToolResultEndEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                state="success",
            ),
        )

        tool_blocks = [b for b in msg.content if b.type == "tool_result"]
        self.assertEqual(len(tool_blocks), 1)
        # b"hello" + b"world" -> base64("helloworld") = "aGVsbG93b3JsZA=="
        self.assertListEqual(
            [b.model_dump() for b in tool_blocks[0].output],
            [
                {
                    "type": "data",
                    "id": "audio-1",
                    "source": {
                        "type": "base64",
                        "data": "aGVsbG93b3JsZA==",
                        "media_type": "audio/wav",
                    },
                    "name": "final.wav",
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    def test_different_block_ids_stay_separate(self) -> None:
        """Different block ids still produce separate DataBlocks."""
        msg = AssistantMsg(name="assistant", content=[])
        msg.append_event(
            ToolResultStartEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                tool_call_name="audio",
            ),
        )
        for block_id, payload in (("a", b"hello"), ("b", b"world")):
            msg.append_event(
                ToolResultDataDeltaEvent(
                    reply_id=msg.id,
                    tool_call_id="tc-1",
                    block_id=block_id,
                    media_type="audio/wav",
                    data=base64.b64encode(payload).decode("ascii"),
                ),
            )
        msg.append_event(
            ToolResultEndEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                state="success",
            ),
        )

        tool_blocks = [b for b in msg.content if b.type == "tool_result"]
        self.assertEqual(len(tool_blocks), 1)
        self.assertListEqual(
            [b.model_dump() for b in tool_blocks[0].output],
            [
                {
                    "type": "data",
                    "id": "a",
                    "source": {
                        "type": "base64",
                        "data": "aGVsbG8=",
                        "media_type": "audio/wav",
                    },
                    "name": None,
                    "created_at": AnyString(),
                    "finished_at": None,
                },
                {
                    "type": "data",
                    "id": "b",
                    "source": {
                        "type": "base64",
                        "data": "d29ybGQ=",
                        "media_type": "audio/wav",
                    },
                    "name": None,
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )

    def test_empty_media_type_does_not_clear_existing_type(self) -> None:
        """An empty media type does not replace a prior non-empty type."""
        msg = AssistantMsg(name="assistant", content=[])
        msg.append_event(
            ToolResultStartEvent(
                reply_id=msg.id,
                tool_call_id="tc-1",
                tool_call_name="audio",
            ),
        )
        for media_type, payload in (
            ("audio/wav", b"hello"),
            ("", b"world"),
        ):
            msg.append_event(
                ToolResultDataDeltaEvent(
                    reply_id=msg.id,
                    tool_call_id="tc-1",
                    block_id="audio-1",
                    media_type=media_type,
                    data=base64.b64encode(payload).decode("ascii"),
                ),
            )

        self.assertListEqual(
            [block.model_dump() for block in msg.content[0].output],
            [
                {
                    "type": "data",
                    "id": "audio-1",
                    "source": {
                        "type": "base64",
                        "data": "aGVsbG93b3JsZA==",
                        "media_type": "audio/wav",
                    },
                    "name": None,
                    "created_at": AnyString(),
                    "finished_at": None,
                },
            ],
        )


class BlockReplayTimestampTest(TestCase):
    """Replayed block timestamps come from their recorded events."""

    _START = "2026-01-01T00:00:00+00:00"
    _END = "2026-01-01T00:00:02+00:00"

    def test_replay_preserves_all_streamed_block_timestamps(self) -> None:
        """Start and end events provide both block timestamps."""
        cases: list[tuple[str, Any, Any, dict]] = [
            (
                "text",
                TextBlockStartEvent(
                    reply_id="reply",
                    block_id="block",
                    created_at=self._START,
                ),
                TextBlockEndEvent(
                    reply_id="reply",
                    block_id="block",
                    created_at=self._END,
                ),
                {
                    "type": "text",
                    "id": "block",
                    "text": "",
                    "created_at": self._START,
                    "finished_at": self._END,
                },
            ),
            (
                "thinking",
                ThinkingBlockStartEvent(
                    reply_id="reply",
                    block_id="block",
                    created_at=self._START,
                ),
                ThinkingBlockEndEvent(
                    reply_id="reply",
                    block_id="block",
                    created_at=self._END,
                ),
                {
                    "type": "thinking",
                    "id": "block",
                    "thinking": "",
                    "created_at": self._START,
                    "finished_at": self._END,
                },
            ),
            (
                "data",
                DataBlockStartEvent(
                    reply_id="reply",
                    block_id="block",
                    media_type="image/png",
                    created_at=self._START,
                ),
                DataBlockEndEvent(
                    reply_id="reply",
                    block_id="block",
                    created_at=self._END,
                ),
                {
                    "type": "data",
                    "id": "block",
                    "source": {
                        "type": "base64",
                        "data": "",
                        "media_type": "image/png",
                    },
                    "name": None,
                    "created_at": self._START,
                    "finished_at": self._END,
                },
            ),
            (
                "tool_call",
                ToolCallStartEvent(
                    reply_id="reply",
                    tool_call_id="block",
                    tool_call_name="lookup",
                    created_at=self._START,
                ),
                ToolCallEndEvent(
                    reply_id="reply",
                    tool_call_id="block",
                    created_at=self._END,
                ),
                {
                    "type": "tool_call",
                    "id": "block",
                    "name": "lookup",
                    "input": "",
                    "state": "pending",
                    "suggested_rules": [],
                    "created_at": self._START,
                    "finished_at": self._END,
                },
            ),
            (
                "tool_result",
                ToolResultStartEvent(
                    reply_id="reply",
                    tool_call_id="block",
                    tool_call_name="lookup",
                    created_at=self._START,
                ),
                ToolResultEndEvent(
                    reply_id="reply",
                    tool_call_id="block",
                    state=ToolResultState.SUCCESS,
                    created_at=self._END,
                ),
                {
                    "type": "tool_result",
                    "id": "block",
                    "name": "lookup",
                    "output": [],
                    "state": "success",
                    "metadata": {},
                    "created_at": self._START,
                    "finished_at": self._END,
                },
            ),
        ]
        playback_time = "2026-01-02T00:00:00+00:00"

        with patch(
            "agentscope._utils._common._timestamp_factory",
            return_value=playback_time,
        ):
            for block_type, start_event, end_event, expected in cases:
                with self.subTest(block_type=block_type):
                    msg = AssistantMsg(
                        name="assistant",
                        content=[],
                        id="reply",
                    )
                    msg.append_event(start_event)
                    msg.append_event(end_event)

                    block = msg.content[0]
                    self.assertEqual(block.type, block_type)
                    self.assertDictEqual(block.model_dump(), expected)

    def test_replay_preserves_tool_result_output_block_timestamps(
        self,
    ) -> None:
        """Tool result text and data blocks keep their delta timestamps."""
        events: list[Any] = [
            ToolResultStartEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                tool_call_name="inspect",
                created_at="2026-01-01T00:00:00+00:00",
            ),
            ToolResultTextDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                delta="Found:",
                created_at="2026-01-01T00:00:01+00:00",
            ),
            ToolResultTextDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                delta=" 2 items",
                created_at="2026-01-01T00:00:02+00:00",
            ),
            ToolResultDataDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                block_id="audio-1",
                media_type="audio/wav",
                data=base64.b64encode(b"hello").decode("ascii"),
                created_at="2026-01-01T00:00:03+00:00",
            ),
            ToolResultDataDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                block_id="audio-1",
                media_type="audio/wav",
                data=base64.b64encode(b"world").decode("ascii"),
                created_at="2026-01-01T00:00:04+00:00",
            ),
            ToolResultDataDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                block_id="img-1",
                media_type="image/png",
                url="https://example.com/a.png",
                name="a.png",
                created_at="2026-01-01T00:00:05+00:00",
            ),
            ToolResultTextDeltaEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                delta="Done.",
                created_at="2026-01-01T00:00:06+00:00",
            ),
            ToolResultEndEvent(
                reply_id="reply",
                tool_call_id="tc-1",
                state=ToolResultState.SUCCESS,
                created_at="2026-01-01T00:00:07+00:00",
            ),
        ]
        playback_time = "2026-01-02T00:00:00+00:00"

        with patch(
            "agentscope._utils._common._timestamp_factory",
            return_value=playback_time,
        ):
            msg = AssistantMsg(name="assistant", content=[], id="reply")
            for event in events:
                msg.append_event(event)

        self.assertDictEqual(
            msg.content[0].model_dump(),
            {
                "type": "tool_result",
                "id": "tc-1",
                "name": "inspect",
                "output": [
                    {
                        "type": "text",
                        "id": AnyString(),
                        "text": "Found: 2 items",
                        "created_at": "2026-01-01T00:00:01+00:00",
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": "audio-1",
                        "source": {
                            "type": "base64",
                            "data": "aGVsbG93b3JsZA==",
                            "media_type": "audio/wav",
                        },
                        "name": None,
                        "created_at": "2026-01-01T00:00:03+00:00",
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": "img-1",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/a.png",
                            "media_type": "image/png",
                        },
                        "name": "a.png",
                        "created_at": "2026-01-01T00:00:05+00:00",
                        "finished_at": None,
                    },
                    {
                        "type": "text",
                        "id": AnyString(),
                        "text": "Done.",
                        "created_at": "2026-01-01T00:00:06+00:00",
                        "finished_at": None,
                    },
                ],
                "state": "success",
                "metadata": {},
                "created_at": "2026-01-01T00:00:00+00:00",
                "finished_at": "2026-01-01T00:00:07+00:00",
            },
        )

    def test_replay_preserves_string_tool_result_timestamp_on_delta(
        self,
    ) -> None:
        """Promoting a string tool output to blocks keeps its timestamp."""
        delta_time = "2026-01-01T00:00:01+00:00"
        playback_time = "2026-01-02T00:00:00+00:00"
        cases: list[tuple[str, Any, list[dict]]] = [
            (
                "text_delta",
                ToolResultTextDeltaEvent(
                    reply_id="reply",
                    tool_call_id="tc-1",
                    delta=" more",
                    created_at=delta_time,
                ),
                [
                    {
                        "type": "text",
                        "id": AnyString(),
                        "text": "initial more",
                        "created_at": self._START,
                        "finished_at": None,
                    },
                ],
            ),
            (
                "data_delta",
                ToolResultDataDeltaEvent(
                    reply_id="reply",
                    tool_call_id="tc-1",
                    block_id="img-1",
                    media_type="image/png",
                    url="https://example.com/a.png",
                    created_at=delta_time,
                ),
                [
                    {
                        "type": "text",
                        "id": AnyString(),
                        "text": "initial",
                        "created_at": self._START,
                        "finished_at": None,
                    },
                    {
                        "type": "data",
                        "id": "img-1",
                        "source": {
                            "type": "url",
                            "url": "https://example.com/a.png",
                            "media_type": "image/png",
                        },
                        "name": None,
                        "created_at": delta_time,
                        "finished_at": None,
                    },
                ],
            ),
        ]

        with patch(
            "agentscope._utils._common._timestamp_factory",
            return_value=playback_time,
        ):
            for label, delta_event, expected_output in cases:
                with self.subTest(case=label):
                    msg = AssistantMsg(
                        name="assistant",
                        content=[
                            ToolResultBlock(
                                id="tc-1",
                                name="inspect",
                                output="initial",
                                state=ToolResultState.RUNNING,
                                created_at=self._START,
                            ),
                        ],
                        id="reply",
                    )
                    msg.append_event(delta_event)

                    self.assertDictEqual(
                        msg.content[0].model_dump(),
                        {
                            "type": "tool_result",
                            "id": "tc-1",
                            "name": "inspect",
                            "output": expected_output,
                            "state": "running",
                            "metadata": {},
                            "created_at": self._START,
                            "finished_at": None,
                        },
                    )
