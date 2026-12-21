# -*- coding: utf-8 -*-
"""Tests for the fallback chat model token estimation."""
import json
from unittest.async_case import IsolatedAsyncioTestCase

from utils import MockModel

from agentscope.formatter import OpenAIResponseFormatter
from agentscope.message import (
    AssistantMsg,
    Base64Source,
    DataBlock,
    TextBlock,
    ThinkingBlock,
    URLSource,
    UserMsg,
)


class ModelCountTokensTest(IsolatedAsyncioTestCase):
    """Test the base chat model token estimation behavior."""

    async def asyncSetUp(self) -> None:
        """Set up a mock model that uses ChatModelBase.count_tokens."""
        self.model = MockModel()

    async def test_data_blocks_use_flat_multimodal_estimate(self) -> None:
        """Large base64 payloads are not counted as prompt text."""
        data = "a" * 400_000
        tokens = await self.model.count_tokens(
            [
                UserMsg(
                    name="user",
                    content=[
                        TextBlock(text="hi"),
                        DataBlock(
                            source=Base64Source(
                                data=data,
                                media_type="image/png",
                            ),
                        ),
                    ],
                ),
            ],
            None,
        )

        self.assertEqual(tokens, 2001)

    async def test_base64_and_url_data_blocks_have_same_estimate(self) -> None:
        """The same data block should not differ by source representation."""
        base64_tokens = await self.model.count_tokens(
            [
                UserMsg(
                    name="user",
                    content=[
                        DataBlock(
                            source=Base64Source(
                                data="a" * 400_000,
                                media_type="image/png",
                            ),
                        ),
                    ],
                ),
            ],
            None,
        )
        # The file does not need to exist; token estimation must not read
        # URLSource payloads.
        url_tokens = await self.model.count_tokens(
            [
                UserMsg(
                    name="user",
                    content=[
                        DataBlock(
                            source=URLSource(
                                url="file:///tmp/image.png",
                                media_type="image/png",
                            ),
                        ),
                    ],
                ),
            ],
            None,
        )

        self.assertEqual(base64_tokens, 2000)
        self.assertEqual(url_tokens, 2000)

    async def test_encrypted_reasoning_item_is_counted(self) -> None:
        """The encrypted reasoning replayed by the Responses formatter is
        included in the estimate."""
        reasoning_item_raw = {
            "id": "rs-order",
            "type": "reasoning",
            "summary": [],
            "encrypted_content": "A" * 6000,
        }
        msgs = [
            UserMsg("staff", "Prepare an order for two notebook boxes."),
            AssistantMsg(
                name="order_assistant",
                content=[
                    ThinkingBlock(
                        thinking="",
                        reasoning_item_id="rs-order",
                        reasoning_item_raw=reasoning_item_raw,
                    ),
                    TextBlock(text="Ordered two notebook boxes."),
                ],
            ),
        ]
        formatted = await OpenAIResponseFormatter().format(msgs)
        formatted_bytes = len(
            json.dumps(formatted, ensure_ascii=False).encode("utf-8"),
        )

        tokens = await self.model.count_tokens(msgs, None)

        self.assertGreaterEqual(tokens, formatted_bytes // 8)

    async def test_reasoning_item_raw_is_counted_once_per_message(
        self,
    ) -> None:
        """Split thinking blocks share one replayed reasoning item."""
        reasoning_item_raw = {
            "type": "reasoning",
            "id": "rs_encrypted",
            "summary": [
                {"type": "summary_text", "text": "summary text"},
            ],
            "content": [
                {"type": "reasoning_text", "text": "reasoning text"},
            ],
            "encrypted_content": "encrypted" * 20,
        }
        summary_block = ThinkingBlock(
            thinking="summary text",
            reasoning_item_id="rs_encrypted",
            reasoning_item_raw=reasoning_item_raw,
        )
        content_block = summary_block.model_copy(
            update={"id": "reasoning-block", "thinking": "reasoning text"},
        )
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[summary_block, content_block],
            ),
        ]

        tokens = await self.model.count_tokens(msgs, None)

        raw_json = json.dumps(reasoning_item_raw, ensure_ascii=False)
        self.assertEqual(
            tokens,
            int(len(raw_json.encode("utf-8")) / 4 + 0.5),
        )

    async def test_unreplayable_reasoning_item_raw_is_not_counted(
        self,
    ) -> None:
        """Only raw items the formatter replays are counted."""
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ThinkingBlock(
                        thinking="summary",
                        reasoning_item_id="rs_expected",
                        reasoning_item_raw={
                            "type": "reasoning",
                            "id": "rs_other",
                            "encrypted_content": "A" * 6000,
                        },
                    ),
                ],
            ),
        ]

        tokens = await self.model.count_tokens(msgs, None)

        self.assertEqual(
            tokens,
            int((len("summary") + len("rs_expected")) / 4 + 0.5),
        )

    async def test_deduplicated_reasoning_block_keeps_other_metadata(
        self,
    ) -> None:
        """Skipping a duplicate reasoning item keeps its other metadata."""
        reasoning_item_raw = {
            "type": "reasoning",
            "id": "rs_shared",
            "summary": [],
            "encrypted_content": "encrypted" * 20,
        }
        signature = "sig" * 100
        msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    ThinkingBlock(
                        thinking="",
                        reasoning_item_id="rs_shared",
                        reasoning_item_raw=reasoning_item_raw,
                    ),
                    ThinkingBlock(
                        thinking="",
                        reasoning_item_id="rs_shared",
                        signature=signature,
                    ),
                ],
            ),
        ]

        tokens = await self.model.count_tokens(msgs, None)

        raw_json = json.dumps(reasoning_item_raw, ensure_ascii=False)
        self.assertEqual(
            tokens,
            int((len(raw_json) + len(signature)) / 4 + 0.5),
        )

    async def test_anthropic_thinking_metadata_is_counted(self) -> None:
        """Anthropic thinking signatures and redacted payloads are sent
        upstream and must be counted."""
        signature = "sig" * 100
        redacted_data = "data" * 500
        signature_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="thought",
                            signature=signature,
                        ),
                    ],
                ),
            ],
            None,
        )
        redacted_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="",
                            redacted_thinking_data=redacted_data,
                        ),
                    ],
                ),
            ],
            None,
        )

        self.assertEqual(
            signature_tokens,
            int((len("thought") + len(signature)) / 4 + 0.5),
        )
        self.assertEqual(
            redacted_tokens,
            int(len(redacted_data) / 4 + 0.5),
        )

    async def test_thinking_block_without_metadata_is_unchanged(self) -> None:
        """Absent or empty metadata adds nothing to the estimate."""
        plain_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[ThinkingBlock(thinking="hello")],
                ),
            ],
            None,
        )
        empty_metadata_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="hello",
                            signature="",
                            redacted_thinking_data="",
                            reasoning_item_id="",
                            reasoning_item_raw=None,
                        ),
                    ],
                ),
            ],
            None,
        )

        self.assertEqual(plain_tokens, 1)
        self.assertEqual(empty_metadata_tokens, plain_tokens)
