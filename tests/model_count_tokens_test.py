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
    ToolResultBlock,
    URLSource,
    UserMsg,
)


class ModelCountTokensTest(IsolatedAsyncioTestCase):
    """Test the base chat model token estimation behavior."""

    async def asyncSetUp(self) -> None:
        """Set up a mock model that uses ChatModelBase.count_tokens."""
        self.model = MockModel()

    async def test_reported_payloads_bound_tokenizer_counts(self) -> None:
        """The issue's exact payloads stay above their pure-text counts."""
        english = (
            "Please analyze the quarterly revenue trends, cost breakdown, "
            "and operating profit margin across all departments for Q3 "
            "2026."
        )
        chinese = "请分析2026年第三季度集团财务营收趋势、成本结构明细以及各事业部的营业利润率情况。"
        sql = (
            "SELECT order_id, sum(amount * (1 - discount)) as net_total, "
            "count(item_id) as total_items FROM orders WHERE amount > "
            "10000.50 AND customer_id IN (88392019482, 88392019483, "
            "88392019484)   AND create_time >= '2026-01-01 00:00:00' "
            "AND status IN ('PAID', 'SETTLED', 'DELIVERED') GROUP BY "
            "order_id HAVING net_total > 500000.00 ORDER BY net_total "
            "DESC LIMIT 100;"
        )
        json_result = (
            '{"status": "success", "code": 200, "data": ['
            '{"order_id": 1001, "amount": 15200.5, "customer_id": '
            '88392019482, "status": "PAID"}, {"order_id": 1002, '
            '"amount": 83400.0, "customer_id": 88392019483, '
            '"status": "SETTLED"}], "summary": {"total_count": 2, '
            '"sum_amount": 98600.5}}'
        )
        mixed = "".join(
            [
                "请帮我查询 2026 年 Q3 大额订单及结算状态。",
                "好的，我将调用数据库执行 SQL 查询：SELECT * FROM orders "
                "WHERE amount > 50000;",
                '返回结果如下：{"orders": [{"id": 1, "amount": '
                '62000.0, "status": "SETTLED"}], "total": 1}',
                "已获取到 1 笔大额订单，金额为 62,000.00 元，状态为已结算。请问还需要进一步汇总分析吗？",
            ],
        )
        # Pure Qwen token counts reported in issue #2385, without framing.
        for text, actual in (
            (english, 26),
            (chinese, 24),
            (sql, 149),
            (json_result, 134),
            (mixed, 136),
        ):
            with self.subTest(text=text[:40]):
                estimate = await self.model.count_tokens(
                    [UserMsg("user", text)],
                    None,
                )
                self.assertGreaterEqual(estimate, actual)
                self.assertLessEqual(estimate, actual * 2)

    async def test_text_weights(self) -> None:
        """Keep prose near four characters per token and weight dense text."""
        for text, expected in (
            ("", 0),
            ("This is ordinary English prose with natural punctuation.", 14),
            ("上下文压缩", 5),
            ("1年2月3日", 7),
            ("1234567890" * 1700, 13600),
            ("12,34,56,78,90\n" * 1200, 17699),
            ("    return (value)\n" * 100, 595),
            ("alpha  bravo  delta  gamma\n" * 1960, 14014),
            (" " * 10, 3),
        ):
            with self.subTest(text=text[:40]):
                estimate = await self.model.count_tokens(
                    [UserMsg("user", text)],
                    None,
                )
                self.assertEqual(estimate, expected)
                legacy = int(len(text.encode("utf-8")) / 4 + 0.5)
                self.assertGreaterEqual(estimate, legacy)

    async def test_appending_prose_preserves_structured_weight(self) -> None:
        """Crossing a punctuation density threshold must not reduce counts."""
        messages = [UserMsg("user", "foo bar baz qux bat," * 2000)]
        before = await self.model.count_tokens(messages, None)
        after = await self.model.count_tokens(
            [*messages, UserMsg("user", "more")],
            None,
        )
        self.assertEqual(after, before + 1)

    async def test_numeric_array_keeps_compression_headroom(self) -> None:
        """An integer array must reach the default 80% compression trigger."""
        text = json.dumps(list(range(2500)))
        estimate = await self.model.count_tokens([UserMsg("user", text)], None)
        # Qwen counts 13,890 tokens and cl100k_base counts 9,000.
        self.assertGreaterEqual(estimate, 0.8 * 13890)
        self.assertLessEqual(estimate, 1.3 * 9000)

    async def test_mixed_prefixes_never_lose_tokens(self) -> None:
        """Appending a digit, separator or space cannot reduce the count."""
        text = "    items=[12, 345, 6789012345]\n中文"
        counts = [
            await self.model.count_tokens([UserMsg("user", text[:i])], None)
            for i in range(len(text) + 1)
        ]
        self.assertEqual(counts, sorted(counts))

    async def test_numeric_tool_result(self) -> None:
        """Count short CSV fields even inside a multi-block tool result."""
        result = ToolResultBlock(
            id="report",
            name="query",
            output=[TextBlock(text="rows"), TextBlock(text="12,34")],
        )
        self.assertEqual(
            await self.model.count_tokens(
                [AssistantMsg("agent", [result])],
                None,
            ),
            6,
        )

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

    async def test_encrypted_reasoning_payload_is_not_counted_as_text(
        self,
    ) -> None:
        """Opaque encrypted_content length must not drive the token
        estimate."""

        async def estimate(payload: str) -> tuple[int, int]:
            reasoning_item_raw = {
                "id": "rs-order",
                "type": "reasoning",
                "summary": [],
                "encrypted_content": payload,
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
            return (
                await self.model.count_tokens(msgs, None),
                formatted_bytes,
            )

        short_tokens, short_bytes = await estimate("A" * 60)
        long_tokens, long_bytes = await estimate("A" * 6000)

        self.assertEqual(short_tokens, long_tokens)
        self.assertGreater(long_bytes - short_bytes, 5000)
        self.assertLess(long_tokens, 6000 // 8)

    async def test_reasoning_item_visible_fields_are_counted_once(
        self,
    ) -> None:
        """Split thinking blocks count their readable raw item once."""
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
        duplicate_msgs = [
            AssistantMsg(
                name="assistant",
                content=[
                    summary_block,
                    content_block,
                    summary_block.model_copy(update={"id": "dup-block"}),
                ],
            ),
        ]
        duplicate_tokens = await self.model.count_tokens(
            duplicate_msgs,
            None,
        )
        visible_raw = {
            key: value
            for key, value in reasoning_item_raw.items()
            if key != "encrypted_content"
        }
        visible_tokens = await self.model.count_tokens(
            [UserMsg("user", json.dumps(visible_raw, ensure_ascii=False))],
            None,
        )

        self.assertEqual(tokens, visible_tokens)
        self.assertEqual(duplicate_tokens, tokens)

    async def test_unreplayable_reasoning_item_raw_uses_thinking(
        self,
    ) -> None:
        """Raw items the formatter does not replay are ignored."""
        plain_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="summary",
                            reasoning_item_id="rs_expected",
                        ),
                    ],
                ),
            ],
            None,
        )
        raw_tokens = await self.model.count_tokens(
            [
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
            ],
            None,
        )

        self.assertEqual(raw_tokens, plain_tokens)

    async def test_opaque_thinking_metadata_is_not_counted_as_text(
        self,
    ) -> None:
        """Anthropic signatures and redacted payloads are opaque too."""
        plain_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[ThinkingBlock(thinking="thought")],
                ),
            ],
            None,
        )
        signature_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[
                        ThinkingBlock(
                            thinking="thought",
                            signature="sig" * 100,
                        ),
                    ],
                ),
            ],
            None,
        )
        empty_tokens = await self.model.count_tokens(
            [
                AssistantMsg(
                    name="assistant",
                    content=[ThinkingBlock(thinking="")],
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
                            redacted_thinking_data="data" * 500,
                        ),
                    ],
                ),
            ],
            None,
        )

        self.assertEqual(signature_tokens, plain_tokens)
        self.assertEqual(redacted_tokens, empty_tokens)

    async def test_thinking_block_without_metadata_is_unchanged(self) -> None:
        """Absent or empty metadata adds nothing to the estimate."""
        text_tokens = await self.model.count_tokens(
            [UserMsg("user", "hello")],
            None,
        )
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

        self.assertEqual(plain_tokens, text_tokens)
        self.assertEqual(empty_metadata_tokens, plain_tokens)
