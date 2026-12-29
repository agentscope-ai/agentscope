# -*- coding: utf-8 -*-
"""The unittests for the tool result compression."""
# pylint: disable=protected-access, unused-argument
from typing import AsyncGenerator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from utils import MockModel, AnyString

from agentscope.agent import Agent, ContextConfig
from agentscope.agent._compression import truncate_tool_result
from agentscope.exception import ContentBlockedError
from agentscope.message import (
    AssistantMsg,
    ToolResultBlock,
    ToolCallBlock,
    TextBlock,
    UserMsg,
    DataBlock,
    Base64Source,
    URLSource,
)
from agentscope.model import ChatResponse
from agentscope.model._base import _fit_tool_result_prefix
from agentscope.state import AgentState
from agentscope.tool import FunctionTool, ToolChunk, Toolkit


class ToolResultCompressionTest(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """Test cases for tool result compression."""

    async def asyncSetUp(self) -> None:
        """The async setup method."""
        self.mock_model = MockModel()
        self.agent = Agent(
            name="TestAgent",
            system_prompt="Test system prompt",
            model=self.mock_model,
            toolkit=Toolkit(),
            context_config=ContextConfig(
                tool_result_limit=100,
            ),
            state=AgentState(session_id="test_session"),
        )

    async def test_failed_stream_limits_history_only(self) -> None:
        """Keep progress on the wire and only the bounded prefix in memory."""
        text = "x" * 10000
        source = Base64Source(data="YWJj", media_type="image/png")
        interrupted = (
            "<system-reminder>The tool call has been interrupted "
            "by a failure.</system-reminder>"
        )

        async def lookup() -> AsyncGenerator[ToolChunk, None]:
            """Emit text and an optional image before failing."""
            yield ToolChunk(content=[TextBlock(text=text)])
            if image:
                yield ToolChunk(content=[DataBlock(source=source)])
            if fail_tool:
                raise failure

        for limit, image, storage, fail_tool in (
            (50, False, "none", True),
            (50, True, "ok", True),
            (0, True, "ok", True),
            (50, True, "fail", True),
            (50, True, "fail", False),
        ):
            with self.subTest(limit=limit, storage=storage, tool=fail_tool):
                failure = ContentBlockedError("blocked", requires_review=True)
                disk_error = OSError("disk full")
                offloader = AsyncMock()
                save = offloader.offload_tool_result
                save.return_value = "saved.txt"
                if storage == "fail":
                    save.side_effect = disk_error
                model = MockModel(context_size=100000)
                call = ToolCallBlock(id="1", name="lookup", input="{}")
                model.set_responses(
                    [ChatResponse(content=[call], is_last=True)],
                )
                tool = FunctionTool(
                    lookup,
                    is_read_only=True,
                    is_concurrency_safe=False,
                )
                agent = Agent(
                    name="TestAgent",
                    system_prompt="",
                    model=model,
                    toolkit=Toolkit(tools=[tool]),
                    context_config=ContextConfig(tool_result_limit=limit),
                    offloader=offloader if storage != "none" else None,
                )
                events = []
                expected = failure if fail_tool else disk_error
                with self.assertRaises(type(expected)) as caught:
                    async for event in agent.reply_stream(UserMsg("u", "go")):
                        events.append(event)
                self.assertIs(caught.exception, expected)
                msg = agent.state.get_reply_message(agent.name)
                replay = AssistantMsg(agent.name, [], id=msg.id)
                for event in events:
                    replay.append_event(event)
                (full,) = list(replay.get_content_blocks("tool_result"))
                (result,) = msg.get_content_blocks("tool_result")
                self.assertEqual(
                    (full.state, result.state, events[-1].finished_reason),
                    ("interrupted", "interrupted", "error"),
                )
                self.assertEqual(
                    "".join(b.text for b in full.output if b.type == "text"),
                    text + interrupted,
                )
                self.assertEqual(
                    [b.source for b in full.output if b.type == "data"],
                    [source] if image else [],
                )
                prefix = text[: limit * 4]
                path = (
                    " You can refer to the file in 'saved.txt' "
                    "for the truncated content if needed."
                    if storage == "ok"
                    else ""
                )
                (kept,) = result.output
                self.assertEqual(
                    kept.text,
                    f"{prefix}\n<<<TRUNCATED>>>\n<system-reminder>The "
                    "remaining content has been omitted for limited "
                    f"context.{path}</system-reminder>{interrupted}",
                )
                if storage == "none":
                    save.assert_not_awaited()
                else:
                    save.assert_awaited_once()
                    remainder = save.await_args.args[1]
                    tail, data = remainder.output
                    self.assertEqual(
                        (tail.text, data.source, remainder.state),
                        (
                            text[len(prefix) :],
                            source,
                            "interrupted" if fail_tool else "success",
                        ),
                    )

    async def test_below_limit(self) -> None:
        """Test when tool result is below the token limit."""
        tool_result = ToolResultBlock(
            id="test_1",
            name="test_tool",
            output=[
                TextBlock(text="Short text 1"),
                TextBlock(text="Short text 2"),
            ],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function that returns a fixed count."""
            return 50

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        self.assertEqual(reserved, tool_result)
        self.assertIsNone(offload)

    async def test_failed_offload_keeps_truncated_result(self) -> None:
        """A failed save costs the path, not the result."""
        offloader = AsyncMock()
        offloader.offload_tool_result.side_effect = RuntimeError

        result = await truncate_tool_result(
            self.agent,
            ToolResultBlock(
                id="test_offload",
                name="test_tool",
                output=[TextBlock(text="A" * 1000)],
            ),
            session_id="test_session",
            offloader=offloader,
        )

        self.assertEqual(
            result.output[0].text,
            "A" * 400 + "\n<<<TRUNCATED>>>\n<system-reminder>The remaining "
            "content has been omitted for limited context.</system-reminder>",
        )

    async def test_count_failure_offloads_entire_result(self) -> None:
        """Keep the original output available when no prefix is safe."""
        block = ToolResultBlock(
            id="test_count",
            name="test_tool",
            output=[TextBlock(text="uncounted")],
        )
        offloader = AsyncMock()
        offloader.offload_tool_result.return_value = "result.txt"
        with (
            patch.object(
                self.mock_model,
                "count_tokens",
                side_effect=ValueError,
            ),
            self.assertLogs("as", level="WARNING"),
        ):
            result = await truncate_tool_result(
                self.agent,
                block,
                session_id="original",
                offloader=offloader,
            )

        offloader.offload_tool_result.assert_awaited_once_with(
            "original",
            block,
        )
        self.assertEqual(
            result.output[0].text,
            "\n<<<TRUNCATED>>>\n<system-reminder>The remaining content has "
            "been omitted for limited context. You can refer to the file in "
            "'result.txt' for the truncated content if needed."
            "</system-reminder>",
        )

    async def test_equal_to_limit(self) -> None:
        """Test when tool result is exactly at the token limit."""
        tool_result = ToolResultBlock(
            id="test_2",
            name="test_tool",
            output=[TextBlock(text="Text at limit")],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function that returns a fixed count."""
            return 100

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        self.assertEqual(reserved, tool_result)
        self.assertIsNone(offload)

    async def test_keep_images_that_exactly_fill_limit(self) -> None:
        """Offload only the pages beyond the last image that fits."""
        pages = [
            DataBlock(
                source=URLSource(
                    url=f"https://example.com/page-{i}.png",
                    media_type="image/png",
                ),
            )
            for i in range(3)
        ]
        result = ToolResultBlock(id="pages", name="render_pdf", output=pages)

        for count in (1, 2):
            with self.subTest(count=count):
                limit = await self.mock_model.count_tokens(
                    [AssistantMsg(self.agent.name, content=pages[:count])],
                    None,
                )
                self.agent.context_config.tool_result_limit = limit
                (
                    reserved,
                    offload,
                ) = await self.agent._split_tool_result_for_compression(result)

                self.assertEqual(reserved.output, pages[:count])
                self.assertIsNotNone(offload)
                self.assertEqual(offload.output, pages[count:])

    async def test_mixed_result_counts_text_across_blocks_once(self) -> None:
        """Count digit runs across images without rebuilding every prefix."""
        blocks: list[DataBlock | TextBlock] = []
        for i in range(64):
            source = URLSource(
                url=f"https://example.com/{i}.png",
                media_type="image/png",
            )
            blocks.extend([DataBlock(source=source), TextBlock(text="1")])
        result = ToolResultBlock(id="preview", name="preview", output=blocks)
        # The three digits form one run worth two tokens, not three.
        self.agent.context_config.tool_result_limit = (
            await self.mock_model.count_tokens(
                [AssistantMsg(self.agent.name, content=blocks[:6])],
                None,
            )
        )
        with patch(
            "agentscope.agent._agent.AssistantMsg",
            wraps=AssistantMsg,
        ) as build_message:
            (
                reserved,
                offload,
            ) = await self.agent._split_tool_result_for_compression(result)

        self.assertEqual(reserved.output, blocks[:6])
        self.assertIsNotNone(offload)
        self.assertEqual(offload.output, blocks[6:])
        build_message.assert_called_once()

    async def test_dense_report_before_image(self) -> None:
        """Truncate a CSV report even when its byte estimate fits."""
        csv = "12,34,56,78,90\n" * 3600
        image = DataBlock(
            source=URLSource(
                url="https://example.com/chart.png",
                media_type="image/png",
            ),
        )
        result = ToolResultBlock(
            id="report",
            name="report",
            output=[TextBlock(text=csv), image],
        )
        self.agent.context_config.tool_result_limit = 50000
        kept, rest = await self.agent._split_tool_result_for_compression(
            result,
        )
        assert rest is not None
        self.assertLessEqual(
            await self.mock_model.count_tokens(
                [AssistantMsg(self.agent.name, content=kept.output)],
                None,
            ),
            self.agent.context_config.tool_result_limit,
        )
        (head,) = kept.output
        tail, chart = rest.output
        self.assertEqual((head.text + tail.text, chart), (csv, image))

    async def test_prefix_matches_full_counter(self) -> None:
        """Compare incremental estimates with counting each joined prefix."""
        blocks: list[TextBlock | DataBlock] = [
            TextBlock(text=part)
            for part in ('{"年":1', "", "23", "月", "4", ",", "56", "}", "ab")
        ]
        counts = [
            await self.mock_model.count_tokens(
                [AssistantMsg(self.agent.name, content=blocks[:i])],
                None,
            )
            for i in range(len(blocks) + 1)
        ]
        for limit in range(counts[-1]):
            with self.subTest(limit=limit):
                end = max(i for i, n in enumerate(counts) if n <= limit)
                self.assertEqual(
                    _fit_tool_result_prefix(blocks, limit),
                    (end, end > 0 and counts[end] == limit),
                )

    async def test_oversized_string_output(self) -> None:
        """Split a raw string as one text block without mutating it."""
        text = "a" * 800
        result = ToolResultBlock(id="log", name="log", output=text)
        kept, rest = await self.agent._split_tool_result_for_compression(
            result,
        )
        assert rest is not None
        self.assertEqual(
            ([b.text for b in kept.output], [b.text for b in rest.output]),
            ([text[:400]], [text[400:]]),
        )
        self.assertEqual(result.output, text)

    async def test_nonmonotonic_token_counter(self) -> None:
        """A custom tokenizer may fit three blocks even when two overflow."""
        blocks = [TextBlock(text=part) for part in "abcde"]
        result = ToolResultBlock(id="logs", name="logs", output=blocks)

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Simulate a tokenizer with non-monotonic token counts."""
            tokens_by_length = (0, 80, 101, 100, 120, 150)
            return tokens_by_length[len(messages[0].content)]

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(result)

        self.assertEqual(reserved.output, blocks[:3])
        self.assertIsNotNone(offload)
        self.assertEqual(offload.output, blocks[3:])

    async def test_boundary_last_block_text(self) -> None:
        """Test when boundary is the last block and it is a TextBlock."""
        block1 = TextBlock(text="A" * 20, id="block1")
        block2 = TextBlock(text="B" * 20, id="block2")
        block3 = TextBlock(text="C" * 100, id="block3")

        tool_result = ToolResultBlock(
            id="test_3",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function that counts text length in
            blocks."""
            content = messages[0].content
            if isinstance(content, list):
                total = sum(len(b.text) for b in content if hasattr(b, "text"))
                return total
            return 0

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results
        self.assertIsNotNone(reserved)
        self.assertIsNotNone(offload)

        # Verify ToolResultBlock metadata
        self.assertEqual(reserved.id, tool_result.id)
        self.assertEqual(reserved.name, tool_result.name)
        self.assertEqual(reserved.state, tool_result.state)
        self.assertEqual(offload.id, tool_result.id)
        self.assertEqual(offload.name, tool_result.name)
        self.assertEqual(offload.state, tool_result.state)

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "text",
                "text": "A" * 20,
                "id": "block1",
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "text",
                "text": "B" * 20 + "C" * 60,
                "id": "block2",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "text",
                "text": "C" * 40,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_boundary_last_block_data(self) -> None:
        """Test when boundary is the last block and it is a DataBlock."""
        block1 = TextBlock(text="A" * 20, id="block1")
        block2 = TextBlock(text="B" * 20, id="block2")
        block3 = DataBlock(
            source=Base64Source(data="base64data", media_type="image/png"),
            id="block3",
        )

        tool_result = ToolResultBlock(
            id="test_4",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function based on content length."""
            content = messages[0].content
            if isinstance(content, list):
                if len(content) == 3:
                    return 150
                elif len(content) == 2:
                    return 80
            return 50

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results
        self.assertIsNotNone(reserved)
        self.assertIsNotNone(offload)

        # Verify ToolResultBlock metadata
        self.assertEqual(reserved.id, tool_result.id)
        self.assertEqual(offload.id, tool_result.id)

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "text",
                "text": "A" * 20,
                "id": "block1",
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "text",
                "text": "B" * 20,
                "id": "block2",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "data",
                "id": "block3",
                "source": {
                    "type": "base64",
                    "data": "base64data",
                    "media_type": "image/png",
                },
                "name": None,
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_boundary_first_block_text(self) -> None:
        """Test when boundary is the first block and it is a TextBlock."""
        block1 = TextBlock(text="A" * 100, id="block1")
        block2 = TextBlock(text="B" * 20, id="block2")
        block3 = TextBlock(text="C" * 20, id="block3")

        tool_result = ToolResultBlock(
            id="test_5",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function that counts text length in
            blocks."""
            content = messages[0].content
            if isinstance(content, list):
                total = sum(len(b.text) for b in content if hasattr(b, "text"))
                return total
            return 0

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "text",
                "text": "A" * 100,
                "id": "block1",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "text",
                "text": "B" * 20,
                "id": "block2",
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "text",
                "text": "C" * 20,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        print(offload.output)
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_boundary_first_block_data(self) -> None:
        """Test when boundary is the first block and it is a DataBlock."""
        block1 = DataBlock(
            source=Base64Source(data="base64data", media_type="image/png"),
            id="block1",
        )
        block2 = TextBlock(text="B" * 20, id="block2")
        block3 = TextBlock(text="C" * 20, id="block3")

        tool_result = ToolResultBlock(
            id="test_6",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function based on content length."""
            content = messages[0].content
            if isinstance(content, list):
                if len(content) == 3:
                    return 150
                elif len(content) == 2:
                    return 80
                elif len(content) == 1:
                    return 60
            return 50

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results
        self.assertIsNotNone(reserved)
        self.assertIsNotNone(offload)

        # Verify ToolResultBlock metadata
        self.assertEqual(reserved.id, tool_result.id)
        self.assertEqual(offload.id, tool_result.id)

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "data",
                "id": "block1",
                "source": {
                    "type": "base64",
                    "data": "base64data",
                    "media_type": "image/png",
                },
                "name": None,
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "text",
                "text": "B" * 20 + "C" * 5,
                "id": "block2",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "text",
                "text": "C" * 15,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_boundary_middle_block_text(self) -> None:
        """Test when boundary is a middle block and it is a TextBlock."""
        block1 = TextBlock(text="A" * 20, id="block1")
        block2 = TextBlock(text="B" * 100, id="block2")
        block3 = TextBlock(text="C" * 20, id="block3")

        tool_result = ToolResultBlock(
            id="test_7",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function that counts text length in
            blocks."""
            content = messages[0].content
            if isinstance(content, list):
                total = sum(len(b.text) for b in content if hasattr(b, "text"))
                return total
            return 0

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results
        self.assertIsNotNone(reserved)
        self.assertIsNotNone(offload)

        # Verify ToolResultBlock metadata
        self.assertEqual(reserved.id, tool_result.id)
        self.assertEqual(offload.id, tool_result.id)

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "text",
                "text": "A" * 20 + "B" * 80,
                "id": "block1",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "text",
                "text": "B" * 20 + "C" * 20,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_boundary_middle_block_data(self) -> None:
        """Test when boundary is a middle block and it is a DataBlock."""
        block1 = TextBlock(text="A" * 20, id="block1")
        block2 = DataBlock(
            source=Base64Source(data="base64data", media_type="image/png"),
            id="block2",
        )
        block3 = TextBlock(text="C" * 20, id="block3")

        tool_result = ToolResultBlock(
            id="test_8",
            name="test_tool",
            output=[block1, block2, block3],
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function based on text and data blocks."""
            content = messages[0].content
            if isinstance(content, list):
                text = sum(len(b.text) for b in content if hasattr(b, "text"))
                data = sum(75 for b in content if b.type == "data")
                return text + data
            return 50

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        # Verify results
        self.assertIsNotNone(reserved)
        self.assertIsNotNone(offload)

        # Verify ToolResultBlock metadata
        self.assertEqual(reserved.id, tool_result.id)
        self.assertEqual(offload.id, tool_result.id)

        # Verify results using assertListEqual
        expected_reserved = [
            {
                "type": "text",
                "text": "A" * 20,
                "id": "block1",
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "data",
                "id": "block2",
                "source": {
                    "type": "base64",
                    "data": "base64data",
                    "media_type": "image/png",
                },
                "name": None,
                "created_at": AnyString(),
                "finished_at": None,
            },
            {
                "type": "text",
                "text": "C" * 5,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]
        expected_offload = [
            {
                "type": "text",
                "text": "C" * 15,
                "id": "block3",
                "created_at": AnyString(),
                "finished_at": None,
            },
        ]

        self.assertListEqual(
            [b.model_dump() for b in reserved.output],
            expected_reserved,
        )
        self.assertListEqual(
            [b.model_dump() for b in offload.output],
            expected_offload,
        )

    async def test_split_keeps_metadata_and_timestamps(self) -> None:
        """Both halves of a split tool result keep metadata and timestamps."""
        tool_result = ToolResultBlock(
            id="test_9",
            name="Write",
            output=[
                TextBlock(text="A" * 20, id="block1"),
                TextBlock(text="B" * 400, id="block2"),
            ],
            state="success",
            metadata={"diff": "--- a/x\n+++ b/x", "file_path": "/tmp/x.py"},
            created_at="2026-09-21T10:00:00",
            finished_at="2026-09-21T10:00:05",
        )

        async def mock_count_tokens(
            messages: list,
            tools: list | None = None,
        ) -> int:
            """Mock token counting function based on content length."""
            content = messages[0].content
            if isinstance(content, list):
                return sum(len(b.text) for b in content if hasattr(b, "text"))
            return 0

        self.mock_model.count_tokens = mock_count_tokens
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )

        self.assertDictEqual(
            reserved.model_dump(),
            {
                "type": "tool_result",
                "id": "test_9",
                "name": "Write",
                "output": [
                    {
                        "type": "text",
                        "text": "A" * 20 + "B" * 80,
                        "id": "block1",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "success",
                "metadata": {
                    "diff": "--- a/x\n+++ b/x",
                    "file_path": "/tmp/x.py",
                },
                "created_at": "2026-09-21T10:00:00",
                "finished_at": "2026-09-21T10:00:05",
            },
        )
        self.assertDictEqual(
            offload.model_dump(),
            {
                "type": "tool_result",
                "id": "test_9",
                "name": "Write",
                "output": [
                    {
                        "type": "text",
                        "text": "B" * 320,
                        "id": "block2",
                        "created_at": AnyString(),
                        "finished_at": None,
                    },
                ],
                "state": "success",
                "metadata": {
                    "diff": "--- a/x\n+++ b/x",
                    "file_path": "/tmp/x.py",
                },
                "created_at": "2026-09-21T10:00:00",
                "finished_at": "2026-09-21T10:00:05",
            },
        )

    async def test_dense_tail_keeps_fitting_summary(self) -> None:
        """A numeric export must not push a short summary out of context."""
        summary = "All checks passed. " * 12 + "Ship the order.\n"
        text = summary + "1,2,3\n" * 1000
        result = ToolResultBlock(id="report", name="report", output=text)
        kept, rest = await self.agent._split_tool_result_for_compression(
            result,
        )
        assert rest is not None
        (head,) = kept.output
        (tail,) = rest.output
        self.assertTrue(head.text.startswith(summary))
        self.assertEqual(head.text + tail.text, text)

        async def count(prefix: str) -> int:
            return await self.mock_model.count_tokens(
                [AssistantMsg(self.agent.name, prefix)],
                None,
            )

        limit = self.agent.context_config.tool_result_limit
        self.assertLessEqual(await count(head.text), limit)
        self.assertGreater(await count(head.text + tail.text[0]), limit)

    async def test_multibyte_prefix_stays_within_counted_limit(
        self,
    ) -> None:
        """A dense prefix is shortened until the counter itself fits."""
        dense_char = "\u20ac"
        payload = dense_char * 400 + "a" * 1200
        tool_result = ToolResultBlock(
            id="test_mixed",
            name="test_tool",
            output=[TextBlock(text=payload, id="block1")],
        )
        original = tool_result.model_dump()
        (
            reserved,
            offload,
        ) = await self.agent._split_tool_result_for_compression(
            tool_result,
        )
        assert offload is not None
        self.assertLessEqual(
            await self.mock_model.count_tokens(
                [AssistantMsg(self.agent.name, content=reserved.output)],
                None,
            ),
            self.agent.context_config.tool_result_limit,
        )
        # Each non-ASCII character in the dense prefix costs one token.
        expected_block = {
            "type": "text",
            "id": "block1",
            "created_at": AnyString(),
            "finished_at": None,
        }
        self.assertListEqual(
            [reserved.model_dump(), offload.model_dump()],
            [
                {**original, "output": [{**expected_block, "text": text}]}
                for text in (payload[:100], payload[100:])
            ],
        )
        self.assertDictEqual(tool_result.model_dump(), original)

    async def asyncTearDown(self) -> None:
        """The async teardown method."""
