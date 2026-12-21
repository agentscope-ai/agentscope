# -*- coding: utf-8 -*-
"""The unittests for the tool result compression."""
# pylint: disable=protected-access, unused-argument
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import MockModel, AnyString

from agentscope.agent import Agent, ContextConfig
from agentscope.message import (
    AssistantMsg,
    ToolResultBlock,
    TextBlock,
    DataBlock,
    Base64Source,
    URLSource,
)
from agentscope.state import AgentState
from agentscope.tool import Toolkit


class ToolResultCompressionTest(IsolatedAsyncioTestCase):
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
        """Count the combined UTF-8 bytes without rebuilding every prefix."""
        blocks: list[DataBlock | TextBlock] = []
        for i in range(64):
            source = URLSource(
                url=f"https://example.com/{i}.png",
                media_type="image/png",
            )
            blocks.extend([DataBlock(source=source), TextBlock(text="\u20ac")])
        result = ToolResultBlock(id="preview", name="preview", output=blocks)
        # Three euro signs count as two tokens together, three separately.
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
        # 133 three-byte characters use 399 bytes; 134 use 402 (101 tokens).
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
                for text in (payload[:133], payload[133:])
            ],
        )
        self.assertDictEqual(tool_result.model_dump(), original)

    async def asyncTearDown(self) -> None:
        """The async teardown method."""
