# -*- coding: utf-8 -*-
"""Unit tests for the MiniMax chat model and formatter."""
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
from anthropic import BadRequestError

from agentscope.credential import MiniMaxCredential
from agentscope.formatter import (
    MiniMaxChatFormatter,
    MiniMaxMultiAgentFormatter,
)
from agentscope.message import (
    Base64Source,
    DataBlock,
    Msg,
    TextBlock,
    URLSource,
)
from agentscope.model import MiniMaxChatModel


class MiniMaxTest(IsolatedAsyncioTestCase):
    """Tests for the MiniMax-specific behavior."""

    async def test_m4_propagates_disable_thinking_error(self) -> None:
        """Propagate MiniMax's rejection when the caller disables thinking."""
        model = MiniMaxChatModel(
            credential=MiniMaxCredential(api_key="test"),
            model="MiniMax-M4",
            parameters=MiniMaxChatModel.Parameters(thinking_enable=False),
            stream=False,
        )
        error = BadRequestError(
            "MiniMax-M4 requires adaptive thinking",
            response=httpx.Response(
                400,
                request=httpx.Request("POST", "https://example.com/messages"),
            ),
            body=None,
        )
        create = AsyncMock(side_effect=error)
        with patch.object(model.client.messages, "create", create):
            with self.assertRaises(BadRequestError) as raised:
                await model([])
        self.assertIs(raised.exception, error)
        create.assert_awaited_once_with(
            model="MiniMax-M4",
            messages=[],
            stream=False,
            max_tokens=8192,
            thinking={"type": "disabled"},
        )

    async def test_thinking_enable_nullable(self) -> None:
        """Null omits thinking, while booleans send explicit modes."""
        self.assertIsNone(MiniMaxChatModel.Parameters().thinking_enable)
        model = MiniMaxChatModel(
            credential=MiniMaxCredential(api_key="test"),
            model="MiniMax-M3",
            stream=False,
        )
        response = MagicMock(id="msg-1", content=[])
        response.usage = MagicMock(input_tokens=1, output_tokens=1)
        model.client = MagicMock()
        mock_create = AsyncMock(return_value=response)
        model.client.messages.create = mock_create

        for params in (
            {},
            {"thinking_enable": None},
            {"thinking_enable": False},
            {"thinking_enable": True},
        ):
            with self.subTest(params=params):
                model.parameters = MiniMaxChatModel.Parameters(**params)
                await model([])

                expected = {
                    "model": "MiniMax-M3",
                    "messages": [],
                    "stream": False,
                    "max_tokens": 8192,
                }
                if params.get("thinking_enable") is False:
                    expected["thinking"] = {"type": "disabled"}
                elif params.get("thinking_enable"):
                    expected["thinking"] = {"type": "adaptive"}
                self.assertEqual(mock_create.call_args.kwargs, expected)

    async def test_request_kwargs(self) -> None:
        """Thinking is sent as adaptive without budget or output config."""
        model = MiniMaxChatModel(
            credential=MiniMaxCredential(api_key="test"),
            model="MiniMax-M3",
            stream=False,
        )
        response = MagicMock(id="msg-1", content=[])
        response.usage = MagicMock(input_tokens=1, output_tokens=1)
        model.client = MagicMock()
        model.client.messages.create = AsyncMock(return_value=response)
        msgs = [Msg(name="user", content=[TextBlock(text="Hi")], role="user")]

        await model(msgs)
        model.parameters.thinking_enable = True
        await model(msgs)

        self.assertListEqual(
            [_.kwargs for _ in model.client.messages.create.await_args_list],
            [
                {
                    "model": "MiniMax-M3",
                    "max_tokens": 8192,
                    "stream": False,
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Hi"}],
                        },
                    ],
                },
                {
                    "model": "MiniMax-M3",
                    "max_tokens": 8192,
                    "stream": False,
                    "thinking": {"type": "adaptive"},
                    "messages": [
                        {
                            "role": "user",
                            "content": [{"type": "text", "text": "Hi"}],
                        },
                    ],
                },
            ],
        )

    async def test_format_video(self) -> None:
        """Supported videos become video blocks, unsupported ones skipped."""
        formatter = MiniMaxChatFormatter(
            input_types=["text/plain", "image/*", "video/mp4"],
        )
        msgs = [
            Msg(
                name="user",
                content=[
                    DataBlock(
                        source=Base64Source(
                            data="AAAA",
                            media_type="video/mp4",
                        ),
                    ),
                    DataBlock(
                        source=URLSource(
                            url="https://example.com/a.mkv",
                            media_type="video/x-matroska",
                        ),
                    ),
                    DataBlock(
                        source=Base64Source(
                            data="BBBB",
                            media_type="image/png",
                        ),
                    ),
                ],
                role="user",
            ),
        ]

        self.assertListEqual(
            await formatter.format(msgs),
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "source": {
                                "type": "base64",
                                "media_type": "video/mp4",
                                "data": "AAAA",
                            },
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": "BBBB",
                            },
                        },
                    ],
                },
            ],
        )

    async def test_format_video_extra_params(self) -> None:
        """DataBlock extra params are forwarded to video blocks, like the
        image and PDF blocks inherited from the Anthropic formatter."""
        formatter = MiniMaxChatFormatter()
        msgs = [
            Msg(
                name="user",
                content=[
                    DataBlock(
                        source=Base64Source(
                            data="AAAA",
                            media_type="video/mp4",
                        ),
                        cache_control={"type": "ephemeral"},
                    ),
                ],
                role="user",
            ),
        ]

        self.assertListEqual(
            await formatter.format(msgs),
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "source": {
                                "type": "base64",
                                "media_type": "video/mp4",
                                "data": "AAAA",
                            },
                            "cache_control": {"type": "ephemeral"},
                        },
                    ],
                },
            ],
        )

        multi_agent_res = await MiniMaxMultiAgentFormatter().format(msgs)
        self.assertIn(
            {
                "type": "video",
                "source": {
                    "type": "base64",
                    "media_type": "video/mp4",
                    "data": "AAAA",
                },
                "cache_control": {"type": "ephemeral"},
            },
            multi_agent_res[0]["content"],
        )

    async def test_format_uppercase_video_media_type(self) -> None:
        """Both MiniMax formatters match uppercase video MIME types."""
        msgs = [
            Msg(
                name="user",
                content=[
                    DataBlock(
                        source=Base64Source(
                            data="AAAA",
                            media_type="VIDEO/MP4",
                        ),
                    ),
                ],
                role="user",
            ),
        ]
        expected_block = {
            "type": "video",
            "source": {
                "type": "base64",
                "media_type": "video/mp4",
                "data": "AAAA",
            },
        }
        for formatter in (
            MiniMaxChatFormatter(),
            MiniMaxMultiAgentFormatter(),
        ):
            with self.subTest(formatter=type(formatter).__name__):
                res = await formatter.format(msgs)
                self.assertIn(expected_block, res[0]["content"])

    def test_model_cards(self) -> None:
        """The MiniMax model cards carry the documented limits."""
        cards = sorted(MiniMaxChatModel.list_models(), key=lambda _: _.name)

        self.assertListEqual(
            [
                {
                    "name": _.name,
                    "context_size": _.context_size,
                    "output_size": _.output_size,
                    "input_types": _.input_types,
                }
                for _ in cards
            ],
            [
                {
                    "name": "MiniMax-M2.7",
                    "context_size": 204800,
                    "output_size": 65536,
                    "input_types": ["text/plain", "application/x-thinking"],
                },
                {
                    "name": "MiniMax-M2.7-highspeed",
                    "context_size": 204800,
                    "output_size": 65536,
                    "input_types": ["text/plain", "application/x-thinking"],
                },
                {
                    "name": "MiniMax-M3",
                    "context_size": 1000000,
                    "output_size": 131072,
                    "input_types": [
                        "text/plain",
                        "application/x-thinking",
                        "image/jpeg",
                        "image/png",
                        "image/gif",
                        "image/webp",
                        "video/mp4",
                        "video/x-msvideo",
                        "video/x-matroska",
                    ],
                },
                {
                    "name": "MiniMax-M4",
                    "context_size": 1000000,
                    "output_size": 262144,
                    "input_types": [
                        "text/plain",
                        "application/x-thinking",
                        "image/jpeg",
                        "image/png",
                        "image/gif",
                        "image/webp",
                        "video/mp4",
                        "video/x-msvideo",
                        "video/quicktime",
                        "video/x-matroska",
                    ],
                },
            ],
        )

    def test_default_base_url(self) -> None:
        """The credential defaults to the Anthropic-compatible endpoint."""
        self.assertEqual(
            MiniMaxCredential(api_key="test").base_url,
            "https://api.minimax.io/anthropic",
        )
