# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Probe: GLM's input-side filter rejection (HTTP 400, code 1301)."""
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import openai
from pydantic import BaseModel

from agentscope.credential import ZhipuCredential
from agentscope.exception import ContentBlockedError
from agentscope.message import UserMsg
from agentscope.model import ZhipuChatModel


def _model(**kwargs: object) -> ZhipuChatModel:
    return ZhipuChatModel(
        credential=ZhipuCredential(api_key="sk-offline-placeholder"),
        model="glm-4.6",
        stream=False,
        **kwargs,
    )


def _blocked_400() -> openai.BadRequestError:
    request = httpx.Request(
        "POST",
        "https://open.bigmodel.cn/api/paas/v4/chat/completions",
    )
    response = httpx.Response(400, request=request)
    return openai.BadRequestError(
        "Error code: 400",
        response=response,
        body={
            "error": {
                "code": "1301",
                "message": "系统检测到输入或生成内容可能包含不安全或敏感内容。",
            },
        },
    )


class _Sentiment(BaseModel):
    label: str


class ZhipuInputFilterTest(unittest.IsolatedAsyncioTestCase):
    """An input-side 1301 must become ContentBlockedError when opted in."""

    async def test_plain_call_raises_content_blocked(self) -> None:
        """A 1301 rejection is normalized when the opt-in is enabled."""
        model = _model(raise_on_content_filter=True, max_retries=0)

        with patch.object(
            model.client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=_blocked_400(),
        ):
            with self.assertRaises(ContentBlockedError) as raised:
                await model([UserMsg("user", "hello")])

        self.assertEqual(raised.exception.original_code, "1301")
        self.assertEqual(raised.exception.provider, "zhipu")

    async def test_structured_output_does_not_fall_back(self) -> None:
        """A blocked request is not retried through the fallback ladder."""
        model = _model(raise_on_content_filter=True, max_retries=0)
        create = AsyncMock(side_effect=_blocked_400())

        with patch.object(
            model.client.chat.completions,
            "create",
            new=create,
        ):
            with self.assertRaises(ContentBlockedError):
                await model.generate_structured_output(
                    [UserMsg("user", "hello")],
                    _Sentiment,
                )

        self.assertEqual(create.await_count, 1)

    async def test_opt_out_keeps_raw_sdk_error(self) -> None:
        """Without the opt-in the SDK error still propagates unchanged."""
        model = _model(raise_on_content_filter=False, max_retries=0)

        with patch.object(
            model.client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=_blocked_400(),
        ):
            with self.assertRaises(openai.BadRequestError):
                await model([UserMsg("user", "hello")])


if __name__ == "__main__":
    unittest.main()
