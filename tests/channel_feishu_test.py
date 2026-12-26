# -*- coding: utf-8 -*-
"""Tests for Feishu group messages and approval callbacks."""

# pylint: disable=protected-access,missing-function-docstring
import asyncio
import base64
import json
from types import SimpleNamespace
from typing import Any
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import httpx

from agentscope.app.channel import FeishuChannel
from agentscope.app.channel._base import (
    ChannelAuthConfirmationResultEvent,
    ChannelConfirmationResultEvent,
    ChannelDecisionStatus,
    ChannelEvent,
    ChatKind,
)
from agentscope.app.channel._feishu._card_templates import (
    _build_approval_card,
)

_BOT_OPEN_ID = "ou-bot"
_BOT_MENTION = ("@_user_1", _BOT_OPEN_ID, "Bot")


def _channel(only_at_reply: bool = True) -> FeishuChannel:
    """A Feishu channel that never logs in."""
    return FeishuChannel(
        "feishu-1",
        FeishuChannel.Credentials(app_id="app-id", app_secret="secret"),
        FeishuChannel.Config(only_at_reply=only_at_reply),
    )


def _text_event(text: str, mentions: list[tuple[str, str, str]]) -> Any:
    """A lark ``P2ImMessageReceiveV1``-shaped group text message."""
    message = SimpleNamespace(
        message_type="text",
        content=json.dumps({"text": text}),
        chat_id="chat-1",
        chat_type="group",
        message_id="om-1",
        mentions=[
            SimpleNamespace(
                key=key,
                id=SimpleNamespace(open_id=open_id),
                name=name,
            )
            for key, open_id, name in mentions
        ],
    )
    return SimpleNamespace(
        event=SimpleNamespace(
            message=message,
            sender=SimpleNamespace(
                sender_id=SimpleNamespace(open_id="ou-1"),
            ),
        ),
        header=SimpleNamespace(tenant_key="tenant-1"),
    )


class FeishuResponseTest(IsolatedAsyncioTestCase):
    """Partial Feishu responses must not interrupt message delivery."""

    async def test_expired_token_on_inbound_file(self) -> None:
        """An attachment can be the first request after a long idle."""
        channel = _channel()
        channel._user_name_cache["ou-1"] = "Ada"
        channel._token = "old"
        event = _text_event("", [])
        message = event.event.message
        message.chat_type = "p2p"
        message.message_type = "file"
        message.content = json.dumps({"file_key": "fk", "file_name": "a.json"})
        calls = []
        payload = b'{"code":99991663}'

        def respond(request: httpx.Request) -> httpx.Response:
            calls.append(
                (request.method, request.headers.get("authorization")),
            )
            if request.method == "POST":
                return httpx.Response(
                    200,
                    json={"code": 0, "tenant_access_token": "new"},
                )
            if request.headers["authorization"] == "Bearer old":
                return httpx.Response(400, json={"code": 99991663})
            return httpx.Response(
                200,
                content=payload,
                headers={"content-type": "application/json"},
            )

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as channel._http:
            result = await channel._normalize(event)
        self.assertIsNotNone(result)
        self.assertEqual(result.content[0].name, "a.json")
        self.assertEqual(
            base64.b64decode(result.content[0].source.data),
            payload,
        )
        self.assertEqual(
            calls,
            [("GET", "Bearer old"), ("POST", None), ("GET", "Bearer new")],
        )

    async def test_resource_retry_is_limited_to_token_expiry(self) -> None:
        for code, refresh, gets, posts in [
            (99991663, 0, 2, 1),  # Still rejected after renewal
            (99991663, 10002, 1, 1),  # Renewal failed
            (99991672, 0, 1, 0),  # No permission
        ]:
            with self.subTest(code=code, refresh=refresh):
                channel = _channel()
                channel._token = "old"
                channel._http = AsyncMock()
                channel._http.get.return_value = httpx.Response(
                    400,
                    json={"code": code},
                )
                token_response: dict[str, Any] = {"code": refresh}
                if refresh == 0:
                    token_response["tenant_access_token"] = "new"
                channel._http.post.return_value = httpx.Response(
                    200,
                    json=token_response,
                )
                self.assertIsNone(
                    await channel._download_resource(
                        "om",
                        "key",
                        "image",
                        "image/png",
                        "photo",
                    ),
                )
                self.assertEqual(channel._http.get.await_count, gets)
                self.assertEqual(channel._http.post.await_count, posts)

    async def test_download_reuses_token_refreshed_in_flight(self) -> None:
        """A late rejection should not invalidate a newer cached token."""
        channel = _channel()
        channel._token = "old"
        calls = []

        def respond(request: httpx.Request) -> httpx.Response:
            calls.append(request.headers.get("authorization"))
            if len(calls) == 1:
                # Another request refreshed the token while this GET ran.
                channel._token = "new"
                return httpx.Response(400, json={"code": 99991663})
            return httpx.Response(200, content=b"photo")

        async with httpx.AsyncClient(
            transport=httpx.MockTransport(respond),
        ) as channel._http:
            block = await channel._download_resource(
                "om",
                "key",
                "image",
                "image/png",
                "photo",
            )
        self.assertIsNotNone(block)
        self.assertEqual(calls, ["Bearer old", "Bearer new"])

    async def test_ws_exit_skips_pending_bot_retry(self) -> None:
        """A thread that exits during sleep must go straight to backoff."""
        channel = _channel()
        backoffs = []

        async def tick(seconds: float) -> None:
            if seconds == 5.0:
                launch.return_value.is_alive.return_value = False
                channel.status.state = "retrying"
                channel.status.last_error = "WS disconnected"
            else:
                backoffs.append(
                    (seconds, channel.status.state, channel.status.last_error),
                )
                channel._stop.set()

        with (
            patch.object(channel, "_refresh_token"),
            patch.object(channel, "_refresh_bot_id") as refresh,
            patch.object(channel, "_launch_ws_thread") as launch,
            patch.object(asyncio, "sleep", side_effect=tick),
        ):
            await channel.start_listening(AsyncMock())

        self.assertEqual(backoffs, [(2.0, "retrying", "WS disconnected")])
        refresh.assert_awaited_once_with()

    async def test_bot_identity_recovers_on_live_connection(self) -> None:
        channel = _channel()
        group = _text_event("@_user_1 hello", [_BOT_MENTION])
        direct = _text_event("hello", [])
        direct.event.message.chat_type = "p2p"
        direct.event.message.chat_id = "private"
        channel._user_name_cache["ou-1"] = "Ada"
        channel._chat_name_cache["chat-1"] = "Team"
        emit = AsyncMock()

        elapsed = 0.0

        async def tick(seconds: float) -> None:
            nonlocal elapsed
            if elapsed == 0:
                await channel._on_message(group)
                await channel._on_message(direct)
            elif elapsed == 5:
                await channel._on_message(group)
            elif elapsed >= 70:
                # A known identity must survive the next retry interval.
                channel._stop.set()
            elapsed += seconds

        with (
            patch.object(channel, "_refresh_token"),
            patch.object(channel, "_launch_ws_thread") as launch,
            patch.object(
                channel,
                "_api",
                side_effect=[
                    {"code": 0, "bot": None},
                    {"code": 0, "bot": {"open_id": _BOT_OPEN_ID}},
                ],
            ) as api,
            patch.object(asyncio, "sleep", side_effect=tick),
        ):
            await channel.start_listening(emit)

        launch.assert_called_once_with()
        self.assertEqual(api.await_count, 2)
        self.assertEqual(
            [
                (event.chat_id, event.content[0].text)
                for (event,), _ in emit.await_args_list
            ],
            [("private", "hello"), ("chat-1", "hello")],
        )

    async def test_missing_names_allow_delivery_and_retry(self) -> None:
        channel = _channel()
        channel._bot_open_id = _BOT_OPEN_ID
        group = _text_event("@_user_1 hello", [_BOT_MENTION])
        emit = AsyncMock()
        channel._emit = emit
        with patch.object(
            channel,
            "_api",
            side_effect=[
                {"code": 0, "data": {"user": None}},
                {"code": 99991672, "data": None},
                {"code": 0, "data": {"user": {"name": "Ada"}}},
                {"code": 0, "data": {"name": "Team"}},
            ],
        ) as api:
            for _ in range(3):
                await channel._on_message(group)
        self.assertEqual(api.await_count, 4)
        self.assertEqual(
            [
                (event.channel_user_name, event.chat_name)
                for (event,), _ in emit.await_args_list
            ],
            [("", ""), ("Ada", "Team"), ("Ada", "Team")],
        )

    async def test_chat_kind_retries_until_known(self) -> None:
        channel = _channel()
        with patch.object(
            channel,
            "_api",
            side_effect=[
                {"code": 99991672, "data": None},
                {"code": 0, "data": {"chat_mode": []}},
                {"code": 0, "data": {"chat_mode": "group"}},
            ],
        ) as api:
            self.assertEqual(
                [await channel.chat_kind("chat-1") for _ in range(4)],
                [None, None, ChatKind.GROUP, ChatKind.GROUP],
            )
        self.assertEqual(api.await_count, 3)

    async def test_partial_pages_preserve_chats_and_members(self) -> None:
        channel = _channel()
        chat = {"chat_id": "chat-1", "name": "Team", "chat_type": "group"}
        member = {"member_id": "ou-1", "name": "Ada"}

        def first_page(item: dict) -> dict:
            return {
                "code": 0,
                "data": {
                    "items": [item, None],
                    "has_more": True,
                    "page_token": "next",
                },
            }

        for payload in (
            None,
            {"items": None},
            {"items": None, "has_more": True, "page_token": None},
        ):
            empty = {"code": 0, "data": payload}
            with self.subTest(payload=payload), patch.object(
                channel,
                "_api",
                side_effect=[
                    empty,
                    empty,
                    first_page(chat),
                    empty,
                    first_page(member),
                    empty,
                ],
            ):
                self.assertEqual(await channel.list_bot_chats(), [])
                self.assertEqual(
                    await channel.list_chat_members("chat-1"),
                    [],
                )
                self.assertEqual(await channel.list_bot_chats(), [chat])
                self.assertEqual(
                    await channel.list_chat_members("chat-1"),
                    [{"open_id": "ou-1", "name": "Ada"}],
                )

    async def test_partial_card_and_reaction_responses(self) -> None:
        channel = _channel()
        event = ChannelEvent(
            channel_id="feishu-1",
            channel_user_id="ou-1",
            chat_id="chat-1",
            channel_message_id="om-1",
        )
        with (
            patch.object(
                channel,
                "_api",
                return_value={"code": 0, "data": None},
            ),
            patch.object(channel, "_send") as send,
        ):
            self.assertIsNone(await channel.send_reaction(event, "OnIt"))
            ref = await channel._card_open(event)
            await channel._finish_card(event, ref, "hello")
        send.assert_awaited_once_with(
            "om-1",
            "chat-1",
            "text",
            '{"text": "hello"}',
        )


class FeishuMentionCleanupTest(IsolatedAsyncioTestCase):
    """Test mentions in inbound group text messages."""

    async def _assert_group_text(
        self,
        text: str,
        mentions: list[tuple[str, str, str]],
        expected: str,
        only_at_reply: bool = False,
    ) -> None:
        channel = _channel(only_at_reply)
        channel._bot_open_id = _BOT_OPEN_ID
        with patch.object(channel, "_api", AsyncMock(return_value={})):
            event = await channel._normalize(_text_event(text, mentions))

        self.assertIsNotNone(event)
        self.assertEqual(
            [(block.type, block.text) for block in event.content],
            [("text", expected)],
        )

    async def test_group_text_strips_bot_mention(self) -> None:
        """Strip the bot mention with either reply setting."""
        for only_at_reply in (False, True):
            with self.subTest(only_at_reply=only_at_reply):
                await self._assert_group_text(
                    "@_user_1 hello",
                    [_BOT_MENTION],
                    "hello",
                    only_at_reply=only_at_reply,
                )

    async def test_member_mention_alone_is_preserved(self) -> None:
        """Keep the addressee even when the mention is the entire message."""
        for name, expected in [("Alex", "@Alex"), ("", "@ou-member")]:
            with self.subTest(name=name):
                await self._assert_group_text(
                    "@_user_1",
                    [("@_user_1", "ou-member", name)],
                    expected,
                )

    async def test_numbered_mention_keys_match_in_full(self) -> None:
        """Resolve overlapping keys in a message addressed to the bot."""
        await self._assert_group_text(
            "@_user_1 send the report to @_user_10",
            [_BOT_MENTION, ("@_user_10", "ou-member", "Alex")],
            "send the report to @Alex",
            only_at_reply=True,
        )


def _callback() -> SimpleNamespace:
    return SimpleNamespace(
        event=SimpleNamespace(
            action=SimpleNamespace(
                value={
                    "type": "tool_guard_approval",
                    "chat_id": "chat-1",
                    "action": "approve",
                    "approval_id": "approval-1",
                },
            ),
            operator=SimpleNamespace(open_id="other-user"),
        ),
    )


def _body(response: Any) -> dict:
    if isinstance(response, dict):
        return response
    return {
        "toast": {
            "type": response.toast.type,
            "content": response.toast.content,
        },
        **({"card": response.card} if response.card is not None else {}),
    }


class FeishuApprovalTest(IsolatedAsyncioTestCase):
    """Feishu authorizes synchronously, then resumes in the background."""

    async def test_unauthorized_callback_returns_toast_without_card(
        self,
    ) -> None:
        channel = _channel()
        received: list[ChannelConfirmationResultEvent] = []

        async def emit(
            event: ChannelConfirmationResultEvent,
        ) -> ChannelDecisionStatus:
            received.append(event)
            return ChannelDecisionStatus.UNAUTHORIZED

        channel._emit = emit
        loop = asyncio.get_running_loop()

        response = await asyncio.to_thread(
            channel._on_card_action,
            _callback(),
            loop,
        )

        body = _body(response)
        self.assertNotIn("card", body)
        self.assertEqual(body["toast"]["type"], "warning")
        self.assertIn("requester", body["toast"]["content"])
        self.assertDictEqual(
            received[0].model_dump(),
            {
                "channel_id": "feishu-1",
                "chat_id": "chat-1",
                "channel_user_id": "other-user",
                "approved": True,
                "actor": "other-user",
                "approval_id": "approval-1",
            },
        )
        self.assertIsInstance(
            received[0],
            ChannelAuthConfirmationResultEvent,
        )

    async def test_authorized_callback_resumes_in_background(self) -> None:
        channel = _channel()
        received: list[ChannelConfirmationResultEvent] = []
        resumed = asyncio.Event()

        async def emit(
            event: ChannelConfirmationResultEvent,
        ) -> ChannelDecisionStatus:
            received.append(event)
            if isinstance(event, ChannelAuthConfirmationResultEvent):
                return ChannelDecisionStatus.AUTHORIZED
            resumed.set()
            return ChannelDecisionStatus.ACCEPTED

        channel._emit = emit
        response = await asyncio.to_thread(
            channel._on_card_action,
            _callback(),
            asyncio.get_running_loop(),
        )
        await asyncio.wait_for(resumed.wait(), timeout=1.0)

        self.assertIn("card", _body(response))
        self.assertEqual(len(received), 2)
        self.assertIsInstance(
            received[0],
            ChannelAuthConfirmationResultEvent,
        )
        self.assertNotIsInstance(
            received[1],
            ChannelAuthConfirmationResultEvent,
        )

    async def test_slow_resume_does_not_delay_callback(self) -> None:
        channel = _channel()
        resume_started = asyncio.Event()
        release_resume = asyncio.Event()

        async def emit(
            event: ChannelConfirmationResultEvent,
        ) -> ChannelDecisionStatus:
            if isinstance(event, ChannelAuthConfirmationResultEvent):
                return ChannelDecisionStatus.AUTHORIZED
            resume_started.set()
            await release_resume.wait()
            return ChannelDecisionStatus.ACCEPTED

        channel._emit = emit
        response = await asyncio.wait_for(
            asyncio.to_thread(
                channel._on_card_action,
                _callback(),
                asyncio.get_running_loop(),
            ),
            timeout=1.0,
        )

        self.assertIn("card", _body(response))
        await asyncio.wait_for(resume_started.wait(), timeout=1.0)
        release_resume.set()
        await asyncio.sleep(0)

    async def test_authorization_timeout_has_no_mutating_second_emit(
        self,
    ) -> None:
        channel = _channel()
        received: list[ChannelConfirmationResultEvent] = []
        release_authorization = asyncio.Event()
        authorization_finished = asyncio.Event()

        async def emit(
            event: ChannelConfirmationResultEvent,
        ) -> ChannelDecisionStatus:
            received.append(event)
            await release_authorization.wait()
            authorization_finished.set()
            return ChannelDecisionStatus.AUTHORIZED

        channel._emit = emit
        try:
            with patch(
                "agentscope.app.channel._feishu._channel."
                "_AUTHORIZATION_TIMEOUT_SECS",
                0.01,
            ):
                response = await asyncio.to_thread(
                    channel._on_card_action,
                    _callback(),
                    asyncio.get_running_loop(),
                )
        finally:
            # Keep authorization pending until the callback has timed out.
            release_authorization.set()
        await asyncio.wait_for(authorization_finished.wait(), timeout=1.0)

        body = _body(response)
        self.assertNotIn("card", body)
        self.assertIn("try again", body["toast"]["content"])
        self.assertEqual(len(received), 1)
        self.assertIsInstance(
            received[0],
            ChannelAuthConfirmationResultEvent,
        )

    async def test_card_buttons_round_trip_opaque_id(self) -> None:
        card = json.loads(
            _build_approval_card(
                "chat-1",
                "Bash",
                "{}",
                approval_id="approval-1",
            ),
        )

        buttons = card["elements"][2]["actions"]
        self.assertEqual(
            [button["value"]["approval_id"] for button in buttons],
            ["approval-1", "approval-1"],
        )
