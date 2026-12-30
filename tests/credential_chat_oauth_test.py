# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Verify browser login, encrypted grants and inference without billing."""

import asyncio
import base64
from collections.abc import AsyncIterator
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlencode, urlsplit

import httpx
from cryptography.fernet import Fernet
from fastapi import HTTPException

from agentscope.app import OpenAIOAuthConfig
from agentscope.app._service._oauth import OAuthService
from agentscope.credential import (
    CredentialFactory,
    HuggingFaceOAuthCredential,
    OpenAIOAuthCredential,
    OpenRouterOAuthCredential,
)
from agentscope.credential._openai_oauth import _auth, _storage
from agentscope.credential._openai_oauth._credential import (
    ChatOAuthCredential,
    OAuthModel,
)
from agentscope.exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from agentscope.exception._classification import _classify_error
from agentscope.message import UserMsg
from agentscope.model import OpenAIChatModel


def _callback(query: dict, redirect: str) -> str:
    return (
        query[redirect][0]
        + "?"
        + urlencode(
            {"state": query["state"][0], "code": "once"},
        )
    )


def _token(**changes: object) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "access_token": "test-token",
            "expires_in": 3600,
            "token_type": "Bearer",
            "scope": "openid profile inference-api",
            **changes,
        },
    )


class ChatOAuthTest(IsolatedAsyncioTestCase):
    """Use temporary encrypted profiles and the real OpenAI client."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()  # pylint: disable=consider-using-with
        self.root = Path(self.enterContext(directory))
        self.enterContext(
            patch.object(_storage, "user_config_path", return_value=self.root),
        )
        self.enterContext(
            patch.object(_storage, "_key", return_value=Fernet.generate_key()),
        )
        self.enterContext(
            patch.dict(
                os.environ,
                AGENTSCOPE_HF_CLIENT_ID="test-client",
                OPENAI_BASE_URL="https://unused.invalid",
                OPENAI_API_KEY="unused",
            ),
        )
        self.router = OpenRouterOAuthCredential()
        self.hf = HuggingFaceOAuthCredential()

    async def test_browser_and_inference(self) -> None:
        """Exercise a real loopback listener and the SDK stream parser."""
        opened = []

        def browser(url: str) -> bool:
            query = parse_qs(urlsplit(url).query)
            opened.append(query)
            with httpx.Client(trust_env=False) as client:
                client.get(_callback(query, "callback_url")).raise_for_status()
            return True

        with (
            patch.object(_auth.webbrowser, "open", side_effect=browser),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(200, json={"key": "router-key"}),
            ) as exchange,
        ):
            credential = await OpenRouterOAuthCredential.login()
        grant = exchange.call_args.kwargs["json"]
        digest = hashlib.sha256(grant["code_verifier"].encode()).digest()
        challenge = base64.urlsafe_b64encode(digest).decode().rstrip("=")
        self.assertEqual(opened[0]["code_challenge"], [challenge])
        self.assertNotIn("code_verifier", opened[0])
        exchange.assert_called_once_with(
            "https://openrouter.ai/api/v1/auth/keys",
            json={
                "code": "once",
                "code_verifier": grant["code_verifier"],
                "code_challenge_method": "S256",
            },
            timeout=15,
        )
        self.assertNotIn("router-key", credential.model_dump_json())
        for path in (self.root / "oauth").iterdir():
            self.assertNotIn(b"router-key", path.read_bytes())
        for other in (self.hf, OpenAIOAuthCredential()):
            self.assertFalse((await other.status())["signed_in"])
        self.assertIsNone(
            CredentialFactory.get_credential_class(credential.type),
        )
        self.assertEqual(
            await credential.status(),
            {
                "profile": "default",
                "signed_in": True,
                "plan_enabled": True,
                "can_refresh": False,
                "expires_at": None,
            },
        )
        await self._inference(credential)
        self.assertFalse(await credential.logout())
        with self.assertRaisesRegex(ValueError, "new OpenRouter profile"):
            credential.pending_login()
        with self.assertRaises(PermissionError):
            await credential.fetch_models()

    async def _inference(
        self,
        credential: OpenRouterOAuthCredential | HuggingFaceOAuthCredential,
    ) -> None:
        requests = []
        event = {
            "id": "completion",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "answer"},
                    "finish_reason": "stop",
                },
            ],
        }

        async def send(request: httpx.Request, **_: object) -> httpx.Response:
            requests.append(request)
            if request.method == "GET":
                return httpx.Response(
                    200,
                    request=request,
                    json={"data": [{"id": "org/model", "name": "Model"}]},
                )
            if len(requests) > 2:
                return httpx.Response(429, request=request, text="private")
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(event)}\n\ndata: [DONE]\n\n",
            )

        with self.assertRaises(ValueError):
            OpenAIChatModel(
                credential,
                "org/model",
                client_kwargs={"base_url": "https://unused.invalid"},
            )
        model = OpenAIChatModel(credential, "org/model")
        self.addAsyncCleanup(model.client.close)
        with patch.object(httpx.AsyncClient, "send", side_effect=send):
            self.assertEqual(
                await credential.fetch_models(),
                [OAuthModel("org/model", "Model", None)],
            )
            messages = [UserMsg("user", "hello")]
            stream = await model(messages)
            final = [part async for part in stream][-1]
            self.assertEqual(final.content[0].text, "answer")
            with self.assertRaises(ModelGenerationError) as caught:
                await model(messages)
            self.assertIsNone(caught.exception.__cause__)
            self.assertFalse(caught.exception.fallback_allowed)
            self.assertNotIn("private", str(caught.exception))
        self.assertEqual(model.client.api_key, "")
        if isinstance(credential, OpenRouterOAuthCredential):
            base = "https://openrouter.ai/api/v1"
            catalog = "/models/user"
            token = "Bearer router-key"
        else:
            base = "https://router.huggingface.co/v1"
            catalog = "/models"
            token = "Bearer test-token"
        self.assertEqual(
            [(str(r.url), r.headers["authorization"]) for r in requests],
            [
                (base + catalog, token),
                (base + "/chat/completions", token),
                (base + "/chat/completions", token),
            ],
        )

    async def test_huggingface(self) -> None:
        """Check user identity, refresh serialization and server revocation."""
        with patch.dict(os.environ, AGENTSCOPE_HF_CLIENT_ID=""):
            with self.assertRaises(ValueError):
                self.hf.pending_login()
        pending = self.hf.pending_login()
        manual = pending.manual()
        query = parse_qs(urlsplit(manual.url()).query)
        self.assertEqual(query["client_id"], ["test-client"])
        self.assertEqual(query["scope"], ["openid profile inference-api"])
        url = _callback(query, "redirect_uri")
        for invalid in (
            query["redirect_uri"][0] + "?error=access_denied",
            url + "&state=duplicate",
            url + "#fragment",
            url.replace("state=", "state=wrong"),
            url.replace("127.0.0.1", "localhost"),
        ):
            with self.assertRaises(ValueError):
                manual.parse(invalid)
        with (
            patch.object(
                httpx,
                "post",
                side_effect=[
                    _token(expires_in=10, refresh_token="renew"),
                    _token(refresh_token="next"),
                ],
            ) as post,
            patch.object(
                httpx,
                "get",
                return_value=httpx.Response(
                    200,
                    request=httpx.Request("GET", "https://huggingface.co"),
                    json={"sub": "original"},
                ),
            ),
        ):
            await pending.commit(manual.parse(url))
            self.assertTrue((await self.hf.status())["can_refresh"])
            first, second = await asyncio.gather(
                self.hf._access_token(),
                self.hf._access_token(),
            )
            self.assertEqual((first, second), ("test-token", "test-token"))
            await self._inference(self.hf)
            self.assertEqual(post.call_count, 2)
            post.assert_called_with(
                "https://huggingface.co/oauth/token",
                data={
                    "client_id": "test-client",
                    "grant_type": "refresh_token",
                    "refresh_token": "renew",
                },
                timeout=15,
            )
        with patch.object(
            httpx,
            "post",
            return_value=httpx.Response(200),
        ) as revoke:
            self.assertTrue(await self.hf.logout())
            self.assertEqual(
                [c.kwargs["data"]["token"] for c in revoke.call_args_list],
                ["next"],
            )
        self.assertFalse((await self.hf.status())["signed_in"])

    async def test_logout_without_refresh_token(self) -> None:
        """Revoke the access token if no refresh token was issued."""
        await self._login_hf()
        with patch.object(
            httpx,
            "post",
            return_value=httpx.Response(200),
        ) as revoke:
            self.assertTrue(await self.hf.logout())
        revoke.assert_called_once_with(
            "https://huggingface.co/oauth/revoke",
            data={
                "client_id": "test-client",
                "token": "test-token",
                "token_type_hint": "access_token",
            },
            timeout=10,
        )

    async def _login_hf(self, **changes: object) -> None:
        """Issue a short-lived grant for refresh and catalog checks."""
        with (
            patch.object(httpx, "post", return_value=_token(**changes)),
            patch.object(
                httpx,
                "get",
                return_value=httpx.Response(
                    200,
                    request=httpx.Request("GET", "https://huggingface.co"),
                    json={"sub": "original"},
                ),
            ),
        ):
            await self.hf.pending_login().commit(({},))

    async def test_refresh_failure_modes(self) -> None:
        """Only retry explicit transient failures or unsent requests."""
        for error in (
            httpx.Response(503),
            httpx.Response(429),
            httpx.ConnectTimeout("offline"),
        ):
            await self._login_hf(expires_in=10, refresh_token="first")
            with patch.object(
                httpx,
                "post",
                side_effect=[error, _token(access_token="fresh")],
            ) as post:
                with self.assertRaises((RuntimeError, httpx.ConnectTimeout)):
                    await self.hf._access_token()
                self.assertTrue((await self.hf.status())["can_refresh"])
                self.assertEqual(await self.hf._access_token(), "fresh")
                self.assertEqual(post.call_count, 2)

        for error in (
            httpx.Response(400, json={"error": "invalid_grant"}),
            httpx.ReadTimeout("unknown"),
        ):
            await self._login_hf(expires_in=10, refresh_token="first")
            with patch.object(httpx, "post", side_effect=[error]) as post:
                with self.assertRaises((PermissionError, httpx.ReadTimeout)):
                    await self.hf._access_token()
                self.assertFalse((await self.hf.status())["signed_in"])
                with self.assertRaises(PermissionError):
                    await self.hf._access_token()
                post.assert_called_once()

    async def test_refresh_errors(self) -> None:
        """Report the same refresh problem before and after discovery."""
        service = OAuthService(
            OpenAIOAuthConfig("local_browser", None, "http://localhost"),
            None,
        )
        model = OpenAIChatModel(self.hf, "org/chat")
        self.addAsyncCleanup(model.client.close)
        invalid = httpx.Response(400, json={"error": "invalid_grant"})
        for error, code, kind, connected in (
            (invalid, "login_required", "authentication", False),
            (
                httpx.ReadTimeout("uncertain"),
                "login_required",
                "authentication",
                False,
            ),
            (httpx.Response(429), "provider_rate_limited", "rate_limit", True),
            (httpx.Response(503), "catalog_unavailable", "upstream", True),
        ):
            with self.subTest(kind=kind, error=error):
                await self._login_hf(expires_in=5, refresh_token="old")
                with (
                    patch.object(httpx, "post", side_effect=[error]),
                    self.assertRaises(HTTPException) as result,
                ):
                    await service.catalog("user", self.hf, login_status=409)
                self.assertEqual(
                    (
                        result.exception.detail["code"],
                        (await self.hf.status())["signed_in"],
                    ),
                    (code, connected),
                )
                await self._login_hf(expires_in=5, refresh_token="old")
                with (
                    patch.object(httpx, "post", side_effect=[error]),
                    patch.object(httpx.AsyncClient, "send") as send,
                    self.assertRaises(ModelGenerationError) as failed,
                ):
                    await model([UserMsg("user", "hi")])
                send.assert_not_awaited()
                self.assertEqual(
                    (
                        _classify_error(failed.exception).type,
                        (await self.hf.status())["signed_in"],
                    ),
                    (kind, connected),
                )

    async def test_catalog_tools(self) -> None:
        """Keep unknown capabilities and mixed live routes selectable."""
        desktop = OAuthService(
            OpenAIOAuthConfig("local_browser", None, "http://localhost"),
            None,
        )
        with patch.object(
            httpx,
            "post",
            return_value=httpx.Response(200, json={"key": "k"}),
        ):
            await self.router.pending_login().commit(({},))
        await self._login_hf()
        yes = {"status": "live", "supports_tools": True}
        no = {"status": "live", "supports_tools": False}
        down = {"status": "error", "supports_tools": True}
        cases: tuple[tuple[ChatOAuthCredential, dict, dict], ...] = (
            (
                self.router,
                {"supported_parameters": ["temperature"]},
                {"supported_parameters": ["temperature", "tools"]},
            ),
            (self.hf, {"providers": [no, down]}, {"providers": [no, yes]}),
        )
        for credential, plain, capable in cases:
            rows = [
                {"id": "plain", **plain},
                {"id": "tools", **capable},
                {"id": "unknown"},
            ]
            with patch.object(
                httpx.AsyncClient,
                "get",
                return_value=httpx.Response(200, json={"data": rows}),
            ):
                models = await desktop.catalog(
                    "user",
                    credential,
                    login_status=409,
                )
                self.assertEqual(
                    [m.name for m in models],
                    ["tools", "unknown"],
                )
                self.assertEqual(
                    [m.name for m in await credential.fetch_models()],
                    ["plain", "tools", "unknown"],
                )

    async def test_hf_model_context(self) -> None:
        """Use a safe window across live endpoints for the same model."""
        await self._login_hf()
        providers = [
            {"status": "error", "context_length": 1024},
            {"status": "live", "context_length": 65536},
            {"status": "live", "context_length": 32768},
            {"status": "live", "context_length": None},
        ]
        items = [
            {"id": "org/chat", "providers": providers},
            {"id": "org/unknown", "context_length": -1},
        ]
        with patch.object(
            httpx.AsyncClient,
            "get",
            return_value=httpx.Response(200, json={"data": items}),
        ):
            models = await self.hf.fetch_models()
        self.assertEqual(
            [(item.name, item.context_size) for item in models],
            [("org/chat", 32768), ("org/unknown", None)],
        )

    async def _login_router(self) -> None:
        """Authorize a temporary OpenRouter grant."""
        with patch.object(
            httpx,
            "post",
            return_value=httpx.Response(200, json={"key": "test"}),
        ):
            await self.router.pending_login().commit(({},))

    def _chat_response(self, body: dict, stream: bool) -> httpx.Response:
        """Return a completion or a final event following partial output."""
        request = httpx.Request("POST", self.router.base_url)
        if not stream:
            return httpx.Response(200, request=request, json=body)
        first = {"index": 0, "delta": {"content": "answer"}}
        start = {"id": "reply", "choices": [first]}
        return httpx.Response(
            200,
            request=request,
            headers={"content-type": "text/event-stream"},
            content=(
                f"data: {json.dumps(start)}\n\n"
                f"data: {json.dumps(body)}\n\n"
            ),
        )

    async def test_completion_errors(self) -> None:
        """Reject errors inside a successful HTTP completion without replay."""
        await self._login_router()
        model = OpenAIChatModel(self.router, "org/chat", stream=False)
        self.addAsyncCleanup(model.client.close)
        choice = {"index": 0, "finish_reason": "error", "message": {}}
        error = {"code": 402, "message": "provider detail"}
        cases: list[tuple[dict, int | None, int | None]] = [
            ({"choices": [choice], "error": error}, 402, None),
            ({"choices": [{**choice, "error": error}]}, 402, None),
            ({"choices": [choice]}, None, None),
            ({"error": {"code": "provider detail"}}, None, None),
            ({"error": {"code": "401"}}, 401, 200),
            ({"error": {"code": 401}}, 401, 401),
        ]
        for body, code, check in cases:
            with (
                self.subTest(body=body, check=check),
                patch.object(
                    httpx.AsyncClient,
                    "send",
                    return_value=self._chat_response(body, False),
                ) as post,
                patch.object(
                    httpx.AsyncClient,
                    "get",
                    return_value=httpx.Response(check or 200),
                ) as probe,
            ):
                with self.assertRaises(ModelGenerationError) as caught:
                    await model([UserMsg("user", "hello")])
                post.assert_awaited_once()
                self.assertEqual(probe.await_count, int(check is not None))
                failure = caught.exception
                self.assertEqual(
                    (
                        failure.provider,
                        failure.reason,
                        failure.status_code,
                        failure.fallback_allowed,
                        failure.partial_output,
                        (await self.router.status())["signed_in"],
                    ),
                    (
                        "openrouter",
                        f"http_{code}" if code else "request_failed",
                        code,
                        False,
                        False,
                        check != 401,
                    ),
                )
                self.assertNotIn(
                    "provider detail",
                    "".join(traceback.format_exception(failure)),
                )

    async def test_content_blocks(self) -> None:
        """Keep the opt-in block contract without logging refusal text."""
        await self._login_router()
        for stream in (True, False):
            model = OpenAIChatModel(
                self.router,
                "org/chat",
                stream=stream,
                raise_on_content_filter=True,
                raise_on_refusal=True,
            )
            self.addAsyncCleanup(model.client.close)
            field = "delta" if stream else "message"
            refusal = {"refusal": "provider detail"}
            for code, reason, content, status in (
                ("content_filter", "content_filter", {}, None),
                ("refusal", "stop", refusal, None),
                ("content_filter", "content_filter", {}, 403),
                ("refusal", "stop", refusal, 403),
            ):
                choice: dict = {
                    "index": 0,
                    "finish_reason": reason,
                    field: content,
                }
                if status:
                    choice["error"] = {"code": status}
                body = {"id": "reply", "choices": [choice]}
                with (
                    self.subTest(stream=stream, code=code, status=status),
                    patch.object(
                        httpx.AsyncClient,
                        "send",
                        return_value=self._chat_response(body, stream),
                    ),
                ):
                    with self.assertRaises(ContentBlockedError) as caught:
                        result = await model([UserMsg("user", "hello")])
                        if stream:
                            async for _ in result:
                                pass
                    error = caught.exception
                    self.assertEqual(
                        (
                            error.provider,
                            error.phase,
                            error.original_code,
                            error.request_id,
                            error.partial_output,
                            error.requires_review,
                            error.allow_agent_recovery,
                        ),
                        (
                            "openrouter",
                            ContentBlockedPhase.OUTPUT,
                            code,
                            "reply",
                            stream,
                            False,
                            False,
                        ),
                    )
                    self.assertNotIn(
                        "provider detail",
                        "".join(traceback.format_exception(error)),
                    )

    async def test_filter_code(self) -> None:
        """Only an explicit filter code opts into input block handling."""
        await self._login_router()
        for stream in (True, False):
            for enabled, code in (
                (True, "content_filter"),
                (False, "content_filter"),
                (True, 403),
            ):
                model = OpenAIChatModel(
                    self.router,
                    "org/chat",
                    stream=stream,
                    raise_on_content_filter=enabled,
                )
                self.addAsyncCleanup(model.client.close)
                body = {"error": {"code": code, "message": "provider detail"}}
                blocked = enabled and code == "content_filter"
                expected = (
                    ContentBlockedError if blocked else ModelGenerationError
                )
                with (
                    self.subTest(stream=stream, enabled=enabled, code=code),
                    patch.object(
                        httpx.AsyncClient,
                        "send",
                        return_value=self._chat_response(body, stream),
                    ),
                ):
                    with self.assertRaises(expected) as caught:
                        result = await model([UserMsg("user", "hello")])
                        if stream:
                            async for _ in result:
                                pass
                    error = caught.exception
                    if isinstance(error, ContentBlockedError):
                        self.assertEqual(
                            (
                                error.phase,
                                error.original_code,
                                error.can_recover,
                            ),
                            (ContentBlockedPhase.INPUT, code, False),
                        )
                    else:
                        self.assertEqual(
                            error.reason,
                            "http_403" if code == 403 else "request_failed",
                        )
                    self.assertNotIn(
                        "provider detail",
                        "".join(traceback.format_exception(error)),
                    )

    async def test_stream_errors(self) -> None:
        """Classify errors inside a successful HTTP stream without replay."""
        await self._check_stream_errors(nested=False)

    async def test_stream_choice_errors(self) -> None:
        """Apply the same classification to errors on choice zero."""
        await self._check_stream_errors(nested=True)

    async def _check_stream_errors(self, nested: bool) -> None:
        await self._login_router()
        model = OpenAIChatModel(self.router, "org/chat")
        self.addAsyncCleanup(model.client.close)

        final = {"delta": {}, "index": 0, "finish_reason": "error"}
        for code, expected, check in (
            (402, "invalid_request", None),
            (429, "rate_limit", None),
            (502, "upstream", None),
            (401, "authentication", httpx.Response(200)),
            (401, "authentication", httpx.Response(503)),
            (401, "authentication", httpx.ReadTimeout("unknown")),
            (401, "authentication", httpx.Response(401)),
        ):
            detail = {"code": code, "message": "provider detail"}
            body: dict = {"id": "reply", "choices": [final]}
            if nested:
                body["choices"] = [{**final, "error": detail}]
            else:
                body["error"] = detail
            with (
                patch.object(
                    httpx.AsyncClient,
                    "send",
                    return_value=self._chat_response(body, True),
                ) as post,
                patch.object(
                    httpx.AsyncClient,
                    "get",
                    side_effect=[check],
                ) as probe,
            ):
                stream = await model([UserMsg("user", "hello")])
                with self.assertRaises(ModelGenerationError) as caught:
                    async for _ in stream:
                        pass
                post.assert_awaited_once()
            if check is None:
                probe.assert_not_awaited()
            else:
                probe.assert_awaited_once_with(
                    "https://openrouter.ai/api/v1/key",
                    headers={"Authorization": "Bearer test"},
                )
            self.assertEqual(
                (await self.router.status())["signed_in"],
                getattr(check, "status_code", None) != 401,
            )
            error = caught.exception
            self.assertEqual(
                (
                    error.reason,
                    _classify_error(error).type,
                    error.partial_output,
                    error.fallback_allowed,
                ),
                (f"http_{code}", expected, True, False),
            )
            self.assertNotIn("provider detail", str(error))
            self.assertNotIn(
                "provider detail",
                "".join(traceback.format_exception(error)),
            )

    async def test_close_unread_chat_stream(self) -> None:
        """Closing an unread OAuth stream releases its HTTP response."""
        await self._login_hf()
        model = OpenAIChatModel(self.hf, "org/chat")
        self.addAsyncCleanup(model.client.close)

        async def body() -> AsyncIterator[bytes]:
            yield b"data: [DONE]\n\n"

        response = httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body(),
        )
        self.addAsyncCleanup(response.aclose)

        async def send(request: httpx.Request, **_: object) -> httpx.Response:
            response.request = request
            return response

        with patch.object(httpx.AsyncClient, "send", side_effect=send):
            stream = await model([UserMsg("user", "hi")])
            self.assertFalse(response.is_closed)
            await stream.aclose()
            self.assertTrue(response.is_closed)

    async def test_stream_rejection_after_rotation(self) -> None:
        """An old stream can only invalidate its own bearer token."""
        await self._login_hf(access_token="initial")
        model = OpenAIChatModel(self.hf, "org/chat")
        self.addAsyncCleanup(model.client.close)
        failure = {"error": {"code": "401", "message": "denied"}}

        async def send(request: httpx.Request, **_: object) -> httpx.Response:
            return httpx.Response(
                200,
                request=request,
                headers={"content-type": "text/event-stream"},
                content=f"data: {json.dumps(failure)}\n\n",
            )

        with (
            patch.object(httpx.AsyncClient, "send", side_effect=send),
            patch.object(
                httpx.AsyncClient,
                "get",
                return_value=httpx.Response(401),
            ) as probe,
        ):
            stream = await model([UserMsg("user", "hello")])
            await self._login_hf(access_token="newer")
            with self.assertRaises(ModelGenerationError) as caught:
                async for _ in stream:
                    pass
        self.assertEqual(caught.exception.reason, "http_401")
        probe.assert_awaited_once_with(
            "https://huggingface.co/oauth/userinfo",
            headers={"Authorization": "Bearer initial"},
        )
        self.assertEqual(await self.hf._access_token(), "newer")

    async def test_inference_unauthorized(self) -> None:
        """Invalidate only the grant actually rejected during inference."""
        await self._login_hf()
        model = OpenAIChatModel(self.hf, "org/chat")
        self.addAsyncCleanup(model.client.close)

        async def reject(
            request: httpx.Request,
            **_: object,
        ) -> httpx.Response:
            # SDK exceptions may carry a sanitized copy of the request.
            request.headers.pop("authorization")
            return httpx.Response(code, request=request, json={"error": "no"})

        with patch.object(httpx.AsyncClient, "send", side_effect=reject):
            for code in (402, 403, 429, 401):
                with self.assertRaises(ModelGenerationError) as failure:
                    await model([UserMsg("user", "test")])
                self.assertEqual(failure.exception.reason, f"http_{code}")
                if code == 402:
                    self.assertEqual(
                        _classify_error(failure.exception).model_dump(
                            mode="json",
                        ),
                        {
                            "type": "invalid_request",
                            "message": (
                                "HTTP 402 — Payment required. Check your "
                                "provider's billing settings and balance."
                            ),
                        },
                    )
                self.assertEqual(
                    (await self.hf.status())["signed_in"],
                    code != 401,
                )
        await self._login_hf(access_token="replacement")

        async def stale(*_: object, **__: object) -> httpx.Response:
            await self._login_hf(access_token="newer")
            return httpx.Response(401)

        with patch.object(httpx.AsyncClient, "get", side_effect=stale):
            with self.assertRaises(PermissionError):
                await self.hf.fetch_models()
        self.assertEqual(await self.hf._access_token(), "newer")

    async def test_huggingface_reconnect(self) -> None:
        """Never replace the grant of another subject on reconnect."""
        request = httpx.Request("GET", "https://huggingface.co/oauth/userinfo")
        with (
            patch.object(
                httpx,
                "post",
                side_effect=[_token(), _token(access_token="other-token")],
            ),
            patch.object(
                httpx,
                "get",
                side_effect=[
                    httpx.Response(200, request=request, json={"sub": user})
                    for user in ("original", "other")
                ],
            ),
        ):
            await self.hf.pending_login().commit(({},))
            with self.assertRaises(PermissionError):
                await self.hf.pending_login().commit(({},))
        self.assertEqual(await self.hf._access_token(), "test-token")
        with patch.object(httpx, "post", side_effect=httpx.ConnectError("x")):
            self.assertFalse(await self.hf.logout())
            self.assertFalse(await self.hf.logout())
        self.assertFalse((await self.hf.status())["signed_in"])

    async def test_stale_attempt_and_scope(self) -> None:
        """Logout invalidates pending exchanges. Missing scope fails closed."""
        pending = self.router.pending_login()
        self.assertTrue(await self.router.logout())
        with patch.object(httpx, "post") as post:
            with self.assertRaises(RuntimeError):
                await pending.commit(({},))
            post.assert_not_called()
        pending = self.hf.pending_login()
        with patch.object(httpx, "post", return_value=_token(scope="openid")):
            with self.assertRaises(PermissionError):
                await pending.commit(({},))
        self.assertFalse((await self.hf.status())["signed_in"])
