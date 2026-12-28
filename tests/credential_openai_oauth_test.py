# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Isolated OAuth tests with a real loopback listener and encrypted files."""
import asyncio
import base64
import hashlib
import multiprocessing
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from typing import Any
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from cryptography.fernet import Fernet
from cryptography.hazmat.primitives.asymmetric import rsa
import httpx
import jwt

from agentscope.credential import CredentialFactory, OpenAIOAuthCredential
from agentscope.credential._openai_oauth import _auth, _session, _storage
from agentscope.model import OpenAIResponseModel


def _token(**extra: Any) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "access_token": "secret-access",
            "id_token": "identity",
            "refresh_token": "secret-refresh",
            "expires_in": 3600,
            "token_type": "Bearer",
            "scope": _auth.DIRECT,
            **extra,
        },
    )


def _worker(directory: Path, key: bytes, count: Any, ready: Any) -> None:
    """Independently load and refresh a shared profile in a child process."""

    def rotate(*_args: Any, **_kwargs: Any) -> httpx.Response:
        with count.get_lock():
            count.value += 1
        time.sleep(0.1)
        return _token(access_token="renewed")

    with (
        patch.object(_storage, "user_config_path", return_value=directory),
        patch.object(_storage, "_key", return_value=key),
        patch.object(httpx, "post", side_effect=rotate),
    ):
        ready.wait(timeout=30)
        if _session.access_token("work") != "renewed":
            raise AssertionError("Refresh was not visible across processes.")


class OAuthStorageTest(TestCase):
    """Use only temporary files and simulated keyring backends."""

    def test_replace_failure(self) -> None:
        """Bound retries, preserve the old snapshot and remove the temp."""
        for code, attempts in ((5, 5), (32, 5), (87, 1), (None, 1)):
            with self.subTest(code=code), TemporaryDirectory() as directory:
                path = Path(directory) / "profile"
                _storage._replace(path, b"old")
                error = PermissionError("cannot replace")
                if code is not None:
                    error.winerror = code
                with (
                    patch.object(os, "replace", side_effect=error) as replace,
                    self.assertRaises(PermissionError) as caught,
                ):
                    _storage._replace(path, b"new")
                self.assertIs(caught.exception, error)
                self.assertEqual(
                    (
                        replace.call_count,
                        path.read_bytes(),
                        list(path.parent.iterdir()),
                    ),
                    (attempts, b"old", [path]),
                )

    def test_windows_profile_checks(self) -> None:
        """Check the profile only while holding its Windows file lock."""
        private = _storage._private
        checks = []

        def inspect_path(path: Path) -> None:
            if path == store._path:
                checks.append(store._lock.is_locked)
            private(path)

        with (
            TemporaryDirectory() as directory,
            patch.object(
                _storage,
                "user_config_path",
                return_value=Path(directory),
            ),
            patch.object(
                _storage,
                "_key",
                return_value=Fernet.generate_key(),
            ),
            patch.object(_storage, "sys", platform="win32"),
        ):
            store = _storage.storage("work", create=True)
            with store.locked() as record:
                store.save(record)
            with patch.object(_storage, "_private", inspect_path):
                self.assertIs(_storage.storage("work"), store)
                self.assertEqual(store.read(), record)
        self.assertTrue(checks)
        self.assertTrue(all(checks), checks)

    @skipUnless(os.name == "posix", "POSIX file permissions")
    def test_explicit_file_backend(self) -> None:
        """Reject unsafe key permissions and symbolic links."""
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, AGENTSCOPE_OPENAI_OAUTH_STORAGE="file"),
            patch.object(sys, "platform", "linux"),
        ):
            root = Path(directory)
            key = _storage._key(root, "host", create=True)
            self.assertEqual(_storage._key(root, "host"), key)
            path = root / "key"
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            path.chmod(0o644)
            with self.assertRaises(PermissionError):
                _storage._key(root, "host")
            path.rename(root / "original")
            path.symlink_to(root / "original")
            with self.assertRaises(PermissionError):
                _storage._key(root, "host")

    def test_missing_secure_backend(self) -> None:
        """Never choose plaintext storage automatically."""
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, AGENTSCOPE_OPENAI_OAUTH_STORAGE=""),
            patch.object(_storage.keyring, "get_keyring", return_value=None),
            self.assertRaisesRegex(RuntimeError, "keyring"),
        ):
            _storage._key(Path(directory), "host")


# pylint: disable-next=too-many-public-methods
class OAuthCredentialTest(IsolatedAsyncioTestCase):
    """Keep all credentials outside real user configuration."""

    def setUp(self) -> None:
        directory = TemporaryDirectory()  # pylint: disable=consider-using-with
        self.root = Path(self.enterContext(directory))
        self.key = Fernet.generate_key()
        self.enterContext(
            patch.object(_storage, "user_config_path", return_value=self.root),
        )
        self.enterContext(
            patch.object(_storage, "_key", return_value=self.key),
        )
        self.credential = OpenAIOAuthCredential(profile="work")
        self.store = _storage.storage("work", create=True)

    def seed(self, **kwargs: Any) -> None:
        """Install one local registration without launching a browser."""
        with (
            patch.object(_session, "verify", return_value="user"),
            patch.object(httpx, "post", return_value=_token(**kwargs)),
        ):
            _session._complete(self.store, None, "issued", "nonce", {})

    async def test_login(self) -> None:
        """Verify actual loopback, state, PKCE and saved registration."""
        opened = []

        def browser(url: str) -> bool:
            query = parse_qs(urlsplit(url).query)
            opened.append(query)
            redirect = query["redirect_uri"][0]
            self.assertEqual(urlsplit(redirect).hostname, "127.0.0.1")
            params = {"code": "code", "state": "wrong"}
            with httpx.Client(trust_env=False) as client:
                bad = client.get(redirect, params=params)
                self.assertEqual(bad.status_code, 400)
                params["state"] = query["state"][0]
                if len(opened) == 1:
                    params["client_id"] = "issued"
                client.get(redirect, params=params).raise_for_status()
            return True

        with (
            patch.object(_auth.webbrowser, "open", side_effect=browser),
            patch.object(_session, "verify", return_value="user") as verify,
            patch.object(httpx, "post", return_value=_token()) as exchange,
        ):
            for client in ("dynamic_agent_client", "issued"):
                result = await OpenAIOAuthCredential.login("work")
                query = opened[-1]
                form = exchange.call_args.kwargs["data"]
                digest = hashlib.sha256(form["code_verifier"].encode())
                challenge = base64.urlsafe_b64encode(digest.digest())
                self.assertEqual(
                    (
                        query["client_id"],
                        query.get("agent_name_hint"),
                        query["code_challenge"],
                        query["code_challenge_method"],
                        form["client_id"],
                        form["redirect_uri"],
                        form["resource"],
                    ),
                    (
                        [client],
                        ["AgentScope"] if len(opened) == 1 else None,
                        [challenge.decode().rstrip("=")],
                        ["S256"],
                        "issued",
                        query["redirect_uri"][0],
                        _auth.RESOURCE,
                    ),
                )
                verify.assert_called_with(
                    "identity",
                    "issued",
                    query["nonce"][0],
                )
                self.assertEqual(await result._access_token(), "secret-access")
        self.assertEqual(
            opened[0]["ext_agent_host_id"],
            opened[1]["ext_agent_host_id"],
        )
        self.assertNotEqual(opened[0]["nonce"], opened[1]["nonce"])
        self.assertNotIn(b"secret-access", self.store._path.read_bytes())

    async def test_reject_callback(self) -> None:
        """Rejected consent never exchanges a code or replaces a session."""
        self.seed()
        before = self.store.read()

        def browser(url: str) -> bool:
            query = parse_qs(urlsplit(url).query)
            response = httpx.get(
                query["redirect_uri"][0],
                params={"state": query["state"][0], "error": "access_denied"},
                trust_env=False,
            )
            self.assertEqual(response.status_code, 400)
            return True

        with (
            patch.object(_auth.webbrowser, "open", side_effect=browser),
            patch.object(httpx, "post") as post,
            self.assertRaises(PermissionError),
        ):
            await OpenAIOAuthCredential.login("work")
        post.assert_not_called()
        self.assertEqual(self.store.read(), before)

    def test_identity(self) -> None:
        """Verify signed token identity with local, ephemeral signing keys."""
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        claims = {
            "iss": _auth.ISSUER,
            "aud": "issued",
            "exp": int(time.time()) + 60,
            "sub": "user",
            "nonce": "nonce",
        }
        with (
            patch.object(
                _auth,
                "discover",
                return_value="https://example.org",
            ),
            patch.object(jwt, "PyJWKClient") as jwks,
        ):
            signing = jwks.return_value.get_signing_key_from_jwt
            signing.return_value.key = key.public_key()
            token = jwt.encode(claims, key, algorithm="RS256")
            self.assertEqual(_auth.verify(token, "issued", "nonce"), "user")
            with self.assertRaises(ValueError):
                _auth.verify(token, "issued", "other")
            with self.assertRaises(jwt.InvalidAudienceError):
                _auth.verify(token, "other", "nonce")
            array_token = jwt.encode(
                {**claims, "aud": ["issued"]},
                key,
                algorithm="RS256",
            )
            self.assertEqual(
                _auth.verify(array_token, "issued", "nonce"),
                "user",
            )
            changes: list[dict] = [
                {"iss": "untrusted"},
                {"exp": 1},
                {"aud": ["other"]},
                {"aud": ["issued", "other"]},
                {"azp": "other"},
            ]
            for change in changes:
                invalid = jwt.encode(
                    {**claims, **change},
                    key,
                    algorithm="RS256",
                )
                with self.assertRaises(jwt.InvalidTokenError):
                    _auth.verify(invalid, "issued", "nonce")

    async def test_isolation(self) -> None:
        """Validate the SDK-only public reference and identity-only mode."""
        self.seed(scope="openid")
        credential = self.credential
        self.assertEqual(
            credential.model_dump(),
            {
                "name": "",
                "id": credential.id,
                "profile": "work",
                "type": "openai_oauth_credential",
            },
        )
        self.assertIsNone(
            CredentialFactory.get_credential_class(credential.type),
        )
        self.assertEqual(
            credential.get_chat_model_classes(),
            [OpenAIResponseModel],
        )
        self.assertEqual(credential.get_realtime_model_classes(), [])
        self.assertEqual(credential.list_models(), [])
        self.assertFalse((await credential.status())["plan_enabled"])
        with self.assertRaises(PermissionError):
            await credential.fetch_models()
        with self.assertRaises(PermissionError):
            await OpenAIOAuthCredential()._access_token()
        with self.assertRaises(ValueError):
            OpenAIOAuthCredential(profile="../work")

    async def test_refresh(self) -> None:
        """Concurrent SDK requests consume a rotating token exactly once."""
        self.seed(expires_in=5)
        credential = self.credential
        response = _token(access_token="new", refresh_token="next")
        with patch.object(httpx, "post", return_value=response) as post:
            tokens = await asyncio.gather(
                *(credential._access_token() for _ in range(8)),
                return_exceptions=True,
            )
        for token in tokens:
            if isinstance(token, BaseException):
                raise token
        self.assertEqual(tokens, ["new"] * 8)
        post.assert_called_once_with(
            _auth.ISSUER + "/api/accounts/oauth/token",
            data={
                "grant_type": "refresh_token",
                "refresh_token": "secret-refresh",
                "client_id": "issued",
                "resource": _auth.RESOURCE,
            },
            timeout=15,
        )
        self.assertEqual(
            self.store.read()["tokens"]["refresh"],
            "next",
        )

    async def test_status_during_refresh(self) -> None:
        """A catalog refresh must not report a temporary sign-out."""
        self.seed(expires_in=5)
        started = Event()
        release = Event()

        def rotate(*_: object, **__: object) -> httpx.Response:
            started.set()
            if not release.wait(5):
                raise TimeoutError
            return _token(refresh_token="rotated")

        with (
            patch.object(httpx, "post", side_effect=rotate) as exchange,
            patch.object(
                httpx.AsyncClient,
                "get",
                return_value=httpx.Response(200, json={"models": []}),
            ),
        ):
            catalog = asyncio.create_task(self.credential.fetch_models())
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, 3))
                status = asyncio.create_task(self.credential.status())
                done, _ = await asyncio.wait([status], timeout=0.1)
            finally:
                release.set()
            self.assertEqual(await catalog, [])
            info = await status
            self.assertFalse(done)
            self.assertEqual(info, await self.credential.status())
            self.assertTrue(info["plan_enabled"])
            exchange.assert_called_once()

    def test_refresh_retries_only_replace(self) -> None:
        """Retry publication of both snapshots without rotating twice."""
        self.seed(expires_in=5)
        replace = os.replace
        attempted = []

        def publish(tmp: Path, path: Path) -> None:
            attempted.append(tmp)
            if len(attempted) in (1, 3):
                error = PermissionError("busy")
                error.winerror = 5 if len(attempted) == 1 else 32
                raise error
            replace(tmp, path)

        response = _token(access_token="new", refresh_token="next")
        with (
            patch.object(os, "replace", publish),
            patch.object(httpx, "post", return_value=response) as post,
        ):
            self.assertEqual(_session.access_token("work"), "new")
        post.assert_called_once()
        self.assertEqual(len(attempted), 4)
        self.assertEqual(attempted[::2], attempted[1::2])
        self.assertEqual(self.store.read()["tokens"]["refresh"], "next")

    def test_cross_process_refresh(self) -> None:
        """Two fresh interpreters must not reuse the same refresh token."""
        self.seed(expires_in=5)
        context = multiprocessing.get_context("spawn")
        count = context.Value("i", 0)
        ready = context.Barrier(2)
        workers = [
            context.Process(
                target=_worker,
                args=(self.root, self.key, count, ready),
            )
            for _ in range(2)
        ]
        for worker in workers:
            worker.start()
        for worker in workers:
            worker.join(timeout=45)
            if worker.is_alive():
                worker.terminate()
                worker.join()
        self.assertEqual([w.exitcode for w in workers], [0, 0])
        self.assertEqual(count.value, 1)

    async def test_refresh_failure(self) -> None:
        """Keep a session after connect failures and drop revoked grants."""
        self.seed(expires_in=0)
        with patch.object(
            httpx,
            "post",
            side_effect=httpx.ConnectError("offline"),
        ):
            with self.assertRaises(httpx.ConnectError):
                await self.credential._access_token()
        self.assertTrue((await self.credential.status())["signed_in"])
        revoked = httpx.Response(400, json={"error": "invalid_grant"})
        with patch.object(httpx, "post", return_value=revoked):
            with self.assertRaises(PermissionError):
                await self.credential._access_token()
        self.assertFalse((await self.credential.status())["signed_in"])
        record = self.store.read()
        self.assertEqual(record["client_id"], "issued")
        self.assertNotIn("tokens", record)

    async def test_non_json_refresh_error(self) -> None:
        """A temporary error page must not strand the rotation marker."""
        self.seed(expires_in=30)
        offline = httpx.Response(503, text="<html>busy</html>")
        with patch.object(
            httpx,
            "post",
            side_effect=[offline, _token(access_token="new")],
        ):
            with self.assertRaisesRegex(RuntimeError, "503"):
                await self.credential._access_token()
            self.assertTrue((await self.credential.status())["signed_in"])
            self.assertEqual(await self.credential._access_token(), "new")

    async def test_invalid_registration(self) -> None:
        """The next explicit login can replace an invalid registration."""
        invalid = httpx.Response(400, json={"error": "invalid_client"})
        with (
            patch.object(
                _session,
                "authorize",
                side_effect=[("old", "n", {}), ("new", "n", {})],
            ) as browser,
            patch.object(httpx, "post", side_effect=[invalid, _token()]),
            patch.object(_session, "verify", return_value="user"),
        ):
            with self.assertRaisesRegex(ValueError, "registration"):
                await OpenAIOAuthCredential.login("work")
            await OpenAIOAuthCredential.login("work")
            self.assertEqual(browser.call_args.args[1], None)
            self.assertEqual(self.store.read()["client_id"], "new")

    async def test_invalid_client_during_refresh(self) -> None:
        """Invalidate the registration but retain the identity binding."""
        self.seed(expires_in=0)
        invalid = httpx.Response(400, json={"error": "invalid_client"})
        with patch.object(httpx, "post", return_value=invalid):
            with self.assertRaisesRegex(ValueError, "registration"):
                await self.credential._access_token()
        record = self.store.read()
        self.assertEqual(record["subject"], "user")
        self.assertFalse(record.keys() & {"refreshing", "client_id", "tokens"})

    async def test_status_without_login(self) -> None:
        """Inspecting an absent profile must not create files or keys."""
        root = self.root / "empty"
        with (
            patch.object(_storage, "user_config_path", return_value=root),
            patch.object(_storage, "_key", return_value=self.key) as key,
        ):
            self.assertEqual(
                await self.credential.status(),
                {
                    "profile": "work",
                    "signed_in": False,
                    "plan_enabled": False,
                    "can_refresh": False,
                    "expires_at": None,
                },
            )
            self.assertFalse(root.exists())
            key.assert_not_called()

    async def test_storage_reuse(self) -> None:
        """Reuse local setup without caching the decrypted session."""
        self.seed()
        with patch.object(_storage, "_key", return_value=self.key) as key:
            await self.credential._access_token()
            await self.credential._access_token()
            self.assertLessEqual(key.call_count, 1)
            with self.store.locked() as record:
                record.pop("tokens")
                self.store.save(record)
            with self.assertRaises(PermissionError):
                await self.credential._access_token()

    async def test_unconfirmed_logout(self) -> None:
        """A repeat local logout does not confirm a remote revocation."""
        self.seed()
        with (
            patch.object(
                _session,
                "discover",
                return_value="https://example.org",
            ),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(503),
            ) as post,
            patch.object(_session.time, "sleep"),
        ):
            self.assertFalse(await self.credential.logout())
            self.assertFalse(await self.credential.logout())
            self.assertEqual(post.call_count, 2)
        self.assertNotIn("tokens", self.store.read())

    async def test_refresh_window(self) -> None:
        """Never renew before the service permits another exchange."""
        self.seed(expires_in=50, earliest_refresh_at=time.time() + 35)
        with patch.object(httpx, "post") as post:
            self.assertEqual(
                await self.credential._access_token(),
                "secret-access",
            )
            post.assert_not_called()

    async def test_uncertain_rotation(self) -> None:
        """Do not send the same token twice after an ambiguous timeout."""
        self.seed(expires_in=1)
        with patch.object(
            httpx,
            "post",
            side_effect=httpx.ReadTimeout("lost"),
        ) as post:
            with self.assertRaises(httpx.ReadTimeout):
                await self.credential._access_token()
            self.assertFalse((await self.credential.status())["signed_in"])
            with self.assertRaises(PermissionError):
                await self.credential._access_token()
            post.assert_called_once()

    async def test_reauthorization_mismatch(self) -> None:
        """An unexpected identity must leave the active profile intact."""
        self.seed()
        old = self.store.read()
        with (
            patch.object(_session, "verify", return_value="other-user"),
            patch.object(httpx, "post", return_value=_token()),
            self.assertRaises(PermissionError),
        ):
            _session._complete(
                self.store,
                old["revision"],
                "issued",
                "nonce",
                {},
            )
        self.assertEqual(self.store.read(), old)

    async def test_logout(self) -> None:
        """Do not restore stale browser results or cached SDK credentials."""
        self.seed()
        revision = self.store.read()["revision"]
        with (
            patch.object(
                _session,
                "discover",
                return_value="https://example.org",
            ),
            patch.object(
                httpx,
                "post",
                return_value=httpx.Response(200),
            ) as post,
        ):
            self.assertTrue(await self.credential.logout())
            self.assertTrue(await self.credential.logout())
            post.assert_called_once()
        with self.assertRaises(PermissionError):
            await self.credential._access_token()
        with self.assertRaisesRegex(RuntimeError, "changed"):
            _session._complete(self.store, revision, "issued", "nonce", {})
