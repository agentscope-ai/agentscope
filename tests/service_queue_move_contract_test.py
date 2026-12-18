# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""The ``queue_move`` contract must hold for every backend.

A crash recovery is only as strong as the move it is built on: after a
move the destination must see every entry exactly once, in source order,
with the destination's transport ids, and the source must be empty. A
backend that silently re-adds entries to the source, or reuses the
source ids, would make the claim protocol report a resume it cannot
honour.

The same assertions therefore run against both backends. A Redis that
cannot run ``EVAL`` (a fakeredis build without scripting) is skipped
rather than failing, because the contract is about the real server.
"""

from __future__ import annotations

import asyncio
import time
import unittest

import fakeredis.aioredis

from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBus,
    RedisMessageBus,
)

try:
    from redis.exceptions import ResponseError
except ImportError:  # pragma: no cover - redis ships with the optional extra
    ResponseError = Exception  # type: ignore[assignment, misc]


def _is_missing_eval(message: str) -> bool:
    """Return whether *message* says the server cannot run ``EVAL``.

    Only the top-level unknown-command error for ``EVAL`` itself counts:
    a Lua script calling a command the server lacks reports the same
    shape and must fail the suite. Matching is case-insensitive.
    """
    return "unknown command 'eval'" in message.lower()


class _FakeRedisBus(RedisMessageBus):
    """Bus that returns a test-owned fakeredis client on entry."""

    def __init__(self, client: fakeredis.aioredis.FakeRedis) -> None:
        """Store the client the fake server will serve."""
        super().__init__()
        self._fake_client = client
        self._client = None

    async def __aenter__(self) -> "RedisMessageBus":
        self._client = self._fake_client
        return self

    async def aclose(self) -> None:
        """Detach the client without closing the shared connection."""
        self._client = None


class _MoveContract:
    """Backend-agnostic assertions for :meth:`MessageBus.queue_move`."""

    bus: MessageBus

    async def _target_ttl_secs(self, key: str) -> float:
        """Return *key*'s remaining lifetime in seconds.

        Args:
            key (`str`):
                Queue whose remaining expiry is read.

        Returns:
            `float`:
                Seconds until the key expires, or a non-positive value
                when it carries no expiry. The tests assert a positive
                lower bound, so a cleared expiry fails them.
        """
        raise NotImplementedError

    async def test_move_preserves_both_entries_in_order(self) -> None:
        """Two entries come out in source order; the source is empty."""
        await self.bus.queue_push("src", {"i": 1})
        await self.bus.queue_push("src", {"i": 2})

        moved = await self.bus.queue_move("src", "dst")

        self.assertEqual([payload["i"] for _id, payload in moved], [1, 2])
        self.assertEqual(await self.bus.queue_drain("src"), [])
        self.assertEqual(
            [
                payload["i"]
                for _id, payload in await self.bus.queue_read("dst")
            ],
            [1, 2],
        )

    async def test_move_reassigns_transport_ids(self) -> None:
        """The destination mints its own ids; source ids never cross."""
        await self.bus.queue_push("src", {"i": 1})
        before = [
            entry_id for entry_id, _p in await self.bus.queue_read("src")
        ]
        # Redis Stream ids are ``<unix-ms>-<seq>``: a move in the same
        # millisecond as the push can legitimately mint the same id on
        # the destination stream, so step past the current tick first.
        await asyncio.sleep(0.005)

        moved = await self.bus.queue_move("src", "dst")

        self.assertEqual(len(moved), 1)
        self.assertNotIn(moved[0][0], before)
        self.assertEqual(
            [entry_id for entry_id, _p in await self.bus.queue_read("dst")],
            [moved[0][0]],
        )

    async def test_move_to_same_key_is_a_read(self) -> None:
        """Moving a queue onto itself neither drops nor duplicates."""
        await self.bus.queue_push("src", {"i": 1})

        moved = await self.bus.queue_move("src", "src")

        self.assertEqual([payload["i"] for _id, payload in moved], [1])
        self.assertEqual(
            [
                payload["i"]
                for _id, payload in await self.bus.queue_read("src")
            ],
            [1],
        )

    async def test_move_of_empty_queue_is_a_noop(self) -> None:
        """An empty source moves nothing and creates nothing."""
        self.assertEqual(await self.bus.queue_move("src", "dst"), [])
        self.assertEqual(await self.bus.queue_read("dst"), [])

    async def test_move_honours_max_count(self) -> None:
        """``max_count`` moves the oldest entries and leaves the rest."""
        for i in range(3):
            await self.bus.queue_push("src", {"i": i})

        moved = await self.bus.queue_move("src", "dst", max_count=2)

        self.assertEqual([p["i"] for _id, p in moved], [0, 1])
        self.assertEqual(
            [p["i"] for _id, p in await self.bus.queue_read("src")],
            [2],
        )

    async def test_move_appends_to_a_non_empty_destination(self) -> None:
        """Moved entries land after the destination's own, in order."""
        await self.bus.queue_push("dst", {"i": "first"})
        await self.bus.queue_push("src", {"i": 1})
        await self.bus.queue_push("src", {"i": 2})

        await self.bus.queue_move("src", "dst")

        self.assertEqual(
            [p["i"] for _id, p in await self.bus.queue_read("dst")],
            ["first", 1, 2],
        )

    async def test_move_round_trips_nested_payloads(self) -> None:
        """Payload shape survives the move on every backend."""
        payload = {"text": "héllo", "meta": {"n": 1, "deep": [1, 2]}}
        await self.bus.queue_push("src", payload)

        moved = await self.bus.queue_move("src", "dst")

        self.assertEqual(moved[0][1], payload)
        self.assertEqual((await self.bus.queue_read("dst"))[0][1], payload)

    async def test_move_with_ttl_secs_keeps_the_entries(self) -> None:
        """``ttl_secs`` is an expiry hint; it must not drop entries."""
        await self.bus.queue_push("src", {"i": 1}, ttl_secs=60)

        moved = await self.bus.queue_move("src", "dst", ttl_secs=60)

        self.assertEqual([p["i"] for _id, p in moved], [1])
        self.assertEqual(
            [p["i"] for _id, p in await self.bus.queue_read("dst")],
            [1],
        )

    async def test_move_keeps_the_destination_ttl(self) -> None:
        """Moving into a live queue must not clear its expiry."""
        await self.bus.queue_push("dst", {"i": 0}, ttl_secs=100)
        await self.bus.queue_push("src", {"i": 1})

        await self.bus.queue_move("src", "dst")

        ttl = await self._target_ttl_secs("dst")
        self.assertGreater(ttl, 0)
        self.assertLessEqual(ttl, 100)

    async def test_move_refreshes_the_destination_ttl(self) -> None:
        """``ttl_secs`` on the move replaces the destination expiry."""
        await self.bus.queue_push("dst", {"i": 0}, ttl_secs=1000)
        await self.bus.queue_push("src", {"i": 1})

        await self.bus.queue_move("src", "dst", ttl_secs=30)

        ttl = await self._target_ttl_secs("dst")
        self.assertGreater(ttl, 0)
        self.assertLessEqual(ttl, 30)

    async def test_same_key_move_ignores_ttl(self) -> None:
        """A same-key move is a read, so it must not touch the expiry."""
        await self.bus.queue_push("dst", {"i": 0}, ttl_secs=1000)

        await self.bus.queue_move("dst", "dst", ttl_secs=30)

        ttl = await self._target_ttl_secs("dst")
        self.assertGreater(ttl, 30)

    async def test_empty_move_leaves_the_destination_ttl_alone(self) -> None:
        """A move that moves nothing must not touch the expiry."""
        await self.bus.queue_push("dst", {"i": 0}, ttl_secs=1000)

        moved = await self.bus.queue_move("src", "dst", ttl_secs=30)

        self.assertEqual(moved, [])
        ttl = await self._target_ttl_secs("dst")
        self.assertGreater(ttl, 30)
        self.assertEqual(
            [p["i"] for _id, p in await self.bus.queue_read("dst")],
            [0],
        )

    async def test_non_positive_ttl_is_rejected(self) -> None:
        """A non-positive expiry hint is rejected on every backend."""
        await self.bus.queue_push("src", {"i": 0})

        for ttl_secs in (0, -1):
            with self.subTest(ttl_secs=ttl_secs):
                with self.assertRaises(ValueError):
                    await self.bus.queue_move(
                        "src",
                        "dst",
                        ttl_secs=ttl_secs,
                    )

        self.assertEqual(
            [p["i"] for _id, p in await self.bus.queue_read("src")],
            [0],
        )


class TestInMemoryMoveContract(
    _MoveContract,
    unittest.IsolatedAsyncioTestCase,
):
    """The default backend is what every deployment falls back to."""

    async def asyncSetUp(self) -> None:
        self.bus = InMemoryMessageBus()

    async def asyncTearDown(self) -> None:
        await self.bus.aclose()

    async def _target_ttl_secs(self, key: str) -> float:
        expires_at = self.bus._queue_expires_at.get(key)
        if expires_at is None:
            return -1.0
        return expires_at - time.monotonic()


class TestRedisMoveContract(
    _MoveContract,
    unittest.IsolatedAsyncioTestCase,
):
    """The production backend must agree with the in-memory one."""

    async def asyncSetUp(self) -> None:
        self.fr = fakeredis.aioredis.FakeRedis(decode_responses=True)
        self.bus = _FakeRedisBus(self.fr)
        await self.bus.__aenter__()  # pylint: disable=unnecessary-dunder-call
        try:
            await self.bus.queue_move("__contract_probe_src", "dst")
        except ResponseError as exc:
            # Only the top-level "no EVAL" capability error may be
            # skipped. A Lua syntax error, or a script calling a command
            # the server lacks, must fail the suite: both would
            # otherwise turn the whole contract silently green.
            if not _is_missing_eval(str(exc)):
                raise
            await self.asyncTearDown()
            self.skipTest(f"Redis backend cannot run the move script: {exc}")

    async def asyncTearDown(self) -> None:
        await self.bus.aclose()
        await self.fr.aclose()

    async def _target_ttl_secs(self, key: str) -> float:
        return float(await self.fr.ttl(key))


class TestMissingEvalDetection(unittest.TestCase):
    """Only a missing top-level ``EVAL`` may skip the Redis contract."""

    def test_accepts_the_top_level_eval_error(self) -> None:
        """The missing-command error for EVAL itself is recognised."""
        self.assertTrue(
            _is_missing_eval("unknown command 'eval', with args"),
        )
        self.assertTrue(_is_missing_eval("ERR Unknown Command 'EVAL'"))

    def test_rejects_other_unknown_commands(self) -> None:
        """A command whose name merely contains ``eval`` is a regression."""
        for message in (
            "unknown command 'not_eval', with args beginning",
            "unknown command 'evalfoo', with args beginning",
            "unknown command 'evalsha', with args beginning",
            "error running script (call to f_0): '=' expected near 'is'",
        ):
            with self.subTest(message=message):
                self.assertFalse(_is_missing_eval(message))
