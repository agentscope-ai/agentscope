# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`FileEmbeddingCache`."""
import os
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import Mock, patch

from agentscope.embedding import FileEmbeddingCache

WIDTH = 1536


class FileEmbeddingCacheImportTest(TestCase):
    """Check the NumPy import boundary in a fresh Python process."""

    def test_numpy_is_loaded_on_first_cache_write(self) -> None:
        """Importing the public API and looking up a miss stay lightweight."""
        script = """
import asyncio
import sys
from tempfile import TemporaryDirectory

from agentscope.embedding import FileEmbeddingCache


async def main():
    assert "numpy" not in sys.modules
    with TemporaryDirectory() as cache_dir:
        cache = FileEmbeddingCache(cache_dir)
        assert await cache.retrieve("missing") is None
        assert "numpy" not in sys.modules

        vectors = [[0.5, 1.0]]
        await cache.store(vectors, "example")
        assert "numpy" in sys.modules
        assert await cache.retrieve("example") == vectors


asyncio.run(main())
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=False,
            timeout=90,
        )
        self.assertEqual(result.returncode, 0, result.stderr)


def _vectors(count: int) -> list:
    """Build an embeddings list of the given number of vectors.

    Args:
        count (`int`):
            The number of vectors to build.

    Returns:
        `list`:
            A list of float vectors, about ``count * 12`` KB on disk.
    """
    return [[float(row)] * WIDTH for row in range(count)]


class FileEmbeddingCacheEvictionTest(IsolatedAsyncioTestCase):
    """The size limit must never cost more entries than it stores."""

    async def test_unlimited_writes_skip_directory_scan(self) -> None:
        """Storing or replacing a vector needs no scan without limits."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            with patch("os.scandir", wraps=os.scandir) as scan:
                await cache.store([[1.0]], "first")
                await cache.store([[2.0]], "second")
                await cache.store([[3.0]], "first", overwrite=True)

            self.assertEqual(await cache.retrieve("first"), [[3.0]])
            self.assertEqual(await cache.retrieve("second"), [[2.0]])
            scan.assert_not_called()

    def test_negative_limits_are_rejected(self) -> None:
        """Invalid budgets fail before the cache directory is accessed."""
        cases = [
            (-1, None, "max_file_number"),
            (-10, None, "max_file_number"),
            (None, -1, "max_cache_size"),
            (None, -10, "max_cache_size"),
            (-1, -1, "max_file_number"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            cache_dir = os.path.join(directory, "cache")
            for max_file_number, max_cache_size, parameter in cases:
                with self.subTest(
                    max_file_number=max_file_number,
                    max_cache_size=max_cache_size,
                ):
                    with self.assertRaisesRegex(
                        ValueError,
                        f"{parameter} must be non-negative",
                    ):
                        FileEmbeddingCache(
                            cache_dir=cache_dir,
                            max_file_number=max_file_number,
                            max_cache_size=max_cache_size,
                        )
                    self.assertFalse(os.path.exists(cache_dir))

    async def test_cache_size_limits(self) -> None:
        """None, zero, and positive size budgets keep their behavior."""
        embeddings = [[1.0, 2.0]]
        for limit in (None, 0, 1):
            with self.subTest(limit=limit):
                with tempfile.TemporaryDirectory() as cache_dir:
                    cache = FileEmbeddingCache(
                        cache_dir=cache_dir,
                        max_cache_size=limit,
                    )
                    await cache.store(embeddings, "entry")
                    self.assertEqual(
                        await cache.retrieve("entry"),
                        None if limit == 0 else embeddings,
                    )

    async def test_count_only_eviction_skips_file_sizes(self) -> None:
        """A count limit needs only names and modification times."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir, max_file_number=1)
            entries = []
            for name, mtime in (("new.npy", 2), ("old.npy", 1)):
                entry = Mock()
                entry.name = name
                entry.is_file.return_value = True
                entry.stat.return_value = SimpleNamespace(st_mtime=mtime)
                entries.append(entry)

            with patch("os.scandir") as scan, patch("os.remove") as remove:
                scan.return_value.__enter__.return_value = entries
                await cache._maintain_cache_dir()

            remove.assert_called_once_with(os.path.join(cache_dir, "old.npy"))

    async def test_file_count_limits(self) -> None:
        """Only None is unlimited; zero and positive limits are enforced."""
        for limit in (None, 0, 1, 2):
            with self.subTest(limit=limit):
                with tempfile.TemporaryDirectory() as cache_dir:
                    cache = FileEmbeddingCache(
                        cache_dir=cache_dir,
                        max_file_number=limit,
                    )
                    unrelated = os.path.join(cache_dir, "notes.txt")
                    with open(unrelated, "w", encoding="utf-8") as file:
                        file.write("not a cache entry")
                    identifiers = ["first", "second", "third"]
                    for index, identifier in enumerate(identifiers):
                        await cache.store(_vectors(1), identifier)
                        path = os.path.join(
                            cache_dir,
                            cache._get_filename(identifier),
                        )
                        if os.path.exists(path):
                            os.utime(path, (1000 + index, 1000 + index))
                        count = len(
                            [
                                name
                                for name in os.listdir(cache_dir)
                                if name.endswith(".npy")
                            ],
                        )
                        self.assertEqual(
                            count,
                            index + 1
                            if limit is None
                            else min(index + 1, limit),
                        )
                    kept = [
                        await cache.retrieve(identifier) is not None
                        for identifier in identifiers
                    ]
                    self.assertEqual(
                        kept,
                        [True] * 3
                        if limit is None
                        else [False] * (3 - limit) + [True] * limit,
                    )
                    with open(unrelated, encoding="utf-8") as file:
                        self.assertEqual(file.read(), "not a cache entry")

    async def test_zero_limit_evicts_existing_entries_on_overwrite(
        self,
    ) -> None:
        """A zero limit also applies to a directory populated earlier."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            await cache.store(_vectors(1), "first")
            await cache.store(_vectors(1), "second")
            cache.max_file_number = 0

            await cache.store(_vectors(2), "second", overwrite=True)

            self.assertEqual(os.listdir(cache_dir), [])
            self.assertIsNone(await cache.retrieve("first"))
            self.assertIsNone(await cache.retrieve("second"))

    async def test_rejected_write_still_enforces_file_count(self) -> None:
        """Rejected writes must still enforce the independent count cap."""
        cases: list[tuple[int | None, list[str]]] = [
            (0, []),
            (1, ["second"]),
            (None, ["first", "second"]),
        ]
        for limit, retained in cases:
            with self.subTest(limit=limit):
                with tempfile.TemporaryDirectory() as cache_dir:
                    cache = FileEmbeddingCache(cache_dir=cache_dir)
                    for index, identifier in enumerate(("first", "second")):
                        await cache.store(_vectors(1), identifier)
                        path = os.path.join(
                            cache_dir,
                            cache._get_filename(identifier),
                        )
                        os.utime(path, (1000 + index, 1000 + index))
                    unrelated = os.path.join(cache_dir, "notes.txt")
                    with open(unrelated, "w", encoding="utf-8") as file:
                        file.write("keep me")

                    cache.max_file_number = limit
                    cache.max_cache_size = 0
                    await cache.store(_vectors(1), "rejected")

                    self.assertIsNone(await cache.retrieve("rejected"))
                    for identifier in ("first", "second"):
                        self.assertEqual(
                            await cache.retrieve(identifier),
                            _vectors(1) if identifier in retained else None,
                        )
                    self.assertEqual(
                        sorted(os.listdir(cache_dir)),
                        sorted(
                            [cache._get_filename(key) for key in retained]
                            + ["notes.txt"],
                        ),
                    )
                    with open(unrelated, encoding="utf-8") as file:
                        self.assertEqual(file.read(), "keep me")

    async def test_oversized_entry_is_not_cached_and_keeps_the_cache(
        self,
    ) -> None:
        """An entry too large to ever fit is skipped, not cached by force."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir, max_cache_size=1)
            await cache.store(_vectors(10), "seed")

            await cache.store(_vectors(200), "oversized")

            self.assertEqual(
                os.listdir(cache_dir),
                [FileEmbeddingCache._get_filename("seed")],
            )
            self.assertEqual(await cache.retrieve("seed"), _vectors(10))
            self.assertIsNone(await cache.retrieve("oversized"))

    async def test_later_entries_are_still_cached_after_an_oversized_one(
        self,
    ) -> None:
        """A skipped oversized entry leaves the cache usable."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir, max_cache_size=1)
            await cache.store(_vectors(200), "oversized")
            await cache.store(_vectors(10), "after")

            self.assertEqual(await cache.retrieve("after"), _vectors(10))

    async def test_size_eviction_scans_cache_directory_once(self) -> None:
        """Count and size eviction share one scan and keep the newest files."""
        identifiers = [f"old-{index}" for index in range(6)]
        for limit, expected in (
            (None, ["old-4", "old-5"]),
            (4, ["old-4", "old-5"]),
            (2, ["old-5"]),
        ):
            with (
                self.subTest(max_file_number=limit),
                tempfile.TemporaryDirectory() as cache_dir,
            ):
                cache = FileEmbeddingCache(cache_dir, max_cache_size=1)
                for index, identifier in enumerate(identifiers):
                    await cache.store(_vectors(10), identifier)
                    path = os.path.join(
                        cache_dir,
                        cache._get_filename(identifier),
                    )
                    os.utime(path, (1000 + index, 1000 + index))

                # Apply both limits to the same six existing entries.
                cache.max_file_number = limit
                with (
                    patch("os.scandir", wraps=os.scandir) as scan,
                    patch("os.listdir", wraps=os.listdir) as listdir,
                ):
                    await cache.store(_vectors(60), "new")

                scan.assert_called_once_with(cache_dir)
                listdir.assert_not_called()
                retained = [
                    key
                    for key in identifiers
                    if await cache.retrieve(key) is not None
                ]
                self.assertEqual(retained, expected)
                self.assertEqual(await cache.retrieve("new"), _vectors(60))
                self.assertLessEqual(cache._get_cache_size(), 1)

    async def test_size_eviction_stops_counting_dangling_links(self) -> None:
        """Evicting a target also drops its links from the size budget."""
        for new_kib in (300, 600):
            with (
                self.subTest(new_kib=new_kib),
                tempfile.TemporaryDirectory() as cache_dir,
            ):
                cache = FileEmbeddingCache(cache_dir, max_cache_size=1)
                for name, kib in (
                    ("target.npy", 400),
                    ("keep.npy", 300),
                    ("new.npy", new_kib),
                ):
                    path = os.path.join(cache_dir, name)
                    with open(path, "wb") as file:
                        file.truncate(kib * 1024)
                    mtime = 2000 if name == "new.npy" else 1000
                    os.utime(path, (mtime, mtime))

                link = os.path.join(cache_dir, "link.npy")
                try:
                    os.symlink("target.npy", link)
                except (OSError, NotImplementedError) as exc:
                    self.skipTest(f"Symlinks unavailable: {exc}")

                # Pin the scan order for entries with identical mtimes.
                with os.scandir(cache_dir) as entries:
                    by_name = {entry.name: entry for entry in entries}
                with patch("os.scandir") as scan, patch("os.listdir") as ls:
                    scan.return_value.__enter__.return_value = [
                        by_name["target.npy"],
                        by_name["keep.npy"],
                        by_name["link.npy"],
                        by_name["new.npy"],
                    ]
                    await cache._maintain_cache_dir()

                scan.assert_called_once_with(cache_dir)
                ls.assert_not_called()
                self.assertEqual(
                    sorted(os.listdir(cache_dir)),
                    ["keep.npy", "link.npy", "new.npy"],
                )
                self.assertEqual(
                    cache._get_cache_size(),
                    (300 + new_kib) / 1024,
                )

    async def test_size_limit_still_evicts_the_oldest_entries(self) -> None:
        """Fitting a new entry keeps evicting oldest-first, newest intact."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir, max_cache_size=1)
            identifiers = [f"entry-{index}" for index in range(12)]
            for index, identifier in enumerate(identifiers):
                await cache.store(_vectors(10), identifier)
                # Pin the modification times so the eviction order does not
                # depend on how coarse the filesystem timestamp is.
                path = os.path.join(
                    cache_dir,
                    FileEmbeddingCache._get_filename(identifier),
                )
                os.utime(path, (1000 + index, 1000 + index))

            present = [
                await cache.retrieve(identifier) is not None
                for identifier in identifiers
            ]

            # Eviction only ever takes from the oldest end, so the surviving
            # entries form a suffix of the insertion order.
            removed = present.count(False)
            self.assertEqual(
                present,
                [False] * removed + [True] * (len(present) - removed),
            )
            self.assertGreater(removed, 0)
            self.assertTrue(present[-1])
            self.assertEqual(
                await cache.retrieve("entry-11"),
                _vectors(10),
            )
            self.assertLessEqual(cache._get_cache_size(), 1)


class FileEmbeddingCacheKeyOrderTest(IsolatedAsyncioTestCase):
    """A dict identifier must key the cache regardless of key order."""

    async def test_dict_identifier_is_key_order_independent(self) -> None:
        """The same mapping hits the cache however it was spelled."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            stored = {"model": "m", "input": ["a"], "encoding_format": "float"}
            reordered = {
                "encoding_format": "float",
                "input": ["a"],
                "model": "m",
            }

            await cache.store(_vectors(1), stored)

            self.assertEqual(await cache.retrieve(reordered), _vectors(1))
            self.assertEqual(
                FileEmbeddingCache._get_filename(stored),
                FileEmbeddingCache._get_filename(reordered),
            )

    async def test_remove_accepts_a_reordered_identifier(self) -> None:
        """``remove`` must find an entry stored under a different key order."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            stored = {"model": "m", "input": ["a"]}
            reordered = {"input": ["a"], "model": "m"}

            await cache.store(_vectors(1), stored)
            await cache.remove(reordered)

            self.assertIsNone(await cache.retrieve(stored))
