# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for :class:`FileEmbeddingCache`."""
import os
import stat
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator
from unittest import IsolatedAsyncioTestCase, TestCase, skipUnless
from unittest.mock import Mock, patch

import numpy as np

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


class FileEmbeddingCacheConcurrentEvictionTest(IsolatedAsyncioTestCase):
    """Maintenance must tolerate entries another writer already evicted."""

    @staticmethod
    async def _store_aged(cache: FileEmbeddingCache, count: int) -> list[Path]:
        """Store entries with increasing ages, oldest first.

        Args:
            cache (`FileEmbeddingCache`):
                The cache to fill.
            count (`int`):
                The number of entries, stored under the keys ``0..count-1``.

        Returns:
            `list[Path]`:
                The entry paths, oldest first.
        """
        paths = []
        for key in range(count):
            await cache.store(_vectors(50), key)
            path = Path(cache.cache_dir, cache._get_filename(key))
            os.utime(path, (key + 1, key + 1))
            paths.append(path)
        return paths

    async def test_new_entry_evicted_before_maintenance(self) -> None:
        """A second writer evicts the entry the first has just published."""
        limits = [(1, 1), (1, None), (None, 1)]
        for max_file_number, max_cache_size in limits:
            with self.subTest(
                max_file_number=max_file_number,
                max_cache_size=max_cache_size,
            ):
                with tempfile.TemporaryDirectory() as directory:
                    first, second = (
                        FileEmbeddingCache(
                            directory,
                            max_file_number=max_file_number,
                            max_cache_size=max_cache_size,
                        )
                        for _ in range(2)
                    )
                    maintain = first._maintain_cache_dir

                    async def evict_then_maintain(
                        new_file: str,
                        second: FileEmbeddingCache = second,
                        maintain: Any = maintain,
                    ) -> None:
                        """Let the second writer finish before maintenance."""
                        os.utime(new_file, (1, 1))
                        await second.store(_vectors(50), "second")
                        self.assertFalse(os.path.exists(new_file))
                        await maintain(new_file)

                    with patch.object(
                        first,
                        "_maintain_cache_dir",
                        side_effect=evict_then_maintain,
                    ):
                        await first.store(_vectors(50), "first")

                    self.assertIsNone(await first.retrieve("first"))
                    self.assertEqual(
                        await first.retrieve("second"),
                        _vectors(50),
                    )

    async def test_entry_evicted_during_scan(self) -> None:
        """An entry that vanishes while scanning no longer counts."""
        scandir = os.scandir
        # Each entry takes about 0.6 MB, so only one fits in 1 MB.
        for limits in ({"max_file_number": 1}, {"max_cache_size": 1}):
            with self.subTest(**limits):
                with tempfile.TemporaryDirectory() as directory:
                    oldest, newest = await self._store_aged(
                        FileEmbeddingCache(directory),
                        2,
                    )
                    cache = FileEmbeddingCache(directory, **limits)

                    @contextmanager
                    def evict_after_listing(
                        path: str,
                        oldest: Path = oldest,
                    ) -> Iterator[list]:
                        """List the directory, then evict the oldest entry."""
                        with scandir(path) as entries:
                            listed = list(entries)
                        oldest.unlink()
                        yield listed

                    with patch("os.scandir", side_effect=evict_after_listing):
                        await cache._maintain_cache_dir()

                    self.assertEqual(os.listdir(directory), [newest.name])

    async def test_entry_evicted_before_removal(self) -> None:
        """Losing the removal race neither fails nor evicts extra entries."""
        remove = os.remove

        def evict_then_remove(path: str) -> None:
            """Let another writer win the race for every removal."""
            remove(path)
            remove(path)

        for limits in ({"max_file_number": 1}, {"max_cache_size": 1}):
            with self.subTest(**limits):
                with tempfile.TemporaryDirectory() as directory:
                    paths = await self._store_aged(
                        FileEmbeddingCache(directory),
                        3,
                    )
                    cache = FileEmbeddingCache(directory, **limits)
                    with patch("os.remove", side_effect=evict_then_remove):
                        await cache._maintain_cache_dir()
                    self.assertEqual(os.listdir(directory), [paths[-1].name])

    async def test_oversized_entry_evicted_before_removal(self) -> None:
        """A rejected entry may vanish first; older entries are kept."""
        remove = os.remove

        def evict_then_remove(path: str) -> None:
            """Let another writer win the race for every removal."""
            remove(path)
            remove(path)

        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory, max_cache_size=1)
            await cache.store(_vectors(1), "small")
            with patch("os.remove", side_effect=evict_then_remove):
                await cache.store(_vectors(100), "oversized")
            self.assertIsNone(await cache.retrieve("oversized"))
            self.assertEqual(await cache.retrieve("small"), _vectors(1))

    async def test_other_maintenance_errors_propagate(self) -> None:
        """Only missing entries are tolerated, not permission errors."""
        cases = [
            ("os.path.getsize", {"max_cache_size": 1}, 1),
            ("os.remove", {"max_cache_size": 1}, 100),
            ("os.remove", {"max_cache_size": 1}, 50),
            ("os.remove", {"max_file_number": 1}, 1),
        ]
        for target, limits, count in cases:
            with self.subTest(target=target, count=count, **limits):
                with tempfile.TemporaryDirectory() as directory:
                    await self._store_aged(FileEmbeddingCache(directory), 1)
                    cache = FileEmbeddingCache(directory, **limits)
                    with patch(target, side_effect=PermissionError("denied")):
                        with self.assertRaisesRegex(PermissionError, "denied"):
                            await cache.store(_vectors(count), "new")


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


class FileEmbeddingCacheClearTest(IsolatedAsyncioTestCase):
    """``clear`` must remove only cache files and ignore directories."""

    async def test_clear_skips_directories_and_non_cache_files(self) -> None:
        """A ``.npy`` directory must not abort clearing cached files."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            await cache.store(_vectors(1), "first")
            await cache.store(_vectors(1), "second")

            plain_dir = os.path.join(cache_dir, "subdir")
            os.makedirs(plain_dir)
            npy_dir = os.path.join(cache_dir, "0000.npy")
            os.makedirs(npy_dir)
            nested_file = os.path.join(npy_dir, "nested.npy")
            with open(nested_file, "w", encoding="utf-8") as file:
                file.write("keep nested")
            unrelated = os.path.join(cache_dir, "notes.txt")
            with open(unrelated, "w", encoding="utf-8") as file:
                file.write("keep me")

            await cache.clear()

            self.assertIsNone(await cache.retrieve("first"))
            self.assertIsNone(await cache.retrieve("second"))
            self.assertEqual(
                sorted(os.listdir(cache_dir)),
                ["0000.npy", "notes.txt", "subdir"],
            )
            self.assertTrue(os.path.isdir(plain_dir))
            self.assertTrue(os.path.isdir(npy_dir))
            self.assertTrue(os.path.isfile(nested_file))
            with open(unrelated, encoding="utf-8") as file:
                self.assertEqual(file.read(), "keep me")

    async def test_clear_removes_dangling_symlink(self) -> None:
        """A dangling link must not prevent reusing the key after clear."""
        with tempfile.TemporaryDirectory() as cache_dir:
            cache = FileEmbeddingCache(cache_dir=cache_dir)
            link = os.path.join(cache_dir, cache._get_filename("key"))
            target = os.path.join(cache_dir, "missing", "target.npy")
            try:
                os.symlink(target, link)
            except (OSError, NotImplementedError) as error:
                self.skipTest(f"File symlinks are unavailable: {error}")

            await cache.clear()

            self.assertEqual(os.listdir(cache_dir), [])
            await cache.store([[1.0]], "key")
            self.assertEqual(await cache.retrieve("key"), [[1.0]])


class FileEmbeddingCacheAtomicTest(IsolatedAsyncioTestCase):
    """Test atomic cache writes."""

    @skipUnless(os.name == "posix", "Requires POSIX permissions")
    async def test_new_entry_respects_umask(self) -> None:
        """New entries use the same permissions as a direct NumPy save."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            reference = Path(directory, "reference.npy")
            np.save(reference, [[1.0]])

            await cache.store([[1.0]], "key")

            entry = Path(directory, cache._get_filename("key"))
            self.assertEqual(
                stat.S_IMODE(entry.stat().st_mode),
                stat.S_IMODE(reference.stat().st_mode),
            )

    @skipUnless(os.name == "posix", "Requires POSIX permissions")
    async def test_overwrite_preserves_permissions(self) -> None:
        """Replacement keeps shared and private entries' access modes."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            await cache.store([[1.0]], "key")
            entry = Path(directory, cache._get_filename("key"))
            for mode in (0o640, 0o600, 0o660):
                with self.subTest(mode=oct(mode)):
                    entry.chmod(mode)
                    await cache.store([[2.0]], "key", overwrite=True)
                    self.assertEqual(stat.S_IMODE(entry.stat().st_mode), mode)
                    self.assertEqual(await cache.retrieve("key"), [[2.0]])

    async def test_serialization_failure_preserves_cache(self) -> None:
        """Invalid vectors leave the cache unchanged."""
        for existing in (False, True):
            with self.subTest(existing=existing):
                with tempfile.TemporaryDirectory() as directory:
                    cache = FileEmbeddingCache(directory)
                    old = [[1.0, 2.0]]
                    if existing:
                        await cache.store(old, "key")
                    before = sorted(os.listdir(directory))
                    with self.assertRaises(ValueError):
                        await cache.store(
                            [[3.0], [4.0, 5.0]],
                            "key",
                            overwrite=True,
                        )
                    self.assertEqual(
                        await cache.retrieve("key"),
                        old if existing else None,
                    )
                    self.assertEqual(sorted(os.listdir(directory)), before)

    async def test_partial_write_failure_preserves_cache(self) -> None:
        """Partial writes leave the cache unchanged."""

        def fail_save(file: Any, _vectors: Any) -> None:
            """Simulate a mid-write disk error."""
            if hasattr(file, "write"):
                file.write(b"partial")
            else:
                Path(file).write_bytes(b"partial")
            raise OSError("simulated disk write failure")

        for existing in (False, True):
            with self.subTest(existing=existing):
                with tempfile.TemporaryDirectory() as directory:
                    cache = FileEmbeddingCache(directory)
                    old = [[1.0, 2.0]]
                    if existing:
                        await cache.store(old, "key")
                    before = sorted(os.listdir(directory))
                    with patch(
                        "numpy.save",
                        side_effect=fail_save,
                    ):
                        with self.assertRaisesRegex(OSError, "simulated disk"):
                            await cache.store(
                                [[3.0, 4.0]],
                                "key",
                                overwrite=True,
                            )
                    self.assertEqual(
                        await cache.retrieve("key"),
                        old if existing else None,
                    )
                    self.assertEqual(sorted(os.listdir(directory)), before)

    async def test_failed_publication_cleans_temporary_file(self) -> None:
        """Failed replacements leave only the old entry."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            await cache.store([[1.0]], "key")
            before = sorted(os.listdir(directory))
            with patch(
                "agentscope.embedding._file_cache.os.replace",
                side_effect=PermissionError("publication denied"),
            ):
                with self.assertRaisesRegex(
                    PermissionError,
                    "publication denied",
                ):
                    await cache.store([[2.0]], "key", overwrite=True)
            self.assertEqual(await cache.retrieve("key"), [[1.0]])
            self.assertEqual(sorted(os.listdir(directory)), before)

    async def test_reader_sees_old_entry_until_replacement_is_complete(
        self,
    ) -> None:
        """Readers see the old entry until replacement."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            await cache.store([[1.0, 2.0]], "key")
            original = next(Path(directory).glob("*.npy"))
            save = np.save

            def observe_save(file: Any, vectors: Any) -> None:
                """Check the entry before and after serialization."""
                self.assertEqual(np.load(original).tolist(), [[1.0, 2.0]])
                save(file, vectors)
                self.assertEqual(np.load(original).tolist(), [[1.0, 2.0]])

            with patch(
                "numpy.save",
                side_effect=observe_save,
            ):
                await cache.store([[3.0, 4.0]], "key", overwrite=True)
            self.assertEqual(await cache.retrieve("key"), [[3.0, 4.0]])
            self.assertEqual(os.listdir(directory), [original.name])

    async def test_no_overwrite_does_not_serialize(self) -> None:
        """Skip serialization for an existing key."""
        with tempfile.TemporaryDirectory() as directory:
            cache = FileEmbeddingCache(directory)
            await cache.store([[1.0]], "key")
            with patch("numpy.save") as save:
                await cache.store([[2.0]], "key")
                save.assert_not_called()
            self.assertEqual(await cache.retrieve("key"), [[1.0]])
