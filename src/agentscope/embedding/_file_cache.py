# -*- coding: utf-8 -*-
"""A file embedding cache implementation for storing and retrieving
embeddings in binary files."""
import hashlib
import json
import os
from typing import Any, List
from uuid import uuid4

from ._cache_base import EmbeddingCacheBase
from .._logging import logger
from ..types import (
    Embedding,
    JSONSerializableObject,
)


class FileEmbeddingCache(EmbeddingCacheBase):
    """The embedding cache class that stores each embeddings vector in
    binary files."""

    def __init__(
        self,
        cache_dir: str = "./.cache/embeddings",
        max_file_number: int | None = None,
        max_cache_size: int | None = None,
    ) -> None:
        """Initialize the file embedding cache class.

        Args:
            cache_dir (`str`, defaults to `"./.cache/embeddings"`):
                The directory to store the embedding files.
            max_file_number (`int | None`, defaults to `None`):
                The maximum number of files to keep in the cache directory. If
                exceeded, the oldest files will be removed. `None` leaves the
                file count unlimited; `0` retains no embedding files after a
                write. Negative values are not allowed.
            max_cache_size (`int | None`, defaults to `None`):
                The maximum size of the cache directory in MB. If exceeded,
                the oldest files will be removed until the size is within the
                limit. A vector set that exceeds the limit on its own is not
                cached, so that storing it cannot empty the cache. `None`
                leaves the size unlimited; `0` skips caching new entries.
                Negative values are not allowed.

        Raises:
            ValueError:
                If `max_file_number` or `max_cache_size` is negative.
        """
        if max_file_number is not None and max_file_number < 0:
            raise ValueError("max_file_number must be non-negative or None.")
        if max_cache_size is not None and max_cache_size < 0:
            raise ValueError("max_cache_size must be non-negative or None.")

        self._cache_dir = os.path.abspath(cache_dir)
        self.max_file_number = max_file_number
        self.max_cache_size = max_cache_size

    @property
    def cache_dir(self) -> str:
        """The cache directory where the embedding files are stored."""
        if not os.path.exists(self._cache_dir):
            os.makedirs(self._cache_dir, exist_ok=True)
        return self._cache_dir

    async def store(
        self,
        embeddings: List[Embedding],
        identifier: JSONSerializableObject,
        overwrite: bool = False,
        **kwargs: Any,
    ) -> None:
        """Store the embeddings with the given identifier.

        Args:
            embeddings (`List[Embedding]`):
                The embeddings to store.
            identifier (`JSONSerializableObject`):
                The identifier to distinguish the embeddings, which will be
                used to generate a hashable filename, so it should be
                JSON serializable (e.g. a string, number, list, dict).
            overwrite (`bool`, defaults to `False`):
                Whether to overwrite existing embeddings with the same
                identifier. If `True`, existing embeddings will be replaced.
        """
        filename = self._get_filename(identifier)
        path_file = os.path.join(self.cache_dir, filename)

        mode = None
        if os.path.exists(path_file):
            if not os.path.isfile(path_file):
                raise RuntimeError(
                    f"Path {path_file} exists but is not a file.",
                )

            if not overwrite:
                return
            if os.name == "posix":
                mode = os.stat(path_file).st_mode & 0o777

        import numpy as np

        # Let umask govern new entries and keep replacements private
        # until the original permissions are restored.
        temp_path = os.path.join(self.cache_dir, ".embedding-" + uuid4().hex)
        fd = os.open(
            temp_path,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
            0o666 if mode is None else 0o600,
        )
        try:
            with os.fdopen(fd, "wb") as temp_file:
                np.save(temp_file, embeddings)
                if mode is not None:
                    os.fchmod(fd, mode)
            os.replace(temp_path, path_file)
            temp_path = None
        finally:
            if temp_path is not None:
                os.remove(temp_path)

        await self._maintain_cache_dir(path_file)

    async def retrieve(
        self,
        identifier: JSONSerializableObject,
    ) -> List[Embedding] | None:
        """Retrieve the embeddings with the given identifier. If not found,
        return `None`.

        Args:
            identifier (`JSONSerializableObject`):
                The identifier to retrieve the embeddings, which will be
                used to generate a hashable filename, so it should be
                JSON serializable (e.g. a string, number, list, dict).
        """
        filename = self._get_filename(identifier)
        path_file = os.path.join(self.cache_dir, filename)

        if os.path.exists(path_file):
            import numpy as np

            return np.load(path_file).tolist()
        return None

    async def remove(self, identifier: JSONSerializableObject) -> None:
        """Remove the embeddings with the given identifier.

        Args:
            identifier (`JSONSerializableObject`):
                The identifiers to remove the embeddings, which will be
                used to generate a hashable filename, so it should be
                JSON serializable (e.g. a string, number, list, dict).
        """
        filename = self._get_filename(identifier)
        path_file = os.path.join(self.cache_dir, filename)

        if os.path.exists(path_file):
            os.remove(path_file)
        else:
            raise FileNotFoundError(f"File {path_file} does not exist.")

    async def clear(self) -> None:
        """Remove top-level .npy files and symlinks from the cache."""
        for filename in os.listdir(self.cache_dir):
            if filename.endswith(".npy"):
                path_file = os.path.join(self.cache_dir, filename)
                if os.path.islink(path_file) or os.path.isfile(path_file):
                    os.remove(path_file)

    def _get_cache_size(self) -> float:
        """Get the current size of the cache directory in MB."""
        total_size = 0
        for filename in os.listdir(self.cache_dir):
            if filename.endswith(".npy"):
                path_file = os.path.join(self.cache_dir, filename)
                if os.path.isfile(path_file):
                    total_size += os.path.getsize(path_file)
        return total_size / (1024.0 * 1024.0)

    @staticmethod
    def _get_filename(identifier: JSONSerializableObject) -> str:
        """Generate a filename based on the identifier."""
        # ``sort_keys`` is required, not cosmetic: every in-tree provider
        # passes a dict identifier, and without it the SHA-256 depends on key
        # insertion order, so two semantically identical calls hash to
        # different files.
        json_str = json.dumps(
            identifier,
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(json_str.encode("utf-8")).hexdigest() + ".npy"

    @staticmethod
    def _evict(path_file: str) -> bool:
        """Remove a cache file that another writer may evict first.

        Args:
            path_file (`str`):
                The path of the cache file to remove.

        Returns:
            `bool`:
                Whether this call removed the file. `False` means that it was
                already gone. Other errors, e.g. permissions, are raised.
        """
        try:
            os.remove(path_file)
        except FileNotFoundError:
            return False
        return True

    async def _maintain_cache_dir(
        self,
        new_file: str | None = None,
    ) -> None:
        """Maintain the cache directory by removing old files if the number of
        files exceeds the maximum limit or if the cache size exceeds the
        maximum size.

        Other writers may share the directory, so any entry, including
        ``new_file``, can disappear at any point. A missing entry already
        counts as evicted and is not an error.

        Args:
            new_file (`str | None`, defaults to `None`):
                The path of the file that :meth:`store` has just written.
                When that file alone is larger than ``max_cache_size`` it is
                dropped uncached without size-based eviction of older
                entries: evicting oldest-first would still not make it fit.
                The independent file-count limit is still enforced.
        """
        if self.max_file_number is None and self.max_cache_size is None:
            return

        rejected_oversized = False
        if new_file and self.max_cache_size is not None:
            try:
                new_size_mb = os.path.getsize(new_file) / (1024.0 * 1024.0)
            except FileNotFoundError:
                new_size_mb = 0.0
            if new_size_mb > self.max_cache_size:
                self._evict(new_file)
                logger.warning(
                    "Do not cache %s: it holds %.2f MB, which exceeds the "
                    "%d MB cache limit on its own.",
                    os.path.basename(new_file),
                    new_size_mb,
                    self.max_cache_size,
                )
                rejected_oversized = True

        files: list[tuple] = []
        links: list[tuple[str, int]] = []
        with os.scandir(self.cache_dir) as entries:
            for entry in entries:
                if not entry.name.endswith(".npy") or not entry.is_file():
                    continue
                try:
                    info = entry.stat()
                except FileNotFoundError:
                    continue
                if self.max_cache_size is None or rejected_oversized:
                    files.append((entry.name, info.st_mtime))
                elif entry.is_symlink():
                    # A target can be evicted before its links.
                    links.append((entry.path, info.st_size))
                    files.append((entry.name, info.st_mtime, 0))
                else:
                    files.append((entry.name, info.st_mtime, info.st_size))
        files.sort(key=lambda item: item[1])

        if (
            self.max_file_number is not None
            and len(files) > self.max_file_number
        ):
            excess = len(files) - self.max_file_number
            for entry_info in files[:excess]:
                file_name = entry_info[0]
                if self._evict(os.path.join(self.cache_dir, file_name)):
                    logger.info(
                        "Remove cached embedding file %s for limited number "
                        "of files (%d).",
                        file_name,
                        self.max_file_number,
                    )
            files = files[excess:]

        if rejected_oversized:
            return

        if self.max_cache_size is not None:
            limit_bytes = self.max_cache_size * 1024 * 1024
            regular_bytes = sum(size for _, _, size in files)
            removed_files = []
            for filename, _, size in files:
                if regular_bytes <= limit_bytes:
                    linked_bytes = sum(
                        link_size
                        for path, link_size in links
                        if os.path.isfile(path)
                    )
                    if regular_bytes + linked_bytes <= limit_bytes:
                        break
                if self._evict(os.path.join(self.cache_dir, filename)):
                    removed_files.append(filename)
                regular_bytes -= size

            if removed_files:
                logger.info(
                    "Remove %d cached embedding file(s) for limited "
                    "cache size (%d MB).",
                    len(removed_files),
                    self.max_cache_size,
                )
