# -*- coding: utf-8 -*-
"""Protected, per-user ChatGPT registrations and rotating sessions."""
import hashlib
import json
import os
import stat
import sys
import tempfile
import time
import uuid
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator

from cryptography.fernet import Fernet
from filelock import FileLock
import keyring
from platformdirs import user_config_path


def _private(path: Path) -> None:
    """Reject symlinks and shared POSIX storage."""
    if path.is_symlink():
        raise PermissionError("OAuth storage cannot be a symbolic link.")
    if os.name == "posix" and path.exists():
        info = path.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError("OAuth storage must be owner-only.")


def _replace(path: Path, data: bytes) -> None:
    """Commit one complete record on the same filesystem."""
    _private(path)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
            tmp = Path(out.name)
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        # Windows can briefly deny replacement while a handle is open.
        # Retry only the rename of the already flushed snapshot.
        for attempt in range(5):
            try:
                os.replace(tmp, path)
                break
            except PermissionError as exc:
                code = getattr(exc, "winerror", None)
                if code not in (5, 32) or attempt == 4:
                    raise
                time.sleep(0.01 * 2**attempt)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def _key(root: Path, host: str, *, create: bool = False) -> bytes:
    """Select a protected backend, never an implicit plaintext fallback."""
    if os.getenv("AGENTSCOPE_OPENAI_OAUTH_STORAGE") == "file":
        if not sys.platform.startswith("linux"):
            raise PermissionError("OAuth file mode is Linux-only.")
        path = root / "key"
        _private(path)
        if create and not path.exists():
            _replace(path, Fernet.generate_key())
        return path.read_bytes()

    backend = keyring.get_keyring()
    for candidate in getattr(backend, "backends", [backend]):
        if type(candidate).__module__ in {
            "keyring.backends.macOS",
            "keyring.backends.Windows",
            "keyring.backends.SecretService",
        }:
            service = "AgentScope.OpenAI.OAuth"
            secret = candidate.get_password(service, host)
            if secret is None and not create:
                raise RuntimeError(
                    "The OAuth key is missing from the keyring.",
                )
            if secret is None:
                secret = Fernet.generate_key().decode()
                candidate.set_password(service, host, secret)
            return secret.encode()
    raise RuntimeError(
        "No secure OAuth keyring. On headless Linux explicitly set "
        "AGENTSCOPE_OPENAI_OAUTH_STORAGE=file for owner-only storage.",
    )


@lru_cache(maxsize=16)
def _profile_lock(path: Path) -> FileLock:
    """Share the reentrant profile lock across lookup and storage."""
    return FileLock(path.with_suffix(".lock"), timeout=45)


def _profile_exists(path: Path) -> bool:
    """Protect even stat and lstat handles from Windows replacement races."""
    if sys.platform == "win32" and not path.parent.exists():
        # Acquiring a file lock would create the directory on a status query.
        return False
    with _profile_lock(path) if sys.platform == "win32" else nullcontext():
        _private(path)
        return path.exists()


class Storage:
    """Use one installation ID and one file lock per local profile."""

    def __init__(self, path: Path, host: str, cipher: Fernet) -> None:
        self.host = host
        self._cipher = cipher
        self._path = path
        self._lock = _profile_lock(path)

    def read(self) -> dict[str, Any]:
        """Keep Windows read handles from blocking snapshot replacement."""
        _private(self._path.parent)
        with self._lock if sys.platform == "win32" else nullcontext():
            _private(self._path)
            if not self._path.exists():
                return {}
            snapshot = self._path.read_bytes()
        data = self._cipher.decrypt(snapshot)
        record = json.loads(data)
        if record["profile_id"] != self._path.name:
            raise ValueError("OAuth profile mismatch.")
        return record

    @contextmanager
    def locked(self) -> Iterator[dict[str, Any]]:
        """Serialize read-modify-write operations for this profile."""
        with self._lock:
            yield self.read()

    def save(self, record: dict[str, Any]) -> None:
        """Persist account and token rotation together under the lock."""
        record.update(profile_id=self._path.name, revision=uuid.uuid4().hex)
        data = self._cipher.encrypt(json.dumps(record).encode())
        _replace(self._path, data)


@lru_cache(maxsize=16)
def _existing(path: Path, host: str, _backend: str) -> Storage:
    """Cache the lock and cipher only, never decrypted tokens."""
    return Storage(path, host, Fernet(_key(path.parent, host)))


def storage(profile: str, *, create: bool = False) -> Storage | None:
    """Initialize a registration only on explicit sign-in."""
    root = user_config_path("agentscope", appauthor=False) / "oauth"
    path = root / hashlib.sha256(profile.encode()).hexdigest()
    _private(root)
    if not create and not _profile_exists(path):
        return None
    host = root / "host"
    _private(host)
    if create:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with FileLock(root / "setup.lock", timeout=30):
            exists = _profile_exists(path)
            if not host.exists():
                _replace(host, uuid.uuid4().urn.encode())
            host_id = host.read_text(encoding="ascii")
            if not exists:
                _key(root, host_id, create=True)
    else:
        host_id = host.read_text(encoding="ascii")
    backend = os.getenv("AGENTSCOPE_OPENAI_OAUTH_STORAGE", "")
    return _existing(path, host_id, backend)
