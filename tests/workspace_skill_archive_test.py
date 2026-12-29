# -*- coding: utf-8 -*-
"""Test cases for installing a skill from an archive stream."""

import io
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from typing import AsyncIterator, Sequence
from unittest.async_case import IsolatedAsyncioTestCase

from fastapi import UploadFile

from agentscope.app._service import WorkspaceService
from agentscope.app._service._workspace import (
    SkillUploadError,
    UploadManifest,
)
from agentscope.workspace import LocalWorkspace
from agentscope.workspace._base import (
    _EXTRACT_ARCHIVE_SHIM,
    _EXTRACT_TAR_SHIM,
    WorkspaceBase,
)


async def _chunks(data: bytes, size: int = 11) -> AsyncIterator[bytes]:
    """Yield ``data`` in small pieces, so streaming is actually tested."""
    for i in range(0, len(data), size):
        yield data[i : i + size]


def _zip(files: dict[str, str]) -> bytes:
    """Build a ZIP archive from a path -> content mapping."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    return buf.getvalue()


def _tar(files: dict[str, str]) -> bytes:
    """Build a tar archive from a path -> content mapping."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as archive:
        for path, content in files.items():
            data = content.encode("utf-8")
            info = tarfile.TarInfo(name=path)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _skill_md(name: str) -> str:
    """Return a minimal valid ``SKILL.md``."""
    return f"---\nname: {name}\ndescription: a test skill\n---\nbody"


class AddSkillArchiveLocalTest(IsolatedAsyncioTestCase):
    """The LocalWorkspace override, which reuses the path installer."""

    async def asyncSetUp(self) -> None:
        """Open a workspace in a temporary directory."""
        # enterContext is the unittest equivalent of "with", which
        # pylint does not recognize.
        # pylint: disable=consider-using-with
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.workspace = LocalWorkspace(workdir=self.tmp)
        await self.workspace.initialize()

    async def test_install_zip_and_tar(self) -> None:
        """Both formats land, named from the front matter."""
        await self.workspace.add_skill_archive(
            _chunks(_zip({"pack/SKILL.md": _skill_md("alpha")})),
            "zip",
            "pack",
        )
        await self.workspace.add_skill_archive(
            _chunks(_tar({"pack/SKILL.md": _skill_md("beta")})),
            "tar",
            "pack",
        )
        names = sorted(s.name for s in await self.workspace.list_skills())
        self.assertEqual(names, ["alpha", "beta"])

    async def test_duplicate_is_skipped(self) -> None:
        """The same skill twice is deduped by SKILL.md hash."""
        payload = _zip({"pack/SKILL.md": _skill_md("alpha")})
        await self.workspace.add_skill_archive(
            _chunks(payload),
            "zip",
            "pack",
        )
        await self.workspace.add_skill_archive(
            _chunks(payload),
            "zip",
            "pack",
        )
        self.assertEqual(len(await self.workspace.list_skills()), 1)

    async def test_traversing_archive_is_refused(self) -> None:
        """A member escaping the staging directory fails the install."""
        with self.assertRaises(RuntimeError):
            await self.workspace.add_skill_archive(
                _chunks(_zip({"../evil.txt": "pwn"})),
                "zip",
                "pack",
            )
        self.assertFalse(
            os.path.exists(os.path.join(self.tmp, "..", "evil.txt")),
        )

    async def test_archive_without_skill_md_is_refused(self) -> None:
        """An archive with no SKILL.md anywhere is rejected."""
        with self.assertRaises(ValueError):
            await self.workspace.add_skill_archive(
                _chunks(_zip({"pack/readme.md": "hi"})),
                "zip",
                "pack",
            )

    async def test_nothing_is_left_behind(self) -> None:
        """Staging directories and archives do not survive an install."""
        await self.workspace.add_skill_archive(
            _chunks(_zip({"pack/SKILL.md": _skill_md("alpha")})),
            "zip",
            "pack",
        )
        # No ``.mcp``: it is only written once an agent/session
        # diverges from ``default_mcps``.
        self.assertEqual(sorted(os.listdir(self.tmp)), ["skills"])


class AddSkillArchiveSandboxedTest(IsolatedAsyncioTestCase):
    """The base implementation, exercised over a local backend.

    Calling the unbound base method covers the code every sandboxed
    workspace runs, without needing a container.
    """

    async def asyncSetUp(self) -> None:
        """Open a workspace in a temporary directory."""
        # enterContext is the unittest equivalent of "with", which
        # pylint does not recognize.
        # pylint: disable=consider-using-with
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.workspace = LocalWorkspace(workdir=self.tmp)
        await self.workspace.initialize()
        self.skills_dir = os.path.join(self.tmp, "skills", "default")

    @unittest.skipIf(
        shutil.which("mv") is None,
        "base add_skill_archive shells out to POSIX mv/mkdir",
    )
    async def test_directory_name_is_suffixed_when_taken(self) -> None:
        """A repeated name gets a numeric suffix rather than an error."""
        for index in range(3):
            await WorkspaceBase.add_skill_archive(
                self.workspace,
                _chunks(_zip({"pack/SKILL.md": _skill_md(f"s{index}")})),
                "zip",
                "pack",
            )
        self.assertEqual(
            sorted(os.listdir(self.skills_dir)),
            ["pack", "pack-1", "pack-2"],
        )

    @unittest.skipIf(
        shutil.which("mv") is None,
        "base add_skill_archive shells out to POSIX mv/mkdir",
    )
    async def test_flat_archive_is_accepted(self) -> None:
        """SKILL.md at the archive root needs no wrapping folder."""
        await WorkspaceBase.add_skill_archive(
            self.workspace,
            _chunks(_zip({"SKILL.md": _skill_md("flat")})),
            "zip",
            "flat-pack",
        )
        self.assertEqual(os.listdir(self.skills_dir), ["flat-pack"])

    async def test_oversized_expansion_is_refused(self) -> None:
        """An archive expanding past the cap fails inside the sandbox."""
        payload = _zip({"pack/SKILL.md": _skill_md("big") + "A" * 5000})
        with self.assertRaises(RuntimeError) as ctx:
            await WorkspaceBase.add_skill_archive(
                self.workspace,
                _chunks(payload),
                "zip",
                "pack",
                max_extracted_bytes=100,
            )
        self.assertIn("expands to", str(ctx.exception))
        self.assertEqual(os.listdir(self.skills_dir), [])

    async def test_rejects_a_path_as_directory_name(self) -> None:
        """A dir_name with separators never reaches the filesystem."""
        with self.assertRaises(ValueError):
            await WorkspaceBase.add_skill_archive(
                self.workspace,
                _chunks(_zip({"pack/SKILL.md": _skill_md("x")})),
                "zip",
                "../escape",
            )


class UploadManifestTest(IsolatedAsyncioTestCase):
    """Manifest validation and the tar stream built from it."""

    @staticmethod
    def _manifest(files: dict[str, bytes]) -> UploadManifest:
        """Describe ``files`` the way the browser would."""
        return UploadManifest.model_validate(
            {
                "entries": [
                    {"path": path, "size": len(data)}
                    for path, data in files.items()
                ],
            },
        )

    @staticmethod
    def _uploads(files: dict[str, bytes]) -> list[UploadFile]:
        """Wrap ``files`` as multipart parts."""
        return [
            UploadFile(file=io.BytesIO(data), filename=path)
            for path, data in files.items()
        ]

    def test_root_is_returned(self) -> None:
        """A well-formed manifest yields its single root folder."""
        manifest = self._manifest(
            {"pack/SKILL.md": b"x", "pack/lib/run.py": b"y"},
        )
        self.assertEqual(
            WorkspaceService.validate_manifest(manifest, 2),
            "pack",
        )

    def test_rejects_multiple_roots(self) -> None:
        """Files from two folders are not one skill."""
        manifest = self._manifest({"a/SKILL.md": b"x", "b/run.py": b"y"})
        with self.assertRaises(SkillUploadError):
            WorkspaceService.validate_manifest(manifest, 2)

    def test_rejects_duplicate_normalized_paths(self) -> None:
        """Separator aliases must not overwrite another uploaded file."""
        for path in ("pack/lib/run.py", r"pack\lib\run.py"):
            with self.subTest(path=path):
                manifest = self._manifest(
                    {"pack/SKILL.md": b"x", "pack/lib/run.py": b"y"},
                )
                manifest.entries.append(
                    manifest.entries[1].model_copy(update={"path": path}),
                )
                with self.assertRaisesRegex(
                    SkillUploadError,
                    "Duplicate upload path",
                ):
                    WorkspaceService.validate_manifest(manifest, 3)

    def test_rejects_traversal(self) -> None:
        """A ``..`` segment is refused before anything is read."""
        for path in ("pack/../../SKILL.md", r"pack\..\..\SKILL.md"):
            with self.subTest(path=path):
                manifest = self._manifest({path: b"x"})
                with self.assertRaises(SkillUploadError):
                    WorkspaceService.validate_manifest(manifest, 1)

    def test_rejects_missing_skill_md(self) -> None:
        """The root must hold a SKILL.md."""
        for path in ("pack/readme.md", r"pack\readme.md"):
            with self.subTest(path=path):
                manifest = self._manifest({path: b"x"})
                with self.assertRaises(SkillUploadError):
                    WorkspaceService.validate_manifest(manifest, 1)

    def test_rejects_oversized_file(self) -> None:
        """A single part over the per-file limit is refused."""
        manifest = UploadManifest.model_validate(
            {
                "entries": [
                    {"path": "pack/SKILL.md", "size": 1},
                    {"path": "pack/big.bin", "size": 10**12},
                ],
            },
        )
        with self.assertRaises(SkillUploadError):
            WorkspaceService.validate_manifest(manifest, 2)

    def test_rejects_part_count_mismatch(self) -> None:
        """A manifest that does not describe the parts sent is refused.

        The tar headers come from the manifest, so a mismatch would
        pair one file's size with another's bytes.
        """
        manifest = self._manifest(
            {"pack/SKILL.md": b"x", "pack/lib/run.py": b"y"},
        )
        with self.assertRaises(SkillUploadError):
            WorkspaceService.validate_manifest(manifest, 1)

    async def test_stream_round_trips(self) -> None:
        """The emitted tar reads back with the same members."""
        files = {
            "pack/SKILL.md": _skill_md("gamma").encode("utf-8"),
            "pack/lib/run.py": b"print('hi')",
        }
        manifest = self._manifest(files)
        chunks = [
            chunk
            async for chunk in WorkspaceService.tar_stream(
                manifest,
                self._uploads(files),
            )
        ]

        with tarfile.open(fileobj=io.BytesIO(b"".join(chunks))) as archive:
            self.assertEqual(
                sorted(m.name for m in archive.getmembers()),
                ["pack/SKILL.md", "pack/lib/run.py"],
            )
            member = archive.extractfile("pack/lib/run.py")
            assert member is not None
            self.assertEqual(member.read(), b"print('hi')")

    async def test_backslash_upload_installs(self) -> None:
        """Backslash and mixed paths install with their nested files."""
        for path in (r"pack\lib\run.py", "pack/lib/run.py"):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as tmp:
                files = {
                    r"pack\SKILL.md": _skill_md("gamma").encode("utf-8"),
                    path: b"print('hi')",
                }
                manifest = self._manifest(files)
                self.assertEqual(
                    WorkspaceService.validate_manifest(manifest, 2),
                    "pack",
                )
                workspace = LocalWorkspace(workdir=tmp)
                await workspace.initialize()
                await workspace.add_skill_archive(
                    WorkspaceService.tar_stream(
                        manifest,
                        self._uploads(files),
                    ),
                    "tar",
                    "pack",
                )
                self.assertEqual(
                    [skill.name for skill in await workspace.list_skills()],
                    ["gamma"],
                )
                self.assertEqual(
                    await workspace.get_backend().read_file(
                        os.path.join(
                            tmp,
                            "skills",
                            "default",
                            "gamma",
                            "lib",
                            "run.py",
                        ),
                    ),
                    b"print('hi')",
                )

    async def test_declared_size_is_verified(self) -> None:
        """A part longer than declared aborts the stream."""
        manifest = UploadManifest.model_validate(
            {"entries": [{"path": "pack/SKILL.md", "size": 2}]},
        )
        uploads = self._uploads({"pack/SKILL.md": b"much longer"})
        with self.assertRaises(SkillUploadError):
            async for _ in WorkspaceService.tar_stream(manifest, uploads):
                pass


class TarExtractionSafetyTest(IsolatedAsyncioTestCase):
    """Regression tests for tar link escapes, special nodes, and PEP 706."""

    async def asyncSetUp(self) -> None:
        """Place a sentinel beside the extraction directories."""
        # enterContext is the unittest equivalent of "with", which
        # pylint does not recognize.
        # pylint: disable=consider-using-with
        self.root = self.enterContext(tempfile.TemporaryDirectory())
        self.workdir = os.path.join(self.root, "work")
        self.workspace = LocalWorkspace(workdir=self.workdir)
        await self.workspace.initialize()
        self.secret = Path(self.workdir) / "outside_secret.txt"
        self.secret.write_text("secret", encoding="utf-8")

    @staticmethod
    def _build_tar(
        entries: Sequence[tuple[tarfile.TarInfo, bytes | None]],
    ) -> bytes:
        """Serialize arbitrary TarInfo entries into an in-memory tar."""
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as archive:
            for info, data in entries:
                if data is None:
                    archive.addfile(info)
                else:
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    @staticmethod
    def _file_entry(name: str, content: str) -> tuple[tarfile.TarInfo, bytes]:
        """Create a regular file entry."""
        data = content.encode("utf-8")
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        return info, data

    @staticmethod
    def _dir_entry(name: str) -> tuple[tarfile.TarInfo, None]:
        """Create a directory entry."""
        info = tarfile.TarInfo(name=name)
        info.type = tarfile.DIRTYPE
        return info, None

    @staticmethod
    def _link_entry(
        name: str,
        target: str,
        kind: bytes,
    ) -> tuple[tarfile.TarInfo, None]:
        """Create a symlink or hardlink entry."""
        info = tarfile.TarInfo(name=name)
        info.type = kind
        info.linkname = target
        return info, None

    async def test_hardlink_escaping_staging_is_refused(self) -> None:
        """Hardlinks are resolved against dst, not the member's parent."""
        payload = self._build_tar(
            [
                self._file_entry("pack/SKILL.md", _skill_md("hl")),
                self._dir_entry("sub"),
                self._link_entry(
                    "sub/stolen.txt",
                    "../outside_secret.txt",
                    tarfile.LNKTYPE,
                ),
            ],
        )
        with self.assertRaisesRegex(RuntimeError, "unsafe archive path"):
            await self.workspace.add_skill_archive(
                _chunks(payload),
                "tar",
                "pack",
            )
        self.assertEqual(self.secret.read_text(encoding="utf-8"), "secret")
        self.assertEqual(await self.workspace.list_skills(), [])

    async def test_symlink_parent_preserves_target(self) -> None:
        """Both link types follow directory symlinks before applying '..'."""
        root = Path(self.root)
        if os.name == "nt":
            try:
                (root / "probe").symlink_to(
                    self.workdir,
                    target_is_directory=True,
                )
            except OSError as exc:
                if exc.winerror == 1314:
                    self.skipTest("Creating symlinks requires privileges.")
                raise

        entries = [
            self._file_entry("pack/SKILL.md", _skill_md("manual")),
            self._file_entry("pack/manual.txt", "overview"),
            self._file_entry("pack/assets/bin/run.py", ""),
            self._link_entry(
                "pack/current",
                "tools/../manual.txt",
                tarfile.SYMTYPE,
            ),
            self._link_entry("pack/tools", "assets/bin", tarfile.SYMTYPE),
        ]
        with self.assertRaisesRegex(RuntimeError, "unresolved archive link"):
            await self.workspace.add_skill_archive(
                _chunks(self._build_tar(entries)),
                "tar",
                "pack",
            )

        hardlink = self._link_entry(
            "pack/copy.txt",
            "pack/tools/../manual.txt",
            tarfile.LNKTYPE,
        )
        with self.assertRaisesRegex(
            RuntimeError,
            r"unresolved archive link: pack/copy\.txt",
        ):
            await self.workspace.add_skill_archive(
                _chunks(self._build_tar([*entries, hardlink])),
                "tar",
                "pack",
            )

        entries.extend(
            [
                self._file_entry("pack/assets/manual.txt", "asset manual"),
                hardlink,
            ],
        )
        payload = self._build_tar(entries)
        await self.workspace.add_skill_archive(
            _chunks(payload),
            "tar",
            "pack",
        )
        installed = Path(self.workdir) / "skills" / "default" / "manual"
        archive = root / "manual.tar"
        archive.write_bytes(payload)
        dst = root / "extracted"
        subprocess.run(
            [sys.executable, "-c", _EXTRACT_TAR_SHIM, archive, dst],
            check=True,
        )
        self.assertEqual(
            [
                (folder / name).read_text(encoding="utf-8")
                for folder in (installed, dst / "pack")
                for name in ("current", "copy.txt")
            ],
            ["asset manual"] * 4,
        )
        pack = dst / "pack"
        self.assertTrue((pack / "tools").samefile(pack / "assets" / "bin"))
        self.assertTrue(
            (pack / "copy.txt").samefile(pack / "assets" / "manual.txt"),
        )

    async def test_multihop_symlink_chain_is_refused(self) -> None:
        """Chained symlinks cannot escape staging through prior links."""
        payload = self._build_tar(
            [
                self._file_entry("pack/SKILL.md", _skill_md("chain")),
                self._dir_entry("a"),
                self._link_entry("a/b", "..", tarfile.SYMTYPE),
                self._link_entry("a/b/c", "..", tarfile.SYMTYPE),
                self._file_entry("a/b/c/escaped.txt", "pwned"),
            ],
        )
        with self.assertRaises(RuntimeError):
            await self.workspace.add_skill_archive(
                _chunks(payload),
                "tar",
                "pack",
            )
        self.assertFalse(
            os.path.exists(os.path.join(self.workdir, "escaped.txt")),
        )
        self.assertFalse(
            os.path.exists(os.path.join(self.root, "escaped.txt")),
        )

    async def test_forward_referenced_symlink_chain_is_refused(self) -> None:
        """Out-of-order symlink chains are caught by the second pass."""
        payload = self._build_tar(
            [
                self._file_entry("pack/SKILL.md", _skill_md("fwd")),
                self._link_entry("c", "a/b/..", tarfile.SYMTYPE),
                self._dir_entry("a"),
                self._link_entry("a/b", "..", tarfile.SYMTYPE),
            ],
        )
        with self.assertRaises(RuntimeError):
            await self.workspace.add_skill_archive(
                _chunks(payload),
                "tar",
                "pack",
            )
        self.assertEqual(await self.workspace.list_skills(), [])

    async def test_symlink_loop_is_refused(self) -> None:
        """Mutual symlink loops fail validation before extraction."""
        payload = self._build_tar(
            [
                self._file_entry("pack/SKILL.md", _skill_md("loop")),
                self._link_entry("x", "y", tarfile.SYMTYPE),
                self._link_entry("y", "x", tarfile.SYMTYPE),
            ],
        )
        with self.assertRaises(RuntimeError):
            await self.workspace.add_skill_archive(
                _chunks(payload),
                "tar",
                "pack",
            )
        self.assertEqual(await self.workspace.list_skills(), [])

    async def test_special_tar_members_are_refused(self) -> None:
        """FIFO and character device entries are rejected."""
        for kind, name in (
            (tarfile.FIFOTYPE, "pack/pipe"),
            (tarfile.CHRTYPE, "pack/tty"),
        ):
            with self.subTest(name=name):
                special = tarfile.TarInfo(name=name)
                special.type = kind
                payload = self._build_tar(
                    [
                        self._file_entry("pack/SKILL.md", _skill_md("spec")),
                        (special, None),
                    ],
                )
                with self.assertRaises(RuntimeError):
                    await self.workspace.add_skill_archive(
                        _chunks(payload),
                        "tar",
                        "pack",
                    )
                self.assertEqual(await self.workspace.list_skills(), [])

    def test_extract_tar_shim_rejects_escaping_links(self) -> None:
        """The direct tar shim blocks escaping symlinks and hardlinks."""
        cases = (
            (
                "sym",
                [
                    self._link_entry(
                        "pack/leak",
                        "../../outside_secret.txt",
                        tarfile.SYMTYPE,
                    ),
                ],
            ),
            (
                "hl",
                [
                    self._dir_entry("sub"),
                    self._link_entry(
                        "sub/hl",
                        "../outside_secret.txt",
                        tarfile.LNKTYPE,
                    ),
                ],
            ),
        )
        for label, entries in cases:
            with self.subTest(case=label):
                tar_path = os.path.join(self.root, f"{label}.tar")
                dst = os.path.join(self.workdir, f"dst_{label}")
                with open(tar_path, "wb") as handle:
                    handle.write(self._build_tar(entries))
                proc = subprocess.run(
                    [sys.executable, "-c", _EXTRACT_TAR_SHIM, tar_path, dst],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn("unsafe archive path", proc.stderr)
                self.assertFalse(os.path.exists(os.path.join(dst, "pack")))
                self.assertFalse(os.path.exists(os.path.join(dst, "sub")))

    def test_extract_tar_shim_unlinks_archive_on_failure(self) -> None:
        """A failing tar shim still removes the uploaded tar archive."""
        tar_path = os.path.join(self.root, "bad.tar")
        dst = os.path.join(self.workdir, "dst_bad")
        with open(tar_path, "wb") as handle:
            handle.write(
                self._build_tar(
                    [
                        self._file_entry(
                            "pack/SKILL.md",
                            _skill_md("bad"),
                        ),
                        self._link_entry(
                            "pack/leak",
                            "../../outside_secret.txt",
                            tarfile.SYMTYPE,
                        ),
                    ],
                ),
            )
        proc = subprocess.run(
            [sys.executable, "-c", _EXTRACT_TAR_SHIM, tar_path, dst],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(proc.returncode, 0)
        self.assertFalse(os.path.exists(tar_path))

    async def test_valid_tar_with_root_dot_and_hardlink_no_warning(
        self,
    ) -> None:
        """Valid tar installs cleanly with PEP 706 data_filter active."""
        payload = self._build_tar(
            [
                self._dir_entry("."),
                self._file_entry("pack/SKILL.md", _skill_md("valid")),
                self._link_entry(
                    "pack/copy.md",
                    "pack/SKILL.md",
                    tarfile.LNKTYPE,
                ),
            ],
        )
        await self.workspace.add_skill_archive(
            _chunks(payload),
            "tar",
            "pack",
        )
        self.assertEqual(
            [skill.name for skill in await self.workspace.list_skills()],
            ["valid"],
        )

        # Verify neither shim emits Python 3.14 tarfile DeprecationWarning.
        for label, cmd_builder in (
            (
                "archive_shim",
                lambda p, d: [
                    sys.executable,
                    "-W",
                    "default",
                    "-c",
                    _EXTRACT_ARCHIVE_SHIM,
                    p,
                    d,
                    "tar",
                    "100000",
                ],
            ),
            (
                "tar_shim",
                lambda p, d: [
                    sys.executable,
                    "-W",
                    "default",
                    "-c",
                    _EXTRACT_TAR_SHIM,
                    p,
                    d,
                ],
            ),
        ):
            with self.subTest(shim=label):
                tar_path = os.path.join(self.root, f"ok_{label}.tar")
                dst = os.path.join(self.root, f"ok_dst_{label}")
                with open(tar_path, "wb") as handle:
                    handle.write(payload)
                proc = subprocess.run(
                    cmd_builder(tar_path, dst),
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn("DeprecationWarning", proc.stderr)
                self.assertTrue(
                    os.path.isfile(os.path.join(dst, "pack", "copy.md")),
                )
