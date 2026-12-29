# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for the shared workspace skill installers."""
import asyncio
import io
import os
import sys
import tarfile
import tempfile
from collections.abc import AsyncIterator
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from agentscope.tool import LocalBackend
from agentscope.workspace import AgentPurgedError, WorkspaceBase


class _BareWorkspace(WorkspaceBase):  # pylint: disable=abstract-method
    """A workspace using the shared skill installers over a local backend.

    ``LocalWorkspace`` overrides both installers with its indexed variant;
    this subclass keeps the base implementations reachable without a sandbox.
    """

    def __init__(self, workdir: str) -> None:
        """Bind a local backend over ``workdir``."""
        super().__init__()
        self.workdir = workdir
        self._backend = LocalBackend()

    async def initialize(self) -> None:
        """Nothing to provision for this workspace."""

    async def close(self) -> None:
        """Nothing to release for this workspace."""

    @property
    def _python_command(self) -> str:
        """Run the installer shims with this interpreter."""
        return sys.executable

    async def _equip_partition(self, agent_id: str | None) -> str:
        """Return the partition without copying the seed template."""
        partition = self._skill_partition(agent_id)
        os.makedirs(partition, exist_ok=True)
        return partition


class TestWorkspaceBaseSkillInstall(IsolatedAsyncioTestCase):
    """Front-matter validation in the shared (sandboxed) installers."""

    @staticmethod
    def _write_skill(root: str, body: str) -> str:
        """Write a skill directory with ``body`` as its SKILL.md."""
        path = os.path.join(root, "demo")
        os.makedirs(path)
        with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write(body)
        return path

    async def test_add_skill_rejects_missing_frontmatter(self) -> None:
        """A skill without name/description is refused, not silently lost."""
        with tempfile.TemporaryDirectory() as workdir:
            with tempfile.TemporaryDirectory() as src:
                skill_dir = self._write_skill(
                    src,
                    "---\nname: demo\n---\n\nNo description.\n",
                )
                workspace = _BareWorkspace(workdir)

                with self.assertRaisesRegex(
                    ValueError,
                    "missing or malformed",
                ):
                    await workspace.add_skill(skill_dir)

                self.assertEqual(await workspace.list_skills(), [])

    async def test_add_skill_accepts_valid_frontmatter(self) -> None:
        """The validation does not reject a complete skill."""
        with tempfile.TemporaryDirectory() as workdir:
            with tempfile.TemporaryDirectory() as src:
                skill_dir = self._write_skill(
                    src,
                    "---\nname: demo\ndescription: d\n---\n\nBody.\n",
                )
                workspace = _BareWorkspace(workdir)

                await workspace.add_skill(skill_dir)

                self.assertEqual(
                    [skill.name for skill in await workspace.list_skills()],
                    ["demo"],
                )

    async def test_add_skill_archive_rejects_missing_frontmatter(
        self,
    ) -> None:
        """An archive without usable front matter is not installed."""
        with tempfile.TemporaryDirectory() as workdir:
            buffer = io.BytesIO()
            with tarfile.open(fileobj=buffer, mode="w") as archive:
                data = b"---\nname: demo\n---\n\nNo description.\n"
                info = tarfile.TarInfo("demo/SKILL.md")
                info.size = len(data)
                archive.addfile(info, io.BytesIO(data))

            async def stream() -> AsyncIterator[bytes]:
                """Yield the archive in one chunk."""
                yield buffer.getvalue()

            workspace = _BareWorkspace(workdir)
            with self.assertRaisesRegex(ValueError, "missing or malformed"):
                await workspace.add_skill_archive(stream(), "tar", "demo")

            self.assertEqual(await workspace.list_skills(), [])

    async def test_installs_for_a_purged_agent_are_refused(self) -> None:
        """Both shared installers recheck the purge under the skill lock.

        ``_BareWorkspace`` equips without the purge check, which stands in
        for an install that equipped just before the agent was purged.
        """
        valid = "---\nname: demo\ndescription: d\n---\n\nBody.\n"
        with tempfile.TemporaryDirectory() as workdir:
            with tempfile.TemporaryDirectory() as src:
                skill_dir = self._write_skill(src, valid)
                buffer = io.BytesIO()
                with tarfile.open(fileobj=buffer, mode="w") as archive:
                    data = valid.encode()
                    info = tarfile.TarInfo("demo/SKILL.md")
                    info.size = len(data)
                    archive.addfile(info, io.BytesIO(data))

                async def stream() -> AsyncIterator[bytes]:
                    """Yield the archive in one chunk."""
                    yield buffer.getvalue()

                workspace = _BareWorkspace(workdir)
                await workspace.purge_agent(agent_id="A")

                with self.assertRaises(AgentPurgedError):
                    await workspace.add_skill(skill_dir, agent_id="A")
                with self.assertRaises(AgentPurgedError):
                    await workspace.add_skill_archive(
                        stream(),
                        "tar",
                        "demo",
                        agent_id="A",
                    )

                partition = workspace._skill_partition("A")
                self.assertEqual(os.listdir(partition), [])

    async def test_equip_does_not_recreate_a_purged_partition(self) -> None:
        """The shared equip step serialises with the purge and refuses it.

        A purge issued while the equip shim runs waits for it and then
        deletes what it created; later calls do not equip again.
        """
        with tempfile.TemporaryDirectory() as workdir:
            workspace = _SeededWorkspace(workdir)
            partition = workspace._skill_partition("A")
            entered = asyncio.Event()
            release = asyncio.Event()
            exec_shell = workspace._backend.exec_shell

            async def gated_exec(command: list[str], **kwargs: Any) -> Any:
                """Hold the equip shim until the test releases it."""
                if partition in command:
                    entered.set()
                    await release.wait()
                return await exec_shell(command, **kwargs)

            with patch.object(workspace._backend, "exec_shell", gated_exec):
                listing = asyncio.create_task(
                    workspace.list_skills(agent_id="A"),
                )
                purge = None
                try:
                    await asyncio.wait_for(entered.wait(), 5)
                    purge = asyncio.create_task(
                        workspace.purge_agent(agent_id="A"),
                    )
                    # Give an unsynchronised purge time to finish first.
                    await asyncio.wait({purge}, timeout=0.2)
                finally:
                    release.set()
                    await asyncio.wait_for(listing, 5)
                    if purge is not None:
                        await asyncio.wait_for(purge, 5)

            self.assertFalse(os.path.exists(partition))
            self.assertEqual(await workspace.list_skills(agent_id="A"), [])
            self.assertFalse(os.path.exists(partition))


class _SeededWorkspace(_BareWorkspace):  # pylint: disable=abstract-method
    """A bare workspace that equips partitions the shared way."""

    async def _equip_partition(self, agent_id: str | None) -> str:
        """Use the shared equip step instead of the bare shortcut."""
        return await WorkspaceBase._equip_partition(self, agent_id)


class TestWorkspaceBaseRemoveSkill(IsolatedAsyncioTestCase):
    """``remove_skill`` finds skills outside the default partition."""

    @staticmethod
    def _write_skill(root: str) -> str:
        """Write ``<root>/demo`` with complete front matter."""
        path = os.path.join(root, "demo")
        os.makedirs(path)
        with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write("---\nname: demo\ndescription: d\n---\n\nBody.\n")
        return path

    async def test_remove_skill_searches_every_partition(self) -> None:
        """A skill owned by an agent partition is removed by name alone.

        ``remove_skill(agent_id=None)`` documents that it searches every
        partition, but it only listed the default one, so a skill owned
        by an agent was reported as missing.
        """
        with tempfile.TemporaryDirectory() as workdir:
            with tempfile.TemporaryDirectory() as src:
                workspace = _BareWorkspace(workdir)
                await workspace.add_skill(
                    self._write_skill(src),
                    agent_id="agent-a",
                )
                self.assertEqual(
                    len(await workspace.list_skills(agent_id="agent-a")),
                    1,
                )

                await workspace.remove_skill("demo")

                self.assertEqual(
                    await workspace.list_skills(agent_id="agent-a"),
                    [],
                )

    async def test_remove_skill_still_reports_unknown_names(self) -> None:
        """An unknown name raises, as documented, after the sweep."""
        with tempfile.TemporaryDirectory() as workdir:
            workspace = _BareWorkspace(workdir)
            await workspace.list_skills(agent_id="agent-a")
            with self.assertRaisesRegex(KeyError, "not found"):
                await workspace.remove_skill("demo")


class TestWorkspaceBaseSkillSeed(IsolatedAsyncioTestCase):
    """``skill_paths`` reach the seed template without losing entries."""

    @staticmethod
    def _write_skill(root: str, name: str) -> str:
        """Write ``<root>/demo`` with *name* in its front matter."""
        path = os.path.join(root, "demo")
        os.makedirs(path)
        with open(os.path.join(path, "SKILL.md"), "w", encoding="utf-8") as f:
            f.write(f"---\nname: {name}\ndescription: d\n---\n\nBody.\n")
        return path

    async def test_seed_keeps_same_named_skill_directories(self) -> None:
        """Two source dirs named ``demo`` both reach the seed template.

        The seed is a tar archive, and a tar member is identified by its
        name: seeding both under ``demo`` makes the extractor overwrite
        the first skill with the second, so one of them disappears
        without a word.
        """
        with tempfile.TemporaryDirectory() as workdir:
            with tempfile.TemporaryDirectory() as src:
                first = self._write_skill(os.path.join(src, "one"), "one")
                second = self._write_skill(os.path.join(src, "two"), "two")
                workspace = _BareWorkspace(workdir)
                workspace.skill_paths = [first, second]

                await workspace._setup_skills()

                backend = workspace.get_backend()
                seed = workspace._skill_seed_dir
                seeded = []
                for entry in await backend.list_dir(seed):
                    skill_md = backend.join_path(seed, entry, "SKILL.md")
                    if await backend.file_exists(skill_md):
                        raw = await backend.read_file(skill_md)
                        seeded.append(raw.decode("utf-8"))
                self.assertEqual(len(seeded), 2)
                self.assertTrue(any("name: one" in text for text in seeded))
                self.assertTrue(any("name: two" in text for text in seeded))
