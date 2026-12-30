# -*- coding: utf-8 -*-
"""The local skill loader class."""
import asyncio
import os

import aiofiles
import aiofiles.ospath
import frontmatter

from ._base import SkillLoaderBase
from .._logging import logger
from .._utils._common import _normalize_local_path
from ..skill import Skill


def _find_skill_md(
    directory: str,
    filenames: list[str] | None = None,
) -> str | None:
    """Locate the SKILL.md file in *directory*, case-insensitively.

    Returns the path of the actual file, or ``None`` when the directory
    contains no skill manifest under any casing of ``SKILL.md``.
    """
    if filenames is None or "SKILL.md" in filenames:
        path = os.path.join(directory, "SKILL.md")
        if os.path.isfile(path):
            return path
    if filenames is None:
        try:
            filenames = os.listdir(directory)
        except OSError:
            return None
    for name in sorted(n for n in filenames if n.lower() == "skill.md"):
        path = os.path.join(directory, name)
        if os.path.isfile(path):
            return path
    return None


class LocalSkillLoader(SkillLoaderBase):
    """The skill loader that loads skills from a local directory."""

    def __init__(self, directory: str, scan_subdir: bool = False) -> None:
        """Initialize the loader with the directory.

        Args:
            directory (`str`):
                The directory to load skills from.
            scan_subdir (`bool`, defaults to False):
                Whether to scan subdirectories. Defaults to False (only
                scan current directory).
        """
        self.directory = _normalize_local_path(directory)
        self.scan_subdir = scan_subdir
        self._cache: dict[str, Skill] = {}

    async def _load_single_skill(self, skill_md_path: str) -> Skill | None:
        """Load a single skill from its discovered manifest.

        Args:
            skill_md_path (`str`): The path to the skill manifest.

        Returns:
            `Skill | None`: A Skill object or None if loading failed.
        """
        skill_root = os.path.dirname(skill_md_path)

        try:
            # Get file modification time
            updated_at = await aiofiles.ospath.getmtime(skill_md_path)

            # Check cache: if cached skill exists and updated_at matches,
            # return cached
            if skill_md_path in self._cache:
                cached_skill = self._cache[skill_md_path]
                if cached_skill.updated_at == updated_at:
                    return cached_skill

            # Read and parse SKILL.md
            async with aiofiles.open(
                skill_md_path,
                "r",
                # ``utf-8-sig`` also accepts a byte order mark. Windows
                # editors commonly write one, and it would otherwise hide
                # the opening front matter delimiter.
                encoding="utf-8-sig",
            ) as f:
                content_str = await f.read()
                content = frontmatter.loads(content_str)

            name = content.get("name")
            description = content.get("description")

            # YAML may parse these fields as a list/dict/number, and a
            # whitespace-only string is truthy; both count as missing
            # rather than being stringified into a skill name.
            if (
                not isinstance(name, str)
                or not name.strip()
                or not isinstance(description, str)
                or not description.strip()
            ):
                logger.warning(
                    "SKILL.md in %s is missing required fields "
                    "(name or description). Skipping.",
                    skill_root,
                )
                return None

            skill = Skill(
                name=name,
                description=description,
                dir=skill_root,
                markdown=content.content,
                updated_at=updated_at,
            )

            # Update cache
            self._cache[skill_md_path] = skill

            return skill

        except Exception as e:
            logger.warning(
                "Failed to load skill from %s: %s",
                skill_root,
                str(e),
            )
            return None

    async def list_skills(self) -> list[Skill]:
        """List all the available skills from the directory.

        This method will:
        1. Search for SKILL.md in the current directory
        2. If scan_subdir is True, search for SKILL.md in all subdirectories
        3. Load all SKILL.md files concurrently

        Returns:
            `list[Skill]`: A list of Skill objects.
        """
        try:
            # Check if directory exists
            if not await aiofiles.ospath.isdir(self.directory):
                logger.warning(
                    "Skill directory %s does not exist.",
                    self.directory,
                )
                return []

            def _find_manifests() -> list[str]:
                """Find manifest paths before starting concurrent reads."""
                root_manifest = _find_skill_md(self.directory)
                paths = [root_manifest] if root_manifest else []

                if self.scan_subdir:
                    for root, dirnames, filenames in os.walk(self.directory):
                        if root != self.directory:
                            manifest = _find_skill_md(root, filenames)
                            if manifest:
                                paths.append(manifest)
                        # os.walk does not descend into symlinked
                        # directories, so check their manifests directly
                        # without following them any further.
                        for dirname in dirnames:
                            path = os.path.join(root, dirname)
                            if os.path.islink(path):
                                manifest = _find_skill_md(path)
                                if manifest:
                                    paths.append(manifest)

                return paths

            manifests = await asyncio.to_thread(_find_manifests)

            if not manifests:
                logger.info(
                    "No SKILL.md files found in %s",
                    self.directory,
                )
                return []

            # Load all skills concurrently
            tasks = [self._load_single_skill(path) for path in manifests]
            results = await asyncio.gather(*tasks, return_exceptions=True)

            # Filter out None results and exceptions
            skills: list = []
            for i, result in enumerate(results):
                if isinstance(result, Exception):
                    logger.warning(
                        "Failed to load skill from %s: %s",
                        manifests[i],
                        str(result),
                    )
                elif result is not None:
                    skills.append(result)

            return skills

        except Exception as e:
            logger.warning(
                "Failed to list skills from directory %s: %s",
                self.directory,
                str(e),
            )
            return []
