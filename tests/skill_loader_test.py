# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Test cases for LocalSkillLoader."""
import os
import tempfile
import shutil
import time
from dataclasses import asdict
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from utils import AnyValue

from agentscope.skill import LocalSkillLoader
from agentscope.skill._local_loader import _find_skill_md


class SkillLoaderTest(IsolatedAsyncioTestCase):
    """Test cases for LocalSkillLoader."""

    async def asyncSetUp(self) -> None:
        """Set up test fixtures."""
        # Create a temporary directory for testing
        self.test_dir = tempfile.mkdtemp()

        # Create test SKILL.md files
        # 1. Root level skill
        self.root_skill_content = """---
name: root_skill
description: A skill in the root directory
---

This is the root skill content.
"""
        with open(
            os.path.join(self.test_dir, "SKILL.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(self.root_skill_content)

        # 2. Subdirectory skill
        self.subdir1 = os.path.join(self.test_dir, "subdir1")
        os.makedirs(self.subdir1)
        self.subdir1_skill_content = """---
name: subdir1_skill
description: A skill in subdirectory 1
---

This is the subdir1 skill content.
"""
        with open(
            os.path.join(self.subdir1, "SKILL.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(self.subdir1_skill_content)

        # 3. Nested subdirectory skill
        self.subdir2 = os.path.join(self.test_dir, "subdir1", "subdir2")
        os.makedirs(self.subdir2)
        self.subdir2_skill_content = """---
name: subdir2_skill
description: A skill in nested subdirectory 2
---

This is the subdir2 skill content.
"""
        with open(
            os.path.join(self.subdir2, "SKILL.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(self.subdir2_skill_content)

    async def asyncTearDown(self) -> None:
        """Clean up test fixtures."""
        # Remove the temporary directory
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

    async def test_nonexistent_skill(self) -> None:
        """Test loading from a directory without SKILL.md."""
        # Create a directory without SKILL.md
        empty_dir = tempfile.mkdtemp()
        try:
            loader = LocalSkillLoader(empty_dir, scan_subdir=False)
            skills = await loader.list_skills()
            self.assertEqual(len(skills), 0)
        finally:
            shutil.rmtree(empty_dir)

    async def test_non_string_or_blank_frontmatter_is_skipped(
        self,
    ) -> None:
        """Non-string or blank name/description counts as missing.

        YAML parses ``name: [a, b]`` as a list and
        ``description: {x: 1}`` as a dict; stringifying them loaded a
        skill literally named ``"['a', 'b']"``. A whitespace-only
        value is truthy, so it passed the missing-field check too.
        """
        manifests = {
            "valid": "name: valid_skill\ndescription: A valid skill",
            "list_name": "name: [a, b]\ndescription: A valid skill",
            "dict_description": "name: dict_skill\ndescription: {x: 1}",
            "blank_name": 'name: "   "\ndescription: A valid skill',
            "blank_description": 'name: blank_skill\ndescription: "   "',
        }
        with tempfile.TemporaryDirectory() as test_dir:
            for dirname, frontmatter in manifests.items():
                skill_dir = os.path.join(test_dir, dirname)
                os.makedirs(skill_dir)
                with open(
                    os.path.join(skill_dir, "SKILL.md"),
                    "w",
                    encoding="utf-8",
                ) as f:
                    f.write(f"---\n{frontmatter}\n---\nbody")

            skills = await LocalSkillLoader(
                test_dir,
                scan_subdir=True,
            ).list_skills()
            self.assertEqual(
                [skill.name for skill in skills],
                ["valid_skill"],
            )

    async def test_subdir_skill_md_case_insensitive(self) -> None:
        """A ``skill.md`` in any casing is found in subdirectories.

        The subdirectory scan compared filenames case-sensitively, so a
        manifest written as ``skill.md`` -- common on case-insensitive
        filesystems such as Windows and macOS -- was silently skipped
        while the same casing at the scan root was loaded.
        """
        with tempfile.TemporaryDirectory() as test_dir:
            sub = os.path.join(test_dir, "lowercase_skill")
            os.makedirs(sub)
            with open(
                os.path.join(sub, "skill.md"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(
                    "---\n"
                    "name: lowercase_skill\n"
                    "description: A skill with a lowercase manifest\n"
                    "---\nbody",
                )

            skills = await LocalSkillLoader(
                test_dir,
                scan_subdir=True,
            ).list_skills()
            self.assertEqual(
                {skill.name for skill in skills},
                {"lowercase_skill"},
            )

    def test_manifest_precedence(self) -> None:
        """Prefer the canonical name, then sort remaining casing variants."""
        for entries, expected in (
            (["skill.md", "SKILL.MD", "SKILL.md"], "SKILL.md"),
            (["skill.md", "Skill.md"], "Skill.md"),
        ):
            with self.subTest(entries=entries):
                with patch("os.path.isfile", return_value=True):
                    self.assertEqual(
                        _find_skill_md(self.test_dir, entries),
                        os.path.join(self.test_dir, expected),
                    )

    async def test_scan_without_listdir(self) -> None:
        """Read a known root path and reuse names from the directory walk."""
        os.rename(
            os.path.join(self.subdir1, "SKILL.md"),
            os.path.join(self.subdir1, "sKiLl.md"),
        )
        with patch("os.listdir", side_effect=PermissionError) as listdir:
            skills = await LocalSkillLoader(
                self.test_dir,
                scan_subdir=True,
            ).list_skills()
        self.assertEqual(
            sorted(skill.name for skill in skills),
            ["root_skill", "subdir1_skill", "subdir2_skill"],
        )
        listdir.assert_not_called()

    async def test_skill_md_with_utf8_bom(self) -> None:
        """A byte order mark does not hide the front matter.

        Windows editors such as PowerShell's ``Out-File`` write UTF-8 with
        a leading BOM, which used to make the opening ``---`` invisible so
        the skill was dropped with a "missing required fields" warning.
        """
        body = """---
name: bom_skill
description: A skill saved with a byte order mark
---

This skill is loaded despite the BOM.
"""
        with tempfile.TemporaryDirectory() as skill_dir:
            with open(
                os.path.join(skill_dir, "SKILL.md"),
                "wb",
            ) as f:
                f.write(b"\xef\xbb\xbf" + body.encode("utf-8"))

            skills = await LocalSkillLoader(
                skill_dir,
                scan_subdir=False,
            ).list_skills()

            self.assertEqual(
                [asdict(skill) for skill in skills],
                [
                    {
                        "name": "bom_skill",
                        "description": "A skill saved with a byte order mark",
                        "dir": skill_dir,
                        "markdown": "This skill is loaded despite the BOM.",
                        "updated_at": AnyValue(),
                    },
                ],
            )

    async def test_expanduser_directory(self) -> None:
        """Test that ``~`` is expanded before loading skills."""
        with tempfile.TemporaryDirectory() as home_dir:
            skill_dir = os.path.join(home_dir, "tilde_skill")
            os.makedirs(skill_dir)
            with open(
                os.path.join(skill_dir, "SKILL.md"),
                "w",
                encoding="utf-8",
            ) as f:
                f.write(
                    """---
name: tilde_skill
description: A skill under the user home directory
---

This skill is loaded through a tilde path.
""",
                )

            env = {"HOME": home_dir, "USERPROFILE": home_dir}
            drive, tail = os.path.splitdrive(home_dir)
            if drive:
                env["HOMEDRIVE"] = drive
                env["HOMEPATH"] = tail

            with patch("os.environ", {**os.environ, **env}):
                loader = LocalSkillLoader(
                    os.path.join("~", "tilde_skill"),
                    scan_subdir=False,
                )
                self.assertEqual(loader.directory, os.path.abspath(skill_dir))
                skills = await loader.list_skills()

            self.assertListEqual(
                [
                    {
                        "name": skill.name,
                        "description": skill.description,
                        "dir": skill.dir,
                    }
                    for skill in skills
                ],
                [
                    {
                        "name": "tilde_skill",
                        "description": (
                            "A skill under the user home directory"
                        ),
                        "dir": os.path.abspath(skill_dir),
                    },
                ],
            )

    async def test_scan_subdir_flag_controls_subdirectory_scanning(
        self,
    ) -> None:
        """Test that scan_subdir only controls subdirectory scanning.

        The root directory is always scanned regardless of scan_subdir.
        When scan_subdir=False, only root SKILL.md is loaded.
        When scan_subdir=True, root + all subdirectory SKILL.md files
        are loaded.
        """
        loader_no_scan = LocalSkillLoader(self.test_dir, scan_subdir=False)
        skills_no_scan = await loader_no_scan.list_skills()

        loader_with_scan = LocalSkillLoader(self.test_dir, scan_subdir=True)
        skills_with_scan = await loader_with_scan.list_skills()

        # scan_subdir=False: only root skill
        self.assertEqual(len(skills_no_scan), 1)
        self.assertEqual(skills_no_scan[0].name, "root_skill")

        # scan_subdir=True: root skill + both subdirectory skills
        self.assertEqual(len(skills_with_scan), 3)
        skill_names = {s.name for s in skills_with_scan}
        self.assertIn("root_skill", skill_names)
        self.assertIn("subdir1_skill", skill_names)
        self.assertIn("subdir2_skill", skill_names)

    async def test_load_skill_without_scan_subdir(self) -> None:
        """Test loading skill from root directory only (scan_subdir=False)."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=False)
        skills = await loader.list_skills()

        # Should only load the root skill
        self.assertEqual(len(skills), 1)
        self.assertEqual(skills[0].name, "root_skill")
        self.assertEqual(
            skills[0].description,
            "A skill in the root directory",
        )
        self.assertEqual(skills[0].dir, self.test_dir)
        self.assertIn("This is the root skill content.", skills[0].markdown)
        self.assertIsInstance(skills[0].updated_at, float)
        self.assertGreater(skills[0].updated_at, 0)

    async def test_load_skill_with_scan_subdir(self) -> None:
        """Test loading skills from subdirectories (scan_subdir=True)."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=True)
        skills = await loader.list_skills()

        # Should load all three skills
        self.assertEqual(len(skills), 3)

        # Check skill names
        skill_names = {skill.name for skill in skills}
        self.assertEqual(
            skill_names,
            {"root_skill", "subdir1_skill", "subdir2_skill"},
        )

        # Verify each skill has correct attributes
        for skill in skills:
            self.assertIsInstance(skill.name, str)
            self.assertIsInstance(skill.description, str)
            self.assertIsInstance(skill.dir, str)
            self.assertIsInstance(skill.markdown, str)
            self.assertIsInstance(skill.updated_at, float)
            self.assertGreater(skill.updated_at, 0)

    async def test_cache_tracks_selected_manifest(self) -> None:
        """A different manifest with the same mtime must be read."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=True)
        await loader.list_skills()
        original = os.path.join(self.subdir1, "SKILL.md")
        timestamp = os.stat(original).st_mtime_ns
        os.remove(original)
        replacement = os.path.join(self.subdir1, "Skill.md")
        with open(replacement, "w", encoding="utf-8") as f:
            f.write(self.subdir1_skill_content.replace("subdir1", "new"))
        os.utime(replacement, ns=(timestamp, timestamp))

        skills = await loader.list_skills()
        self.assertEqual(
            sorted(skill.name for skill in skills),
            ["new_skill", "root_skill", "subdir2_skill"],
        )

    async def test_cache_mechanism(self) -> None:
        """Test that cache is used when file is not modified."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=False)

        # First load - should read from file
        skills_first = await loader.list_skills()
        self.assertEqual(len(skills_first), 1)
        first_skill = skills_first[0]

        # Verify cache is populated
        manifest = os.path.join(self.test_dir, "SKILL.md")
        self.assertIn(manifest, loader._cache)
        cached_skill = loader._cache[manifest]
        self.assertEqual(cached_skill.name, first_skill.name)
        self.assertEqual(cached_skill.updated_at, first_skill.updated_at)

        # Second load - should use cache (file not modified)
        skills_second = await loader.list_skills()
        self.assertEqual(len(skills_second), 1)
        second_skill = skills_second[0]

        # Should return the same cached object
        self.assertIs(second_skill, cached_skill)
        self.assertEqual(second_skill.updated_at, first_skill.updated_at)

        # Modify the file
        time.sleep(0.01)  # Ensure different mtime
        modified_content = """---
name: modified_root_skill
description: Modified skill description
---

This is the modified content.
"""
        with open(
            os.path.join(self.test_dir, "SKILL.md"),
            "w",
            encoding="utf-8",
        ) as f:
            f.write(modified_content)

        # Third load - should detect change and reload
        skills_third = await loader.list_skills()
        self.assertEqual(len(skills_third), 1)
        third_skill = skills_third[0]

        # Should have new content
        self.assertEqual(third_skill.name, "modified_root_skill")
        self.assertEqual(third_skill.description, "Modified skill description")
        self.assertIn("This is the modified content.", third_skill.markdown)
        self.assertNotEqual(third_skill.updated_at, first_skill.updated_at)

        # Cache should be updated
        self.assertIn(manifest, loader._cache)
        self.assertEqual(
            loader._cache[manifest].name,
            "modified_root_skill",
        )

    async def test_cache_evicts_deleted_manifests_and_missing_directory(
        self,
    ) -> None:
        """Deleted skill manifests and removed roots must not stay cached."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=True)
        skills = await loader.list_skills()
        self.assertEqual(len(skills), 3)
        subdir1_manifest = os.path.join(self.subdir1, "SKILL.md")
        self.assertIn(subdir1_manifest, loader._cache)

        os.remove(subdir1_manifest)
        skills_after_delete = await loader.list_skills()
        self.assertEqual(len(skills_after_delete), 2)
        self.assertNotIn(subdir1_manifest, loader._cache)

        shutil.rmtree(self.test_dir)
        skills_missing_root = await loader.list_skills()
        self.assertEqual(skills_missing_root, [])
        self.assertEqual(loader._cache, {})

    async def test_cache_evicts_entry_when_reloaded_manifest_becomes_invalid(
        self,
    ) -> None:
        """An invalid edit must evict the previously cached skill entry."""
        loader = LocalSkillLoader(self.test_dir, scan_subdir=False)
        manifest = os.path.join(self.test_dir, "SKILL.md")

        skills = await loader.list_skills()
        self.assertEqual(len(skills), 1)
        self.assertIn(manifest, loader._cache)

        time.sleep(0.01)
        with open(manifest, "w", encoding="utf-8") as f:
            f.write("---\ndescription: missing name\n---\nbody\n")

        reloaded = await loader.list_skills()
        self.assertEqual(reloaded, [])
        self.assertNotIn(manifest, loader._cache)
