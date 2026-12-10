# -*- coding: utf-8 -*-
"""Build the Docker gateway wheel from the development host's package."""

import os
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import distribution
from pathlib import Path


def _stage_installed_wheel(source: Path) -> None:
    """Collect installed wheel contents, excluding installer-owned files."""
    dist = distribution("agentscope")
    for entry in dist.files or ():
        root = entry.parts[0]
        if root == "agentscope":
            if "__pycache__" in entry.parts or entry.suffix == ".pyc":
                continue
        elif root.startswith("agentscope-") and root.endswith(".dist-info"):
            if entry.name in {
                "RECORD",
                "INSTALLER",
                "REQUESTED",
                "direct_url.json",
                "uv_cache.json",
            }:
                continue
        else:
            continue
        target = source / entry
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dist.locate_file(entry), target)


def development_wheel(package: Path) -> tuple[str, bytes]:
    """Return a reproducible wheel from a checkout or an installed wheel."""
    with tempfile.TemporaryDirectory(prefix="as-dev-wheel-") as directory:
        root = Path(directory)
        source = root / "source"
        source.mkdir()
        project = package.parent.parent
        if (
            package.parent.name == "src"
            and (project / "pyproject.toml").is_file()
        ):
            for name in ("pyproject.toml", "README.md", "LICENSE"):
                shutil.copy2(project / name, source / name)
            shutil.copytree(
                package,
                source / "src" / "agentscope",
                ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
            )
            command = [
                sys.executable,
                "-c",
                "from setuptools.build_meta import build_wheel; "
                "import sys; build_wheel(sys.argv[1])",
                str(root),
            ]
        else:
            _stage_installed_wheel(source)
            command = [
                sys.executable,
                "-m",
                "wheel",
                "pack",
                ".",
                "-d",
                str(root),
            ]
        result = subprocess.run(
            command,
            cwd=source,
            env={**os.environ, "SOURCE_DATE_EPOCH": "315532800"},
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise RuntimeError(
                f"Cannot build the development wheel: {result.stderr}",
            )
        (wheel,) = root.glob("*.whl")
        return wheel.name, wheel.read_bytes()
