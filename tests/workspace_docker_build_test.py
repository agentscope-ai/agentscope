# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Tests for the Docker build context, which needs no Docker daemon."""
import shutil
import tempfile
import unittest
from collections.abc import AsyncIterator
from importlib.metadata import Distribution
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from zipfile import ZipFile

from agentscope.workspace._utils import UV_VERSION
from agentscope.workspace._docker._docker_workspace import DockerWorkspace
from agentscope.workspace._docker import _make_dockerfile
from agentscope.workspace._docker._dev_wheel import development_wheel
from agentscope.workspace._docker._make_dockerfile import (
    prepare_build_context,
)


class DockerGatewayInstallTest(unittest.TestCase):
    """The gateway image installs agentscope without its dependencies."""

    def setUp(self) -> None:
        self.enterContext(
            patch.object(_make_dockerfile, "__version__", "2.0.13"),
        )

    def test_gateway_script_comes_from_installed_package(self) -> None:
        """Install the host release and take the gateway from that package."""
        context, _, payloads = prepare_build_context()
        self.addCleanup(shutil.rmtree, context)
        dockerfile = (context / "Dockerfile").read_text("utf-8")
        self.assertNotIn("_mcp_gateway_app.py", payloads)
        self.assertIn(
            "ARG AGENTSCOPE_PACKAGE=agentscope==2.0.13\n",
            dockerfile,
        )
        self.assertIn(
            "RUN cp .venv/lib/python*/site-packages/agentscope/"
            "workspace/_mcp_gateway/_mcp_gateway_app.py "
            "./_mcp_gateway_app.py",
            dockerfile,
        )

    def test_dev_image_tracks_version_and_source(self) -> None:
        """Only identical development wheel inputs can reuse the image."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        repo = Path(__file__).resolve().parents[1]
        for name in ("pyproject.toml", "README.md", "LICENSE"):
            shutil.copy2(repo / name, root / name)
        package = root / "src" / "agentscope"
        package.mkdir(parents=True)
        (package / "__init__.py").touch()
        self.enterContext(
            patch.object(
                _make_dockerfile,
                "development_wheel",
                side_effect=lambda _: development_wheel(package),
            ),
        )
        tags = []
        for version, content in (
            ("2.0.14dev", b"first"),
            ("2.0.14dev", b"first"),
            ("2.0.15dev", b"first"),
            ("2.0.15dev", b"second"),
        ):
            (package / "_version.py").write_text(
                f'__version__ = "{version}"\n',
                encoding="utf-8",
            )
            (package / "gateway.py").write_bytes(content)
            with patch.object(_make_dockerfile, "__version__", version):
                context, tag, payloads = prepare_build_context()
            self.addCleanup(shutil.rmtree, context)
            tags.append(tag)
            (wheel,) = context.glob("*.whl")
            self.assertEqual(wheel.read_bytes(), payloads[wheel.name])
            with ZipFile(wheel) as archive:
                self.assertEqual(
                    archive.read("agentscope/gateway.py"),
                    content,
                )
            dockerfile = (context / "Dockerfile").read_text("utf-8")
            self.assertIn(
                f"COPY {wheel.name} /tmp/{wheel.name}\n"
                f"RUN uv pip install --no-deps --reinstall /tmp/{wheel.name}",
                dockerfile,
            )
        self.assertEqual(tags[0], tags[1])
        self.assertEqual(len(set(tags)), 3)

    def test_installed_dev_wheel(self) -> None:
        """An installed development package needs no source checkout."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        package = root / "agentscope"
        package.mkdir()
        (package / "__init__.py").write_bytes(b"# installed")
        info = root / "agentscope-1.dev0.dist-info"
        info.mkdir()
        (info / "METADATA").write_bytes(b"Name: agentscope\nVersion: 1.dev0\n")
        (info / "WHEEL").write_bytes(
            b"Wheel-Version: 1.0\nTag: py3-none-any\n",
        )
        (info / "direct_url.json").write_bytes(b"{}")
        entries = sorted(
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file()
        )
        (info / "RECORD").write_text(
            "".join(f"{name},,\n" for name in entries),
            encoding="utf-8",
        )
        with patch(
            "agentscope.workspace._docker._dev_wheel.distribution",
            return_value=Distribution.at(info),
        ):
            name, data = development_wheel(package)
            self.assertEqual(development_wheel(package), (name, data))
        self.assertEqual(name, "agentscope-1.dev0-py3-none-any.whl")
        with ZipFile(BytesIO(data)) as archive:
            self.assertEqual(
                sorted(archive.namelist()),
                sorted(
                    [
                        "agentscope/__init__.py",
                        f"{info.name}/METADATA",
                        f"{info.name}/RECORD",
                        f"{info.name}/WHEEL",
                    ],
                ),
            )

    def test_pip_install_lines(self) -> None:
        """Only requirements.txt is installed with dependencies."""
        ctx_dir, _, _ = prepare_build_context()
        dockerfile = (ctx_dir / "Dockerfile").read_text(encoding="utf-8")
        shutil.rmtree(ctx_dir, ignore_errors=True)
        self.assertListEqual(
            [
                line
                for line in dockerfile.splitlines()
                if line.startswith("RUN uv pip install")
            ],
            [
                "RUN uv pip install -r /root/.agentscope/requirements.txt",
                'RUN uv pip install --no-deps "$AGENTSCOPE_PACKAGE"',
            ],
        )

    def test_certificate_requirements(self) -> None:
        """Update gateway certificates without modifying system Python."""
        ctx_dir, _, copy_files = prepare_build_context()
        try:
            self.assertEqual(
                sorted(copy_files),
                ["_glob_helper.py", "requirements.txt"],
            )
            requirements = (ctx_dir / "requirements.txt").read_text(
                encoding="utf-8",
            )
            dockerfile = (ctx_dir / "Dockerfile").read_text(encoding="utf-8")
            self.assertIn("certifi>=2026.10.19\n", requirements)
            self.assertIn(
                f"https://astral.sh/uv/{UV_VERSION}/install.sh",
                dockerfile,
            )
            self.assertNotIn("uv pip install --system", dockerfile)
            self.assertNotIn("--break-system-packages", dockerfile)
            self.assertIn("update-ca-certificates", dockerfile)
            self.assertNotIn("| env", dockerfile)
        finally:
            shutil.rmtree(ctx_dir)

    def test_uv_version_changes_image_tag(self) -> None:
        """Changing the installer pin invalidates the generated image tag."""
        ctx_dir, original_tag, _ = prepare_build_context()
        self.addCleanup(shutil.rmtree, ctx_dir)
        with patch(
            "agentscope.workspace._docker._make_dockerfile.UV_VERSION",
            "0.13.5",
        ):
            updated_dir, updated_tag, _ = prepare_build_context()
        self.addCleanup(shutil.rmtree, updated_dir)
        self.assertNotEqual(original_tag, updated_tag)
        self.assertIn(
            "https://astral.sh/uv/0.13.5/install.sh",
            (updated_dir / "Dockerfile").read_text(encoding="utf-8"),
        )


class DockerBuildCompatibilityTest(unittest.IsolatedAsyncioTestCase):
    """Builds preserve local image support and normal layer caching."""

    async def test_local_base_does_not_force_pull_or_disable_cache(
        self,
    ) -> None:
        """A local-only base must not require access to a registry."""
        workspace = DockerWorkspace(
            workspace_id="local-build",
            base_image="local-only:custom",
        )
        workspace._client = MagicMock()
        workspace._client.images.inspect = AsyncMock(side_effect=ValueError)

        async def stream() -> AsyncIterator[dict[str, str]]:
            """Yield one successful Docker build event."""
            yield {"stream": "built"}

        workspace._client.images.build.return_value = stream()
        await workspace._build_or_reuse_image()
        options = workspace._client.images.build.call_args.kwargs
        self.assertNotIn("pull", options)
        self.assertNotIn("nocache", options)

    async def test_current_image_can_be_reused(self) -> None:
        """The changed template yields a new tag; safe cache hits stay fast."""
        workspace = DockerWorkspace(workspace_id="tls-cache")
        workspace._client = MagicMock()
        workspace._client.images.inspect = AsyncMock()
        await workspace._build_or_reuse_image()
        workspace._client.images.build.assert_not_called()
