# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Discovery/default-policy tests; native enforcement is tested separately."""
import json
import os
import sys
import tempfile
from dataclasses import replace
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from agentscope.workspace import FinShieldBackend, FinShieldWorkspace
from agentscope.workspace._finshield import _discovery
from agentscope.workspace._finshield._platform import Runtime


class DiscoveryTest(TestCase):
    """Normal installation defaults remain overridable and fail clearly."""

    def test_explicit_executable_wins_over_environment(self) -> None:
        """A custom installation is never silently replaced."""
        with patch.dict(os.environ, {"FINSHIELD_EXECUTABLE": "environment"}):
            self.assertEqual(_discovery.executable_path("custom"), "custom")
            self.assertEqual(_discovery.executable_path(None), "environment")

    def test_missing_runtime_explains_custom_installation(self) -> None:
        """Discovery cannot turn an absent runtime into ordinary execution."""
        with patch.dict(os.environ, {}, clear=True), patch(
            "shutil.which",
            return_value=None,
        ), patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(FileNotFoundError, "executable="):
                _discovery.executable_path(None)

    def test_windows_installed_product_precedes_stale_path(self) -> None:
        """An old standalone executable on PATH must not shadow the product."""
        with patch.dict(os.environ, {}, clear=True), patch(
            "sys.platform",
            "win32",
        ), patch.object(Path, "is_file", return_value=True), patch(
            "shutil.which",
            return_value="old-finsafe",
        ):
            selected = _discovery.executable_path(None)
        self.assertTrue(selected.endswith("finsafe.exe"))
        self.assertIn("FinSAFE", selected)

    def test_path_installation_is_found(self) -> None:
        """Unix and alternate installations use the normal PATH entry."""
        with patch.dict(os.environ, {}, clear=True), patch(
            "sys.platform",
            "linux",
        ), patch("shutil.which", return_value="/installed/finsafe"):
            self.assertEqual(
                _discovery.executable_path(None),
                "/installed/finsafe",
            )

    def test_only_application_policy_is_discovered(self) -> None:
        """An unrelated app's policy cannot become the new app's default."""
        with tempfile.TemporaryDirectory() as root:
            policies = Path(root) / "policies"
            policies.mkdir()
            (policies / "deerflow.yaml").write_text("other", encoding="utf-8")
            with patch.dict(
                os.environ,
                {"FINSAFE_CONFIG_DIR": root},
                clear=True,
            ), patch("sys.platform", "linux"):
                self.assertIsNone(_discovery.policy_path(None))
                app = policies / "agentscope.yaml"
                app.write_text("selected", encoding="utf-8")
                self.assertEqual(_discovery.policy_path(None), str(app))
                self.assertEqual(
                    _discovery.policy_path("custom.yaml"),
                    os.path.abspath("custom.yaml"),
                )

    def test_native_windows_cli_owns_default_policy(self) -> None:
        """No adapter-selected policy file is needed for prepared Windows."""
        argv = Runtime("finsafe", None, "python", "win32").argv("worker", [])
        self.assertNotIn("--yaml-path", argv)
        self.assertNotIn("--policy", argv)

    def test_zero_argument_workspace_uses_current_python(self) -> None:
        """A usable installation needs no path arguments in SDK code."""
        with patch.dict(os.environ, {}, clear=True), patch.object(
            _discovery,
            "executable_path",
            return_value=sys.executable,
        ), patch.object(
            _discovery,
            "policy_path",
            return_value=None,
        ), patch.object(
            _discovery,
            "workspace_root",
            return_value=tempfile.gettempdir(),
        ):
            workspace = FinShieldWorkspace()
        self.assertEqual(
            workspace._configured_backend.runtime.python,
            sys.executable,
        )
        self.assertNotEqual(workspace.workdir, os.getcwd())

    def test_unix_default_is_private_scoped_and_temporary(self) -> None:
        """Bootstrap prepares app data and keeps control policy outside it."""
        with tempfile.TemporaryDirectory() as root, patch.dict(
            os.environ,
            {},
            clear=True,
        ):
            workdir = Path(root) / "data"
            with patch.object(_discovery, "policy_path", return_value=None):
                backend = FinShieldBackend(
                    executable=sys.executable,
                    workdir=str(workdir),
                )
            backend.runtime = replace(backend.runtime, platform="linux")
            self.assertFalse(workdir.exists())
            with backend.runtime_context() as runtime:
                path = Path(runtime.policy_path)
                policy = json.loads(path.read_text(encoding="utf-8"))
                self.assertNotEqual(path.parent, workdir)
                self.assertEqual(
                    policy["filesystem"]["read_write_paths"],
                    [str(workdir)],
                )
                self.assertFalse(policy["degrade"]["allow_fallback"])
                self.assertFalse(
                    policy["filesystem"]["skip_default_deny_read"],
                )
            self.assertFalse(path.exists())

    def test_default_policy_preserves_interpreter_symlink_chain(self) -> None:
        """Venv launchers need every intermediate executable spelling."""
        with tempfile.TemporaryDirectory() as root:
            base = Path(root)
            launchers = [
                base / name / "python" for name in ("venv", "opt", "real")
            ]
            for launcher in launchers:
                launcher.parent.mkdir()
            launchers[2].touch()
            try:
                alias = base / "linked-prefix"
                alias.symlink_to(launchers[1].parent, target_is_directory=True)
                launchers[1].symlink_to(launchers[2])
                launchers[0].symlink_to(alias / "python")
            except OSError:
                self.skipTest("symlink creation unavailable")
            with patch.object(_discovery, "policy_path", return_value=None):
                backend = FinShieldBackend(
                    executable=sys.executable,
                    python=str(launchers[0]),
                    workdir=str(base / "data"),
                )
            backend.runtime = replace(backend.runtime, platform="linux")
            with backend.runtime_context() as runtime:
                policy = json.loads(
                    Path(runtime.policy_path).read_text(encoding="utf-8"),
                )
                self.assertIn(
                    str(alias),
                    policy["filesystem"]["read_only_paths"],
                )
                self.assertIn("/proc", policy["filesystem"]["read_only_paths"])
                for launcher in launchers:
                    self.assertIn(
                        str(launcher.parent.resolve()),
                        policy["filesystem"]["read_only_paths"],
                    )

    def test_custom_policy_is_never_rewritten(self) -> None:
        """Default preparation does not edit a selected policy or its scope."""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "custom.yaml"
            path.write_bytes(b"owned policy")
            workdir = Path(root) / "not-created"
            backend = FinShieldBackend(
                executable=sys.executable,
                policy_path=str(path),
                workdir=str(workdir),
            )
            with backend.runtime_context() as runtime:
                self.assertEqual(runtime.policy_path, str(path))
                self.assertEqual(path.read_bytes(), b"owned policy")
            self.assertFalse(workdir.exists())
