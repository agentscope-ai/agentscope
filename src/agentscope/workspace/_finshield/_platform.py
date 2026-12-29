# -*- coding: utf-8 -*-
"""Platform-specific invocation and execution evidence for FinShield."""
import json
import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Runtime:
    """Installed-runtime inputs, without installation or policy changes."""

    executable: str
    policy_path: str | None
    python: str
    platform: str

    def __post_init__(self) -> None:
        if self.platform not in {"win32", "darwin", "linux"}:
            raise ValueError("FinShield supports Windows, macOS and Linux")
        if not all((self.executable, self.python)):
            raise ValueError(
                "FinShield runtime and Python are required",
            )

    def argv(
        self,
        worker: str,
        arguments: list[str],
        *,
        live: bool = False,
    ) -> list[str]:
        """Build a native CLI invocation without interpolating shell text."""
        argv = [self.executable]
        if not live:
            argv.append("--json")
        if self.platform != "win32" and self.policy_path is not None:
            argv.extend(["--policy", self.policy_path])
        argv.append("run")
        if self.platform == "win32" and self.policy_path is not None:
            argv.extend(["--yaml-path", self.policy_path])
        mode = "pipe-inherit" if self.platform == "win32" else "inherit"
        argv.extend(
            [
                "--stdio",
                mode if live else "capture",
                "--",
                self.python,
                "-I",
                "-c",
                worker,
                *arguments,
            ],
        )
        return argv

    @staticmethod
    def environment() -> dict[str, str]:
        """Keep OS inputs; omit host model and publisher credentials."""
        names = {
            "PATH",
            "PATHEXT",
            "SYSTEMROOT",
            "SYSTEMDRIVE",
            "WINDIR",
            "COMSPEC",
            "HOME",
            "USER",
            "USERNAME",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
            "PROGRAMDATA",
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "COMMONPROGRAMFILES",
            "TEMP",
            "TMP",
            "TMPDIR",
            "LANG",
            "LC_ALL",
            "LC_CTYPE",
            "VIRTUAL_ENV",
            "FINSAFE_CONFIG",
            "FINSAFE_CONFIG_DIR",
            "FINSAFE_POLICIES_DIR",
            "FINSAFE_BWRAP_USERNS",
            "FINSAFE_BWRAP_HARDEN_ARGV",
            "FINSAFE_BWRAP_SECCOMP",
            "FINSAFE_BWRAP_SECCOMP_PROFILE",
            "FINSAFE_HELPER_PATH",
            "FINSAFE_SUPERVISOR_PATH",
            "FINSAFE_LANDLOCK_SHIM_PATH",
            "FINSAFE_HELPER_ALLOWED_CGROUP_ROOT",
        }
        result = {
            key: value
            for key, value in os.environ.items()
            if key.upper() in names
        }
        result.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
        return result

    def unwrap(self, output: bytes) -> Any:
        """Verify native execution evidence before accepting worker output."""
        try:
            outer = json.loads(output)["envelope"]
            inner = outer["inner"]
            evidence = inner["attestation"]
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                "FinShield did not attest native execution",
            ) from error
        expected = {
            "win32": "windows_appcontainer",
            "darwin": "macos_seatbelt_sandbox_exec",
            "linux": "linux_bubblewrap",
        }[self.platform]
        undegraded = evidence.get("degraded_execution") is False
        if self.platform == "darwin":
            # Public macOS 0.12.9 attests the requested/actual tier instead
            # of the common degraded_execution field. Require affirmative
            # unchanged tier and the actual enforced launcher/profile below.
            if "degraded_execution" not in evidence:
                undegraded = (
                    evidence.get("requested_tier") == "b"
                    and evidence.get("actual_tier") == "b"
                )
        valid = (
            evidence.get("backend") == expected
            and undegraded
            and outer.get("fallback_used") is False
        )
        if self.platform == "darwin":
            digest = evidence.get("seatbelt_profile_digest")
            valid = (
                valid
                and evidence.get("seatbelt_mode") == "enforce"
                and evidence.get("sandbox_status") == "sandbox_exec_launched"
                and outer.get("resolved_host_profile") == "mac-seatbelt"
                and isinstance(digest, str)
                and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is not None
            )
        if self.platform == "linux":
            valid = (
                valid
                and evidence.get("seccomp_mode") == "enforce"
                and evidence.get("userns_mode") in {"on", "map"}
                and evidence.get("boundary_class") == "namespace_kernel"
            )
        if not valid:
            raise RuntimeError(
                "FinShield did not attest the required native boundary",
            )
        if inner.get("timed_out"):
            raise TimeoutError(
                "FinShield native policy timeout: "
                + str(inner.get("termination_reason", "")),
            )
        if inner.get("exit_code") != 0:
            raise RuntimeError(
                inner.get("stderr") or "FinShield worker failed",
            )
        try:
            reply = json.loads(inner["stdout"])
        except (KeyError, TypeError, ValueError) as error:
            raise RuntimeError(
                "FinShield returned an invalid worker result",
            ) from error
        if reply.get("confined") is not True:
            raise RuntimeError("FinShield worker did not confirm confinement")
        if "error" in reply:
            detail = reply["error"]
            types = {
                "PermissionError": PermissionError,
                "FileNotFoundError": FileNotFoundError,
                "IsADirectoryError": IsADirectoryError,
                "NotADirectoryError": NotADirectoryError,
                "ValueError": ValueError,
            }
            kind = types.get(detail["type"], OSError)
            if issubclass(kind, OSError):
                raise kind(detail.get("errno") or 0, detail["message"])
            raise kind(detail["message"])
        return reply["value"]
