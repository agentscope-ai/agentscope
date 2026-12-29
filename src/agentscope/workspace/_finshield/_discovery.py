# -*- coding: utf-8 -*-
"""Local installation discovery and application-owned workspace defaults."""
import os
import shutil
import sys
from pathlib import Path
from uuid import uuid4


def executable_path(value: str | None) -> str:
    """Honor overrides; otherwise find the installed native CLI."""
    selected = (
        value if value is not None else os.getenv("FINSHIELD_EXECUTABLE")
    )
    if selected is not None:
        if not selected.strip():
            raise ValueError("FinShield executable must not be empty")
        return selected
    candidates = []
    if sys.platform == "win32":
        candidates.append(
            Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
            / "FinSAFE"
            / "finsafe.exe",
        )
    # Prefer the installed Windows product over a stale CLI elsewhere on PATH.
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("finsafe")
    if found:
        return found
    candidates = (
        [Path.home() / ".local" / "bin" / "finsafe"]
        if sys.platform != "win32"
        else []
    )
    if sys.platform == "darwin":
        candidates += [
            Path("/opt/homebrew/bin/finsafe"),
            Path("/usr/local/bin/finsafe"),
        ]
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise FileNotFoundError(
        "FinShield was not found. Install FinShield, or pass executable= "
        "when using a custom installation path.",
    )


def policy_path(value: str | None) -> str | None:
    """Select an explicit application policy; never guess another app's one."""
    selected = (
        value if value is not None else os.getenv("FINSHIELD_POLICY_PATH")
    )
    if selected is not None:
        if not selected.strip():
            raise ValueError("FinShield policy_path must not be empty")
        return os.path.abspath(selected)
    if sys.platform == "win32":
        # The native CLI owns discovery of its prepared Effective YAML.
        return None
    configured = os.getenv("FINSAFE_POLICIES_DIR")
    if configured:
        directory = Path(configured)
    else:
        config = os.getenv("FINSAFE_CONFIG_DIR")
        directory = (
            Path(config)
            if config
            else Path(os.getenv("XDG_CONFIG_HOME") or Path.home() / ".config")
            / "finsafe"
        ) / "policies"
    for name in ("agentscope.yaml", "agentscope.json"):
        candidate = directory / name
        if candidate.is_file():
            return str(candidate.absolute())
    return None


def workspace_root() -> str:
    """Keep application data separate from the interpreter and package code."""
    if sys.platform == "win32":
        root = Path.home() / "Documents" / "Default Project" / "agentscope"
    elif sys.platform == "darwin":
        root = Path.home() / "Library" / "Application Support" / "AgentScope"
        root /= "FinShield"
    else:
        root = Path(os.getenv("XDG_DATA_HOME") or Path.home() / ".local/share")
        root = root / "agentscope" / "finshield"
    return str(root.absolute())


def workspace_path(value: str | None) -> str:
    """Use a caller directory or allocate a distinct persistent workspace."""
    selected = value if value is not None else os.getenv("FINSHIELD_WORKDIR")
    if selected is not None:
        if not selected.strip():
            raise ValueError("FinShield workdir must not be empty")
        return os.path.abspath(selected)
    return os.path.join(workspace_root(), uuid4().hex)
