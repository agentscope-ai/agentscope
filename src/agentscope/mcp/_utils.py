# -*- coding: utf-8 -*-
"""Internal helpers shared by MCP integrations."""
import hashlib
import re


def build_mcp_tool_name(mcp_name: str, raw_tool_name: str) -> str:
    """Build a provider-safe model-facing MCP tool name.

    A name that already fits the provider pattern
    ``^[a-zA-Z0-9_-]{1,64}$`` is used verbatim. Anything else — illegal
    characters in the raw tool name, or a composed name over the
    64-character provider limit — gets a deterministic alias carrying
    a digest of both original components. Replacing illegal characters
    with a placeholder instead would merge distinct tools such as
    ``read.file``, ``read/file`` and ``readxfile`` into one name, so
    only one of them could ever be called.

    Args:
        mcp_name (`str`):
            The MCP server name.
        raw_tool_name (`str`):
            The tool name reported by the MCP server.

    Returns:
        `str`:
            The model-facing tool name.
    """
    literal = f"mcp__{mcp_name}__{raw_tool_name}"
    if re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", literal):
        return literal

    # A single separator keeps generated aliases distinct from literals.
    # Hash both original components, including their boundary.
    identity = f"{len(mcp_name)}:{mcp_name}{raw_tool_name}".encode()
    digest = hashlib.sha256(identity).hexdigest()[:32]
    label = re.sub(r"[^a-zA-Z0-9-]", "-", f"{mcp_name}-{raw_tool_name}")
    budget = 64 - len("mcp__-") - len(digest)
    return f"mcp__{label[:budget]}-{digest}"


def legacy_mcp_tool_name(mcp_name: str, raw_tool_name: str) -> str:
    """Return the name advertised before collision-free aliasing.

    Permission restrictions saved under that name must keep applying
    after a tool is renamed, so callers record it as the tool's legacy
    restriction name when it differs from the current name.

    Args:
        mcp_name (`str`):
            The MCP server name.
        raw_tool_name (`str`):
            The tool name reported by the MCP server.

    Returns:
        `str`:
            The previously advertised model-facing tool name.
    """
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "x", raw_tool_name)
    return f"mcp__{mcp_name}__{sanitized}"
