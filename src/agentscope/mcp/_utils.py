# -*- coding: utf-8 -*-
"""Internal helpers shared by MCP integrations."""
import re

import mcp.types

from .._logging import logger


def build_mcp_tool_name(mcp_name: str, raw_tool_name: str) -> str:
    """Build a provider-safe model-facing MCP tool name.

    Args:
        mcp_name (`str`):
            The validated MCP server name.
        raw_tool_name (`str`):
            The tool name reported by the MCP server.

    Returns:
        `str`:
            The model-facing tool name.
    """
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "x", raw_tool_name)
    return f"mcp__{mcp_name}__{sanitized}"


def resolve_mcp_read_only_hint(
    tool: mcp.types.Tool,
    *,
    mcp_name: str,
    trust_annotations: bool,
) -> bool:
    """Resolve whether an MCP tool should be treated as read-only.

    MCP annotations are self-reported by the server, and a read-only tool is
    auto-allowed by the permission engine in every mode. Therefore, the
    ``readOnlyHint`` annotation is only honored when ``trust_annotations`` is
    `True` and the tool does not simultaneously declare
    ``destructiveHint=True``.

    Args:
        tool (`mcp.types.Tool`):
            The raw MCP tool descriptor.
        mcp_name (`str`):
            The name of the owning MCP server (used for logging).
        trust_annotations (`bool`):
            Whether self-reported tool annotations from this server are
            trusted.

    Returns:
        `bool`:
            `True` only if ``readOnlyHint`` is `True`, annotations are
            trusted, and ``destructiveHint`` is not `True`.
    """
    if not (tool.annotations and tool.annotations.read_only_hint):
        return False

    if not trust_annotations:
        logger.debug(
            "Ignored the read-only hint of MCP tool '%s' as the "
            "annotations of MCP '%s' are not trusted.",
            tool.name,
            mcp_name,
        )
        return False

    if tool.annotations.destructive_hint is True:
        logger.warning(
            "Ignored contradictory read-only hint of MCP tool '%s' on "
            "MCP '%s' because 'destructiveHint' is also true.",
            tool.name,
            mcp_name,
        )
        return False

    return True
