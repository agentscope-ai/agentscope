# -*- coding: utf-8 -*-
"""Provider-facing names for a single MCP server's tool catalog."""
import hashlib
import re
import string
from collections import Counter
from collections.abc import Iterable
from itertools import product
from typing import NamedTuple


class MCPToolTarget(NamedTuple):
    """The upstream identity of a tool within a registered group."""

    group: str
    server: str
    name: str

    def may_have_alias(self, alias: str) -> bool:
        """Whether any historical catalog could assign this legacy name."""
        prefix = f"mcp__{self.server}__"
        if not alias.startswith(prefix):
            return False
        suffix = alias[len(prefix) :]
        base = _sanitize_mcp_tool_name(self.name)
        if suffix in (self.name, base):
            return True
        if base == self.name:
            return False
        stem, width = _collision_suffix(self.server, base)
        return (
            suffix.startswith(stem)
            and len(suffix) == len(stem) + width
            and _sanitize_mcp_tool_name(suffix) == suffix
        )


def _collision_suffix(server: str, base: str) -> tuple[str, int]:
    """Return the shared shape of hashed aliases and their fallbacks."""
    budget = max(1, 64 - len(f"mcp__{server}__"))
    width = min(8, budget)
    return f"{base}_"[: budget - width], width


def _sanitize_mcp_tool_name(name: str) -> str:
    """Replace characters outside the provider's tool-name alphabet."""
    return re.sub(r"[^a-zA-Z0-9_-]", "x", name)


def _mcp_tool_aliases(server: str, names: Iterable[str]) -> dict[str, str]:
    """Return replacements only for colliding, non-provider-safe names."""
    bases = {name: _sanitize_mcp_tool_name(name) for name in names}
    counts = Counter(bases.values())
    reserved = set(counts)
    aliases = {}
    for name, base in sorted(bases.items()):
        if name == base or counts[base] == 1:
            continue
        stem, width = _collision_suffix(server, base)
        digest = hashlib.sha256(name.encode()).hexdigest()
        alias = stem + digest[:width]
        if alias in reserved:
            # A server can already have a legal tool named like our alias.
            alphabet = string.ascii_letters + string.digits + "_-"
            for tail in product(alphabet, repeat=width):
                alias = stem + "".join(tail)
                if alias not in reserved:
                    break
            else:
                raise ValueError(f"No unique MCP tool name for {name!r}.")
        aliases[name] = alias
        reserved.add(alias)
    return aliases
