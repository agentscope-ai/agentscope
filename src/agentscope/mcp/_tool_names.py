# -*- coding: utf-8 -*-
"""Provider-facing names for a single MCP server's tool catalog."""
import hashlib
import re
import string
from collections import Counter
from collections.abc import Iterable
from itertools import product


def _sanitize_mcp_tool_name(name: str) -> str:
    """Replace characters outside the provider's tool-name alphabet."""
    return re.sub(r"[^a-zA-Z0-9_-]", "x", name)


def _mcp_tool_aliases(server: str, names: Iterable[str]) -> dict[str, str]:
    """Return replacements only for colliding, non-provider-safe names."""
    bases = {name: _sanitize_mcp_tool_name(name) for name in names}
    counts = Counter(bases.values())
    reserved = set(counts)
    aliases = {}
    budget = max(1, 64 - len(f"mcp__{server}__"))
    for name, base in sorted(bases.items()):
        if name == base or counts[base] == 1:
            continue
        width = min(8, budget)
        stem = f"{base}_"[: budget - width]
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
