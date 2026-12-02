# -*- coding: utf-8 -*-
"""Permission rule model for tool usage."""
from collections.abc import Iterable

from pydantic import BaseModel, Field

from ._types import PermissionBehavior
from .._utils._mcp_tool_names import MCPToolTarget


class PermissionRule(BaseModel):
    """Permission rule for tool usage.

    A permission rule defines whether a specific tool or tool operation
    should be allowed, denied, or require user confirmation. The
    rule_content field has different semantics depending on the tool_name:

    - For "Bash": rule_content is a substring pattern matched against the
      command Example: rule_content="npm install" matches "npm install express"

    - For "Write"/"Read": rule_content is a glob pattern matched against file
      paths Example: rule_content="src/**" matches "src/main.py"

    - For other tools: rule_content is a tool-specific filter pattern
    """

    tool_name: str
    """The name of the tool this rule applies to (e.g., "Bash",
    "Write", "Read")."""

    mcp_target: MCPToolTarget | None = Field(
        default=None,
        exclude_if=lambda value: value is None,
    )
    """The MCP identity this rule was granted for, when known."""

    rule_content: str | None
    """Optional filter pattern - semantics depend on tool_name."""

    behavior: PermissionBehavior
    """The permission behavior ("allow", "deny", or "ask")."""

    source: str
    """Where this rule originated from (e.g., "userSettings",
    "projectSettings")."""

    def bind_to_tool(
        self,
        name: str,
        target: MCPToolTarget | None,
        suggestions: Iterable["PermissionRule"] = (),
    ) -> "PermissionRule":
        """Bind a name-only rule when its originating call is known."""
        if target is None or self.mcp_target is not None:
            return self
        if self.tool_name == name or any(
            r.tool_name == self.tool_name and r.mcp_target == target
            for r in suggestions
        ):
            return self.model_copy(update={"mcp_target": target})
        return self
