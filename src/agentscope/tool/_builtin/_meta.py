# -*- coding: utf-8 -*-
"""The meta tool class."""
from typing import Any, List

from pydantic import Field, create_model
from jinja2 import Template

from .._tool_group import ToolGroup
from ...permission import (
    PermissionContext,
    PermissionDecision,
    PermissionBehavior,
    PermissionRule,
)
from .._response import ToolChunk
from .._base import ToolBase, ToolMiddlewareBase
from ...exception import DeveloperOrientedException
from ...message import TextBlock, ToolResultState
from ...state import AgentState


class ResetTools(ToolBase):
    """A meta tool allows agent to self-manage its equipped tools by
    activating or deactivating tool groups dynamically."""

    name: str = "reset_tools"
    description: str = (
        "This tool allows you to reset your equipped tools based on your "
        "current task requirements. These tools are organized into different "
        "groups, and you can activate/deactivate them by specifying the "
        "boolean values for each group in the input.\n\n"
        "**Important: The input booleans are the final state of their "
        "corresponding tool groups, not incremental changes.** Any group not "
        "explicitly set to True will be deactivated, regardless of its "
        "previous state.\n\n"
        "**Best practice**: Actively manage your tool groups——activate only "
        "what you need for the current task, and promptly deactivate groups "
        "as soon as they are no longer needed to conserve context space.\n\n"
        "This tool will return the usage instructions for the activated tool "
        "groups, which you **MUST pay attention to and follow**. You can "
        "also reuse this tool to re-check the instructions."
    )
    is_mcp: bool = False
    is_read_only: bool = False
    is_concurrency_safe: bool = True
    is_external_tool: bool = False
    is_state_injected: bool = True

    def __init__(
        self,
        groups: list[ToolGroup],
        response_template: str,
        middlewares: List[ToolMiddlewareBase] | None = None,
    ) -> None:
        """Initialize the meta tool with the current tool groups."""
        super().__init__(middlewares=middlewares)
        self.groups = groups
        self.response_template = response_template

    @property
    def input_schema(self) -> dict[str, Any]:  # type: ignore[override]
        """Dynamically generate the input schema based on the current
        available tool groups."""
        fields = {}
        for group in self.groups:
            if group.name == "basic":
                continue
            fields[group.name] = (
                bool,
                Field(
                    default=False,
                    description=group.description,
                ),
            )

        model = create_model("_DynamicModel", **fields)
        schema = model.model_json_schema()
        return schema

    def _activating_groups(self, tool_input: dict[str, Any]) -> List[str]:
        """Names of non-basic groups this input would activate."""
        return [
            group.name
            for group in self.groups
            if group.name != "basic" and tool_input.get(group.name) is True
        ]

    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Gate non-basic group activations behind the permission engine.

        Activations fall through (``PASSTHROUGH``) so allow rules and the
        mode fallback govern them like any other operation; pure
        deactivations (and the basic group) stay ``ALLOW`` — tightening
        the permission surface is not an escalation.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data for this invocation.
            context (`PermissionContext`):
                The permission context for this invocation.

        Returns:
            `PermissionDecision`:
                ``PASSTHROUGH`` if any non-basic group is being activated,
                ``ALLOW`` otherwise.
        """
        if self._activating_groups(tool_input):
            return PermissionDecision(
                behavior=PermissionBehavior.PASSTHROUGH,
                message="ResetTools requests group activation.",
            )
        return PermissionDecision(
            behavior=PermissionBehavior.ALLOW,
            message=(
                "The meta tool call does not activate any "
                "non-basic tool group."
            ),
        )

    def get_permission_inputs(
        self,
        tool_input: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Split activations into per-group inputs.

        Each activated non-basic group becomes one input, so allow rules
        must cover every activated group while deny/ask rules match any
        of them (mirrors how ``Bash`` splits compound commands).
        """
        activations = self._activating_groups(tool_input)
        if not activations:
            return [tool_input]
        return [{name: True} for name in activations]

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        """Match tool-name-level rules and per-group rules.

        ``None`` matches every invocation; otherwise the rule content
        must name a group being activated by this input.
        """
        if rule_content is None:
            return True
        return rule_content in self._activating_groups(tool_input)

    async def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Suggest one per-group allow rule per activated group.

        Group-granular suggestions avoid the tool-wide wildcard that
        would silently allow activating every other non-basic group.
        """
        return [
            PermissionRule(
                tool_name=self.name,
                rule_content=name,
                behavior=PermissionBehavior.ALLOW,
                source="suggested",
            )
            for name in self._activating_groups(tool_input)
        ]

    async def call(
        self,
        _agent_state: AgentState,
        **kwargs: Any,
    ) -> ToolChunk:
        """Activate or deactivate tool groups based on the input arguments,
        and return their usage instructions."""
        if _agent_state is None:
            raise DeveloperOrientedException(
                "Error: ResetTools requires state to be provided.",
            )

        # First verify the existence of the given group names
        unexist_groups: list[str] = []
        cur_groups: list[str] = [
            _.name for _ in self.groups if _.name != "basic"
        ]
        for key in kwargs:
            if key not in cur_groups:
                unexist_groups.append(key)

        if unexist_groups:
            return ToolChunk(
                content=[
                    TextBlock(
                        text=(
                            "Invalid group name(s): "
                            f"{', '.join(unexist_groups)}. The current "
                            f"available groups are: {', '.join(cur_groups)}"
                        ),
                    ),
                ],
                state=ToolResultState.ERROR,
            )

        to_activate = []
        for key, value in kwargs.items():
            if not isinstance(value, bool):
                return ToolChunk(
                    content=[
                        TextBlock(
                            text=f"Invalid arguments: the argument '{key}' "
                            f"should be a bool value, but got {type(value)}.",
                        ),
                    ],
                    state=ToolResultState.ERROR,
                )

            if value:
                to_activate.append(key)

        template = Template(self.response_template)
        activated_groups = [_ for _ in self.groups if _.name in to_activate]
        response = ToolChunk(
            content=[
                TextBlock(
                    text=template.render(groups=activated_groups),
                ),
            ],
            state=ToolResultState.SUCCESS,
        )
        _agent_state.tool_context.activated_groups[:] = to_activate
        return response
