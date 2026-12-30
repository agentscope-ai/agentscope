# -*- coding: utf-8 -*-
"""The toolkit class for tool calls in AgentScope."""
import asyncio
import builtins
import json
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from typing import (
    Any,
    AsyncGenerator,
    Awaitable,
    Callable,
    Type,
    Generator,
    Sequence,
)

import anyio
import mcp
from jinja2 import Template
from pydantic import (
    BaseModel,
    Field,
    ValidationError,
    create_model,
)
from pydantic_core import to_jsonable_python

from ._builtin import ResetTools, SkillViewer
from ._base import ToolBase
from ._response import ToolResponse, ToolChunk
from ..skill import SkillLoaderBase, Skill
from ._types import RegisteredTool
from .._utils._common import _describe_exception, _json_loads_with_repair
from ..exception import (
    DeveloperOrientedException,
    ModelGenerationError,
    ToolNotFoundError,
    ToolGroupInactiveError,
)
from ..mcp import MCPClient
from ..message import (
    ToolCallBlock,
    TextBlock,
    ToolResultState,
)
from ._tool_group import ToolGroup
from .._logging import logger
from ..state import AgentState


def _tool_input(
    tool: ToolBase,
    call: ToolCallBlock,
    state: AgentState,
) -> tuple[dict, bool]:
    """Repair and validate model input before any trusted injections."""
    kwargs = _json_loads_with_repair(call.input, tool.input_schema)
    # pylint: disable-next=protected-access
    tool._validate_model_input(kwargs)
    inject_state = (
        tool.is_state_injected
        and not tool.is_mcp
        and not tool.is_external_tool
    )
    if inject_state:
        kwargs["_agent_state"] = state
    return kwargs, inject_state


def _is_native_json(value: Any) -> bool:
    """JSON encoding can silently coerce tuples and non-string keys."""
    kind = type(value)
    if kind is list:
        return all(_is_native_json(item) for item in value)
    if kind is dict:
        return all(
            type(key) is str and _is_native_json(item)
            for key, item in value.items()
        )
    return value is None or kind in (str, int, float, bool)


def _dispatch_arguments(
    tool: ToolBase,
    final: dict,
    state: AgentState | None,
    *,
    middleware: bool,
) -> tuple[dict, dict, dict, str | None]:
    """Snapshot execution values and project public arguments for approval."""
    public, injected = (
        # pylint: disable-next=protected-access
        tool._dispatch_inputs(final)
        if middleware
        else (final, {})
    )
    if state is not None:
        injected["_agent_state"] = state
    # Middleware can retain references while the reviewer awaits.
    arguments = deepcopy(
        {k: v for k, v in public.items() if k not in injected},
    )
    projected = {}
    if not middleware:
        return arguments, injected, projected, None
    for name, value in arguments.items():
        if _is_native_json(value):
            continue
        try:
            public = to_jsonable_python(value, by_alias=True)
            projected[name] = value, json.dumps(public, sort_keys=True)
            arguments[name] = public
        except Exception:
            raise ValueError("Invalid public tool arguments") from None
    key = json.dumps(arguments, sort_keys=True, allow_nan=False)
    return arguments, injected, projected, key


def _approved_arguments(
    tool: ToolBase,
    arguments: dict,
    projected: dict,
    injected: dict,
) -> dict:
    """Rebuild unchanged typed inputs, respecting edits to each field."""
    result = {**arguments, **injected}
    for name, (original, key) in projected.items():
        if name in arguments and key == json.dumps(
            arguments[name],
            sort_keys=True,
        ):
            # pylint: disable-next=protected-access
            result[name] = tool._checked_argument(
                name,
                arguments[name],
                original,
            )
    return result


def _separate_mcp_items(tool: ToolBase, chunk: ToolChunk) -> ToolChunk:
    """Separate complete items for both events and accumulation."""
    if not tool.is_mcp or len(chunk.content) < 2:
        return chunk

    content = chunk.content.copy()
    for index, block in enumerate(content):
        if (
            index > 0
            and isinstance(block, TextBlock)
            and isinstance(content[index - 1], TextBlock)
        ):
            content[index] = block.model_copy(
                update={"text": f"\n{block.text}"},
            )
    return chunk.model_copy(update={"content": content})


def _describe_tool_error(error: Exception) -> str:
    """Hide lazy item errors raised inside a tool or its output stream."""

    def is_item_error(exc: BaseException) -> bool:
        # Pydantic uses this title for deferred Iterable item validation.
        return (
            isinstance(exc, ValidationError)
            and exc.title == "ValidatorIterator"
        )

    if is_item_error(error) or (
        isinstance(error, builtins.BaseExceptionGroup)
        and error.subgroup(is_item_error)
    ):
        return "Invalid iterable argument"
    return _describe_exception(error)


# pylint: disable=line-too-long
DEFAULT_META_TOOL_RESPONSE_TEMPLATE = """{% if groups | length == 0 %}All tool groups are currently deactivated.{% else %}The currently activated tool group(s): {{ groups | map(attribute='name') | join(', ') }}.{% if groups | selectattr('instructions', 'ne', None) | list | length > 0 %}
<tool-instructions>
The tool instructions are a collection of suggestions, rules and notifications about how to use the tools in the activated groups.
{% for group in groups %}{% if group.instructions %}<group name="{{ group.name }}">{{ group.instructions }}</group>{% endif %}{% endfor %}
</tool-instructions>{% endif %}{% endif %}"""  # noqa: E501


DEFAULT_SKILL_INSTRUCTION = """<agent-skills>
Skills are a collection of instructions, scripts, and resources to extend your capabilities.

**IMPORTANT**: Skills are NOT tools, and you cannot call a skill directly. To use a skill, you MUST use the `{{ skill_viewer }}` tool to read the skill's full instructions, and then follow those instructions to use the tools and resources provided by the skill.

# Available Skills:{% for skill in skills %}
<skill>
<name>{{ skill.name }}</name>
<description>{{ skill.description }}</description>
<dir>{{ skill.dir }}</dir>
</skill>{% endfor %}
</agent-skills>
"""  # noqa: E501


_TOOL_DISCOVERY_SCOPE: ContextVar[
    dict[int, tuple[MCPClient, tuple[object, ...], list[ToolBase]]] | None
] = ContextVar("agentscope_tool_discovery_scope", default=None)


class Toolkit:
    """Toolkit is the core module to register, manage and delete tool
    functions, MCP clients, Agent skills in AgentScope.

    About tool functions:

    - Register and parse JSON schemas from their docstrings automatically.
    - Group-wise tools management, and agentic tools activation/deactivation.
    - Extend the tool function JSON schema dynamically with Pydantic BaseModel.
    - Tool function execution with unified streaming interface.

    About MCP clients:

    - Register tool functions from MCP clients directly.
    - Client-level tool functions removal.

    About Agent skills:

    - Register agent skills from the given directory.
    - Provide prompt for the registered skills to the agent.
    """

    def __init__(
        self,
        tools: list[ToolBase] | None = None,
        skills_or_loaders: Sequence[str | Skill | SkillLoaderBase]
        | None = None,
        mcps: list[MCPClient] | None = None,
        tool_groups: list[ToolGroup] | None = None,
        meta_tool_response_template: str = DEFAULT_META_TOOL_RESPONSE_TEMPLATE,
        skill_instruction_template: str = DEFAULT_SKILL_INSTRUCTION,
    ) -> None:
        """Initialize the toolkit.

        Args:
            tools (`list[ToolBase] | None`, optional):
                The tool objects that belong to the "basic" tool group.
            skills_or_loaders (`list[str | Skill | SkillLoaderBase] | None`, \
            optional):
                The agent skill directories to be registered in the "basic"
                tool group.
            mcps (`list[MCPClient] | None`, optional):
                The mcp clients to be registered in the "basic" tool group.
            tool_groups (`list[ToolGroup] | None`, optional):
                The tool groups to be registered.
            meta_tool_response_template (`str`, optional):
                The template for meta tool responses.
            skill_instruction_template (`str`):
                A Jinja2 template for generating the agent skill instruction.
        """

        if tool_groups is not None and any(
            _.name == "basic" for _ in tool_groups
        ):
            raise ValueError(
                "The 'basic' tool group is reserved for the default tool "
                "group. Don't include 'basic' in the tool_groups argument "
                "when you also provide tools, skills or mcps in the "
                "constructor.",
            )

        self.tool_groups = [
            ToolGroup(
                name="basic",
                tools=tools or [],
                skills_or_loaders=skills_or_loaders or [],
                mcps=mcps or [],
            ),
        ] + (tool_groups or [])

        # Check name conflict for tool groups
        if len(set(_.name for _ in self.tool_groups)) != len(
            self.tool_groups,
        ):
            raise ValueError(
                "Tool groups must not contain duplicate tool groups.",
            )

        # The stateful MCP clients should be initialized already
        for group in self.tool_groups:
            for client in group.mcps:
                if client.is_stateful and not client.is_connected:
                    raise ValueError(
                        f"The MCP client '{client.name}' is stateful, but "
                        f"not connected.",
                    )

        self.meta_tool_response_template = meta_tool_response_template
        self.skill_instruction_template = skill_instruction_template

        self.builtin_meta_tool = RegisteredTool(
            tool=ResetTools(
                # An inference value for groups so that it can generate the
                # corresponding input schema.
                groups=self.tool_groups,
                response_template=meta_tool_response_template,
            ),
        )

        self.builtin_skill_viewer = RegisteredTool(
            tool=SkillViewer(
                get_skills_method=self._get_available_skills,
            ),
        )

    async def get_tool_schemas(
        self,
        groups: list[str] | None = None,
    ) -> list[dict]:
        """Get the JSON schemas of the currently available tool functions
        based on the given activated tool groups.

        .. note:: The preset keyword arguments is removed from the JSON
         schema, and the extended model is applied if it is set.

        Args:
            groups (`list[str] | None`, optional):
                A list of group names to filter the tool function. The "basic"
                group will always be included regardless of the filter. If not
                provided, only the "basic" group will be included.

        Example:
            .. code-block:: JSON
                :caption: Example of tool function JSON schemas

                [
                    {
                        "type": "function",
                        "function": {
                            "name": "google_search",
                            "description": "Search on Google.",
                            "parameters": {
                                "type": "object",
                                "properties": {
                                    "query": {
                                        "type": "string",
                                        "description": "The search query."
                                    }
                                },
                                "required": ["query"]
                            }
                        }
                    },
                    ...
                ]

        Returns:
            `list[dict]`:
                A list of function JSON schemas.
        """
        function_schemas = []

        # Get all available tools
        tools_dict = await self._get_available_tools(groups)
        for tool in tools_dict.values():
            function_schemas.append(tool.get_tool_schema())

        return function_schemas

    @contextmanager
    def tool_discovery_scope(self) -> Generator[None, None, None]:
        """Reuse unchanged MCP catalogs across one reasoning-acting round."""
        previous = _TOOL_DISCOVERY_SCOPE.get()
        _TOOL_DISCOVERY_SCOPE.set({})
        try:
            yield
        finally:
            # Cleanup may run in another task, where resetting the
            # producer task's ContextVar token would raise.
            _TOOL_DISCOVERY_SCOPE.set(previous)

    async def call_tool(
        self,
        tool_call: ToolCallBlock,
        state: AgentState,
        *,
        before_call: Callable[
            [ToolBase, dict[str, Any]],
            Awaitable[bool | ToolBase],
        ]
        | None = None,
        edit_input: Callable[[ToolBase, dict], dict | None] | None = None,
    ) -> AsyncGenerator[ToolChunk | ToolResponse, None]:
        """Call the tool function, return the incremental tool result in
        a ToolChunk stream, and finally return the complete tool result in a
        ToolResponse object. **Note the accumulation process occurs within this
        function, so the tool functions only need to return/yield the
        ToolChunk objects in an incremental manner.**

        Args:
            tool_call (`ToolCallBlock`):
                A tool call block.
            state (`AgentState`):
                The current agent state, used to state injection.
            before_call:
                Optional dispatch check on the resolved tool and repaired
                arguments. Return a bound tool to execute it, true to use the
                resolved tool, or false to stop before invocation. Tool
                middleware may retry the same call after an exception
                before the first tool or middleware output. Each attempt
                is checked again.
            edit_input:
                Project a confirmed edit before checking the effective input.
                A changed cache key restarts lookup at the serving layer.

        Yields:
            `ToolChunk | ToolResponse`:
                The incremental tool result in a ToolChunk stream, and finally
                the complete tool result in a ToolResponse object.
        """
        tool_response = ToolResponse(id=tool_call.id)

        try:
            tool_func = await self.check_tool_available(
                tool_call.name,
                state.tool_context.activated_groups,
            )
        except (ToolGroupInactiveError, ToolNotFoundError) as exc:
            chunk = ToolChunk(
                content=[TextBlock(text=exc.message)],
                state=ToolResultState.ERROR,
            )
            yield chunk
            yield tool_response.append_chunk(chunk)
            return

        # Async function
        try:
            kwargs, inject_state = _tool_input(tool_func, tool_call, state)
            middleware = getattr(tool_func, "_middlewares", [])
            edit_applied = False
            dispatched = None
            permitted = None
            published = False

            async def prepare(
                final: dict,
                cached: bool = False,
            ) -> tuple[dict | None, ToolBase | None]:
                nonlocal dispatched, permitted, edit_applied
                assert before_call is not None
                if published:
                    raise RuntimeError("Tool already dispatched")
                (
                    arguments,
                    injected,
                    projected,
                    input_key,
                ) = _dispatch_arguments(
                    tool_func,
                    final,
                    state if inject_state else None,
                    middleware=bool(middleware),
                )
                approved_key = input_key
                if edit_input is not None and (not edit_applied or dispatched):
                    edited = edit_input(tool_func, arguments)
                    if edited is not None:
                        # pylint: disable-next=protected-access
                        tool_func._validate_model_input(edited)
                        edit_applied = True
                        arguments = edited
                        approved_key = json.dumps(arguments, sort_keys=True)
                        if cached and input_key != approved_key:
                            return {**arguments, **injected}, None
                if middleware:
                    invocation = (tool_func.approval_identity(), approved_key)
                    if dispatched is not None and (
                        cached or not permitted or invocation != dispatched
                    ):
                        raise ValueError("Cannot retry a different tool call")
                    dispatched = invocation
                decision = await before_call(tool_func, arguments)
                permitted = False
                if not isinstance(decision, ToolBase) and not decision:
                    return None, None
                target = (
                    decision if isinstance(decision, ToolBase) else tool_func
                )
                if cached and input_key != json.dumps(
                    arguments,
                    sort_keys=True,
                ):
                    raise ValueError(
                        "Cached result does not match the approved input.",
                    )
                prepared = _approved_arguments(
                    target,
                    arguments,
                    projected,
                    injected,
                )
                permitted = True
                return prepared, target

            if before_call is not None and middleware:
                # pylint: disable-next=protected-access
                res = tool_func._run_middlewares(
                    kwargs,
                    middleware,
                    prepare,
                )
            else:
                if before_call is not None:
                    prepared, target = await prepare(kwargs)
                    if prepared is None or target is None:
                        return
                    tool_func, kwargs = target, prepared
                # pylint: disable-next=protected-access
                res = await tool_func._call_from_json(kwargs)

            if isinstance(res, (ToolChunk, Generator)):
                items = (res,) if isinstance(res, ToolChunk) else res
                for item in items:
                    chunk = _separate_mcp_items(tool_func, item)
                    yield chunk
                    tool_response.append_chunk(chunk)

            # If return an async generator
            elif isinstance(res, AsyncGenerator):
                buffered: list[ToolChunk] = []
                async for item in res:
                    chunk = _separate_mcp_items(tool_func, item)
                    if before_call is not None and permitted is None:
                        # Middleware may stream before reaching the tool.
                        buffered.append(chunk)
                        continue
                    if permitted is False:
                        continue
                    # Progress emitted by middleware also commits the call.
                    published = True
                    for early in buffered:
                        yield early
                        tool_response.append_chunk(early)
                    buffered.clear()
                    yield chunk
                    tool_response.append_chunk(chunk)
                if before_call is not None and permitted is not True:
                    return
                # An approved chain may have buffered only progress chunks.
                for early in buffered:
                    yield early
                    tool_response.append_chunk(early)

            else:
                raise DeveloperOrientedException(
                    "The tool function must return a ToolChunk object, or an "
                    "AsyncGenerator/Generator of ToolChunk objects, "
                    f"but got {type(res)}.",
                )

        except mcp.shared.exceptions.MCPError as e:
            chunk = ToolChunk(
                content=[
                    TextBlock(
                        type="text",
                        text=f"Error occurred when calling MCP tool: {e}",
                    ),
                ],
                state=ToolResultState.ERROR,
            )
            yield chunk
            tool_response.append_chunk(chunk)

        except Exception as e:
            if isinstance(e, DeveloperOrientedException) or (
                isinstance(e, ModelGenerationError)
                and not e.can_retry_and_fallback
            ):
                raise
            # Let the agent decide how to recover. Never rerun the tool here.
            chunk = ToolChunk(
                content=[
                    TextBlock(
                        type="text",
                        text=_describe_tool_error(e),
                    ),
                ],
                state=ToolResultState.ERROR,
            )
            yield chunk
            tool_response.append_chunk(chunk)

        except asyncio.CancelledError:
            chunk = ToolChunk(
                content=[
                    TextBlock(
                        type="text",
                        text="<system-reminder>"
                        "The tool call has been interrupted "
                        "by the user."
                        "</system-reminder>",
                    ),
                ],
                state=ToolResultState.INTERRUPTED,
            )
            yield chunk
            tool_response.append_chunk(chunk)

        # A propagated exception must not publish a successful result.
        yield tool_response

    async def _get_available_skills(
        self,
        groups: list[str] | None = None,
    ) -> dict[str, Skill]:
        """A unified method to collect all skills from the registered skill
        loaders.

        Args:
            groups (`list[str] | None`, optional):
                A list of group names to filter the skill loaders. The "basic"
                group will always be included regardless of the filter. If not
                provided, only the "basic" group will be included.

        Returns:
            `dict[str, Skill]`:
                A dictionary of skill name and their corresponding Skill
                objects.
        """
        groups_filter = ["basic"] + (groups or [])

        skills = OrderedDict()
        for group in self.tool_groups:
            if group.name not in groups_filter:
                continue

            for skill in await group.list_skills():
                if skill.name in skills:
                    logger.warning(
                        "Duplicate skill name '%s' found in group '%s', "
                        "overwriting it.",
                        skill.name,
                        group.name,
                    )
                skills[skill.name] = skill

        return skills

    async def get_skill_instructions(
        self,
        activated_groups: list[str] | None = None,
    ) -> str | None:
        """Get the prompt for all registered agent skills, which can be
        attached to the system prompt for the agent.

        The prompt is consisted of an overall instruction and the detailed
        descriptions of each skill, including its name, description, and
        directory.

        .. note:: If no skill is registered, None will be returned.

        Args:
            activated_groups (`list[str] | None`, optional):
                The currently activated tool groups. If omitted, all groups
                will be included for backwards compatibility.

        Returns:
            `str | None`:
                The combined prompt for registered agent skills, or None
                if no skill is registered.
        """
        if activated_groups is None:
            activated_groups = [_.name for _ in self.tool_groups]

        skills = await self._get_available_skills(
            activated_groups,
        )

        # If no skills were collected, return None
        if len(skills) == 0:
            return None

        # Generate the skill instruction prompt with the template
        template = Template(self.skill_instruction_template)

        return template.render(
            skills=skills.values(),
            skill_viewer=self.builtin_skill_viewer.tool.name,
        )

    async def _get_available_tools(
        self,
        groups: list[str] | None,
        *,
        skill_groups: list[str] | None = None,
    ) -> dict[str, RegisteredTool]:
        """Return the currently available tools based on the given
        activated tool groups. Tools in the ``"basic"`` group are always
        included. When at least one tool group is registered, the built-in
        meta tool is also included.

        .. note:: MCP clients are queried concurrently. Each client's tools
         are sorted by name. Tool group, Python tool and MCP client order
         is preserved.

        Args:
            groups (`list[str]`):
                The list of currently activated tool group names.
            skill_groups (`list[str] | None`):
                Groups with skills already discovered for this lookup.

        Returns:
            `dict[str, RegisteredTool]`:
                The dictionary of available tool name and their corresponding
                RegisteredTool objects.
        """
        available_tools = {}

        # Use the same loader results for visibility and activation hints.
        if skill_groups is None:
            skill_groups = await self._get_skill_group_names(groups)
        if skill_groups:
            available_tools[
                self.builtin_skill_viewer.tool.name
            ] = self.builtin_skill_viewer

        # Builtin meta tool is only included when there is at least one tool
        # group
        if (
            len(self.tool_groups) == 1
            and self.tool_groups[0].name != "basic"
            or len(self.tool_groups) > 1
        ):
            available_tools[
                self.builtin_meta_tool.tool.name
            ] = self.builtin_meta_tool

        async def _list_mcp_tools(
            group_name: str,
            client: MCPClient,
        ) -> tuple[str, list[ToolBase]]:
            """Isolate discovery failures to the affected client."""
            try:
                scope = _TOOL_DISCOVERY_SCOPE.get()
                if scope is not None:
                    revision = client.tool_discovery_revision()
                    cached = scope.get(id(client))
                    if (
                        cached is not None
                        and cached[0] is client
                        and cached[1] == revision
                    ):
                        return group_name, cached[2]

                tools = sorted(
                    await client.list_tools(),
                    key=lambda tool: tool.name,
                )
                if scope is not None:
                    scope[id(client)] = (
                        client,
                        client.tool_discovery_revision(),
                        tools,
                    )
                return group_name, tools
            except Exception as e:
                logger.warning(
                    "Skipping MCP '%s' in group '%s': listing its "
                    "tools failed with %s",
                    client.name,
                    group_name,
                    _describe_exception(e),
                )
                return group_name, []

        groups_filter = ["basic"] + (groups or [])
        active_groups = [
            group for group in self.tool_groups if group.name in groups_filter
        ]
        tools_by_group = {
            group.name: [
                RegisteredTool(tool=tool, group=group.name)
                for tool in group.tools
            ]
            for group in active_groups
        }
        tasks = [
            asyncio.create_task(_list_mcp_tools(group.name, client))
            for group in active_groups
            for client in group.mcps
        ]
        # Gather preserves client order for provider-side prompt caching.
        batch = asyncio.gather(*tasks)
        try:
            # Keep repeated caller cancellation from reaching the clients.
            listings = await asyncio.shield(batch)
        except asyncio.CancelledError:
            for task in tasks:
                if not task.done() and not task.cancelling():
                    task.cancel()
            # Retrieve the batch exception and wait for every sibling,
            # even if the caller's AnyIO scope has already expired.
            with anyio.CancelScope(shield=True):
                cleanup = asyncio.gather(batch, *tasks, return_exceptions=True)
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        # A direct Task.cancel() bypasses AnyIO shields.
                        continue
            raise
        for group_name, tools in listings:
            for tool in tools:
                try:
                    entry = RegisteredTool(tool=tool, group=group_name)
                except ValueError:
                    logger.warning(
                        "Skipping MCP tool '%s' in group '%s': "
                        "invalid input schema.",
                        tool.name,
                        group_name,
                    )
                    continue
                tools_by_group[group_name].append(entry)

        for group_name, entries in tools_by_group.items():
            for entry in entries:
                name = entry.tool.name
                if name in available_tools:
                    logger.warning(
                        "Duplicate tool name '%s' found in group '%s', "
                        "overwriting it.",
                        name,
                        group_name,
                    )
                available_tools[name] = entry

        return available_tools

    async def _get_skill_group_names(
        self,
        groups: list[str] | None,
    ) -> list[str]:
        """Return groups providing skills in registration order."""
        included = {"basic", *(groups or [])}
        return [
            group.name
            for group in self.tool_groups
            if group.name in included and await group.list_skills()
        ]

    async def check_tool_available(
        self,
        tool_name: str,
        activated_groups: list[str],
    ) -> ToolBase:
        """Check if the tool is available now. If not, raise the
        agent-oriented exception.

        Args:
            tool_name (`str`):
                The name of the tool to be checked.
            activated_groups (`list[str]`):
                The currently activated tool groups.

        Returns:
            `ToolBase`:
                If the tool is available, return the corresponding ToolBase
                object. Otherwise, raise the agent-oriented exception with the
                error message.
        """
        tools = await self._get_available_tools(activated_groups)
        if tool_name in tools:
            return tools[tool_name].tool

        # Look across all groups to distinguish inactive and missing tools.
        all_groups = [group.name for group in self.tool_groups]
        skill_groups = await self._get_skill_group_names(all_groups)
        all_tools = await self._get_available_tools(
            all_groups,
            skill_groups=skill_groups,
        )
        registered_tool = all_tools.get(tool_name)
        if registered_tool is None:
            raise ToolNotFoundError(
                f"ToolNotFoundError: The tool named '{tool_name}' doesn't "
                f"exist.",
            )

        group_name = registered_tool.group
        meta_tool_name = self.builtin_meta_tool.tool.name
        if registered_tool is self.builtin_skill_viewer:
            # A dynamic loader may have gained skills since the first lookup.
            if "basic" in skill_groups or any(
                name in activated_groups for name in skill_groups
            ):
                return registered_tool.tool
            if len(skill_groups) > 1:
                groups_str = ", ".join(f"'{name}'" for name in skill_groups)
                raise ToolGroupInactiveError(
                    f"ToolGroupInactiveError: The tool '{tool_name}' has "
                    f"skills in inactive groups ({groups_str}). Use "
                    f"'{meta_tool_name}' to activate the group that "
                    "provides the requested skill.",
                )
            group_name = skill_groups[0]

        raise ToolGroupInactiveError(
            f"ToolGroupInactiveError: The tool '{tool_name}' in group "
            f"'{group_name}' is currently inactive. You should first "
            f"activate the group by calling the '{meta_tool_name}' tool.",
        )

    async def get_tool(self, name: str) -> ToolBase | None:
        """Get tool instance by its name.

        Args:
            name (`str`):
                The name of the tool to be checked.

        Returns:
            `ToolBase | None`:
                The tool instance, or `None` if no tool is found.
        """
        tools = await self._get_available_tools(
            [_.name for _ in self.tool_groups],
        )
        registered_tool = tools.get(name, None)
        if registered_tool is None:
            return None
        return registered_tool.tool

    def _get_meta_tool_schema(self) -> Type[BaseModel]:
        """Get the meta tool schema based on the current tool groups."""
        fields = {}
        for group in self.tool_groups:
            if group.name == "basic":
                continue
            fields[group.name] = (
                bool,
                Field(
                    default=False,
                    description=group.description,
                ),
            )
        return create_model("_DynamicModel", **fields)

    def clear(self) -> None:
        """Clear the registered tools, skills and MCPs.

        The reserved "basic" group is kept (empty), so the toolkit returns to
        the state of a newly constructed one and ``add_tool`` keeps working.
        The list is cleared in place because the built-in meta tool holds a
        reference to it.
        """
        self.tool_groups[:] = [ToolGroup(name="basic")]

    async def add_tool(
        self,
        tool: ToolBase | list[ToolBase],
        group_name: str = "basic",
    ) -> None:
        """Add tool to the toolkit on-the-fly.

        Args:
            tool (`ToolBase | list[ToolBase]`):
                The tool to be added.
            group_name (`str`):
                The group name of the tool to be added.
        """

        new_tools = tool if isinstance(tool, list) else [tool]

        for group in self.tool_groups:
            if group.name == group_name:
                existing_tools = {_.name for _ in group.tools}
                for new_tool in new_tools:
                    if new_tool.name in existing_tools:
                        logger.warning(
                            "Duplicate tool name '%s' found in group '%s', "
                            "overwriting it.",
                            new_tool.name,
                            group.name,
                        )
                        # override the existing tool
                        group.tools = [
                            t for t in group.tools if t.name != new_tool.name
                        ] + [new_tool]
                    else:
                        group.tools.append(new_tool)
                        existing_tools.add(new_tool.name)

                return

        raise ValueError(
            f"Cannot find group '{group_name}' in toolkit, only "
            f"{[_.name for _ in self.tool_groups]} are available.",
        )

    async def remove_tool(self, tool_name: str | list[str]) -> None:
        """Remove tool from the toolkit on-the-fly.

        Args:
            tool_name (`str | list[str]`):
                The name of the tool to be removed.
        """
        if isinstance(tool_name, str):
            tool_name = [tool_name]

        for group in self.tool_groups:
            group.tools = [
                tool for tool in group.tools if tool.name not in tool_name
            ]
