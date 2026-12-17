# -*- coding: utf-8 -*-
"""The toolkit class for tool calls in AgentScope."""
import asyncio
import builtins
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from typing import (
    AsyncGenerator,
    Callable,
    Type,
    Generator,
    Iterator,
    Sequence,
)
from weakref import ref

import anyio
import mcp
from jinja2 import Template
from pydantic import (
    BaseModel,
    Field,
    PrivateAttr,
    ValidationError,
    create_model,
)

from ._builtin import ResetTools, SkillViewer
from ._base import ToolBase
from ._response import ToolResponse, ToolChunk
from ..skill import SkillLoaderBase, Skill
from ._types import RegisteredTool
from .._utils._common import _describe_exception, _json_loads_with_repair
from ..exception import (
    AgentOrientedException,
    DeveloperOrientedException,
    ToolNotFoundError,
    ToolGroupInactiveError,
)
from ..mcp import MCPClient
from ..mcp._mcp_client import _CatalogInvalidated
from ..message import (
    ToolCallBlock,
    TextBlock,
    ToolResultState,
)
from ._tool_group import ToolGroup
from .._logging import logger
from ..state import AgentState


class _ListingContext:
    """Let a task borrow a listing without retaining it in child tasks."""

    def __init__(self, name: str) -> None:
        self._scope: ContextVar[
            tuple[ref[object], ref[asyncio.Task], ref[_MCPListings]] | None
        ] = ContextVar(name, default=None)

    @contextmanager
    def bind(self, owner: object, listings: "_MCPListings") -> Iterator[None]:
        """The calling frame owns the snapshot until the binding ends."""
        task = asyncio.current_task()
        if task is None:
            yield
            return
        token = self._scope.set((ref(owner), ref(task), ref(listings)))
        try:
            yield
        finally:
            self._scope.reset(token)

    def get(self, owner: object) -> "_MCPListings | None":
        """Only the original owner and task may reuse the snapshot."""
        scope = self._scope.get()
        if scope is not None and scope[0]() is owner:
            task = scope[1]()
            if task is not None and task is asyncio.current_task():
                return scope[2]()
        return None


_schema_listings = _ListingContext("_schema_listings")


# Delegated checks may run in child tasks. Only the enclosing hook owns
# the callback, so a background task cannot retain its registration data.
_capture_registration: ContextVar[
    ref[Callable[["Toolkit", RegisteredTool], None]] | None
] = ContextVar("_capture_registration", default=None)


class _BoundToolCall(ToolCallBlock):
    """Carry an execution target through acting without putting it in state."""

    # pylint: disable=protected-access
    _target: ToolBase = PrivateAttr()
    _client: MCPClient | None = PrivateAttr()
    _version: tuple | None = PrivateAttr()
    _definition: str = PrivateAttr()

    @classmethod
    def bind(
        cls,
        call: ToolCallBlock,
        entry: RegisteredTool,
    ) -> "_BoundToolCall":
        """Capture the selected wrapper before permission checks can yield."""
        tool = entry.tool
        client = entry.mcp_client or tool._mcp_client
        return cls.model_construct(
            **vars(call),
            _target=tool,
            _client=client,
            _version=cls._current_version(client),
            _definition=tool._authorization_definition(),
        )

    @staticmethod
    def _current_version(client: MCPClient | None) -> tuple | None:
        if client is None:
            return None
        try:
            version = client.tool_catalog_version
        except Exception as exc:
            raise AgentOrientedException(
                "MCP registration could not be verified.",
            ) from exc
        if version is None:
            version = client._discovery_scope, client._catalog_revision
        return version, client.trust_annotations

    def confirmation_key(self) -> str | None:
        """Identify the exact definition that was presented for approval."""
        return self._target.authorization_identity(
            self._definition,
            client=self._client,
        )

    @property
    def target(self) -> ToolBase:
        """Expose the approved instance to permission checks."""
        return self._target

    @property
    def is_remote(self) -> bool:
        """Include local adapters registered by a remote client."""
        return self._client is not None or self._target.is_mcp

    def verified_target(
        self,
        entry: RegisteredTool | None = None,
    ) -> ToolBase | None:
        """Use a refreshed lookup only to verify the original target."""
        client = self._client
        tool = self._target
        if entry is not None:
            tool = entry.tool
            if (entry.mcp_client or tool._mcp_client) is not client:
                return None
        try:
            current = self._current_version(client)
        except AgentOrientedException:
            return None
        if (
            self.name != tool.name
            or current != self._version
            or self._target._authorization_definition() != self._definition
        ):
            return None
        if tool is not self._target:
            if (
                client is None
                or tool._authorization_definition() != self._definition
            ):
                return None
        return self._target

    def registered_target(
        self,
        toolkit: "Toolkit",
        groups: list[str],
    ) -> ToolBase | None:
        """Reuse only built-in listings with a live active registration."""
        if type(toolkit) is not Toolkit:
            return None
        client = self._client
        if client is not None and not client._is_builtin_client:
            return None
        for group in toolkit.tool_groups:
            if group.name != "basic" and group.name not in groups:
                continue
            if client is None:
                if any(tool is self._target for tool in group.tools):
                    return self._target
            elif any(owner is client for owner in group.mcps):
                return self._target
        return None


class _MCPListings:
    """Keep successful client listings for one agent reasoning step."""

    def __init__(self) -> None:
        self._entries: dict[
            int,
            tuple[MCPClient, tuple[tuple, int], list[ToolBase]],
        ] = {}

    async def schemas(
        self,
        toolkit: "Toolkit",
        groups: list[str],
    ) -> list[dict]:
        """Limit reuse to the public schema hook in the calling task."""
        with _schema_listings.bind(toolkit, self):
            return await toolkit.get_tool_schemas(groups)

    def current(self, client: MCPClient) -> list[ToolBase] | None:
        """Return wrappers only while their published version is current."""
        cached = self._entries.get(id(client))
        if cached is not None:
            owner, published, wrappers = cached
            if owner is client and published == client.tool_catalog_version:
                return wrappers
        return None

    async def list_tools(self, client: MCPClient) -> list[ToolBase]:
        """Respect invalidations and explicit refreshes by other callers."""
        cached = self.current(client)
        if cached is not None:
            return cached
        version = client.tool_catalog_version
        # Only the client can determine which tools it should expose.
        tools = sorted(await client.list_tools(), key=lambda tool: tool.name)
        if version is None:
            return tools

        # A custom hook can yield after wrapping an older revision. Let
        # the resolver retry unless the entire version remained stable.
        current = client.tool_catalog_version
        if (
            current is not None
            and version[0] == current[0]
            # pylint: disable-next=protected-access
            and (version == current or client._is_builtin_client)
        ):
            self._entries[id(client)] = (client, current, tools)
        return tools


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

        # Keep custom resolution hooks on their original one-argument path.
        lookup = getattr(self._get_available_tools, "__func__", None)
        listings = _schema_listings.get(self)
        if listings is not None and lookup is Toolkit._get_available_tools:
            tools_dict = await self._resolve_tools(groups, listings)
        else:
            tools_dict = await self._get_available_tools(groups)
        for tool in tools_dict.values():
            function_schemas.append(tool.get_tool_schema())

        return function_schemas

    async def call_tool(
        self,
        tool_call: ToolCallBlock,
        state: AgentState,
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

        Yields:
            `ToolChunk | ToolResponse`:
                The incremental tool result in a ToolChunk stream, and finally
                the complete tool result in a ToolResponse object.
        """
        tool_response = ToolResponse(id=tool_call.id)

        # Check
        groups = state.tool_context.activated_groups
        bound = tool_call if isinstance(tool_call, _BoundToolCall) else None
        target = bound.registered_target(self, groups) if bound else None
        entry = None
        if target is None:
            available_tools = await self._get_available_tools(groups)
            entry = available_tools.get(tool_call.name)
            target = entry.tool if entry else None

        if bound is not None:
            if target is not None:
                target = bound.verified_target(entry)
            if target is None:
                chunk = ToolChunk(
                    content=[
                        TextBlock(text="Tool changed after authorization."),
                    ],
                    state=ToolResultState.ERROR,
                )
                yield chunk
                yield tool_response.append_chunk(chunk)
                return

        if target is None:
            all_tools = await self._get_available_tools(
                groups=[_.name for _ in self.tool_groups],
            )
            # Not activate
            if tool_call.name in all_tools:
                group_name = all_tools[tool_call.name].group
                chunk = ToolChunk(
                    content=[
                        TextBlock(
                            text=(
                                "ToolGroupInactiveError: The tool "
                                f"'{tool_call.name}' in group '{group_name}' "
                                "is currently inactive. You should first "
                                "activate the group by calling the "
                                f"'{self.builtin_meta_tool.tool.name}' tool."
                            ),
                        ),
                    ],
                    state=ToolResultState.ERROR,
                )
                yield chunk
                yield tool_response.append_chunk(chunk)
                return

            # Not exist
            chunk = ToolChunk(
                content=[
                    TextBlock(
                        text=f"ToolNotFoundError: The tool named "
                        f"'{tool_call.name}' doesn't exist.",
                    ),
                ],
                state=ToolResultState.ERROR,
            )
            yield chunk
            yield tool_response.append_chunk(chunk)
            return

        # Obtain the tool function
        tool_func = target

        # Async function
        try:
            # Prepare keyword arguments, repairing the argument types
            # against the tool schema when the model got them wrong.
            kwargs = _json_loads_with_repair(
                tool_call.input,
                tool_func.input_schema,
            )

            # State injection
            if (
                tool_func.is_state_injected
                and not tool_func.is_mcp
                and not tool_func.is_external_tool
            ):
                kwargs["_agent_state"] = state

            # pylint: disable-next=protected-access
            res = await tool_func._call_from_json(kwargs)

            if isinstance(res, ToolChunk):
                yield res
                tool_response.append_chunk(res)

            # If return an async generator
            elif isinstance(res, AsyncGenerator):
                async for chunk in res:
                    yield chunk
                    tool_response.append_chunk(chunk)

            # If return a sync generator
            elif isinstance(res, Generator):
                for chunk in res:
                    yield chunk
                    tool_response.append_chunk(chunk)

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
            # Raise the developer-oriented exception
            if isinstance(e, DeveloperOrientedException):
                raise e from None

            # The exceptions should be handled by the agent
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

        finally:
            # Finally, yield the complete tool response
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

        Returns:
            `dict[str, RegisteredTool]`:
                The dictionary of available tool name and their corresponding
                RegisteredTool objects.
        """
        return await self._resolve_tools(groups, _MCPListings())

    async def _resolve_tools(
        self,
        groups: list[str] | None,
        listings: _MCPListings,
    ) -> dict[str, RegisteredTool]:
        """Resolve active registrations while isolating failed clients."""
        available_tools = {}

        # Built-in skill viewers
        skills = await self._get_available_skills(groups)
        if len(skills):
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

        def _warn_failure(
            group_name: str,
            client: MCPClient,
            error: Exception,
        ) -> None:
            logger.warning(
                "Skipping MCP '%s' in group '%s': listing its "
                "tools failed with %s",
                client.name,
                group_name,
                _describe_exception(error),
            )

        async def _list_mcp_tools(
            client: MCPClient,
        ) -> list[ToolBase] | Exception:
            """Keep failures distinct from successful empty listings."""
            try:
                return await listings.list_tools(client)
            except Exception as exc:
                return exc

        groups_filter = ["basic"] + (groups or [])
        active_groups = [
            group for group in self.tool_groups if group.name in groups_filter
        ]
        tools_by_group: dict[str, list[RegisteredTool]] = {
            group.name: [
                RegisteredTool(tool=tool, group=group.name)
                for tool in group.tools
            ]
            for group in active_groups
        }
        # Resolve sharing before starting any tasks. A failed version read
        # must not be treated as an opt-out from caching.
        registrations = []
        failed: set[object] = set()
        shared: dict[object, tuple[str, MCPClient]] = {}
        pending: dict[object, tuple[str, MCPClient]] = {}
        for group in active_groups:
            for client in group.mcps:
                key: object = id(client)
                if key in failed:
                    continue
                if key not in shared:
                    try:
                        version = client.tool_catalog_version
                    except Exception as e:
                        _warn_failure(group.name, client, e)
                        failed.add(key)
                        continue
                    if version is None:
                        key = object()
                    else:
                        shared[key] = (group.name, client)
                    pending[key] = (group.name, client)
                registrations.append((group.name, key, client))

        results: dict[object, list[ToolBase] | None] = {}
        for attempt in range(2):
            if not pending:
                break
            tasks = {
                key: asyncio.create_task(_list_mcp_tools(client))
                for key, (_, client) in pending.items()
            }
            await self._wait_for_listings(list(tasks.values()))
            for key, task in tasks.items():
                group_name, client = pending.pop(key)
                result = task.result()
                if isinstance(result, Exception):
                    results[key] = None
                    # Explicit invalidation applies to every registration,
                    # including clients that opt out of sharing.
                    if (
                        isinstance(result, _CatalogInvalidated)
                        and attempt == 0
                        and client.enabled
                    ):
                        pending[key] = (group_name, client)
                    else:
                        _warn_failure(group_name, client, result)
                else:
                    results[key] = result

            # A peer can invalidate a result during either wait. Retry a
            # stale listing once, but skip clients with unreadable metadata.
            for key, (group_name, client) in shared.items():
                tools = results[key]
                if tools is None:
                    continue
                try:
                    current = listings.current(client) is tools
                except Exception as e:
                    _warn_failure(group_name, client, e)
                    results[key] = None
                    continue
                if not current:
                    results[key] = None
                    if attempt == 0 and client.enabled:
                        pending[key] = (group_name, client)
                    elif client.enabled:
                        _warn_failure(
                            group_name,
                            client,
                            _CatalogInvalidated(
                                "Catalog changed during discovery.",
                            ),
                        )

        # Merge in registration order for precedence and prompt caching.
        for group_name, key, client in registrations:
            tools = results[key]
            if tools is None:
                continue
            if key not in shared or shared[key][1].enabled:
                tools_by_group[group_name].extend(
                    RegisteredTool(
                        tool=tool,
                        group=group_name,
                        mcp_client=client,
                    )
                    for tool in tools
                )

        for group_name, tools in tools_by_group.items():
            for entry in tools:
                tool = entry.tool
                if tool.name in available_tools:
                    logger.warning(
                        "Duplicate tool name '%s' found in group '%s', "
                        "overwriting it.",
                        tool.name,
                        group_name,
                    )
                available_tools[tool.name] = entry

        return available_tools

    @staticmethod
    async def _wait_for_listings(tasks: list[asyncio.Task]) -> None:
        """Drain all discovery tasks even on repeated cancellation."""
        batch = asyncio.gather(*tasks)
        try:
            # Keep repeated caller cancellation from reaching the clients.
            await asyncio.shield(batch)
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
        if tool_name not in tools:
            # The dict above is already filtered to the basic + activated
            # groups, so a tool from an inactive group is missing from it.
            # Look the name up across all registered groups to distinguish
            # "inactive" from "doesn't exist" - the same fallback call_tool
            # performs - so the agent gets the activation hint instead of a
            # misleading not-found error.
            all_tools = await self._get_available_tools(
                [_.name for _ in self.tool_groups],
            )
            if tool_name in all_tools:
                raise ToolGroupInactiveError(
                    f"ToolGroupInactiveError: The tool '{tool_name}' in "
                    f"group '{all_tools[tool_name].group}' is currently "
                    f"inactive. You should first activate the group by "
                    f"calling the "
                    f"'{self.builtin_meta_tool.tool.name}' tool.",
                )
            raise ToolNotFoundError(
                f"ToolNotFoundError: The tool named '{tool_name}' doesn't "
                f"exist.",
            )

        entry = tools[tool_name]
        scope = _capture_registration.get()
        capture = scope() if scope is not None else None
        if capture is not None:
            capture(self, entry)
        return entry.tool

    async def _bind_tool_call(
        self,
        call: ToolCallBlock,
        groups: list[str],
    ) -> _BoundToolCall:
        """Run the public hook once and retain its exact registration."""
        captured: list[tuple[str, MCPClient | None, _BoundToolCall]] = []
        active = True

        def capture(owner: Toolkit, entry: RegisteredTool) -> None:
            if active and owner is self and entry.tool.name == call.name:
                bound = _BoundToolCall.bind(call, entry)
                captured.append((entry.group, entry.mcp_client, bound))

        token = _capture_registration.set(ref(capture))
        try:
            tool = await self.check_tool_available(call.name, groups)
        finally:
            # A child task may still have its own copy of the context.
            active = False
            _capture_registration.reset(token)

        matches = [item for item in captured if item[2].target is tool]
        if matches:
            group, source, bound = matches[0]
            # Every observation must still match the live definition and
            # version. Two clients can return the very same tool instance.
            if all(
                name == group
                and client is source
                and candidate.verified_target() is tool
                for name, client, candidate in matches
            ):
                return bound

        # A non-delegating hook supplies no registration. Never infer a
        # local grant when a remote adapter could own this name.
        if not captured and (
            # pylint: disable-next=protected-access
            tool._mcp_client is not None
            or not any(
                group.mcps
                for group in self.tool_groups
                if group.name == "basic" or group.name in groups
            )
        ):
            return _BoundToolCall.bind(call, RegisteredTool(tool=tool))
        raise AgentOrientedException(
            "Tool registration changed during availability check.",
        )

    def _concurrent_tool_names(self, groups: list[str]) -> set[str]:
        """Prove local concurrency without consulting a changing catalog."""
        if type(self) is not Toolkit:
            return set()
        local = {}
        has_mcp = False
        for group in self.tool_groups:
            if group.name != "basic" and group.name not in groups:
                continue
            for client in group.mcps:
                has_mcp = True
                try:
                    if not client.uses_standard_tool_names:
                        return set()
                except Exception as exc:
                    logger.warning(
                        "Cannot verify MCP namespace for %s: %s",
                        client.name,
                        exc,
                    )
                    return set()
            # Match the last active registration, including unsafe overrides.
            local.update((tool.name, tool) for tool in group.tools)
        return {
            name
            for name, tool in local.items()
            if tool.is_concurrency_safe
            and not (has_mcp and name.startswith("mcp__"))
        }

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
        """Clear the registered tools, skills and MCPs."""
        self.tool_groups.clear()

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
