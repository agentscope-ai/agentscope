# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Session-scoped tool discovery and execution identity resolution."""
import json
import re
from copy import deepcopy
from typing import TYPE_CHECKING

import jsonschema

from .._utils._common import _json_loads_with_repair, fingerprint
from ..exception import AgentOrientedException
from ..event import ConfirmResult
from ..message import AssistantMsg, TextBlock, ToolCallBlock, ToolCallState
from ..message import ToolResultState
from ..permission import PermissionBehavior, PermissionDecision
from ..state._state import DiscoverySnapshot, ToolCallBinding
from ..tool import AskUser, AskUserParams, FunctionTool, ToolBase, ToolChunk
from ..tool._types import RegisteredTool
from ._config import ToolDiscoveryConfig
from ._structured_output_tool import _GenerateStructuredOutput

if TYPE_CHECKING:
    from ._agent import Agent


SEARCH = "search_tools"
CALL = "call_tool"
INSTRUCTIONS = (
    "Use search_tools to find tools by keyword or exact name. Read the "
    "returned parameters, then use call_tool with the target name and a "
    "JSON object encoded as arguments_json. You may reuse a known schema."
)


def _schema(*names: str) -> dict:
    return {
        "type": "object",
        "properties": {name: {"type": "string"} for name in names},
        "required": list(names),
        "additionalProperties": False,
    }


def _definition(entry: RegisteredTool, live_identity: str) -> str:
    tool = entry.tool
    func = getattr(tool, "_func", tool)
    policy = tool._permission if isinstance(tool, FunctionTool) else None
    client = entry.mcp_client
    revision = client.approval_version if client else tool.approval_version
    return fingerprint(
        [
            revision,
            None if revision else live_identity,
            client.trust_annotations if client else None,
            (
                [
                    policy.behavior.value,
                    policy.message,
                    policy.decision_reason,
                    policy.updated_input,
                    policy.bypass_immune,
                    [
                        r.model_dump(mode="json")
                        for r in policy.suggested_rules or []
                    ],
                ]
                if policy is not None
                else None
            ),
            entry.group,
            type(tool).__module__,
            type(tool).__qualname__,
            getattr(func, "__module__", None),
            getattr(func, "__qualname__", None),
            tool.mcp_name,
            entry.get_tool_schema(),
            tool.metadata_schema,
            tool.is_concurrency_safe,
            tool.is_read_only,
            tool.is_state_injected,
            tool.is_external_tool,
        ],
    )


def validate_input(raw: str, tool: ToolBase) -> dict:
    """Normalize a business argument object and validate its schema."""
    if not raw.strip():
        raise AgentOrientedException("Expected a JSON object.")
    value = _json_loads_with_repair(raw)
    value = _json_loads_with_repair(json.dumps(value), tool.input_schema)
    if tool.is_state_injected and "_agent_state" in value:
        raise AgentOrientedException("The agent provides _agent_state.")
    try:
        jsonschema.validate(value, tool.input_schema)
        if isinstance(tool, AskUser):
            AskUserParams.model_validate(value)
    except (jsonschema.ValidationError, jsonschema.SchemaError) as exc:
        raise AgentOrientedException(exc.message) from exc
    except ValueError as exc:
        raise AgentOrientedException(str(exc)) from exc
    return value


def _call_entry() -> ToolChunk:
    raise RuntimeError("call_tool must be resolved by the Agent.")


class ToolDiscovery:
    """Keep protocol tools local to the agent sharing a toolkit."""

    def __init__(self, agent: "Agent", config: ToolDiscoveryConfig) -> None:
        self.agent = agent
        self.config = config.model_copy(deep=True)
        self.acting_tools: dict[str, ToolBase] = {}
        self.search = FunctionTool(
            self._search,
            name=SEARCH,
            description="Find available tools by exact name or keywords.",
            input_schema=_schema("query"),
            is_read_only=True,
            is_state_injected=True,
            permission=PermissionDecision(PermissionBehavior.ALLOW, SEARCH),
        )
        self.call = FunctionTool(
            _call_entry,
            name=CALL,
            description="Call a tool with its JSON-encoded arguments.",
            input_schema=_schema("name", "arguments_json"),
        )
        toolkit = agent.toolkit
        self.controls = {
            SEARCH,
            CALL,
            toolkit.builtin_meta_tool.tool.name,
            toolkit.builtin_skill_viewer.tool.name,
            agent._compression_tool.name,
            _GenerateStructuredOutput.name,
        }
        self.eager = set(self.config.eager_tools) - self.controls
        for group in toolkit.tool_groups:
            self._check_reserved({tool.name for tool in group.tools})

    @staticmethod
    def _check_reserved(names: set[str]) -> None:
        conflicts = names & {SEARCH, CALL}
        if conflicts:
            raise ValueError(f"Reserved discovery tool names: {conflicts}")

    async def catalog(self, groups: list[str]) -> dict[str, RegisteredTool]:
        """Collect the current catalog with unambiguous protocol names."""
        catalog = await self.agent.toolkit._get_available_tools(groups)
        self._check_reserved(set(catalog))
        return catalog

    def binds(self, name: str) -> bool:
        """Return whether the wire call invokes a bound business tool."""
        return name == CALL or name in self.eager

    async def snapshot(self) -> DiscoverySnapshot:
        """Keep advertised eager parameters in sync with the active catalog."""
        context = self.agent.state.tool_context
        config = self.config.model_dump()
        snap = context.discovery_snapshot
        eager = self.eager
        groups = [g.name for g in self.agent.toolkit.tool_groups]
        selected = {"basic", *context.activated_groups}
        active = [group for group in groups if group in selected]
        if snap and snap.config == config:
            if eager:
                await self._refresh_eager(snap, eager, active)
            return snap
        catalog = await self.catalog(active) if eager else {}
        missing = eager - catalog.keys()
        if missing and groups != active:
            missing -= (await self.catalog(groups)).keys()
        if missing:
            raise ValueError(f"Unknown eager tools: {sorted(missing)}")
        available = eager & catalog.keys()
        schemas = [
            RegisteredTool(tool).get_tool_schema()
            for tool in (self.search, self.call)
        ]
        schemas.extend(
            catalog[name].get_tool_schema() for name in sorted(available)
        )
        snap = DiscoverySnapshot(
            config=config,
            schemas=schemas,
            instructions=INSTRUCTIONS,
            active_groups=active,
            eager_sources={name: catalog[name].group for name in available},
        )
        context.discovery_snapshot = snap
        return snap

    async def _refresh_eager(
        self,
        snap: DiscoverySnapshot,
        eager: set[str],
        active: list[str],
    ) -> None:
        """Publish active eager tools and retain unchanged saved schemas."""
        catalog = await self.catalog(active)
        sources = {
            name: catalog[name].group for name in eager if name in catalog
        }
        changed = {
            name
            for name, group in sources.items()
            if snap.eager_sources.get(name) != group
        }
        if snap.active_groups is None:
            # Legacy snapshots did not record the winning group. Preserve
            # unambiguous frozen schemas even if the catalog was edited.
            mismatched = set()
            for item in snap.schemas:
                name = item["function"]["name"]
                if name in sources and item != catalog[name].get_tool_schema():
                    mismatched.add(name)
            changed = set()
            for group in self.agent.toolkit.tool_groups:
                if not mismatched - changed:
                    break
                candidates = await self.catalog([group.name])
                changed.update(
                    name
                    for name in mismatched & candidates.keys()
                    if sources[name] != candidates[name].group
                )
        saved = {item["function"]["name"]: item for item in snap.schemas[2:]}
        schemas = snap.schemas[:2]
        for name in sorted(sources):
            current = catalog[name].get_tool_schema()
            previous = saved.get(name)
            if (
                previous is not None
                and name not in changed
                and previous["function"]["parameters"]
                == current["function"]["parameters"]
            ):
                schemas.append(previous)
            else:
                schemas.append(current)
        snap.schemas = schemas
        snap.eager_sources = sources
        snap.active_groups = active

    async def schemas(self) -> list[dict]:
        """Add the controls enabled for this agent and reply."""
        snapshot = await self.snapshot()
        toolkit = self.agent.toolkit
        dynamic = {
            toolkit.builtin_meta_tool.tool.name,
            toolkit.builtin_skill_viewer.tool.name,
        }
        # Older snapshots also contain the controls visible at save time.
        eager = [
            item
            for item in snapshot.schemas[2:]
            if item["function"]["name"] not in dynamic
        ]
        controls = await toolkit._get_control_tools(
            self.agent.state.tool_context.activated_groups,
        )
        eager.extend(entry.get_tool_schema() for entry in controls.values())
        schemas = deepcopy(
            snapshot.schemas[:2]
            + sorted(eager, key=lambda item: item["function"]["name"]),
        )
        if self.agent.context_config.compression_tool_enabled:
            compression = RegisteredTool(self.agent._compression_tool)
            schemas.append(compression.get_tool_schema())
        schema = self.agent.state.reply_context.structured_schema
        if schema:
            tool = _GenerateStructuredOutput(schema)
            schemas.append(RegisteredTool(tool).get_tool_schema())
        return schemas

    async def _search(self, query: str, **_kwargs: object) -> ToolChunk:
        agent = self.agent
        catalog = await self.catalog(agent.state.tool_context.activated_groups)
        query = query.strip().casefold()
        words = re.findall(r"[^\W_]+", query)
        ranked = []
        for name, entry in catalog.items():
            if name in self.controls or not query:
                continue
            label = name.casefold()
            description = entry.tool.description.casefold()
            tokens = set(re.findall(r"[^\W_]+", f"{label} {description}"))
            score = sum(
                word in tokens
                or (
                    bool(re.search(r"[\u3400-\u9fff]", word))
                    and (word in label or word in description)
                )
                for word in words
            )
            if score or label == query:
                ranked.append((label != query, -score, name))
        ranked.sort()
        instructions = {
            g.name: g.instructions for g in agent.toolkit.tool_groups
        }
        entries: list[dict] = []
        count = len(ranked)

        def result() -> TextBlock:
            return TextBlock(
                text=json.dumps(
                    {"tools": entries, "has_more": len(entries) < count},
                    ensure_ascii=False,
                    separators=(",", ":"),
                ),
            )

        for _, _, name in ranked[: self.config.max_search_results]:
            item = catalog[name]
            entries.append(
                {
                    **item.get_tool_schema()["function"],
                    "group": item.group,
                    "instructions": instructions[item.group],
                },
            )
            size = await agent.model.count_tokens(
                [AssistantMsg(agent.name, content=[result()])],
                None,
            )
            if size > agent.context_config.tool_result_limit:
                entries.pop()
                if not entries:
                    error = {
                        "error": "Tool schema exceeds result budget",
                        "name": name,
                    }
                    return ToolChunk(
                        content=[TextBlock(text=json.dumps(error))],
                        state=ToolResultState.ERROR,
                    )
                break
        return ToolChunk(content=[result()])

    def _target_input(self, source: ToolCallBlock) -> tuple[str, str]:
        """Read the business tool name and raw arguments from a wire call."""
        if source.name == CALL:
            outer = _json_loads_with_repair(source.input)
            try:
                jsonschema.validate(outer, self.call.input_schema)
            except jsonschema.ValidationError as exc:
                raise AgentOrientedException(exc.message) from exc
            name = outer["name"]
            if name in self.controls:
                raise AgentOrientedException(f"Call '{name}' directly.")
            return name, outer["arguments_json"]
        if source.name in self.eager:
            return source.name, source.input if source.input.strip() else "{}"
        raise AgentOrientedException(f"Use call_tool for '{source.name}'.")

    def can_run_concurrently(
        self,
        source: ToolCallBlock,
        catalog: dict[str, RegisteredTool],
    ) -> bool:
        """Inspect the current target without changing any bindings."""
        name = source.name
        if name == self.agent.toolkit.builtin_meta_tool.tool.name:
            return False
        if name == SEARCH:
            return self.search.is_concurrency_safe
        if self.binds(name):
            try:
                name, _ = self._target_input(source)
            except AgentOrientedException:
                return False
        entry = catalog.get(name)
        return entry is not None and entry.tool.is_concurrency_safe

    async def resolve(
        self,
        source: ToolCallBlock,
        catalog: dict[str, RegisteredTool] | None = None,
    ) -> tuple[ToolBase, ToolCallBinding]:
        """Resolve against the active catalog and verify any saved binding."""
        state = self.agent.state
        context = state.tool_context
        bindings = context.call_bindings.get(state.reply_id, {})
        binding = bindings.get(source.id)
        name, raw = self._target_input(source)
        if catalog is None:
            catalog = await self.catalog(context.activated_groups)
        entry = catalog.get(name)
        if entry is None:
            raise AgentOrientedException(f"Tool '{name}' is unavailable.")
        registration = self.agent.toolkit._registration_stamp(entry)
        client = entry.mcp_client
        generation = client.approval_generation if client else None
        identity = generation[0] if generation else registration[1]
        definition = _definition(entry, identity)
        expected = definition
        if (
            binding
            and generation
            and binding.mcp_generation == generation
            and binding.registration
            and binding.definition_hash != definition
        ):
            # Older MCP bindings used the toolkit token in their hash.
            # Accept that hash only for the same live client and counters.
            expected = _definition(entry, binding.registration[1])
        source_hash = fingerprint(source.input)
        if binding is None:
            if source.state != ToolCallState.PENDING:
                raise AgentOrientedException("Missing saved tool binding.")
            binding = ToolCallBinding(
                wire_name=source.name,
                source_hash=source_hash,
                target=name,
                definition_hash=definition,
                registration=registration,
                mcp_generation=generation,
                arguments=validate_input(raw, entry.tool),
            )
            context.call_bindings.setdefault(state.reply_id, {})[
                source.id
            ] = binding
        elif (
            binding.wire_name != source.name
            or binding.target != name
            or binding.source_hash != source_hash
        ):
            raise AgentOrientedException("The bound tool call changed.")
        elif (
            binding.definition_hash != expected
            or not binding.matches_registration(registration, generation)
        ):
            raise AgentOrientedException(
                "Tool definition or registration changed. Request a new "
                "call and approval for the current tool.",
            )
        if source.state == ToolCallState.ALLOWED:
            expected_hash = binding.approval_hash
            if expected_hash is None and not binding.edited:
                # Automatic allows have only the original wire arguments.
                expected_hash = fingerprint(validate_input(raw, entry.tool))
            if expected_hash != fingerprint(binding.arguments):
                raise AgentOrientedException(
                    "No matching approval for this call.",
                )
        # Pin a successfully restored version to its new live registry.
        binding.registration = registration
        binding.definition_hash = definition
        binding.mcp_generation = generation
        return entry.tool, binding

    async def review_confirmation(
        self,
        source: ToolCallBlock,
        item: ConfirmResult,
    ) -> tuple[ToolCallBinding, str | None]:
        """Stage an approval without modifying any persisted state."""
        tool, saved = await self.resolve(source)
        if item.tool_call.name != saved.target or any(
            rule.tool_name != saved.target for rule in item.rules or []
        ):
            raise ValueError("Approval target differs from request.")
        arguments = validate_input(item.tool_call.input, tool)
        approval = fingerprint(arguments)
        edited = approval != fingerprint(saved.arguments)
        binding = saved.model_copy(
            update={
                "arguments": arguments,
                "approval_hash": approval,
                "edited": edited or saved.edited,
            },
        )
        if edited:
            view = binding.execution_call(source)
            view.state = ToolCallState.PENDING
            decision = await self.agent._check_permission(
                view,
                tool,
                deepcopy(arguments),
            )
            if decision.behavior == PermissionBehavior.DENY:
                return binding, decision.message
        return binding, None
