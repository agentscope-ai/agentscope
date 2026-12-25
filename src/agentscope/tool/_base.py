# -*- coding: utf-8 -*-
# pylint: disable=unused-argument
"""The tool protocol in agentscope."""
import asyncio
import fnmatch
import hashlib
import inspect
import json
import marshal
import os
import uuid
from abc import abstractmethod, ABC
from contextvars import ContextVar
from copy import deepcopy
from pathlib import PurePath, PurePosixPath, PureWindowsPath
from typing import (
    Awaitable,
    AsyncGenerator,
    Any,
    Callable,
    List,
    TYPE_CHECKING,
)

import jsonschema

from pydantic import BaseModel

from .._logging import logger
from ..message import ToolResultState
from ._constants import DEFAULT_DANGEROUS_FILES, DEFAULT_DANGEROUS_DIRECTORIES
from ..permission import (
    PermissionContext,
    PermissionDecision,
    PermissionRule,
    PermissionBehavior,
)
from ..permission._decision import _WorkspaceEditGrant
from ._response import ToolChunk
from ._utils import _remove_title_field

if TYPE_CHECKING:
    from ..message import ToolResultBlock
    from ._builtin._backend import BackendBase


# A legacy __call__ may delegate to super() after its middleware has run.
_legacy_body: ContextVar[tuple | None] = ContextVar(
    "legacy_tool_body",
    default=None,
)


def _implementation_identity(func: Callable) -> tuple:
    """Include the implementation even for two functions with one name."""
    if not inspect.isroutine(func):
        func = type(func).__call__
    code = getattr(func, "__code__", None)
    return (
        getattr(func, "__module__", None),
        getattr(func, "__qualname__", None),
        hashlib.sha256(marshal.dumps(code, 2)).hexdigest() if code else None,
    )


def _windows_name(
    name: str,
    *,
    literal: bool = False,
    intermediate: bool = False,
) -> str:
    """Match streams by their owning file and preserve verbatim names."""
    owner = name.partition(":")[0]
    if literal:
        return owner
    if intermediate:
        # Only a single trailing period is removed before a separator.
        return owner if owner.endswith("..") else owner.removesuffix(".")
    return owner.rstrip(". ")


def _match_path_rule(file_path: str, pattern: str) -> bool:
    """Match a file path against a permission-rule glob pattern.

    The raw path is matched first, preserving existing rule semantics.
    The symlink-resolved path (and the path with only its parent
    directory resolved, for a file that is itself a symlink) is
    then matched as well, so a path that
    reaches a protected directory through a symlink cannot evade a
    deny/ask rule written for the real directory (and an allow rule
    for the real directory covers the same file reached through a
    link). The pattern's literal directory prefix is resolved too,
    so a rule written through a symlinked prefix (e.g. ``/tmp`` on
    macOS) still matches the resolved path.

    Args:
        file_path (`str`):
            The path from the tool input.
        pattern (`str`):
            The glob pattern from the permission rule.

    Returns:
        `bool`:
            True if either form of the path matches the pattern.
    """
    if fnmatch.fnmatch(file_path, pattern):
        return True
    # Also try resolving only the parent directory: if the file
    # itself is a symlink (e.g. ``protected/.env -> /shared/env``),
    # full resolution leaves the protected tree entirely, so a
    # ``protected/**`` rule would not match ``lnk/.env``.
    parent, name = os.path.split(file_path)
    candidates = (
        os.path.realpath(file_path),
        os.path.join(os.path.realpath(parent), name),
    )
    if any(fnmatch.fnmatch(path, pattern) for path in candidates):
        return True
    # Resolve symlinks in the pattern's literal (non-glob) prefix.
    glob_at = len(pattern)
    for char in "*?[":
        at = pattern.find(char)
        if at != -1:
            glob_at = min(glob_at, at)
    literal = pattern[:glob_at]
    if literal.endswith((os.sep, "/")):
        prefix, rest = literal, pattern[len(literal) :]
    else:
        prefix = os.path.dirname(literal)
        rest = pattern[len(prefix) :].lstrip("/" + os.sep)
    if not prefix:
        return False
    resolved_pattern = os.path.join(os.path.realpath(prefix), rest)
    return any(
        fnmatch.fnmatch(path, resolved_pattern) for path in candidates
    )


class ParamsBase(BaseModel):
    """A base class for tool parameters that remove the title field from the
    exported JSON schema.
    """

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict:
        """An override implementation to remove the title field from the
        exported schema.
        """
        return _remove_title_field(super().model_json_schema(*args, **kwargs))


class ToolMiddlewareBase(ABC):
    """Base class for tool middlewares.

    A tool middleware wraps the execution of a tool in an onion fashion: the
    first registered middleware is the outermost layer and runs its pre-logic
    before any inner layer, then its post-logic after all inner layers have
    completed. Subclass this and implement :meth:`on_tool_call` — the signature
    is already spelled out, so second-party developers only need to fill in the
    body without reasoning about the wrapping protocol.

    Streaming and non-streaming tools are unified: ``next_handler`` always
    returns an async generator, so a middleware never needs to know whether the
    underlying tool yields a stream of chunks or returns a single chunk.

    Example:
        ```python
        class LoggingMiddleware(ToolMiddlewareBase):
            async def on_tool_call(self, tool, input_kwargs, next_handler):
                print(f"Calling {tool.name} with {input_kwargs}")
                async for chunk in next_handler(**input_kwargs):
                    yield chunk
                print(f"Finished {tool.name}")

        tool = MyTool(middlewares=[LoggingMiddleware()])
        ```
    """

    @abstractmethod
    async def on_tool_call(
        self,
        tool: "ToolBase",
        input_kwargs: dict[str, Any],
        next_handler: Callable[..., AsyncGenerator[ToolChunk, None]],
    ) -> AsyncGenerator[ToolChunk, None]:
        """Intercept a single tool invocation.

        Add pre-/post-logic around ``next_handler``, rewrite the tool inputs by
        passing modified keyword arguments to ``next_handler``, or transform
        the yielded chunks.

        Args:
            tool (`ToolBase`):
                The tool instance being invoked.
            input_kwargs (`dict[str, Any]`):
                The tool's input arguments for this invocation. Pass them on
                via ``next_handler(**input_kwargs)``; mutate or replace them to
                change what the inner layers and the tool itself receive.
            next_handler (`Callable[..., AsyncGenerator[ToolChunk, None]]`):
                Call it as ``next_handler(**input_kwargs)`` to run the next
                layer. It always returns an async generator, regardless of
                whether the underlying tool is streaming or not.

        Yields:
            `ToolChunk`:
                The chunks produced by this tool invocation.
        """


async def _run_tool_middlewares(
    tool: "ToolBase",
    handler: Callable,
    kwargs: dict[str, Any],
) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
    """Run the middleware chain with a per-call terminal handler."""
    # Subclasses may omit super().__init__().
    middlewares = getattr(tool, "_middlewares", [])
    active = _legacy_body.get()
    if not middlewares or (
        active and active[0] is tool and active[1] is asyncio.current_task()
    ):
        result = handler(**kwargs)
        return await result if inspect.isawaitable(result) else result

    # Keep the private cursor separate from tool arguments named "index".
    async def execute_chain(
        index: int = 0,
        /,
        **chain_kwargs: Any,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Execute the tool middleware chain."""
        if index >= len(middlewares):
            result = handler(**chain_kwargs)
            if inspect.isawaitable(result):
                result = await result
            if isinstance(result, AsyncGenerator):
                async for chunk in result:
                    yield chunk
            else:
                yield result
        else:
            mw = middlewares[index]
            input_kwargs = dict(chain_kwargs)

            async def next_handler(
                **kw: Any,
            ) -> AsyncGenerator[ToolChunk, None]:
                async for chunk in execute_chain(index + 1, **kw):
                    yield chunk

            async for chunk in mw.on_tool_call(
                tool=tool,
                input_kwargs=input_kwargs,
                next_handler=next_handler,
            ):
                yield chunk

    return execute_chain(**kwargs)


class ToolBase(ABC):
    """The tool protocol."""

    name: str
    """The name presented to the agent."""
    description: str
    """The agent-oriented tool description."""
    input_schema: dict[str, Any]
    """The input schema of the tool, following JSON schema format."""
    is_concurrency_safe: bool
    """If this tool is concurrency safe."""
    is_read_only: bool
    """If this tool is read-only, which will be used in the permission
    checking."""
    is_external_tool: bool = False
    """If this tool is an external tool, which doesn't need to implement the
    __call__ method and the agent will yield the external tool call event."""
    is_state_injected: bool = False
    """If this tool requires agent state to be injected when called. If `True`,
    the state will be injected by an argument named `_agent_state`. Note your
    tool should be able to accept such argument.
    """
    metadata_schema: dict[str, Any] | None = None
    """What an external executor must put in
    :attr:`~..message.ToolResultBlock.metadata`, as a JSON schema.

    The counterpart of :attr:`input_schema`: that one tells the model how
    to call the tool, this one tells whoever executes it how to answer.
    ``output`` stays whatever reads well to the model — this is the half
    a caller may depend on. ``None`` means nothing is promised."""

    is_mcp: bool = False
    """If this tool is an MCP tool, which will be used in the permission"""
    mcp_name: str | None = None
    """The name of the MCP server this tool belongs to, which is required if
    this tool is an MCP tool."""

    _confirmation_binding: str | None = None

    # Class attributes for dangerous path checking
    dangerous_files: list[str] = DEFAULT_DANGEROUS_FILES
    """List of dangerous files that should be protected from auto-editing."""
    dangerous_directories: list[str] = DEFAULT_DANGEROUS_DIRECTORIES
    """List of dangerous directories that should be protected from
    auto-editing."""

    def __init__(
        self,
        middlewares: List["ToolMiddlewareBase"] | None = None,
    ) -> None:
        """Initialize the tool with optional middlewares.

        Args:
            middlewares (`List[ToolMiddlewareBase] | None`, optional):
                A list of :class:`ToolMiddlewareBase` instances wrapping the
                tool execution in an onion fashion. Defaults to an empty list.
        """
        self._middlewares: List["ToolMiddlewareBase"] = (
            middlewares if middlewares is not None else []
        )

    def approval_identity(self) -> tuple:
        """Identify this concrete tool for the duration of one approval."""
        return (id(self),)

    def bind_for_dispatch(self) -> "ToolBase":
        """Return the execution target for this approved invocation."""
        return self

    def confirmation_identity(self) -> str:
        """Fingerprint the approved definition across checkpoint restores."""
        scope = repr(self._confirmation_scope())
        return hashlib.sha256(scope.encode()).hexdigest()

    def _confirmation_scope(self) -> tuple:
        """Include the exposed contract and the local dispatch code.

        Tools with configurable execution targets should extend this scope.
        Opaque MCP transports can reuse approval only on the same instance.
        """
        if not self.is_mcp:
            return (
                type(self).__module__,
                type(self).__qualname__,
                self.name,
                self.description,
                json.dumps(self.input_schema, sort_keys=True),
                self.is_external_tool,
                self.is_state_injected,
                self.is_read_only,
                _implementation_identity(self.__call__),
                _implementation_identity(self.call),
            )
        return self._instance_binding(), self.approval_identity()

    def _instance_binding(self) -> str:
        """Limit approvals of opaque bindings to this tool instance."""
        if self._confirmation_binding is None:
            self._confirmation_binding = uuid.uuid4().hex
        return self._confirmation_binding

    def _validate_model_input(self, kwargs: dict) -> None:
        """Reject reserved arguments before middleware can supply them."""

    def _dispatch_inputs(self, kwargs: dict) -> tuple[dict, dict]:
        """Separate public inputs from Python-only middleware bindings."""
        return kwargs, {}

    def _checked_argument(self, key: str, value: Any, original: Any) -> Any:
        """Reject Python values without a declared JSON conversion."""
        raise ValueError("Invalid public tool arguments")

    async def _call_from_json(self, kwargs: dict[str, Any]) -> Any:
        """Dispatch toolkit inputs through the existing tool entry point."""
        result = self(**kwargs)
        return await result if inspect.isawaitable(result) else result

    async def call(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        """Execute the tool logic.

        This is the new override point for tool implementations.
        Subclasses should override this method instead of
        :meth:`__call__`.  The base implementation raises
        :exc:`NotImplementedError` for non-external tools and
        :exc:`RuntimeError` for external tools.

        Args:
            **kwargs: Tool input arguments.

        Returns:
            `ToolChunk | AsyncGenerator[ToolChunk, None]`:
                A single :class:`~agentscope.tool.ToolChunk` or an
                async generator that yields them.
        """
        if not self.is_external_tool:
            raise NotImplementedError(
                f"{self.__class__.__name__} does not implement call",
            )

        raise RuntimeError(
            f"{self.__class__.__name__} is an external tool and should not "
            f"be called directly",
        )

    async def __call__(
        self,
        /,
        *args: Any,
        **kwargs: Any,
    ) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        """Invoke the tool, layering any registered middlewares around
        :meth:`call`.

        Tools are always invoked with keyword arguments only. ``*args`` is
        accepted in the signature solely to stay Liskov-compatible with
        subclasses that override ``__call__`` with their own positional
        parameters; any positional argument actually passed here is rejected
        (raising :exc:`TypeError`) so it fails loudly instead of being silently
        dropped.
        The receiver is positional-only so a tool can accept ``self`` as an
        input key.

        Middlewares are applied in an onion fashion: the first registered
        middleware is the outermost layer and runs its pre-logic before
        any inner layers, then its post-logic after all inner layers
        have completed.
        """
        if args:
            raise TypeError(
                f"{type(self).__name__} must be called with keyword arguments "
                f"only, but got {len(args)} positional argument(s).",
            )
        # ``getattr`` with a default so the no-middleware path keeps working
        # even if a subclass overrides ``__init__`` without calling
        # ``super().__init__()``.
        middlewares = getattr(self, "_middlewares", [])
        active = _legacy_body.get()
        if not middlewares or (
            active
            and active[0] is self
            and active[1] is asyncio.current_task()
        ):
            if inspect.isasyncgenfunction(self.call):
                return self.call(**kwargs)
            return await self.call(**kwargs)

        return self._run_middlewares(kwargs, middlewares)

    def _run_middlewares(
        self,
        kwargs: dict,
        middlewares: list[ToolMiddlewareBase],
        prepare: Callable[
            [dict, bool],
            Awaitable[tuple[dict | None, "ToolBase | None"]],
        ]
        | None = None,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Run the tool chain and prepare its final arguments at the leaf."""

        attempted = False

        # Keep the private cursor separate from tool arguments named "index".
        async def execute_chain(
            index: int = 0,
            /,
            **chain_kwargs: Any,
        ) -> AsyncGenerator[ToolChunk, None]:
            """Execute the tool middleware chain."""
            nonlocal attempted
            if index >= len(middlewares):
                # Innermost layer: run the tool's own ``call``. ``call`` is
                # always async but comes in two shapes — an async generator
                # function (e.g. ``Bash``) or a coroutine returning a single
                # ``ToolChunk`` / an async generator (e.g. ``FunctionTool``).
                # Normalize both into a single stream so middlewares never have
                # to distinguish them.
                target = self
                if prepare is not None:
                    if attempted:
                        raise RuntimeError("Tool already dispatched")
                    attempted = True
                    prepared, target = await prepare(chain_kwargs, False)
                    if prepared is None or target is None:
                        return
                    # Only a failure before any output permits a retry.
                    emitted = False
                    try:
                        # pylint: disable-next=protected-access
                        stream = target._legacy_chunks(prepared)
                        async for chunk in stream:
                            emitted = True
                            yield chunk
                    except Exception:
                        attempted = emitted
                        raise
                elif inspect.isasyncgenfunction(target.call):
                    async for chunk in target.call(**chain_kwargs):
                        yield chunk
                else:
                    result = await target.call(**chain_kwargs)
                    if isinstance(result, AsyncGenerator):
                        async for chunk in result:
                            yield chunk
                    else:
                        yield result
            else:
                mw = middlewares[index]
                input_kwargs = dict(chain_kwargs)
                forwarded = False
                pending: list[ToolChunk] = []
                if prepare is not None:
                    # Freeze this layer's key before middleware can mutate
                    # nested arguments. Preserve the injected state reference.
                    state = (
                        input_kwargs.get("_agent_state")
                        if self.is_state_injected
                        else None
                    )
                    _, injected = self._dispatch_inputs(chain_kwargs)
                    memo = {id(value): value for value in injected.values()}
                    memo[id(state)] = state
                    cache_input = deepcopy(chain_kwargs, memo)

                async def next_handler(
                    **kw: Any,
                ) -> AsyncGenerator[ToolChunk, None]:
                    nonlocal forwarded
                    forwarded = True
                    async for chunk in execute_chain(index + 1, **kw):
                        yield chunk

                async for chunk in mw.on_tool_call(
                    tool=self,
                    input_kwargs=input_kwargs,
                    next_handler=next_handler,
                ):
                    if prepare is not None and not forwarded:
                        pending.append(chunk)
                        continue
                    for early in pending:
                        yield early
                    pending.clear()
                    yield chunk

                if prepare is not None and not forwarded:
                    prepared, target = await prepare(cache_input, True)
                    if prepared is None:
                        return
                    if target is None:
                        pending.clear()
                        async for chunk in execute_chain(index, **prepared):
                            yield chunk
                        return
                for early in pending:
                    yield early

        return execute_chain(**kwargs)

    async def _legacy_chunks(self, arguments: dict) -> AsyncGenerator:
        """Run a legacy override once, including calls through super()."""
        owner = (self, asyncio.current_task())
        token = _legacy_body.set(owner)
        try:
            result = await self._call_from_json(arguments)
        finally:
            _legacy_body.reset(token)
        if isinstance(result, ToolChunk):
            yield result
            return
        # Keep the marker local to advancing the legacy implementation.
        # Consumers and middleware handling a yielded chunk run outside it.
        while True:
            token = _legacy_body.set(owner)
            try:
                if inspect.isasyncgen(result):
                    chunk = await anext(result)
                elif inspect.isgenerator(result):
                    chunk = next(result)
                else:
                    raise TypeError("Expected tool chunks from legacy tool")
            except (StopIteration, StopAsyncIteration):
                return
            finally:
                _legacy_body.reset(token)
            yield chunk

    @abstractmethod
    async def check_permissions(
        self,
        tool_input: dict[str, Any],
        context: PermissionContext,
    ) -> PermissionDecision:
        """Check permissions for the tool usage."""

    async def check_external_result(
        self,
        result: "ToolResultBlock",
    ) -> None:
        """Reject a result an external executor sent back.

        Called only for externally executed calls — a tool that produced
        its own result has nothing to check. Shape only, against
        :attr:`metadata_schema`; whether the content is any good is the
        caller's judgement, not this tool's, since a user who answers
        "no idea" has produced a perfectly valid result. Only successful
        results are checked, since the schema describes a successful run.

        Raises:
            `jsonschema.ValidationError`:
                If the metadata does not match what the tool promised its
                caller. The reply stays parked, so the executor can fix
                what it sent and try again.
        """
        if (
            self.metadata_schema is not None
            and result.state == ToolResultState.SUCCESS
        ):
            jsonschema.validate(result.metadata, self.metadata_schema)

    async def check_read_only(
        self,
        tool_input: dict[str, Any],
    ) -> bool:
        """Decide whether this specific invocation is read-only.

        Returns the static :attr:`is_read_only` attribute by default.
        Subclasses with input-dependent semantics (e.g. ``Bash``) should
        override this to inspect ``tool_input`` — for example, ``Bash`` is
        statically marked as not read-only but ``ls -a`` is in fact read-only.

        Keep this check cheap. The engine may skip it when a rule or
        :meth:`check_permissions` already determines the outcome.
        Returning ``True`` indicates that the invocation has no side effects
        and does not override a refusal from :meth:`check_permissions`.

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data for this invocation.

        Returns:
            `bool`:
                ``True`` if this invocation is read-only, ``False`` otherwise.
        """
        return self.is_read_only

    def get_permission_inputs(
        self,
        tool_input: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Return the inputs that must each be covered by permission rules.

        Compound tools may split an invocation into individual operations.
        Deny and ask rules apply when any operation matches; allow rules
        must cover every operation. Safety checks still receive the
        original input. The returned list must not be empty.
        """
        return [tool_input]

    async def match_rule(
        self,
        rule_content: str | None,
        tool_input: dict[str, Any],
    ) -> bool:
        """Check if a permission rule matches the tool input.

        .. note:: This is an optional method. A rule with no content (``None``)
        is a tool-name-level rule that matches every invocation; a rule
        with content requires the tool to override this method with its
        own matching logic, otherwise it returns ``False``.

        This means:
        - ``_FunctionTool`` and ``MCPTool`` (which do not override this)
          can still be controlled at the tool-name level via rules like
          ``{"tool_name": "my_tool", "rule_content": None}``.
        - Specific tools (Bash, Read, Write, Edit, Glob, Grep) override
          this method to support fine-grained pattern matching.

        Args:
            rule_content (`str | None`):
                The rule pattern to match. ``None`` means "match all
                invocations of this tool" (tool-name-level rule).
            tool_input (`dict[str, Any]`):
                The tool input data

        Returns:
            `bool`:
                True if the rule matches, False otherwise
        """
        # None rule_content = tool-name-level rule, matches everything
        return rule_content is None

    async def generate_suggestions(
        self,
        tool_input: dict[str, Any],
    ) -> List[PermissionRule]:
        """Generate suggested permission rules for the tool input.

        .. note:: Suggest a single tool-name-level rule (``rule_content=None``)
        that allows all invocations of this tool. Tools can override this to
        provide finer-grained suggestions.

        For example:
        - File tools (Read/Write/Edit): suggest a glob pattern covering the
          parent directory (e.g., "src/main.py" -> "src/**")
        - Bash: suggest command prefix patterns (e.g., "git commit -m 'xxx'"
          -> "git commit:*")
        - Grep/Glob: suggest patterns based on search paths

        Args:
            tool_input (`dict[str, Any]`):
                The tool input data

        Returns:
            `List[PermissionRule]`:
                List of suggested permission rules (usually 1, max 5 for
                compound operations)
        """
        return [
            PermissionRule(
                tool_name=self.name,
                rule_content=None,
                behavior=PermissionBehavior.ALLOW,
                source="suggested",
            ),
        ]

    async def _check_file_permissions(
        self,
        file_path: str | None,
        context: PermissionContext,
        backend: "BackendBase",
        action: str,
    ) -> PermissionDecision:
        """Check Edit and Write against the filesystem used for I/O."""
        if not file_path:
            return PermissionDecision(
                behavior=PermissionBehavior.PASSTHROUGH,
                message="No file path provided",
            )

        try:
            path = await backend.expanduser(file_path)
            roots: dict[str | None, str] = {}
            if context.allow_workspace_edits or not backend.isabs(path):
                cwd = await backend.getcwd()
                if not backend.isabs(cwd):
                    raise ValueError("Invalid backend working directory")
                # Preserve path components until backend symlink resolution.
                if not backend.isabs(path):
                    path = backend.join_path(cwd, path)
                if context.allow_workspace_edits:
                    roots[None] = cwd
            if roots:
                for directory in tuple(context.working_directories):
                    root = await backend.expanduser(directory)
                    if backend.isabs(root) and root != roots[None]:
                        roots[directory] = root
            target, *resolved_roots = await backend.realpaths(
                [path, *roots.values()],
            )
        except Exception as exc:  # pylint: disable=broad-except
            # Backend SDKs have distinct transport errors. Cancellation
            # propagates because asyncio.CancelledError is a BaseException.
            # Exception messages and tracebacks can contain private paths.
            code = exc.errno if isinstance(exc, OSError) else None
            logger.debug(
                "Workspace path resolution failed "
                "tool=%s backend=%s error=%s errno=%s",
                self.name,
                type(backend).__name__,
                type(exc).__name__,
                code if isinstance(code, int) else None,
            )
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Could not verify {self.name} path {file_path}",
                decision_reason="Workspace path resolution failed",
                bypass_immune=True,
            )

        path_type = (
            PureWindowsPath if backend.os_name == "nt" else PurePosixPath
        )
        if self._is_sensitive_target(path_type(target), path):
            return PermissionDecision(
                behavior=PermissionBehavior.ASK,
                message=f"Permission required: {self.name} operation on "
                f"sensitive file {file_path}",
                decision_reason="Safety check: dangerous file or directory",
                bypass_immune=True,
            )

        matching = tuple(
            key
            for key, root in zip(roots, resolved_roots, strict=True)
            if backend.is_within(target, root)
        )
        if matching:
            grant = _WorkspaceEditGrant(
                behavior=PermissionBehavior.ALLOW,
                roots=matching,
                message=f"Permission granted for {action} {file_path} "
                "(in working directory)",
                decision_reason="File is in working directory and not "
                "a dangerous path",
            )
            if grant.is_current(context):
                return grant
        return PermissionDecision(
            behavior=PermissionBehavior.PASSTHROUGH,
            message="",
        )

    def _path_in_allowed_working_path(
        self,
        file_path: str,
        context: PermissionContext,
        base_dir: str | None = None,
    ) -> bool:
        """Check if a file path is within any allowed working directory.

        A "working directory" is ``base_dir`` (defaulting to the process's
        current directory) plus any entries in
        :attr:`PermissionContext.working_directories`. Paths
        are compared via :func:`os.path.realpath` so that aliases like
        macOS's ``/tmp`` → ``/private/tmp`` and symlinked working
        directories compare equal on both sides.

        Used by Bash for filesystem commands with workspace edit grants.

        Args:
            file_path (`str`):
                The file path to check.
            context (`PermissionContext`):
                The permission context containing the working directories.
            base_dir (`str | None`, optional):
                Directory used as the tool's working directory and as the
                base for resolving a relative ``file_path``. Defaults to the
                process's current directory when omitted.

        Returns:
            `bool`:
                True if ``file_path`` is within any allowed working
                directory.
        """
        # A tool that runs in its own directory (e.g. Bash on a backend)
        # works there, so that directory replaces the process cwd.
        current_dir = base_dir if base_dir is not None else os.getcwd()
        additional_dirs = list(context.working_directories.keys())
        all_working_dirs = [current_dir] + additional_dirs

        expanded_path = os.path.expanduser(file_path)
        if base_dir is not None and not os.path.isabs(expanded_path):
            expanded_path = os.path.join(base_dir, expanded_path)
        abs_file_path = os.path.realpath(expanded_path)

        for working_dir in all_working_dirs:
            abs_working_dir = os.path.realpath(
                os.path.expanduser(working_dir),
            )
            try:
                relative = os.path.relpath(abs_file_path, abs_working_dir)
            except ValueError:
                # On Windows, relpath raises ValueError if paths are on
                # different drives.
                continue
            # A plain prefix test misses every filesystem root: for
            # ``/`` it builds ``"//"`` and for ``D:\`` it builds
            # ``"D:\\"``, neither of which a real path starts with. The
            # relative path is ``"."`` for the directory itself and
            # otherwise only escapes upwards when it begins with
            # ``".."``.
            if relative != os.pardir and not relative.startswith(
                os.pardir + os.sep,
            ):
                return True

        return False

    def _is_dangerous_path(
        self,
        file_path: str,
        base_dir: str | None = None,
    ) -> bool:
        """Check if a file path is dangerous (sensitive file or directory).

        A path is considered dangerous if:
        1. The filename matches a dangerous file (e.g., .bashrc, .gitconfig)
        2. Any path segment matches a dangerous directory (e.g., .git, .ssh)

        Case-insensitive matching is used to prevent bypasses on
        case-insensitive filesystems (macOS, Windows).

        Args:
            file_path (`str`):
                The file path to check
            base_dir (`str | None`, optional):
                Directory a relative ``file_path`` is resolved against.
                Defaults to the process's current directory.

        Returns:
            `bool`:
                True if the path is dangerous and should require explicit
                permission

        Example:
            >>> self._is_dangerous_path("/home/user/.bashrc")
            True
            >>> self._is_dangerous_path("/home/user/.git/config")
            True
            >>> self._is_dangerous_path("/home/user/project/main.py")
            False
        """

        # Resolve symlinks so an alias is judged by its target
        expanded_path = os.path.expanduser(file_path)
        if base_dir is not None and not os.path.isabs(expanded_path):
            expanded_path = os.path.join(base_dir, expanded_path)
        abs_path = os.path.realpath(expanded_path)

        return self._is_sensitive_target(PurePath(abs_path), expanded_path)

    def _is_sensitive_target(
        self,
        path: PurePath,
        expanded_path: str,
    ) -> bool:
        """Match an already resolved path using its filesystem's syntax."""
        path_parts = path.parts
        filename = path.name
        dangerous_files = self.dangerous_files
        dangerous_directories = self.dangerous_directories
        backend = getattr(self, "_backend", None)
        if (
            isinstance(path, PureWindowsPath)
            and getattr(backend, "os_name", "nt") == "nt"
        ):
            # Missing names may retain aliases after realpath(). Preserve
            # the anchor and distinguish directory segments from the leaf.
            literal = expanded_path.startswith("\\\\?\\")
            filename = _windows_name(filename, literal=literal)
            parents = tuple(
                _windows_name(part, literal=literal, intermediate=True)
                for part in path_parts[1:-1]
            )
            path_parts = (*path_parts[:1], *parents, filename)

            # Protect both the configured spelling and its ordinary alias.
            dangerous_files = [
                _windows_name(name, literal=verbatim)
                for name in dangerous_files
                for verbatim in (False, True)
            ]
            dangerous_directories = [
                _windows_name(name, literal=verbatim, intermediate=True)
                for name in dangerous_directories
                for verbatim in (False, True)
            ]
        path_parts_lower = [p.lower() for p in path_parts]

        # Check if filename matches dangerous files (case-insensitive)
        filename_lower = filename.lower()
        for dangerous_file in dangerous_files:
            if filename_lower == dangerous_file.lower():
                return True

        # Check if any path segment matches dangerous directories
        # (case-insensitive)
        for dangerous_dir in dangerous_directories:
            dangerous_dir_lower = dangerous_dir.lower()
            if dangerous_dir_lower in path_parts_lower:
                return True

        return False
