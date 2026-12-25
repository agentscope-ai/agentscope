# -*- coding: utf-8 -*-
"""Adapters to convert functions and MCP tools to ToolProtocol."""
import asyncio
import inspect
import json
import os
import uuid
import warnings
from copy import copy, deepcopy
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import dataclass
from functools import partial
from typing import Callable, Any, AsyncGenerator, Generator, get_args
from weakref import WeakKeyDictionary, ref

import anyio
import mcp
from pydantic import AnyUrl, BaseModel, ValidationError
from pydantic_core import ErrorType

from ._types import Function
from ._base import (
    ToolBase,
    ToolMiddlewareBase,
    _implementation_identity,
    _run_tool_middlewares,
)
from ..permission import (
    PermissionBehavior,
    PermissionDecision,
)
from ._response import ToolChunk
from ._utils import (
    _build_tool_inputs,
    _extract_func_description,
    _get_callable_docstring,
    _get_callable_name,
    _remove_title_field,
)
from ..mcp._mcp_client import _StatelessToolConnection
from ..mcp._stateful_http import StatefulToolHTTPClient
from .._logging import logger
from ..mcp._utils import build_mcp_tool_name
from ..message import (
    Base64Source,
    TextBlock,
    DataBlock,
    ToolResultState,
    URLSource,
)


# A wrapper may be rebuilt around the same live closure after a checkpoint.
_FUNCTION_BINDINGS: WeakKeyDictionary[Callable, str] = WeakKeyDictionary()
_METHOD_RECEIVERS: dict[int, tuple[ref[object], str]] = {}


def _receiver_binding(receiver: object) -> str | None:
    """Identify a live receiver without relying on its hash or equality."""
    key = id(receiver)
    binding = _METHOD_RECEIVERS.get(key)
    if binding is None:
        try:
            reference = ref(
                receiver,
                lambda _: _METHOD_RECEIVERS.pop(key, None),
            )
        except TypeError:
            # Non-weakrefable objects must keep the original wrapper.
            return None
        binding = _METHOD_RECEIVERS.setdefault(
            key,
            (reference, uuid.uuid4().hex),
        )
    # An address may be reused after the original receiver is gone.
    return binding[1] if binding[0]() is receiver else None


def _model_argument_error(key: str | int, exc: Exception) -> ValueError:
    """Expose only a declared key and a built-in validation code.

    Locations, custom codes and messages can contain private inputs.
    """
    code = "validation_error"
    if isinstance(exc, ValidationError):
        errors = exc.errors(
            include_url=False,
            include_input=False,
            include_context=False,
        )
        if errors and errors[0]["type"] in get_args(ErrorType):
            code = errors[0]["type"]
    return ValueError(f"Invalid argument '{key}' [type={code}]")


@dataclass
class _CheckedArgument:
    """A value validated once from the approved JSON."""

    value: Any


class FunctionTool(ToolBase):
    """Adapter to convert a Python function to ToolProtocol.

    This class wraps a regular Python function and makes it compatible with
    the ToolProtocol interface. It automatically extracts metadata from the
    function's signature and docstring, and normalizes the return value to
    ToolChunk or AsyncGenerator[ToolChunk, None].

    For inferred schemas, toolkit calls convert model arguments after
    middleware and reserve schema-hidden parameters for Python code.
    Middleware must supply ready-to-use values for additional arguments.
    Direct Python calls and custom schemas keep the supplied values.
    Override ``call`` to receive converted inputs. An overridden ``__call__``
    retains control of dispatch and receives the original arguments.

    When rebuilding tools after a user confirmation, a bound method can
    reuse the approval only if its instance supports weak references.
    Otherwise, keep the original ``FunctionTool`` instance across calls.
    For slotted dataclasses on Python 3.11 or later, use
    ``@dataclass(slots=True, weakref_slot=True)`` to enable weak references.
    """

    is_external_tool: bool = False
    """If this tool is an external tool, which doesn't need to implement the
    __call__ method and the agent will yield the external tool call event."""
    is_mcp: bool = False
    """If this tool is an MCP tool, which will be used in the permission"""
    mcp_name: str | None = None
    """The name of the MCP server this tool belongs to, which is required if
    this tool is an MCP tool."""

    def __init__(
        self,
        func: Function,
        name: str | None = None,
        description: str | None = None,
        input_schema: dict | type[BaseModel] | None = None,
        is_concurrency_safe: bool = True,
        is_read_only: bool = False,
        is_state_injected: bool = False,
        middlewares: list[ToolMiddlewareBase] | None = None,
        permission: PermissionDecision | None = None,
    ) -> None:
        """Initialize the FunctionTool.

        Args:
            func (`Callable`):
                The Python function to wrap.
            name (`str | None`, optional):
                Custom tool name. If None, uses the function name or the
                callable object's class name when it has no function name.
            description (`str | None`, optional):
                Custom tool description. If None, extracts from docstring.
            input_schema (`dict | type[BaseModel] | None`, optional):
                Custom input schema for the tool, either a JSON schema
                dict or a pydantic ``BaseModel`` subclass (converted via
                its ``model_json_schema()``). If None, generates the
                schema from the function's type annotations and
                docstring, where constraints (e.g. enums, value ranges)
                can be expressed with ``typing.Literal`` and
                ``typing.Annotated`` with ``pydantic.Field``.
            is_concurrency_safe (`bool`, optional):
                Whether this tool is safe to call concurrently.
            is_read_only (`bool`, optional):
                Whether this tool only reads data without side effects.
            is_state_injected (`bool`, optional):
                Whether this tool requires agent state injection.
            middlewares (`list[ToolMiddlewareBase] | None`, optional):
                Tool middlewares wrapping the tool execution.
            permission (`PermissionDecision | None`, optional):
                The permission decision of this tool. If not provided, the
                user will be asked to confirm the tool call.
        """
        super().__init__(middlewares=middlewares)
        self.name = name or _get_callable_name(func)
        self.description = description or _extract_func_description(
            _get_callable_docstring(func),
        )
        if isinstance(input_schema, type) and issubclass(
            input_schema,
            BaseModel,
        ):
            input_schema = _remove_title_field(
                input_schema.model_json_schema(),
            )
        if input_schema is None:
            input_schema, self._arguments, self._hidden = _build_tool_inputs(
                func,
                is_state_injected,
            )
        elif input_schema == {}:
            # Registered tools require an object schema even for open input.
            input_schema = {"type": "object", "properties": {}}
        self.input_schema = input_schema
        self.is_concurrency_safe = is_concurrency_safe
        self.is_read_only = is_read_only
        self.is_state_injected = is_state_injected
        self.is_external_tool = False
        self.is_mcp = False
        self._func = func
        self._permission = permission
        self._cache_call_parameters()

    def _function_identity(self, func: Callable) -> tuple:
        """Include Python bindings that are absent from the tool schema."""

        def binding(value: Any) -> tuple:
            """Avoid invoking user repr or equality on opaque values."""
            if value is None or type(value) in (bool, int, float, str, bytes):
                return (type(value).__name__, value)
            if type(value) is tuple:
                return ("tuple", tuple(binding(v) for v in value))
            # Keep opaque captures local to the original Python callable.
            key = _FUNCTION_BINDINGS.get(func)
            if key is None:
                key = _FUNCTION_BINDINGS.setdefault(func, uuid.uuid4().hex)
            return ("instance", key, id(value))

        if type(func) is partial:
            return (
                "partial",
                self._function_identity(func.func),
                binding(func.args),
                binding(tuple(func.keywords.items())),
            )
        if inspect.ismethod(func):
            receiver = _receiver_binding(func.__self__)
            if receiver is not None:
                return (
                    "method",
                    os.getpid(),
                    receiver,
                    self._function_identity(func.__func__),
                )
        identity = _implementation_identity(func)
        if not inspect.isfunction(func):
            return identity, self._instance_binding(), id(func)
        if not (func.__closure__ or func.__defaults__ or func.__kwdefaults__):
            return identity
        try:
            captures = tuple(c.cell_contents for c in func.__closure__ or ())
        except ValueError:
            # An empty closure cell has no portable value yet.
            return identity, binding(func)
        return (
            identity,
            binding(captures),
            binding(func.__defaults__),
            binding(tuple((func.__kwdefaults__ or {}).items())),
        )

    def _confirmation_scope(self) -> tuple:
        """Distinguish functions registered under the same public name."""
        return (
            *super()._confirmation_scope(),
            self._function_identity(self._func),
        )

    def approval_identity(self) -> tuple:
        """Catch rebinding while a review or confirmation is pending."""
        return id(self), self.confirmation_identity()

    def __getstate__(self) -> Any:
        """Rebuild argument adapters lazily after restoring the callable."""
        state = super().__getstate__()
        # Subclasses with slots also have a separate slot-state dictionary.
        attrs = state[0] if isinstance(state, tuple) else state
        if attrs and "_arguments" in attrs:
            attrs = {**attrs, "_arguments": None}
            return (attrs, state[1]) if isinstance(state, tuple) else attrs
        return state

    def _cache_call_parameters(self) -> None:
        """Track how named tool inputs bind to the wrapped callable."""
        try:
            parameters = inspect.signature(self._func).parameters.values()
        except (TypeError, ValueError):
            parameters = []
        self._positional_only_params = [
            param
            for param in parameters
            if param.kind == inspect.Parameter.POSITIONAL_ONLY
        ]
        self._accepts_extra_keywords = any(
            param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters
        )

    async def check_permissions(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the tool usage.

        Returns:
            `PermissionDecision`:
                The permission decision given in the constructor, or asking
                the user to confirm the tool call if not provided.
        """
        if self._permission is not None:
            return self._permission

        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="Custom function tools must be explicitly allowed "
            "by the user.",
        )

    def _validate_model_input(self, kwargs: dict) -> None:
        """Only middleware can provide schema-hidden arguments."""
        if not hasattr(self, "_arguments"):  # Custom schema or legacy pickle.
            return
        if self._arguments is None:
            _, self._arguments, self._hidden = _build_tool_inputs(
                self._func,
                self.is_state_injected,
            )
        if self._hidden.intersection(kwargs):
            raise ValueError("Cannot supply a hidden tool argument")

    def _dispatch_inputs(self, kwargs: dict) -> tuple[dict, dict]:
        """Use public aliases for approval and keep hidden objects local."""
        if not hasattr(self, "_arguments"):
            return super()._dispatch_inputs(kwargs)
        public = kwargs.copy()
        injected = {k: public.pop(k) for k in self._hidden if k in public}
        for key, (name, _) in self._arguments.items():
            if name in public and name not in self._arguments:
                if key in public:
                    raise ValueError(f"Multiple values for argument '{name}'")
                public[key] = public.pop(name)
        return public, injected

    def _checked_argument(
        self,
        key: str,
        value: Any,
        original: Any,
    ) -> _CheckedArgument:
        """Require the approved JSON to reconstruct the middleware value."""
        if (
            not hasattr(self, "_arguments")
            or key not in self._arguments
            or type(self).__call__ is not ToolBase.__call__
        ):
            return super()._checked_argument(key, value, original)
        _, adapter = self._arguments[key]
        if adapter is None:
            return super()._checked_argument(key, value, original)
        try:
            restored = adapter.validate_json(json.dumps(value))
            if type(restored) is not type(original) or restored != original:
                raise ValueError("Lossy tool argument conversion")
            return _CheckedArgument(restored)
        except Exception as exc:
            raise _model_argument_error(key, exc) from None

    async def _call_from_json(self, kwargs: dict[str, Any]) -> Any:
        """Convert only declared model inputs after middleware runs."""
        if (
            not hasattr(self, "_arguments")
            or type(self).__call__ is not ToolBase.__call__
        ):
            return await super()._call_from_json(kwargs)

        # A public alias takes precedence over another parameter's name.
        supplied = {
            key: (name, adapter)
            for key, (name, adapter, _) in self._arguments.items()
            if key in kwargs
            or (name in kwargs and name not in self._arguments)
        }

        def invoke(**inputs: Any) -> Any:
            converted = {}
            for key, (name, adapter) in supplied.items():
                # A middleware may normalize a public alias to its name.
                source = key
                if name != key and name in inputs and name not in supplied:
                    if key in inputs:
                        raise ValueError(
                            f"Multiple values for argument '{name}'",
                        )
                    source = name
                if source not in inputs:
                    continue
                if (
                    name != key
                    and self._accepts_extra_keywords
                    and any(
                        p.name == name
                        and p.default is not inspect.Parameter.empty
                        for p in self._positional_only_params
                    )
                ):
                    raise ValueError(f"Ambiguous positional argument '{key}'")

                value = inputs.pop(source)
                if isinstance(value, _CheckedArgument):
                    value = value.value
                elif adapter is not None:
                    try:
                        try:
                            payload = json.dumps(value)
                        except TypeError:
                            # Middleware can replace JSON with a Python object.
                            value = adapter.validate_python(value)
                        else:
                            value = adapter.validate_json(payload)
                            # Only direct JSON iterables are known to end.
                            # A custom validator can return an infinite one.
                            if adapter.core_schema["type"] == "generator":
                                value = iter(list(value))
                    except Exception as exc:
                        raise _model_argument_error(key, exc) from None
                converted[name] = value
            # Apply defaults declared through ``Field``, which the schema
            # advertises but the Python signature does not provide. This
            # also covers an argument that a middleware removed.
            for key, (name, adapter, field) in self._arguments.items():
                if field is None or name in inputs or name in converted:
                    continue
                # A factory may read the arguments converted so far.
                value = field.get_default(
                    call_default_factory=True,
                    validated_data=dict(converted),
                )
                if field.validate_default and adapter is not None:
                    try:
                        value = adapter.validate_python(value)
                    except Exception as exc:
                        raise _model_argument_error(key, exc) from None
                converted[name] = value
            return self.call(**inputs, **converted)

        return await _run_tool_middlewares(self, invoke, kwargs)

    async def call(
        self,
        **kwargs: Any,
    ) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        """Invoke the wrapped function in an async style.

        Returns:
            `ToolChunk` or `AsyncGenerator[ToolChunk, None]`:
                The normalized result of the function execution.
        """
        # In a legacy pickle the callable may be restored after its tool.
        if not (
            hasattr(self, "_positional_only_params")
            and hasattr(self, "_accepts_extra_keywords")
        ):
            self._cache_call_parameters()

        args: list[Any] = []
        # Defaults of omitted parameters, needed only if a later
        # positional-only argument is given.
        skipped_defaults: list[Any] = []
        for param in self._positional_only_params:
            is_injected_state = (
                self.is_state_injected and param.name == "_agent_state"
            )
            # An undeclared key can match an optional positional-only
            # parameter and still belong in **kwargs (e.g. Counter).
            if param.name in kwargs and (
                not self._accepts_extra_keywords
                or param.default is inspect.Parameter.empty
                or param.name in self.input_schema.get("properties", {})
                or is_injected_state
            ):
                args.extend(skipped_defaults)
                skipped_defaults = []
                args.append(kwargs.pop(param.name))
            elif param.default is not inspect.Parameter.empty:
                skipped_defaults.append(param.default)
            else:
                break

        result = self._func(*args, **kwargs)
        if inspect.isawaitable(result):
            result = await result

        if isinstance(result, AsyncGenerator):

            async def _stream() -> AsyncGenerator[ToolChunk, None]:
                async for chunk in result:
                    if isinstance(chunk, ToolChunk):
                        yield chunk
                    else:
                        yield self._convert_func_result_to_chunk(chunk)

            return _stream()

        if isinstance(result, Generator):

            async def _stream() -> AsyncGenerator[ToolChunk, None]:
                for chunk in result:
                    if isinstance(chunk, ToolChunk):
                        yield chunk
                    else:
                        yield self._convert_func_result_to_chunk(chunk)

            return _stream()

        return self._convert_func_result_to_chunk(result)

    @staticmethod
    def _convert_func_result_to_chunk(
        result: Any,
    ) -> ToolChunk:
        if isinstance(result, ToolChunk):
            return result
        if isinstance(result, str):
            text = result
        else:
            try:
                text = json.dumps(result, ensure_ascii=False)
            except (TypeError, ValueError):
                text = str(result)
        return ToolChunk(
            content=[TextBlock(text=text)],
            state=ToolResultState.RUNNING,
        )


class MCPTool(ToolBase):
    """Adapter to convert an MCP tool to ToolProtocol.

    This class wraps an MCP tool and makes it compatible with the ToolProtocol
    interface. It handles the conversion between MCP's result format and
    AgentScope's ToolChunk format.
    """

    is_mcp: bool = True
    """Whether this tool is an MCP tool."""
    is_state_injected: bool = False
    """The mcp tools is prohibited state injection for safety reason."""

    def __init__(
        self,
        mcp_name: str,
        tool: mcp.types.Tool,
        client_gen: Callable[..., AbstractAsyncContextManager[Any]]
        | None = None,
        session: Any | None = None,
        timeout: float | None = None,
        middlewares: list[ToolMiddlewareBase] | None = None,
        stream_progress: bool = False,
        trust_annotations: bool = True,
        service_scope: bytes = b"",
        stateful_http: StatefulToolHTTPClient | None = None,
        check_enabled: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the MCPTool.

        Args:
            mcp_name (`str`):
                The name of the MCP server instance.
            tool (`mcp.types.Tool`):
                The MCP tool definition.
            client_gen (`Callable[..., AbstractAsyncContextManager[Any]] \
            | None`, optional):
                The MCP client generator function for stateless clients.
                Its context manager should yield a connected ``mcp.Client``.
                Legacy transport tuples are accepted with a deprecation
                warning; only their read and write streams are used.
                Either this or ``session`` must be provided.
            session (`mcp.Client | None`, optional):
                The MCP high-level client for stateful clients.
                Either this or ``client_gen`` must be provided.
            timeout (`float | None`, optional):
                The timeout in seconds for tool execution.
            middlewares (`list[ToolMiddlewareBase] | None`, optional):
                Tool middlewares wrapping the tool execution.
            stream_progress (`bool`, defaults to `False`):
                Return a progress/result stream instead of the final chunk.
            stateful_http:
                Live HTTP transport used to check approved credentials.
            service_scope (`bytes`):
                Opaque fingerprint of the configured service and credentials.
            trust_annotations (`bool`, defaults to `True`):
                Whether to trust the tool annotations reported by the MCP
                server. If `False`, the ``readOnlyHint`` annotation is
                ignored and the tool is never treated as read-only.
            check_enabled:
                Check the owning server before starting a new call.
        """
        super().__init__(middlewares=middlewares)
        self.mcp_name = mcp_name
        self.stream_progress = stream_progress
        self._check_enabled = check_enabled

        # LLM providers enforce ^[a-zA-Z0-9_-]+$ on tool names.
        # mcp_name is validated in MCPClient.model_post_init;
        # tool.name comes from the MCP server and may contain dots,
        # colons, etc. — replace illegal chars with "x" (not "_")
        # to avoid collisions with the "__" separator.
        # self._tool.name retains the original for server-side calls.
        self.name = build_mcp_tool_name(mcp_name, tool.name)
        if not self.name.endswith(f"__{tool.name}"):
            logger.debug(
                "MCP tool name sanitized: '%s' -> '%s'.",
                tool.name,
                self.name,
            )

        self.description = tool.description or ""

        # Preserve the full input_schema (including $defs, anyOf, oneOf,
        # etc.) rather than only copying "properties" and "required",
        # which would silently drop any nested type definitions that the
        # LLM needs to resolve $ref pointers.
        _schema = dict(tool.input_schema) if tool.input_schema else {}
        _schema.setdefault("type", "object")
        _schema.setdefault("properties", {})
        _schema.setdefault("required", [])
        self.input_schema = _schema

        # By default
        self.is_concurrency_safe = False
        self.is_external_tool = False

        # Extract is_read_only from MCP tool annotations. The annotations are
        # self-reported by the server, and a read-only tool is auto-allowed
        # by the permission engine in every mode, so the hint is only
        # honored for trusted servers.
        self.is_read_only = False
        if tool.annotations and tool.annotations.read_only_hint:
            if trust_annotations:
                self.is_read_only = True
            else:
                logger.debug(
                    "Ignored the read-only hint of MCP tool '%s' as the "
                    "annotations of MCP '%s' are not trusted.",
                    tool.name,
                    mcp_name,
                )

        # Store MCP tool and connection info
        self._approval_scope = (service_scope, trust_annotations)
        self._tool = tool
        self._client_gen = client_gen
        self._session = session
        self._stateful_http = stateful_http
        self._discovery_version = (
            stateful_http.credential_version if stateful_http else None
        )
        self._approved_version: int | None = None
        self._approved_definition: str | None = None

        if timeout:
            self._timeout = float(timeout)
        else:
            self._timeout = None

        # Validate that either client_gen or session is provided
        if (client_gen is None and session is None) or (
            client_gen is not None and session is not None
        ):
            raise ValueError(
                "Either client_gen or session must be provided, but not both.",
            )

    @staticmethod
    def _descriptor_identity(tool: mcp.types.Tool) -> str:
        """Compare complete JSON definitions, including typed schema values."""
        return json.dumps(tool.model_dump(mode="json"), sort_keys=True)

    def _definition_identity(self) -> tuple:
        """Snapshot the configured service, tool definition and policy."""
        scope = self._approval_scope
        if isinstance(self._client_gen, _StatelessToolConnection):
            scope = (self._client_gen.service_scope(), scope[1])
        return (
            type(self),
            self.mcp_name,
            scope,
            self._descriptor_identity(self._tool),
            self.is_read_only,
        )

    def approval_identity(self) -> tuple:
        """Bind in-flight approval to the live client and middleware."""
        factory = self._client_gen
        if isinstance(factory, _StatelessToolConnection):
            factory_id = (id(factory.client), id(type(factory)))
        else:
            factory_id = (
                id(getattr(factory, "__self__", None)),
                id(getattr(factory, "__func__", factory)),
            )
        return (
            self._definition_identity(),
            id(self._session),
            self._stateful_http.credential_version
            if self._stateful_http
            else None,
            factory_id,
            tuple(map(id, self._middlewares)),
        )

    def bind_for_dispatch(self) -> "MCPTool":
        """Capture the transport and remote tool selected at commitment."""
        # pylint: disable=protected-access
        bound = copy(self)
        bound._middlewares = list(self._middlewares)
        bound._tool = self._tool.model_copy(deep=True)
        bound._approved_definition = self._descriptor_identity(bound._tool)
        bound._approved_version = self._discovery_version
        if isinstance(self._client_gen, _StatelessToolConnection):
            bound._client_gen = self._client_gen.bind()
        return bound

    def _confirmation_scope(self) -> tuple:
        """Configured endpoints can be recognized after a restart."""
        if self._approval_scope[0] and not self._middlewares:
            return self._definition_identity()
        return super()._confirmation_scope()

    async def check_permissions(
        self,
        *_args: Any,
        **_kwargs: Any,
    ) -> PermissionDecision:
        """Check permissions for the MCP tool usage.

        Default implementation allows all operations.

        Returns:
            `PermissionDecision`:
                Permission decision (default: ask for confirmation).
        """
        if self.is_read_only:
            return PermissionDecision(
                behavior=PermissionBehavior.ALLOW,
                message="This is a read-only MCP tool. Allowing execution.",
            )
        return PermissionDecision(
            behavior=PermissionBehavior.ASK,
            message="MCP tools must be explicitly allowed by the user.",
        )

    async def call(
        self,
        /,
        **kwargs: Any,
    ) -> ToolChunk | AsyncGenerator[ToolChunk, None]:
        """Return the final result, or stream when ``stream_progress=True``.

        Progress is best-effort snapshot delivery, not a lossless event log.
        At most 1024 pending progress updates are retained; overflow drops
        the oldest updates without reporting a dropped count. Consumers
        must not depend on receiving every update. Buffer overflow does not
        discard the final result, which is emitted separately.

        Args:
            **kwargs: Arguments to pass to the MCP tool.

        Returns:
            `ToolChunk | AsyncGenerator[ToolChunk, None]`:
                The final result by default. When streaming is enabled,
                progress chunks followed by the converted tool result.
        """
        stream = self._stream_call(
            deepcopy(kwargs),
            self._session,
            self._client_gen,
            self._tool.name,
            self._timeout,
            self._approved_version,
        )
        if self.stream_progress:
            return stream
        final_chunk: ToolChunk | None = None
        async for chunk in stream:
            if chunk.is_last:
                final_chunk = chunk
        if final_chunk is None:
            raise RuntimeError(
                f"MCP tool {self.name!r} returned no final chunk.",
            )
        return final_chunk

    def _retry_client(self, client: mcp.Client) -> mcp.Client:
        """Check the fresh descriptor before the SDK resends a bound call."""
        approved = self._approved_definition
        if approved is None:
            return client

        async def relist(name: str) -> None:
            cursor = None
            # Match the SDK's bounded, timeout-guarded refresh on mismatch.
            for _ in range(100):
                page = await client.list_tools(
                    cursor=cursor,
                    cache_mode="refresh",
                )
                for tool in page.tools:
                    if tool.name == name:
                        if self._descriptor_identity(tool) == approved:
                            return
                        raise RuntimeError(
                            f"MCP tool {name!r} changed; fresh approval "
                            "is required before retrying.",
                        )
                cursor = page.next_cursor
                if cursor is None:
                    break
            raise RuntimeError(f"Cannot verify approved MCP tool {name!r}.")

        # The original client and session can serve concurrent approvals.
        # Only this invocation replaces the SDK's mismatch-recovery hook.
        scoped = copy(client)
        scoped._relist_tool = relist  # pylint: disable=protected-access
        return scoped

    async def _stream_call(
        self,
        kwargs: dict[str, Any],
        session: Any,
        client_gen: Callable[..., AbstractAsyncContextManager[Any]] | None,
        remote_name: str,
        timeout: float | None,
        approved_version: int | None,
    ) -> AsyncGenerator[ToolChunk, None]:
        """Run one MCP call and expose request-scoped progress updates."""
        if self._check_enabled is not None:
            self._check_enabled()
        # Progress is a snapshot; retain the newest 1024 pending updates.
        progress_queue: asyncio.Queue[ToolChunk] = asyncio.Queue(maxsize=1024)
        accepting_progress = True

        async def _on_progress(
            progress: float,
            total: float | None,
            message: str | None,
        ) -> None:
            if accepting_progress:
                if progress_queue.full():
                    progress_queue.get_nowait()
                progress_queue.put_nowait(
                    ToolChunk(
                        content=[],
                        state=ToolResultState.RUNNING,
                        is_last=False,
                        metadata={
                            "mcp_progress": {
                                "progress": progress,
                                "total": total,
                                "message": message,
                            },
                        },
                    ),
                )

        async def _invoke() -> mcp.types.CallToolResult:
            async with AsyncExitStack() as stack:
                client = session
                if client_gen:
                    client = await stack.enter_async_context(
                        client_gen(),
                    )
                    if isinstance(client, tuple):
                        warnings.warn(
                            "MCPTool client_gen yielding transport tuples "
                            "is deprecated; yield a connected mcp.Client "
                            "instead.",
                            DeprecationWarning,
                            stacklevel=2,
                        )
                        client = await stack.enter_async_context(
                            mcp.ClientSession(client[0], client[1]),
                        )
                        await client.initialize()
                options = {}
                if approved_version is not None:
                    key = StatefulToolHTTPClient.version_key
                    options["meta"] = {key: approved_version}
                if isinstance(client, mcp.Client):
                    client = self._retry_client(client)
                return await client.call_tool(
                    remote_name,
                    arguments=kwargs,
                    read_timeout_seconds=timeout,
                    progress_callback=_on_progress,
                    **options,
                )

        call_task = asyncio.create_task(_invoke())
        progress_task: asyncio.Task[ToolChunk] | None = None
        try:
            while not call_task.done():
                progress_task = asyncio.create_task(progress_queue.get())
                done, _ = await asyncio.wait(
                    {call_task, progress_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if progress_task in done:
                    yield progress_task.result()
                    progress_task = None
                else:
                    progress_task.cancel()
                    try:
                        await progress_task
                    except asyncio.CancelledError:
                        pass
                    progress_task = None

            accepting_progress = False
            while not progress_queue.empty():
                yield progress_queue.get_nowait()
            result = await call_task

            content = self._convert_mcp_content_to_blocks(result.content)
            if result.structured_content is not None and not any(
                isinstance(block, TextBlock) for block in content
            ):
                content.append(
                    TextBlock(
                        text=json.dumps(
                            result.structured_content,
                            ensure_ascii=False,
                        ),
                    ),
                )

            yield ToolChunk(
                content=content,
                state=(
                    ToolResultState.ERROR
                    if result.is_error
                    else ToolResultState.RUNNING
                ),
                is_last=True,
            )
        finally:
            accepting_progress = False
            # Repeated AnyIO cancellation must not interrupt the SDK's
            # cancellation notification while we wait for its cleanup.
            with anyio.CancelScope(shield=True):
                if progress_task is not None and not progress_task.done():
                    progress_task.cancel()
                    try:
                        await progress_task
                    except asyncio.CancelledError:
                        pass
                if not call_task.done():
                    call_task.cancel()
                    try:
                        await call_task
                    except asyncio.CancelledError:
                        pass
                elif not call_task.cancelled():
                    # The stream may close at a progress yield after a failure.
                    call_task.exception()

    @staticmethod
    def _convert_mcp_content_to_blocks(
        mcp_content_blocks: list,
    ) -> list[TextBlock | DataBlock]:
        """Convert MCP content directly to AgentScope message blocks."""
        blocks: list[TextBlock | DataBlock] = []
        for content in mcp_content_blocks:
            if isinstance(content, mcp.types.TextContent):
                blocks.append(TextBlock(text=content.text))
            elif isinstance(
                content,
                (mcp.types.ImageContent, mcp.types.AudioContent),
            ):
                blocks.append(
                    DataBlock(
                        source=Base64Source(
                            media_type=content.mime_type,
                            data=content.data,
                        ),
                    ),
                )
            elif isinstance(content, mcp.types.EmbeddedResource):
                if isinstance(
                    content.resource,
                    mcp.types.TextResourceContents,
                ):
                    blocks.append(
                        TextBlock(
                            text=content.resource.model_dump_json(
                                indent=2,
                            ),
                        ),
                    )
                elif isinstance(
                    content.resource,
                    mcp.types.BlobResourceContents,
                ):
                    blocks.append(
                        DataBlock(
                            source=Base64Source(
                                media_type=content.resource.mime_type
                                or "application/octet-stream",
                                data=content.resource.blob,
                            ),
                        ),
                    )
                else:
                    logger.error(
                        "Unsupported EmbeddedResource content type: %s.",
                        type(content.resource),
                    )
            elif isinstance(
                content,
                (mcp.types.ResourceLink, mcp.types.ResourceContents),
            ):
                media_type = content.mime_type
                name = None
                if isinstance(content, mcp.types.ResourceLink):
                    media_type = media_type or "application/octet-stream"
                    name = content.name
                try:
                    url = AnyUrl(str(content.uri))
                except ValidationError:
                    message = (
                        f"<unconvertible MCP resource URI: {content.uri}>"
                    )
                    logger.warning(message)
                    blocks.append(TextBlock(text=message))
                    continue
                blocks.append(
                    DataBlock(
                        source=URLSource(media_type=media_type, url=url),
                        name=name,
                    ),
                )
            else:
                logger.warning(
                    "Unsupported content type: %s. Skipping this content.",
                    type(content),
                )
        return blocks
