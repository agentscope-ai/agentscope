# -*- coding: utf-8 -*-
"""The common utilities for agentscope library."""
import base64
import copy
import inspect
import json
import os
import re
import uuid
from collections.abc import Iterator
from datetime import datetime
from typing import Any, Callable, Final
from urllib.parse import unquote

from pydantic_core import from_json

from .._logging import logger
from ..exception import ToolJSONDecodeError


# These mappings use property names as keys and schemas as values.
_SCHEMA_MAP_KEYWORDS = frozenset(
    {"properties", "patternProperties", "dependentSchemas", "dependencies"},
)
_NAMED_SCHEMA_MAPS = _SCHEMA_MAP_KEYWORDS | {"$defs", "definitions"}
# These keywords hold instance data, which must be kept verbatim.
_INSTANCE_VALUE_KEYWORDS = frozenset(
    {"default", "const", "enum", "examples"},
)
# Match escape pairs and individual quotes without looking for a closing quote.
_ARGUMENT_TOKENS = re.compile(
    r"""\\[\s\S]|["']|[:\[,][ \t\r\n]*"""
    r"(?P<word>[+-]?[^\W\d][\w.-]*)(?=[ \t\r\n]*(?P<end>[,}\]]))",
)

_id_factory: Callable[[], str] = lambda: uuid.uuid4().hex
_timestamp_factory: Callable[[], str] = lambda: datetime.now().isoformat()


def set_id_factory(factory: Callable[[], str]) -> None:
    """Override the global ID factory used by all AgentScope entities.

    Entity IDs default to ``uuid.uuid4().hex``. Call this once at
    startup to substitute a different strategy.

    .. note::
        Security-sensitive tokens (gateway tokens, Redis lock tokens)
        are **not** affected and always use ``uuid.uuid4().hex``.

    Args:
        factory (`Callable[[], str]`):
            A no-arg callable returning a string ID.

    Raises:
        TypeError: If ``factory`` is not callable.

    Example:
        >>> from agentscope import set_id_factory
        >>> set_id_factory(lambda: uuid7().hex)
    """
    if not callable(factory):
        raise TypeError(
            f"factory must be a callable, got {type(factory).__name__}",
        )
    global _id_factory
    _id_factory = factory


def set_timestamp_factory(factory: Callable[[], str]) -> None:
    """Override the global timestamp factory used by all AgentScope entities.

    Args:
        factory (`Callable[[], str]`):
            A no-arg callable returning a string ID.

    Raises:
        TypeError: If ``factory`` is not callable.
    """
    if not callable(factory):
        raise TypeError(
            f"factory must be a callable, got {type(factory).__name__}",
        )
    global _timestamp_factory
    _timestamp_factory = factory


def _generate_id() -> str:
    """Generate an ID string using the current global ID factory."""
    return _id_factory()


def _generate_timestamp() -> str:
    """Generate a timestamp string using the current global
    timestamp factory."""
    return _timestamp_factory()


def _normalize_local_path(path: str) -> str:
    """Expand user-home shorthand and return an absolute local path."""
    return os.path.abspath(os.path.expanduser(path))


def _has_dropped_keys(original: Any, repaired: Any) -> bool:
    """Whether any dict in ``repaired`` lost a key it has in ``original``."""
    if isinstance(original, dict) and isinstance(repaired, dict):
        return bool(original.keys() - repaired.keys()) or any(
            _has_dropped_keys(original[key], value)
            for key, value in repaired.items()
            if key in original
        )
    if isinstance(original, list) and isinstance(repaired, list):
        # ``zip`` below stops at the shorter list, so a truncated repair
        # would otherwise hide the trailing elements it dropped.
        if len(repaired) < len(original):
            return True
        return any(
            _has_dropped_keys(item, fixed)
            for item, fixed in zip(original, repaired)
        )
    return False


def _mark_bare_values(text: str) -> tuple[str, dict[str, tuple[str, str]]]:
    """Label each bare word to locate its source separator in a test parse."""
    quote = ""
    parts = []
    last_end = 0
    labels: dict[str, tuple[str, str]] = {}
    prefix = ""
    for match in _ARGUMENT_TOKENS.finditer(text):
        if match[0] in ('"', "'"):
            if quote == match[0]:
                quote = ""
            elif not quote:
                quote = match[0]
        elif not quote and (word := match["word"]):
            if word.lower() in ("true", "false", "null"):
                continue
            start, end = match.span("word")
            if not labels:
                prefix = uuid.uuid4().hex
            label = f"{prefix}:{start}"
            parts.extend((text[last_end:start], f'"{label}"'))
            last_end = end
            labels[label] = (word, match["end"])
    if parts:
        parts.append(text[last_end:])
        return "".join(parts), labels
    return text, labels


def _absorbed_separator(
    value: Any,
    reference: Any,
    labels: dict[str, tuple[str, str]],
) -> bool:
    """Check corresponding fields for a bare word plus its source separator."""
    if isinstance(value, dict) and isinstance(reference, dict):
        return any(
            _absorbed_separator(item, reference[key], labels)
            for key, item in value.items()
            if key in reference
        )
    if isinstance(value, list) and isinstance(reference, list):
        return any(
            _absorbed_separator(item, other, labels)
            for item, other in zip(value, reference)
        )
    if (
        isinstance(value, str)
        and isinstance(reference, str)
        and reference in labels
    ):
        word, separator = labels[reference]
        if word in ("-Infinity", "+Infinity") and value.startswith("Infinity"):
            word = "Infinity"
        if value.startswith(word):
            return value[len(word) :].lstrip().startswith(separator)
    return False


def _recover_json_prefix(error: json.JSONDecodeError) -> Any:
    """Recover values only when the input ends within a JSON document."""
    # The strict reader waits for four digits before checking a Unicode escape.
    if error.msg == "Invalid \\uXXXX escape" and not re.fullmatch(
        r"u[0-9a-fA-F]{0,4}",
        error.doc[error.pos :],
    ):
        return None
    try:
        from_json(error.doc, allow_inf_nan=False)
    except ValueError as exc:
        if str(exc).startswith("EOF while parsing "):
            return from_json(
                error.doc,
                allow_partial="trailing-strings",
                allow_inf_nan=False,
            )
    return None


def _json_loads_with_repair(
    json_str: str,
    schema: dict | None = None,
) -> dict:
    """The given json_str maybe incomplete, e.g. '{"key', or carry arguments
    whose types don't match the schema, e.g. '{"n": "42"}', so we need to
    repair and load it into a Python object.

    .. note::
        This function is currently only used for parsing the streaming output
        of the argument field in `tool_use`, so the parsed result must be a
        dict.

    Args:
        json_str (`str`):
            The JSON string to parse, which may be incomplete or malformed.
        schema (`dict`, optional):
            An optional JSON schema to guide the repair process. The repair
            is best-effort: arguments that it cannot fix are returned
            unchanged, so that the caller's validation reports them.

    Returns:
        `dict`:
            A dictionary parsed from the JSON string after repair attempts.

    Raises:
        `ToolJSONDecodeError`:
            If the JSON string cannot be loaded into a dict.
    """
    # Some providers stream no arguments at all for a no-argument tool call
    if not json_str.strip():
        return {}

    parsed = None
    repair_input = json_str
    error_message = "Error: Failed to parse your tool arguments."
    try:
        # Loads directly. A valid dict still goes through the repair below
        # when a schema is given, because its argument types may be wrong.
        parsed = json.loads(json_str)
        if not isinstance(parsed, dict):
            error_message = (
                f"Error: Your argument string is decoded into a "
                f"{type(parsed)} object, but a dict object is expected!"
            )

        elif schema is None:
            try:
                # NaN and Infinity are accepted as numbers by jsonschema, but
                # silently bypass the minimum/maximum constraints. Apply the
                # same guard as the schema path so both paths treat them
                # identically.
                json.dumps(parsed, allow_nan=False)
            except ValueError:
                error_message = (
                    "Error: NaN and Infinity are not valid JSON numbers."
                )
            else:
                return parsed
    except json.JSONDecodeError as e:
        error_message = (
            f"Error: When decoding your tool arguments from JSON format "
            f"to a Python dictionary, a JSONDecodeError was raised with "
            f"message: {str(e)}."
        )
        try:
            recovered = _recover_json_prefix(e)
            if isinstance(recovered, dict):
                repair_input = json.dumps(recovered, allow_nan=False)
                if schema is None:
                    return recovered
                parsed = recovered
        except ValueError:
            pass

    try:
        # Try to repair with json_repair
        from json_repair import repair_json

        source = parsed
        if parsed is None:
            source = repair_json(
                json_str,
                stream_stable=True,
                return_objects=True,
            )
            if isinstance(source, dict):
                marked, labels = _mark_bare_values(json_str)
                if labels:
                    reference = repair_json(
                        marked,
                        stream_stable=True,
                        return_objects=True,
                    )
                    if _absorbed_separator(source, reference, labels):
                        raise ValueError("bare value absorbed a separator")
                if schema is not None:
                    repair_input = json.dumps(source, allow_nan=False)

        if schema is None and isinstance(source, dict):
            res = source
        else:
            try:
                res = repair_json(
                    repair_input,
                    stream_stable=True,
                    schema=schema,
                    return_objects=True,
                )
            except ValueError:
                res = parsed

        if isinstance(res, dict):
            if (
                res is not source
                and isinstance(source, dict)
                and _has_dropped_keys(source, res)
            ):
                res = source

            try:
                # NaN and Infinity are accepted as numbers by jsonschema, but
                # silently bypass the minimum/maximum constraints.
                json.dumps(res, allow_nan=False)
            except ValueError:
                error_message = (
                    "Error: NaN and Infinity are not valid JSON numbers."
                )
            else:
                return res

    except Exception:
        # Whatever the error is, we throw the original error message to the
        # agent, which is more helpful for debugging.
        pass

    # If still failed, we throw the original error message to the agent, rather
    # than the error from json_repair, which is less helpful for debugging.
    if len(json_str) > 200:
        error_json_str = json_str[:100] + "[TRUNCATE]" + json_str[-100:]
        ellipsis_hint = (
            "(Because the JSON string is too long, a truncated label "
            '"[TRUNCATE]" is used here to indicate the truncation)'
        )
    else:
        error_json_str = json_str
        ellipsis_hint = ""

    raise ToolJSONDecodeError(
        f"""<system-reminder>{error_message}

Your argument string is decoded by the following code snippet{ellipsis_hint}:
```python
import json

your_tool_arguments = {repr(error_json_str)}
json.loads(your_tool_arguments)
```

**You should recorrect the arguments in JSON format.**</system-reminder>""",
    )


def _get_timestamp(add_random_suffix: bool = False) -> str:
    """Get the current timestamp in the format YYYY-MM-DD HH:MM:SS.sss."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

    if add_random_suffix:
        # Add a random suffix to the timestamp
        timestamp += f"_{os.urandom(3).hex()}"

    return timestamp


async def _execute_async_or_sync_func(
    func: Callable,
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Execute an async or sync callable and return its result.

    The callable is invoked first. If that call returns an awaitable,
    the awaitable is awaited before the result is returned. Sync
    callables that return a plain value are unchanged.

    Deciding from the callable alone, with
    ``inspect.iscoroutinefunction``, misses sync wrappers around
    ``async def``: a ``functools.wraps`` decorator, ``functools.partial``
    on older Python versions, and a callable object whose ``__call__``
    is async. Those wrappers return a coroutine, and a coroutine object
    is truthy, so a permission hook would match every input if the
    coroutine were left un-awaited.

    Args:
        func (`Callable`):
            The function to be executed, which can be either async or sync.
        *args (`Any`):
            Positional arguments to be passed to the function.
        **kwargs (`Any`):
            Keyword arguments to be passed to the function.

    Returns:
        `Any`:
            The result of the function execution.
    """

    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        result = await result
    return result


def _get_bytes_from_web_url(
    url: str,
    max_retries: int = 3,
) -> str:
    """Get the bytes from a given URL.

    Args:
        url (`str`):
            The URL to fetch the bytes from.
        max_retries (`int`, defaults to `3`):
            The maximum number of retries.
    """
    import requests

    for _ in range(max_retries):
        try:
            response = requests.get(url)
            response.raise_for_status()
            return response.content.decode("utf-8")

        except UnicodeDecodeError:
            return base64.b64encode(response.content).decode("ascii")

        except Exception as e:
            logger.info(
                "Failed to fetch bytes from URL %s. Error %s. Retrying...",
                url,
                str(e),
            )

    raise RuntimeError(
        f"Failed to fetch bytes from URL `{url}` after {max_retries} retries.",
    )


def _map_text_to_uuid(text: str) -> str:
    """Map the given text to a deterministic UUID string.

    Args:
        text (`str`):
            The input text to be mapped to a UUID.

    Returns:
        `str`:
            A deterministic UUID string derived from the input text.
    """
    return str(uuid.uuid3(uuid.NAMESPACE_DNS, text))


_MISSING: Final = object()


def _schema_objects(node: Any) -> Iterator[dict]:
    """Visit schema objects without interpreting names or instance values."""
    if isinstance(node, dict):
        yield node
        for key, value in node.items():
            if key in _INSTANCE_VALUE_KEYWORDS or key == "discriminator":
                continue
            if key in _NAMED_SCHEMA_MAPS and isinstance(value, dict):
                for sub in value.values():
                    yield from _schema_objects(sub)
            else:
                yield from _schema_objects(value)
    elif isinstance(node, list):
        for item in node:
            yield from _schema_objects(item)


def _can_flatten(schema: dict) -> bool:
    """Keep named resources intact when moving them could break references."""
    has_defs = False
    for node in _schema_objects(schema):
        if (node is not schema and "$id" in node) or node.keys() & {
            "$anchor",
            "$dynamicAnchor",
            "$recursiveAnchor",
        }:
            return False
        has_defs |= isinstance(node.get("$defs"), dict) or isinstance(
            node.get("definitions"),
            dict,
        )
    return has_defs


def _pointer_tokens(ref: Any) -> tuple[str, ...] | None:
    """Decode a fragment once, before interpreting JSON Pointer escapes."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    if re.search(r"%(?![0-9A-Fa-f]{2})", ref):
        return None
    try:
        fragment = unquote(ref[1:], errors="strict")
    except UnicodeDecodeError:
        return None
    if not fragment:
        return ()
    if not fragment.startswith("/") or re.search(r"~(?![01])", fragment):
        return None
    return tuple(
        raw.replace("~1", "/").replace("~0", "~")
        for raw in fragment[1:].split("/")
    )


def _lookup_pointer(root: Any, tokens: tuple[str, ...]) -> Any:
    """Return the referenced value or the missing sentinel."""
    node = root
    for token in tokens:
        if isinstance(node, dict) and token in node:
            node = node[token]
        elif (
            isinstance(node, list)
            and re.fullmatch(r"0|[1-9][0-9]*", token)
            and len(token) <= len(str(len(node)))
            and int(token) < len(node)
        ):
            node = node[int(token)]
        else:
            return _MISSING
    return node


def _points_into_definition_block(tokens: tuple[str, ...]) -> bool:
    """Recognize removed blocks while skipping user-defined map keys."""
    parts = iter(tokens)
    for key in parts:
        if key in _SCHEMA_MAP_KEYWORDS:
            next(parts, None)
        elif key in _INSTANCE_VALUE_KEYWORDS or key == "discriminator":
            return False
        elif key in ("$defs", "definitions"):
            return True
    return False


def _flatten_json_schema(schema: dict) -> dict:
    """Flatten a JSON schema by resolving all local ``$ref`` references.

    Some LLM providers (e.g. Gemini, GLM-5.x via OpenCode Go) cannot
    process ``$defs`` / ``$ref`` patterns in tool parameter schemas.
    When Pydantic generates schemas for complex nested types it emits a
    ``$defs`` block (or the legacy ``definitions`` block) and refers to
    it with ``{"$ref": "#/$defs/TypeName"}``.

    This function resolves every such reference by substituting the full
    definition inline, then drops the ``$defs`` / ``definitions``
    sections so the output is a flat, self-contained schema. Discriminators
    mapping to removed definitions are dropped: their mapping values must
    be strings, not inline schemas. Union branches and their constraints
    are preserved. Other discriminators are left unchanged.

    Circular references are detected and replaced with a fallback object
    schema to avoid infinite recursion. Local JSON Pointers resolve against
    the input document. Schemas with embedded resource IDs or named anchors
    retain their definition blocks so those references continue to resolve.

    Args:
        schema (`dict`):
            The JSON schema that may contain ``$defs`` and ``$ref``
            references.

    Returns:
        `dict`:
            A flattened JSON schema with all references resolved inline.
    """
    if not isinstance(schema, dict) or not _can_flatten(schema):
        return schema

    def _resolve_ref(obj: Any, visited: frozenset = frozenset()) -> Any:
        if isinstance(obj, list):
            return [_resolve_ref(item, visited) for item in obj]
        if not isinstance(obj, dict):
            return obj

        resolved: dict[str, Any] = {}
        siblings = {}
        tokens = _pointer_tokens(obj.get("$ref"))
        target = (
            _lookup_pointer(schema, tokens) if tokens is not None else _MISSING
        )
        if target is not _MISSING:
            if tokens in visited:
                ref_name = tokens[-1] if tokens else "#"
                logger.warning(
                    "Circular reference detected for '%s' in tool schema",
                    ref_name,
                )
                return {
                    "type": "object",
                    "description": f"(circular: {ref_name})",
                }
            resolved = _resolve_ref(target, visited | {tokens})
            if resolved is True:
                # True adds no constraints; preserve the reference's siblings.
                resolved = {}
            elif not isinstance(resolved, dict):
                return resolved
        elif "$ref" in obj:
            siblings["$ref"] = copy.deepcopy(obj["$ref"])

        for key, value in obj.items():
            if key in ("$ref", "$defs", "definitions"):
                continue
            if key in _INSTANCE_VALUE_KEYWORDS:
                siblings[key] = copy.deepcopy(value)
            elif key == "discriminator" and isinstance(value, dict):
                mapping = value.get("mapping")
                if isinstance(mapping, dict) and any(
                    (tokens := _pointer_tokens(ref)) is not None
                    and _points_into_definition_block(tokens)
                    and _lookup_pointer(schema, tokens) is not _MISSING
                    for ref in mapping.values()
                ):
                    continue
                siblings[key] = copy.deepcopy(value)
            elif key in _SCHEMA_MAP_KEYWORDS and isinstance(value, dict):
                siblings[key] = {
                    name: _resolve_ref(sub, visited)
                    for name, sub in value.items()
                }
            else:
                siblings[key] = _resolve_ref(value, visited)
        if not resolved:
            return siblings
        # Adjacent applicators can interact even when their keys differ
        # (e.g. properties beside a target's additionalProperties).
        annotations = {"title", "description", "default", "examples"}
        target_keys = resolved.keys() - annotations
        sibling_keys = siblings.keys() - annotations
        if resolved.get("type") == siblings.get("type"):
            sibling_keys.discard("type")
        if target_keys & sibling_keys or (
            target_keys - {"type", "$ref"} and sibling_keys - {"type"}
        ):
            siblings["allOf"] = [*siblings.get("allOf", []), resolved]
            return siblings
        return {**resolved, **siblings}

    return _resolve_ref(schema)


def _estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a given text."""

    return int(len(text.encode("utf-8")) / 4 + 0.5)


def _estimate_bytes(tokens: int) -> int:
    """Estimate the number of bytes with given tokens."""

    return int(tokens * 4)


def _describe_exception(error: BaseException) -> str:
    """Render an exception as something a person can act on.

    Async transports run inside task groups, so what surfaces is often
    an ``ExceptionGroup`` whose own message is ``"unhandled errors in a
    TaskGroup (1 sub-exception)"`` — true, and of no use to anyone. The
    real cause is a leaf, so leaves are what get reported.

    Args:
        error (`BaseException`):
            The exception to describe.

    Returns:
        `str`:
            The leaf causes, joined; the exception type when a leaf
            carries no message of its own.
    """
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(_describe_exception(sub) for sub in error.exceptions)
    return str(error) or type(error).__name__
