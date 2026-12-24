# -*- coding: utf-8 -*-
"""Public business data shared by SDK result snapshots and journal checks."""
import ctypes
from array import array
from collections import ChainMap, UserDict, UserList
from collections.abc import Callable, Iterator, Mapping, Sequence, Set
from copy import copy, deepcopy, Error as CopyError
from dataclasses import fields, is_dataclass
from enum import Enum
from types import FunctionType, MappingProxyType, MemberDescriptorType
from typing import Any

import numpy as np
from pydantic import BaseModel

try:
    from multidict import MultiDictProxy
except ImportError:
    _PROXIES = (MappingProxyType,)
else:
    _PROXIES = (MappingProxyType, MultiDictProxy)


def is_record(value: Any) -> bool:
    """Recognize structured instances, excluding dataclass types."""
    return isinstance(value, BaseModel) or (
        is_dataclass(value) and not isinstance(value, type)
    )


def record_items(value: Any, *, persisted: bool) -> Iterator[tuple[str, Any]]:
    """Select declared data and computed values without copying resources.

    A runtime copy only needs materialized caches. Before JSON serialization
    validate even lazy computed fields, since Pydantic will emit them.
    Pydantic extras are handled as a separate mapping to preserve aliases.
    """
    if isinstance(value, BaseModel):
        schema = type(value).model_fields
        for name, item in vars(value).items():
            if name in schema and (not persisted or not schema[name].exclude):
                yield name, item
        for name in type(value).model_computed_fields:
            if persisted or name in vars(value):
                yield name, getattr(value, name)
    else:
        for field in fields(value):
            if hasattr(value, field.name):
                yield field.name, getattr(value, field.name)


def _check_container(source: Any, result: Any, memo: dict[int, Any]) -> None:
    """Check visible copy semantics, without inspecting private storage."""
    error = f"Cannot isolate metadata container {type(source).__name__}"
    if type(result) is not type(source) or (
        result is source and not isinstance(source, (tuple, frozenset))
    ):
        raise ValueError(error)
    if isinstance(source, (UserDict, UserList)) and source.data is result.data:
        raise ValueError(error)
    if len(source) != len(result):
        raise ValueError(error)
    if isinstance(source, Set):
        members = {id(item) for item in result}
        for item in source:
            if id(item) in memo and id(memo[id(item)]) not in members:
                raise ValueError(error)
        return

    # A key can occur more than once. Compare each occurrence in order.
    if isinstance(source, Mapping):
        pairs = zip(source.items(), result.items(), strict=True)
    else:
        pairs = zip(enumerate(source), enumerate(result), strict=True)
    for (name, item), (other, copied) in pairs:
        if name != other or type(item) is not type(copied):
            raise ValueError(error)
        if id(item) in memo and copied is not memo[id(item)]:
            raise ValueError(error)
        if type(item) in (str, bytes, int, float) and item is not copied:
            if item != copied:
                raise ValueError(error)


def _copy_view(value: memoryview) -> memoryview:
    """Copy logical bytes without stripping explicit byte order."""
    if (
        isinstance(value.obj, np.ndarray)
        and value.obj.dtype.kind in "biufc"
        and value.format == memoryview(value.obj).format
    ):
        # NumPy understands its own numeric formats, including complex
        # values. Preserve explicit format changes via cast() below.
        view = memoryview(np.asarray(value).copy(order="C"))
        return view.toreadonly() if value.readonly else view
    if (
        len(value.format) == 2
        and value.format[0] in "<>"
        and value.format[1] in "bBhHiIlLqQfd?"
        and hasattr(type(value.obj), "from_buffer_copy")
    ):
        # cast() rejects explicit byte order. A scalar has no shape axis.
        exporter: Any = type(value.obj)
        if isinstance(value.obj, ctypes.Array) and value.shape:
            # A slice may be shorter than the original array.
            element = value.obj._type_  # pylint: disable=protected-access
            exporter = element * value.shape[0]
        view = memoryview(exporter.from_buffer_copy(value.tobytes()))
        return view.toreadonly() if value.readonly else view

    # A read-only view can still refer to a mutable exporter.
    view = memoryview(value.tobytes() if value.readonly else bytearray(value))
    if value.ndim == 1 or value.shape is None:
        return view.cast(value.format)
    return view.cast(value.format, shape=value.shape)


class _ObjectMemo(dict[int, Any]):
    """Let deepcopy read existing aliases and isolate its writes."""

    def __init__(self, shared: dict[int, Any]) -> None:
        super().__init__()
        self.shared = shared

    def __missing__(self, key: int) -> Any:
        return self.shared[key]

    def get(self, key: int, default: Any = None) -> Any:
        return super().get(key, self.shared.get(key, default))


def _copy_object(value: Any, memo: dict[int, Any]) -> Any:
    """Isolate ordinary Python instances, leaving opaque resources alone."""
    if isinstance(value, (type, Enum, FunctionType)):
        return value
    state = getattr(value, "__dict__", None)
    if hasattr(type(value), "__slots__"):
        state = dict(state or {})
        for cls in type(value).__mro__:
            for name, member in vars(cls).items():
                if isinstance(member, MemberDescriptorType) and hasattr(
                    value,
                    name,
                ):
                    state[name] = getattr(value, name)
    if state is None:
        # Arrays have no instance dictionary, but deepcopy also isolates
        # Python objects stored in their elements using the same memo.
        if not isinstance(value, np.ndarray):
            return value
        state = {}

    error = f"Cannot isolate metadata object {type(value).__name__}"
    copied = _ObjectMemo(memo)
    try:
        result = deepcopy(value, copied)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise ValueError(error) from exc
    if result is value or type(result) is not type(value):
        raise ValueError(error)
    if isinstance(value, np.ndarray):
        if np.shares_memory(value, result):
            raise ValueError(error)
        if not value.flags.writeable:
            result.flags.writeable = False
    for name, item in state.items():
        if isinstance(
            item,
            (list, dict, set, bytearray, array, memoryview, np.ndarray),
        ):
            detached = getattr(result, name, None)
            if detached is item or detached is not copied.get(
                id(item),
                detached,
            ):
                raise ValueError(error)
            if type(detached) is not type(item):
                raise ValueError(error)
            copied[id(item)] = detached
    # deepcopy keeps temporary sources alive under its own memo identity.
    memo.setdefault(id(memo), []).extend(copied.pop(id(copied), ()))
    memo.update(copied)
    memo[id(value)] = result
    return result


def _copy_shell(value: Any) -> Any:
    """Require an independent object before writing any public fields."""
    error = f"Cannot isolate metadata container {type(value).__name__}"
    try:
        shell = copy(value)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        raise ValueError(error) from exc
    if shell is value or type(shell) is not type(value):
        raise ValueError(error)
    return shell


def _fill_shell(source: Any, target: Any, clone: Callable[[Any], Any]) -> None:
    """Resolve public members after owners and back-references are known."""
    if is_record(source):
        for name, item in record_items(source, persisted=False):
            object.__setattr__(target, name, clone(item))
        if isinstance(source, BaseModel) and source.model_extra:
            for name, item in source.model_extra.items():
                target.model_extra[name] = clone(item)
    else:
        pairs = (
            source.items() if isinstance(source, dict) else enumerate(source)
        )
        for name, item in pairs:
            target[name] = clone(item)


def copy_runtime_metadata(metadata: dict) -> dict:
    """Preserve completed tools when a runtime object cannot be copied."""
    return copy_tool_metadata(metadata, strict=False)


def copy_tool_metadata(metadata: dict, *, strict: bool = True) -> dict:
    """Detach containers and structured business fields without coercion.

    Private model attributes and opaque runtime objects retain their identity.
    Custom containers must preserve their type, semantics and independent
    storage through their copy protocol. Only visible data can be checked.
    Receipts require a strict copy. Local tools can retain an unsupported
    object as a handle without sharing its siblings or losing aliases.
    """
    memo: dict[int, Any] = {}
    pending: dict[int, tuple[Any, Any]] = {}
    visiting: set[int] = set()
    # Keep temporary proxy backings alive while memo uses their identities.
    backings: list[Mapping] = []

    def fill(key: int) -> None:
        if key in pending:
            source, target = pending.pop(key)
            _fill_shell(source, target, clone)

    def clone(value: Any) -> Any:
        key = id(value)
        if key in memo:
            return memo[key]
        try:
            return clone_value(value, key)
        except Exception:  # pylint: disable=broad-exception-caught
            if strict:
                raise
            # A custom protocol can raise arbitrary exceptions. Never catch
            # cancellation or turn a copy failure into a tool interruption.
            visiting.discard(key)
            # Later entries can point back to this unfinished shell.
            # Unwind only that branch, retaining completed siblings.
            while key in memo:
                child, _ = memo.popitem()
                pending.pop(child, None)
            memo[key] = value
            return value

    def clone_value(value: Any, key: int) -> Any:
        if isinstance(value, memoryview):
            memo[key] = _copy_view(value)
            return memo[key]
        if isinstance(value, (bytearray, array)):
            # Native buffers contain numbers, not references to clone.
            buffer = (
                copy(value)
                if type(value) in (bytearray, array)
                else deepcopy(value)
            )
            if buffer is value or type(buffer) is not type(value):
                raise ValueError(
                    f"Cannot isolate metadata {type(value).__name__}",
                )
            memo[key] = buffer
            return buffer
        if is_record(value):
            record = (
                value.model_copy()
                if isinstance(value, BaseModel)
                else copy(value)
            )
            if record is value:
                raise ValueError("Cannot isolate a shared metadata record")
            memo[key] = record
            _fill_shell(value, record, clone)
            return record
        if isinstance(value, _PROXIES):
            # A plain dict would discard repeated keys or lookup rules.
            try:
                backing = value.copy()
            except (AttributeError, TypeError, CopyError) as exc:
                raise ValueError("Cannot isolate metadata proxy") from exc
            if not isinstance(backing, Mapping) or isinstance(
                backing,
                _PROXIES,
            ):
                raise ValueError("Cannot isolate metadata proxy")
            backings.append(backing)
            visiting.add(key)
            memo[key] = type(value)(clone(backing))
            visiting.remove(key)
            fill(id(backing))
            _check_container(value, memo[key], memo)
            return memo[key]
        if isinstance(value, ChainMap):
            # Iterating visible values misses shadowed keys and resources.
            layers = copy(value)
            if layers is value or type(layers) is not type(value):
                raise ValueError(
                    f"Cannot isolate metadata {type(value).__name__}",
                )
            memo[key] = layers
            layers.maps = clone(value.maps)
            return layers
        if type(value) in (dict, list):
            # Native containers can safely wait for immutable parents.
            memo[key] = value.copy()
            pending[key] = (value, memo[key])
            return memo[key]
        if type(value) in (str, bytes, range, int, float, bool, type(None)):
            return value
        # Copy attributes on string subclasses without iterating characters.
        if isinstance(value, (str, bytes)):
            return _copy_object(value, memo)
        if isinstance(value, (Mapping, Sequence, Set)):
            return clone_container(value)
        return _copy_object(value, memo)

    def shallow_container(value: Any) -> Any:
        """Finish fallible writes before publishing the copy to siblings."""
        key = id(value)
        if key not in memo:
            memo[key] = _copy_shell(value)
        _fill_shell(value, memo[key], clone)
        _check_container(value, memo[key], memo)
        return memo[key]

    def clone_container(value: Any) -> Any:
        """Let the container preserve bounds, repeated keys and layout."""
        key = id(value)
        # Seed public values first to avoid deep-copying runtime handles.
        # Keep the protocol's memo local. Copying the entire graph memo
        # for each row would make a list of tuples quadratic.
        copied: dict[int, Any] = {}
        visiting.add(key)
        values = value.values() if isinstance(value, Mapping) else value
        for item in values:
            if id(item) not in visiting:
                copied[id(item)] = clone(item)
            elif item is not value and isinstance(item, (dict, list)):
                # A back-reference needs its owner before an immutable
                # child (e.g. a tuple) can be constructed.
                if id(item) not in memo:
                    memo[id(item)] = _copy_shell(item)
                copied[id(item)] = memo[id(item)]
        # A back-reference may already have completed an immutable parent.
        visiting.discard(key)
        if key in memo:
            if isinstance(value, (dict, list)):
                return shallow_container(value)
            return memo[key]
        error = f"Cannot isolate metadata container {type(value).__name__}"
        try:
            result = deepcopy(value, copied)
            memo[key] = result
            if (
                isinstance(value, (UserDict, UserList))
                and type(result) is type(value)
                and result.data is value.data
                and vars(result) is not vars(value)
            ):
                # Rebind shared public storage without editing the source.
                result.data = clone(value.data)
                fill(id(value.data))
            _check_container(value, result, memo)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            memo.pop(key, None)
            if not isinstance(value, (dict, list)):
                if isinstance(exc, (TypeError, CopyError)):
                    raise ValueError(error) from exc
                raise
            # Private handles can prevent a deep copy. Discard its local
            # memo and refill a fresh shell from the public members only.
            return shallow_container(value)

        # Publish ancestors only after validating the complete copy.
        for parent in visiting:
            if parent in copied:
                memo[parent] = copied[parent]
        return result

    result = clone(metadata)
    while pending:
        _, (source, target) = pending.popitem()
        _fill_shell(source, target, clone)
    return result
