# -*- coding: utf-8 -*-
"""The tool module utils."""
import inspect
import json
import typing
from functools import partial
from typing import Any, Dict, Callable

from docstring_parser import parse
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    PydanticSchemaGenerationError,
    TypeAdapter,
    create_model,
)
from pydantic.fields import FieldInfo
from pydantic.json_schema import SkipJsonSchema
from pydantic_core import PydanticUndefined
from typing_extensions import TypeAliasType


def _get_callable_name(tool_func: Callable) -> str:
    """Get the effective name of a callable."""
    named_func = tool_func

    while isinstance(named_func, partial):
        explicit_name = vars(named_func).get("__name__")
        if explicit_name is not None:
            return explicit_name

        named_func = named_func.func

    return getattr(named_func, "__name__", type(named_func).__name__)


def _get_callable_docstring(tool_func: Callable) -> str:
    """Get the effective docstring of a callable.

    An explicitly assigned partial docstring takes precedence. Otherwise,
    unwrap partial objects to avoid using ``functools.partial``'s generic
    documentation.
    """
    documented_func = tool_func

    while isinstance(documented_func, partial):
        if "__doc__" in vars(documented_func):
            return documented_func.__doc__ or ""

        documented_func = documented_func.func

    if not (
        inspect.isroutine(documented_func) or inspect.isclass(documented_func)
    ):
        # Prefer instance docs, then __call__ docs, then class docs.
        own_attrs = getattr(documented_func, "__dict__", None) or {}
        if "__doc__" not in own_attrs:
            call_doc = getattr(
                type(documented_func).__call__,
                "__doc__",
                None,
            )
            if inspect.ismemberdescriptor(type(documented_func).__doc__):
                # An unset slot falls back; an explicitly stored None wins.
                return getattr(documented_func, "__doc__", call_doc) or ""
            if call_doc:
                return call_doc

    return documented_func.__doc__ or ""


def _resolve_annotation(
    annotation: Any,
    globalns: dict[str, Any] | None,
) -> Any:
    """Resolve one annotation with the provided global namespace."""

    def _annotation_holder() -> None:
        pass

    _annotation_holder.__annotations__ = {
        "value": annotation,
    }
    return typing.get_type_hints(
        _annotation_holder,
        globalns=globalns,
        include_extras=True,
    )["value"]


def _resolve_partial_type_hints(
    partial_func: Callable,
    globalns: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve each annotation on a callable (or partial) independently,
    skipping the ones that cannot be resolved."""
    raw_annotations = getattr(
        partial_func,
        "__annotations__",
        {},
    )
    if not isinstance(raw_annotations, dict):
        return {}

    type_hints = {}
    for name, annotation in raw_annotations.items():
        try:
            type_hints[name] = _resolve_annotation(
                annotation,
                globalns,
            )
        except Exception:
            continue

    return type_hints


def _resolve_type_hints(tool_func: Callable) -> dict[str, Any]:
    """Resolve and merge annotations from a callable and its partials.

    Annotations are merged from the underlying callable to the outermost
    partial, allowing each partial to override selected annotations.
    """
    partial_funcs = []
    annotated_func = tool_func

    while isinstance(annotated_func, partial):
        partial_funcs.append(annotated_func)
        annotated_func = annotated_func.func

    annotation_sources = [annotated_func]
    if not (
        inspect.isroutine(annotated_func) or inspect.isclass(annotated_func)
    ):
        # Use call hints as defaults, preserving explicit instance hints
        # such as those copied by functools.update_wrapper.
        annotated_func = getattr(annotated_func, "__call__", annotated_func)
        annotation_sources.insert(0, annotated_func)

    globalns = getattr(annotated_func, "__globals__", None)

    type_hints = {}
    for source in annotation_sources:
        try:
            hints = typing.get_type_hints(source, include_extras=True)
        except Exception:
            # An unresolved hint must not discard other valid hints or
            # override hints already resolved from the call method.
            source_globals = getattr(
                inspect.unwrap(source),
                "__globals__",
                globalns,
            )
            hints = _resolve_partial_type_hints(source, source_globals)
        type_hints.update(hints)

    for partial_func in reversed(partial_funcs):
        type_hints.update(
            _resolve_partial_type_hints(
                partial_func,
                globalns,
            ),
        )

    return type_hints


def _remove_title_field(schema: dict) -> dict:
    """Remove the title field from the JSON schema to avoid
    misleading the LLM."""
    # The top level title field
    if "title" in schema:
        schema.pop("title")

    # properties
    if "properties" in schema:
        for prop in schema["properties"].values():
            if isinstance(prop, dict):
                _remove_title_field(prop)

    # items
    if "items" in schema and isinstance(schema["items"], dict):
        _remove_title_field(schema["items"])

    # additionalProperties
    if "additionalProperties" in schema and isinstance(
        schema["additionalProperties"],
        dict,
    ):
        _remove_title_field(schema["additionalProperties"])

    # $defs — referenced sub-schemas, e.g. Pydantic models used as parameter
    # types generate "$defs": {"SubModel": {"title": "SubModel", ...}}.
    # These titles are auto-generated noise just like property titles, and
    # should be removed for the same reason.
    if "$defs" in schema and isinstance(schema["$defs"], dict):
        for def_schema in schema["$defs"].values():
            if isinstance(def_schema, dict):
                _remove_title_field(def_schema)

    return schema


def _extract_func_description(docstring: str) -> str:
    """Extract the function description from the docstring.

    Args:
        docstring (`str`):
            The docstring to extract the function description from.

    Returns:
        `str`:
            The extracted function description.
    """
    parsed_docstring = parse(docstring or "")
    descriptions = []
    if parsed_docstring.short_description is not None:
        descriptions.append(parsed_docstring.short_description)

    if parsed_docstring.long_description is not None:
        descriptions.append(parsed_docstring.long_description)

    return "\n".join(descriptions)


def _build_param_field(
    description: str | None,
    default: Any,
    alias: str | None = None,
) -> Any:
    """Build the pydantic ``Field`` for a parameter, omitting an absent
    description so it doesn't override metadata carried by
    ``Annotated[..., Field(...)]`` annotations."""
    if description is None and alias is None:
        return Field(default=default)
    kwargs = {}
    if description is not None:
        kwargs["description"] = description
    if alias is not None:
        kwargs["alias"] = alias
    return Field(default=default, **kwargs)


def _extract_input_schema(
    tool_func: Callable,
    include_var_positional: bool = False,
    include_var_keyword: bool = False,
    skip_state_injected: bool = False,
) -> dict:
    """Extract input schema from the tool function's docstring

    Args:
        tool_func (`Callable`):
            The tool function to extract the JSON schema from.
        include_var_positional (`bool`):
            Whether to include variable positional arguments in the JSON
            schema.
        include_var_keyword (`bool`):
            Whether to include variable keyword arguments in the JSON schema.
        skip_state_injected (`bool`):
            Whether to omit the toolkit-injected ``_agent_state`` parameter.

    Returns:
        `dict`:
            The extracted input JSON schema.
    """
    model, _ = _build_input_model(
        tool_func,
        include_var_positional,
        include_var_keyword,
        skip_state_injected,
    )
    return _remove_title_field(model.model_json_schema())


class _Argument:
    """Bind one supplied argument using the schema field's metadata."""

    def __init__(self, name: str, field: FieldInfo) -> None:
        self.name = name
        self.hidden = any(
            isinstance(item, SkipJsonSchema) for item in field.metadata
        )
        alias = field.validation_alias
        if alias is None:
            alias = name
        choices = alias.choices if isinstance(alias, AliasChoices) else [alias]
        self.paths: list[AliasPath] = []
        for choice in choices:
            path = (
                choice if isinstance(choice, AliasPath) else AliasPath(choice)
            )
            if path not in self.paths:
                self.paths.append(path)

        annotation = field.rebuild_annotation()
        if field.discriminator is not None:
            annotation = typing.Annotated[
                annotation,
                Field(discriminator=field.discriminator),
            ]
        self.adapter = None
        if annotation is not Any:
            try:
                self.adapter = TypeAdapter(annotation)
            except PydanticSchemaGenerationError as exc:
                if exc.code != "schema-for-unknown-type":
                    raise
                # Apply the fallback to an outer alias. Dataclasses and
                # TypedDicts reject config passed directly to TypeAdapter.
                self.adapter = TypeAdapter(
                    TypeAliasType("ToolArgument", annotation),
                    config=ConfigDict(arbitrary_types_allowed=True),
                )

    def find(self, kwargs: dict[str, Any]) -> tuple[AliasPath, Any] | None:
        """Reject distinct paths that would bind the same parameter."""
        match: tuple[AliasPath, Any] | None = None
        for path in self.paths:
            value = path.search_dict_for_path(kwargs)
            if value is not PydanticUndefined:
                if match is not None:
                    # A nested alias can live under its own fallback key.
                    previous, _ = match
                    if path.path == [self.name] and (
                        previous.path[0] == self.name
                    ):
                        continue
                    raise ValueError(
                        f"Multiple values for argument '{self.name}'",
                    )
                match = path, value
        return match

    def convert(
        self,
        value: Any,
        original: tuple[AliasPath, Any] | None,
    ) -> Any:
        """Keep middleware containers only when validation made a copy."""
        if self.adapter is None:
            return value
        if original is not None and _is_json_value(value, set()):
            result = self.adapter.validate_json(json.dumps(value))
        else:
            result = self.adapter.validate_python(value)
        if (
            (original is None or original[1] is not value)
            and type(value) in (dict, list)
            and _unchanged(value, result)
        ):
            return value
        return result


def _unchanged(original: Any, result: Any) -> bool:
    """Distinguish copies from coercions such as 1 to True."""
    if original is result:
        return True
    if type(original) is not type(result):
        return False
    if type(original) is dict:
        return len(original) == len(result) and all(
            _unchanged(k, key) and _unchanged(v, value)
            for (k, v), (key, value) in zip(original.items(), result.items())
        )
    if type(original) is list:
        return len(original) == len(result) and all(
            _unchanged(a, b) for a, b in zip(original, result)
        )
    return type(original) in (str, int, float, bool) and original == result


def _is_json_value(value: Any, parents: set[int]) -> bool:
    """Allow shared JSON values, but keep cycles and Python types intact."""
    if type(value) not in (dict, list):
        return value is None or type(value) in (str, int, float, bool)
    if id(value) in parents:
        return False
    parents.add(id(value))
    try:
        if type(value) is dict:
            return all(
                type(key) is str and _is_json_value(item, parents)
                for key, item in value.items()
            )
        return all(_is_json_value(item, parents) for item in value)
    finally:
        parents.remove(id(value))


def _build_input_model(
    tool_func: Callable,
    include_var_positional: bool = False,
    include_var_keyword: bool = False,
    skip_state_injected: bool = False,
) -> tuple[type[BaseModel], dict[str, _Argument]]:
    """Build the schema and reusable converters for its parameters."""
    docstring = parse(_get_callable_docstring(tool_func))
    params_docstring = {_.arg_name: _.description for _ in docstring.params}

    # Under PEP 563 (`from __future__ import annotations`) the annotations
    # in the signature are raw strings, which pydantic cannot resolve
    # outside the function's own module. Resolve them here instead.
    type_hints = _resolve_type_hints(tool_func)

    # Create a dynamic model with the function signature
    signature = inspect.signature(tool_func)
    all_names = set(signature.parameters)
    fields = {}
    parameter_names = {}
    for name, param in signature.parameters.items():
        # Skip `self`, `cls`, and the parameter reserved for state injection.
        if name in ["self", "cls"] or (
            skip_state_injected and name == "_agent_state"
        ):
            continue

        annotation = type_hints.get(name, param.annotation)

        # Keep private names and BaseModel members out of the field namespace.
        model_name = name
        if name.startswith("_") or hasattr(BaseModel, name):
            model_name = f"arg{name}"
            while model_name in all_names or model_name in fields:
                model_name += "_"
        alias = name if model_name != name else None

        # Handle `**kwargs`
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            if not include_var_keyword:
                continue

            fields[model_name] = (
                Dict[str, Any]
                if annotation == inspect.Parameter.empty
                else Dict[str, annotation],  # type: ignore
                _build_param_field(
                    description=params_docstring.get(
                        f"**{name}",
                        params_docstring.get(name, None),
                    ),
                    default={}
                    if param.default is param.empty
                    else param.default,
                    alias=alias,
                ),
            )

        elif param.kind == inspect.Parameter.VAR_POSITIONAL:
            if not include_var_positional:
                continue

            fields[model_name] = (
                list[Any]
                if annotation == inspect.Parameter.empty
                else list[annotation],  # type: ignore
                _build_param_field(
                    description=params_docstring.get(
                        f"*{name}",
                        params_docstring.get(name, None),
                    ),
                    default=[]
                    if param.default is param.empty
                    else param.default,
                    alias=alias,
                ),
            )

        else:
            fields[model_name] = (
                Any if annotation == inspect.Parameter.empty else annotation,
                _build_param_field(
                    description=params_docstring.get(name, None),
                    default=...
                    if param.default is param.empty
                    else param.default,
                    alias=alias,
                ),
            )
        parameter_names[model_name] = name

    base_model = create_model(
        "_StructuredOutputDynamicClass",
        __config__=ConfigDict(arbitrary_types_allowed=True),
        **fields,
    )
    arguments = {
        name: _Argument(name, base_model.model_fields[field])
        for field, name in parameter_names.items()
    }
    # Claim explicit aliases before adding Python names as fallbacks.
    claimed: set[tuple[str | int, ...]] = set()
    for argument in arguments.values():
        for path in argument.paths:
            key = tuple(path.path)
            if key in claimed or (
                skip_state_injected and key[0] == "_agent_state"
            ):
                raise ValueError(f"Ambiguous tool argument path {key!r}")
            claimed.add(key)
    for name, argument in arguments.items():
        if (name,) not in claimed:
            argument.paths.append(AliasPath(name))
    return base_model, arguments
