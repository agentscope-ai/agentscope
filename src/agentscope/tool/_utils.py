# -*- coding: utf-8 -*-
"""The tool module utils."""
import inspect
import typing
from functools import partial
from typing import Any, Dict, Callable

from docstring_parser import parse
from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PydanticSchemaGenerationError,
    TypeAdapter,
    create_model,
)
from typing_extensions import TypeAliasType

try:
    from annotationlib import Format as _AnnotationFormat
    from annotationlib import get_annotations as _get_annotations
except ImportError:  # Python < 3.14 (PEP 749)
    _AnnotationFormat = None
    _get_annotations = None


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


def _resolve_annotation_items(
    raw_annotations: dict,
    globalns: dict[str, Any] | None,
) -> dict[str, Any]:
    """Resolve each raw annotation independently, skipping the ones that
    cannot be resolved."""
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

    return _resolve_annotation_items(raw_annotations, globalns)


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
    instance_source: Callable | None = None
    if not (
        inspect.isroutine(annotated_func) or inspect.isclass(annotated_func)
    ):
        # Use call hints as defaults, preserving explicit instance hints
        # such as those copied by functools.update_wrapper.
        instance_source = annotated_func
        annotated_func = getattr(annotated_func, "__call__", annotated_func)
        annotation_sources.insert(0, annotated_func)

    globalns = getattr(annotated_func, "__globals__", None)

    type_hints = {}
    for source in annotation_sources:
        if source is instance_source:
            # Python 3.14 (PEP 749) turns ``__annotations__`` into a
            # descriptor, so entries copied onto an instance — e.g. by
            # ``functools.update_wrapper`` — are not visible to
            # ``get_type_hints`` through the attribute read. Read the
            # annotations via ``annotationlib`` there (falling back to the
            # plain attribute below 3.14) and resolve them against the
            # wrapped callable's module globals (#4147).
            raw_annotations: dict | None = None
            if _get_annotations is not None:
                try:
                    raw_annotations = _get_annotations(
                        source,
                        format=_AnnotationFormat.STRING,
                    )
                except Exception:
                    raw_annotations = None
            if not isinstance(raw_annotations, dict):
                own_annotations = getattr(source, "__annotations__", {})
                raw_annotations = (
                    own_annotations
                    if isinstance(own_annotations, dict)
                    else {}
                )
            source_globals = getattr(
                inspect.unwrap(source),
                "__globals__",
                globalns,
            )
            hints = _resolve_annotation_items(
                raw_annotations,
                source_globals,
            )
        else:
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


def _build_tool_inputs(
    func: Callable,
    skip_state_injected: bool,
) -> tuple[dict, dict[str, tuple[str, TypeAdapter | None]], set[str]]:
    """Build converters only for keys advertised by the inferred schema."""
    model, names = _build_input_model(
        func,
        skip_state_injected=skip_state_injected,
    )
    schema = _remove_title_field(model.model_json_schema())
    fields = model.model_fields
    # A named type alias can hide a field without populating its metadata.
    visible = schema["properties"]
    if any(field.validation_alias is not None for field in fields.values()):
        visible = model.model_json_schema(by_alias=False)["properties"]

    arguments = {}
    hidden = set()
    for internal, name in names.items():
        field = fields[internal]
        alias = field.validation_alias
        keys = [alias] if isinstance(alias, str) else []
        if isinstance(alias, AliasChoices):
            keys = [
                path[0]
                for path in alias.convert_to_aliases()
                if len(path) == 1 and isinstance(path[0], str)
            ]
        if internal not in visible:
            hidden.update([name, *keys])
            continue
        key = keys[0] if keys else name
        if key in arguments or (skip_state_injected and key == "_agent_state"):
            raise ValueError(f"Ambiguous tool argument '{key}'")

        annotation = field.rebuild_annotation()
        if field.discriminator is not None:
            annotation = typing.Annotated[
                annotation,
                Field(discriminator=field.discriminator),
            ]
        try:
            adapter = None if annotation is Any else TypeAdapter(annotation)
        except PydanticSchemaGenerationError as exc:
            if exc.code != "schema-for-unknown-type":
                raise
            # An outer alias accepts config even for a dataclass or TypedDict.
            adapter = TypeAdapter(
                TypeAliasType("ToolArgument", annotation),
                config=model.model_config,
            )
        arguments[key] = (name, adapter)
    return schema, arguments, hidden


def _build_input_model(
    tool_func: Callable,
    include_var_positional: bool = False,
    include_var_keyword: bool = False,
    skip_state_injected: bool = False,
) -> tuple[type[BaseModel], dict[str, str]]:
    """Map internal schema fields back to the callable's parameter names."""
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
    return base_model, parameter_names
