# -*- coding: utf-8 -*-
"""The Google Gemini chat model implementation."""
import base64
import inspect
import json
import os
from datetime import datetime
from typing import Literal, Any, AsyncGenerator, TYPE_CHECKING, List, Type

from jsonschema import Draft202012Validator
from pydantic import Field

from ..._logging import logger
from ..._utils._common import _generate_id, _flatten_json_schema
from .._base import ChatModelBase, _TOOL_CHOICE_LITERAL_MODES
from .._content_block import _enum_name
from .._model_response import ChatResponse, FinishedReason
from .._model_usage import ChatUsage
from .._utils import _response_model
from ...credential import GeminiCredential
from ...exception import (
    ContentBlockedError,
    ContentBlockedPhase,
    ModelGenerationError,
)
from ...formatter import FormatterBase, GeminiChatFormatter
from ...message import Msg, ThinkingBlock, ToolCallBlock, TextBlock
from ...types._tool_choice import ToolChoice

if TYPE_CHECKING:
    from google.genai.types import GenerateContentResponse
else:
    GenerateContentResponse = Any


_GEMINI_PROMPT_BLOCK_REASONS = frozenset(
    {
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "IMAGE_SAFETY",
        "MODEL_ARMOR",
    },
)
_GEMINI_OUTPUT_BLOCK_REASONS = frozenset(
    {
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "IMAGE_SAFETY",
        "MODEL_ARMOR",
    },
)


def _first_candidate(response: Any) -> Any:
    """Select the same generated candidate across stream chunks."""
    return next(
        (
            c
            for c in response.candidates or []
            if getattr(c, "index", None) in (0, None)
        ),
        None,
    )


def _gemini_finish_reason(
    response: Any,
    candidate: Any,
) -> FinishedReason | None:
    """Return None until the prompt is blocked or candidate zero ends."""
    from google.genai.types import BlockedReason

    feedback = getattr(response, "prompt_feedback", None)
    blocked = _enum_name(getattr(feedback, "block_reason", None))
    if (
        blocked in _GEMINI_PROMPT_BLOCK_REASONS
        or blocked in BlockedReason.__members__
    ) and blocked != "BLOCKED_REASON_UNSPECIFIED":
        return FinishedReason.CONTENT_FILTER
    reason = _enum_name(getattr(candidate, "finish_reason", None))
    if reason in (None, "FINISH_REASON_UNSPECIFIED"):
        return None
    if reason == "STOP":
        return FinishedReason.COMPLETED
    if reason in ("MAX_TOKENS", "CONTINUATION"):
        return FinishedReason.LENGTH
    if reason in _GEMINI_OUTPUT_BLOCK_REASONS or reason in (
        "RECITATION",
        "IMAGE_RECITATION",
        "IMAGE_PROHIBITED_CONTENT",
    ):
        return FinishedReason.CONTENT_FILTER
    raise ModelGenerationError(
        f"Gemini generation failed: {reason}.",
        provider="gemini",
        reason=reason,
        request_id=getattr(response, "response_id", None),
    )


def _gemini_content_block_error(
    response: Any,
    *,
    partial_output: bool = False,
) -> ContentBlockedError | None:
    """Build an error from explicit Gemini prompt or candidate signals.

    Inspect recognized ``prompt_feedback.block_reason`` values first
    (INPUT phase), then the first candidate's ``finish_reason`` (OUTPUT
    phase). Return ``None`` for other reasons or absent signals; neither
    generated text nor safety ratings alone determine a match.

    Accept a complete response or a streamed chunk. Copy ``response_id``
    when present and the caller's ``partial_output`` flag, which indicates
    output emitted before this signal. No stream tracking or retry occurs
    inside this helper.
    """
    request_id = getattr(response, "response_id", None)
    prompt_feedback = getattr(response, "prompt_feedback", None)
    block_reason = _enum_name(
        getattr(prompt_feedback, "block_reason", None),
    )
    if block_reason in _GEMINI_PROMPT_BLOCK_REASONS:
        message = getattr(prompt_feedback, "block_reason_message", None)
        return ContentBlockedError(
            message or f"Gemini blocked the prompt: {block_reason}.",
            phase=ContentBlockedPhase.INPUT,
            provider="gemini",
            original_code=block_reason,
            request_id=request_id,
            partial_output=partial_output,
        )

    candidate = _first_candidate(response)
    if candidate is not None:
        finish_reason = _enum_name(
            getattr(candidate, "finish_reason", None),
        )
        if finish_reason in _GEMINI_OUTPUT_BLOCK_REASONS:
            return ContentBlockedError(
                f"Gemini blocked the response: {finish_reason}.",
                phase=ContentBlockedPhase.OUTPUT,
                provider="gemini",
                original_code=finish_reason,
                request_id=request_id,
                partial_output=partial_output,
            )
    return None


def _is_null_schema(schema: Any) -> bool:
    """Return whether a schema represents only JSON null."""
    return isinstance(schema, dict) and schema.get("type") in (
        "null",
        ["null"],
    )


_GEMINI_BOUNDS = {
    "minimum": max,
    "minLength": max,
    "minItems": max,
    "minProperties": max,
    "maximum": min,
    "maxLength": min,
    "maxItems": min,
    "maxProperties": min,
}


def _merge_gemini_all_of(schema: dict) -> dict:
    """Express a conjunction as one Gemini Schema or identify the conflict."""
    branches = schema["allOf"]
    if not isinstance(branches, list) or not branches:
        raise ValueError("Gemini allOf requires a nonempty list of schemas.")
    merged: dict = {}
    restricted_fields = []
    siblings = {k: v for k, v in schema.items() if k != "allOf"}
    for branch in [*branches, siblings]:
        if branch is True:
            continue
        if not isinstance(branch, dict):
            raise ValueError(
                f"Cannot represent Gemini allOf branch {branch!r}.",
            )
        branch = _normalize_gemini_schema_node(branch)
        # A sibling cannot declare new fields on a closed object.
        if branch.get("additionalProperties", True) is not True:
            restricted_fields.append(set(branch.get("properties", {})))
        for key, value in branch.items():
            if key == "additionalProperties":
                if value is not True:
                    merged[key] = value
                continue
            if key == "const":
                key, value = "enum", [value]
            if key == "enum":
                if key in merged:
                    allowed = Draft202012Validator({"enum": value})
                    value = [v for v in merged[key] if allowed.is_valid(v)]
                if not value:
                    raise ValueError(
                        "Gemini allOf has an empty enum intersection.",
                    )
            elif key == "required":
                value = list(dict.fromkeys([*merged.get(key, []), *value]))
            elif key in _GEMINI_BOUNDS:
                value = _GEMINI_BOUNDS[key](merged.get(key, value), value)
            elif key == "properties":
                properties = merged.get(key, {}).copy()
                for name, sub in value.items():
                    if name in properties:
                        sub = {"allOf": [properties[name], sub]}
                    properties[name] = sub
                value = properties
            elif key == "items":
                if key in merged:
                    value = {"allOf": [merged[key], value]}
            elif key in ("type", "format", "pattern", "anyOf"):
                if key in merged and merged[key] != value:
                    raise ValueError(
                        f"Gemini allOf has conflicting values for {key!r}.",
                    )
            elif key not in (
                "title",
                "description",
                "default",
            ):
                raise ValueError(
                    f"Cannot safely merge Gemini allOf keyword {key!r}.",
                )
            merged[key] = value
    fields = set(merged.get("properties", {}))
    fields.update(merged.get("required", []))
    if any(not fields <= allowed for allowed in restricted_fields):
        raise ValueError(
            "Cannot safely merge Gemini allOf additionalProperties.",
        )
    return merged


def _sanitize_schema_for_gemini(schema: Any) -> Any:
    """Sanitize a JSON schema to be compatible with the Gemini API.

    Gemini API does not support certain JSON Schema constructs. This
    function removes or rewrites the following:

    - ``$schema``: removed entirely.
    - ``additionalProperties``: removed entirely.
    - ``patternProperties``: removed entirely, because Gemini's ``Schema``
      has no equivalent for pattern-keyed objects.
    - ``exclusiveMinimum``, ``exclusiveMaximum``, ``multipleOf``,
      ``uniqueItems``, ``examples`` and ``deprecated``: removed entirely.
    - ``const``: converted to an equivalent single-value ``enum``,
      since Gemini's ``Schema`` model does not support ``const``.
    - ``allOf``: merged when the constraints fit one Gemini schema.
      Conjunctions that cannot be represented raise ``ValueError``.
    - ``oneOf``: converted to ``anyOf`` for discriminated unions.
      An existing ``anyOf`` raises ``ValueError`` rather than dropping
      conjunctive constraints.
    - ``prefixItems``: converted to a single ``items`` schema that admits
      both positional elements and any permitted trailing elements.
    - ``type`` arrays containing ``"null"``: simplified to the single
      non-null type or converted to ``anyOf`` for multiple non-null
      types, matching nullable JSON Schema emitted by Pydantic and
      OpenAPI 3.1. Multi-type arrays with an existing ``anyOf`` raise
      ``ValueError`` rather than dropping conjunctive constraints.
    - ``anyOf`` containing a ``{"type": "null"}`` entry: simplified to
      the single non-null type. If there is exactly one non-null
      alternative it is inlined directly; otherwise the ``anyOf`` is
      kept but the null entry is dropped.
    - All nested sub-schemas (``properties``, ``items``, ``$defs``,
      etc.) are processed recursively.

    Args:
        schema (`Any`):
            The JSON schema to sanitize. Non-dict values are returned
            unchanged; lists are recursively sanitized element-wise.

    Returns:
        `Any`:
            A sanitized copy of the schema, or the original value if it
            is not a dict or list.
    """
    if not isinstance(schema, dict):
        if isinstance(schema, list):
            return [_sanitize_schema_for_gemini(v) for v in schema]
        return schema

    has_all_of = "allOf" in schema
    schema = _normalize_gemini_schema_node(schema)
    if has_all_of and not all(
        isinstance(v, str) for v in schema.get("enum", [])
    ):
        raise ValueError("Gemini allOf enum requires string values.")
    schema.pop("additionalProperties", None)

    if "const" in schema:
        const_value = schema.pop("const")
        schema.setdefault("enum", [const_value])

    for key in ["properties", "patternProperties", "$defs"]:
        if key in schema and isinstance(schema[key], dict):
            schema[key] = {
                k: _sanitize_schema_for_gemini(v)
                for k, v in schema[key].items()
            }

    for key in ["items", "not", "if", "then", "else"]:
        if key in schema:
            schema[key] = _sanitize_schema_for_gemini(schema[key])

    if isinstance(schema.get("anyOf"), list):
        schema["anyOf"] = [
            _sanitize_schema_for_gemini(v) for v in schema["anyOf"]
        ]

    return schema


def _normalize_gemini_schema_node(schema: dict) -> dict:
    """Normalize one node, retaining constraints needed to merge branches."""
    if "allOf" in schema:
        return _merge_gemini_all_of(schema)
    schema = dict(schema)

    # Gemini's Schema model does not support the JSON Schema dialect marker.
    schema.pop("$schema", None)

    # Gemini (and many third-party proxies) reject `null` as a standalone
    # functionDeclaration property type. Some MCP servers emit
    # {"type": "null"} directly (not wrapped in anyOf) for parameters that
    # accept None — rewrite it to "object" so it round-trips through the API.
    if _is_null_schema(schema):
        schema["type"] = "object"
    elif isinstance(schema.get("type"), list):
        non_null_types = [v for v in schema["type"] if v != "null"]
        if len(non_null_types) == 1:
            schema["type"] = non_null_types[0]
        elif non_null_types:
            if "anyOf" in schema:
                raise ValueError(
                    "Cannot safely sanitize Gemini schema with both a "
                    "multi-type nullable type array and anyOf.",
                )
            schema.pop("type")
            schema["anyOf"] = [{"type": type_} for type_ in non_null_types]
        else:
            schema["type"] = "object"

    # Gemini tool schemas do not support pattern-based property names.
    schema.pop("patternProperties", None)

    # Remove validation keywords that Gemini's Schema model does not declare;
    # the SDK rejects the whole request on any of them. Pydantic emits them
    # for e.g. `Field(gt=0)`, `set[str]` and `Field(deprecated=True)`. The
    # agent still validates tool arguments against the original schema.
    for keyword in (
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "uniqueItems",
        "examples",
        "deprecated",
    ):
        schema.pop(keyword, None)

    # Gemini lacks `oneOf`; discriminated unions can use `anyOf` because
    # their branches are mutually exclusive.
    schema.pop("discriminator", None)
    if "oneOf" in schema:
        if "anyOf" in schema:
            raise ValueError(
                "Cannot safely sanitize Gemini schema with both oneOf "
                "and anyOf.",
            )
        schema["anyOf"] = schema.pop("oneOf")

    # Gemini uses one item schema for every position in the array.
    prefix_items = schema.pop("prefixItems", None)
    if isinstance(prefix_items, list) and prefix_items:
        prefix_length = len(prefix_items)
        tail = schema.get("items", True)
        max_items = schema.get("maxItems", float("inf"))
        if tail is False:
            max_items = min(max_items, prefix_length)
            schema["maxItems"] = max_items

        has_tail = max_items > prefix_length
        if has_tail and (tail is True or tail == {}):
            # A positional restriction cannot constrain an unrestricted tail.
            schema["items"] = {}
        else:
            candidates = prefix_items + [tail] if has_tail else prefix_items
            elements = [
                _sanitize_schema_for_gemini(item) for item in candidates
            ]
            schema["items"] = (
                elements[0] if len(elements) == 1 else {"anyOf": elements}
            )

    # Simplify anyOf that only differs by a null type, e.g. Optional[X]
    if "anyOf" in schema and isinstance(schema["anyOf"], list):
        any_of = schema["anyOf"]
        non_null = [v for v in any_of if not _is_null_schema(v)]
        if len(non_null) < len(any_of):  # at least one null entry removed
            if len(non_null) == 1:
                # Inline the single non-null type, preserving outer keys
                merged = _normalize_gemini_schema_node(non_null[0])
                for k, v in schema.items():
                    if k != "anyOf":
                        merged.setdefault(k, v)
                schema = merged
            elif non_null:
                schema["anyOf"] = non_null
            else:
                del schema["anyOf"]

    return schema


class GeminiChatModel(ChatModelBase):
    """The Google Gemini chat model."""

    _provider = "gemini"

    class Parameters(ChatModelBase.Parameters):
        """The parameters for the Gemini chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description="The maximum number of tokens for the LLM output.",
            gt=0,
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description="Whether to enable thinking output."
            " When no thinking settings are supplied, the model's"
            " default behavior applies. For Gemini 4 models,"
            " this controls summaries only, not reasoning itself.",
        )

        thinking_budget: int | None = Field(
            default=None,
            title="Thinking Budget",
            description="The thinking budget in tokens.",
            gt=0,
        )

        thinking_level: (
            Literal["low", "medium", "high", "xhigh"] | None
        ) = Field(
            default=None,
            title="Thinking Level",
            description="The reasoning effort for supported Gemini 4 models."
            " Hydrogen and Neon default to high and also support xhigh;"
            " Argon and Carbon default to medium and cap at high.",
        )

        temperature: float | None = Field(
            default=None,
            title="Temperature",
            description="The temperature for the LLM output.",
            ge=0,
            le=2,
        )

        top_p: float | None = Field(
            default=None,
            title="Top P",
            description="The top P value for the LLM output.",
            gt=0,
            le=1,
        )

    type: Literal["gemini_chat"] = "gemini_chat"
    """The type of the chat model."""

    def __init__(
        self,
        credential: GeminiCredential,
        model: str,
        parameters: "GeminiChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 1048576,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_content_filter: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the Gemini chat model.

        Args:
            credential (`GeminiCredential`):
                The Google Gemini credential used to authenticate API calls.
            model (`str`):
                The Gemini model name, e.g. ``gemini-2.0-flash-exp``.
            parameters (`GeminiChatModel.Parameters | None`, defaults to \
            `None`):
                The Gemini API parameters. When ``None``, the default
                parameters will be used.
            max_continuations (`int`, defaults to `0`):
                Maximum extra text continuation turns by AgentScope.
                Google SDK cursor resumes are independent of this limit.
                Pass automatic_continuation=False to disable SDK resumes.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the Gemini API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `1048576`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter that converts ``Msg`` objects to the format
                required by the Gemini API. When ``None``, a
                ``GeminiChatFormatter`` instance will be used.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra keyword arguments forwarded to ``google.genai.Client``
                (e.g. ``vertexai``, ``project``, ``location``,
                ``credentials``, ``http_options``).
                Developer API requests default to ``v1beta`` unless an API
                version is set in the request, client, or environment.
            raise_on_content_filter (`bool`, defaults to `False`):
                Raise ``ContentBlockedError`` for supported filter signals.
                Disabled by default. See ``ChatModelBase.__init__`` for
                compatibility, structured-output, and stream retry limits.
        """
        super().__init__(
            credential=credential,
            model=model,
            parameters=parameters or self.Parameters(),
            stream=stream,
            max_retries=max_retries,
            max_continuations=max_continuations,
            retry_delay=retry_delay,
            context_size=context_size,
            raise_on_content_filter=raise_on_content_filter,
        )
        self.formatter = formatter or GeminiChatFormatter()
        self.client_kwargs = dict(client_kwargs or {})

        from google import genai

        http_options = genai.types.HttpOptions.model_validate(
            self.client_kwargs.get("http_options") or {},
        )
        self._client_extra_body = http_options.extra_body
        if self._is_gemini_4(model):
            # Preserve zero: the SDK uses it to disable client timeouts.
            if http_options.timeout is None:
                http_options = http_options.model_copy(
                    update={"timeout": 900_000},
                )
            self.client_kwargs["http_options"] = http_options

        self.client: genai.Client = genai.Client(
            api_key=self.credential.api_key.get_secret_value(),
            **self.client_kwargs,
        )

    def _effective_extra_body(self, body: dict | None) -> dict:
        """A request body replaces the client default, even when empty."""
        return body if body is not None else self._client_extra_body or {}

    def _should_skip_continuation(self, kwargs: dict) -> bool:
        """Inspect the effective Gemini request body before continuing."""
        from google.genai.types import HttpOptions

        options = kwargs.get("httpOptions", kwargs.get("http_options"))
        body = self._effective_extra_body(
            HttpOptions.model_validate(options or {}).extra_body,
        )
        # The SDK matches wire keys ignoring case and underscores.
        overrides = {k.replace("_", "").lower(): v for k, v in body.items()}
        token = overrides.get(
            "continuationtoken",
            kwargs.get("continuationToken", kwargs.get("continuation_token")),
        )
        if token is not None or "contents" in overrides:
            return True
        if not body:
            return super()._should_skip_continuation(kwargs)
        config = overrides.get("generationconfig", {})
        if not isinstance(config, dict):
            return False
        effective = {
            key.replace("_", "").lower(): value
            for source in (kwargs, config)
            for key, value in source.items()
        }
        return (
            effective.get("responsemimetype") == "application/json"
            or effective.get("responseschema") is not None
            or effective.get("responsejsonschema") is not None
        )

    @classmethod
    def _get_retryable_exceptions(cls) -> tuple[Type[Exception], ...]:
        from google.genai import errors

        # APIError is the common parent of ClientError (4xx) and ServerError
        # (5xx). The google-genai SDK does not expose a dedicated rate-limit
        # subclass, and 429 surfaces as ClientError — so we accept the wider
        # set to make sure 429s are retried, at the cost of also retrying
        # rare 4xx like auth/bad-request a few times.
        return (errors.APIError,)

    @staticmethod
    def _is_gemini_4(model_name: str) -> bool:
        """Match supported Gemini 4 IDs, including qualified API names."""
        return model_name.rsplit("/", 1)[-1] in (
            "gemini-4-argon",
            "gemini-4-carbon",
            "gemini-4-hydrogen",
            "gemini-4-neon",
        )

    @staticmethod
    def _prepare_gemini_4_config(
        config: dict[str, Any],
        model_name: str,
    ) -> None:
        """Validate the final config and omit ignored sampling settings."""
        from google.genai.types import ThinkingConfig

        thinking = config.get("thinking_config")
        if thinking is not None:
            # The SDK normalizes nested aliases and rejects duplicate names.
            thinking = ThinkingConfig.model_validate(thinking).model_dump(
                exclude_none=True,
            )
            if thinking.get("thinking_budget") is not None:
                raise ValueError(
                    "Gemini 4 models require thinking_level "
                    "instead of thinking_budget.",
                )
            level = thinking.get("thinking_level")
            if level is not None:
                level = level.upper()
                levels = ("low", "medium", "high")
                if model_name.rsplit("/", 1)[-1] in (
                    "gemini-4-hydrogen",
                    "gemini-4-neon",
                ):
                    levels += ("xhigh",)
                if level not in tuple(item.upper() for item in levels):
                    raise ValueError(
                        f"{model_name} thinking_level must be one of "
                        f"{', '.join(levels)}.",
                    )
                thinking["thinking_level"] = level
            config["thinking_config"] = thinking

        max_tokens = config.get("max_output_tokens")
        if max_tokens is not None and max_tokens > 65_536:
            raise ValueError(
                "Gemini 4 max_output_tokens must not "
                "exceed 65536; long decode is not supported by this "
                "adapter yet.",
            )
        for key in ("temperature", "top_p", "top_k"):
            if config.pop(key, None) is not None:
                logger.warning(
                    "Gemini 4 models ignore %s; "
                    "the parameter will not be sent.",
                    key,
                )

    async def _call_api(
        self,
        model_name: str,
        messages: list[Msg],
        tools: list[dict] | None = None,
        tool_choice: ToolChoice | None = None,
        **config_kwargs: Any,
    ) -> ChatResponse | AsyncGenerator[ChatResponse, None]:
        """Call the Gemini chat API.

        Args:
            model_name (`str`):
                The model name to use for this call.
            messages (`list`):
                A list of message objects for Gemini API.
            tools (`list[dict]`, default `None`):
                The tools JSON schemas.
            tool_choice (`ToolChoice | None`, optional):
                Controls which (if any) tool is called by the model.
            **config_kwargs (`Any`):
                Extra keyword arguments for the Gemini config.

        Returns:
            `ChatResponse | AsyncGenerator[ChatResponse, None]`:
                A ``ChatResponse`` when streaming is disabled, or an async
                generator of ``ChatResponse`` objects when streaming is
                enabled.
        """
        from google.genai.types import HttpOptions

        config: dict[str, Any] = {}

        if self.parameters.max_tokens is not None:
            config["max_output_tokens"] = self.parameters.max_tokens

        if self.parameters.temperature is not None:
            config["temperature"] = self.parameters.temperature

        if self.parameters.top_p is not None:
            config["top_p"] = self.parameters.top_p

        is_gemini_4 = self._is_gemini_4(model_name)
        if is_gemini_4:
            thinking = {}
            if self.parameters.thinking_enable is not None:
                thinking["include_thoughts"] = self.parameters.thinking_enable
            if self.parameters.thinking_level is not None:
                thinking["thinking_level"] = self.parameters.thinking_level
            if self.parameters.thinking_budget is not None:
                thinking["thinking_budget"] = self.parameters.thinking_budget
            if thinking:
                config["thinking_config"] = thinking
        elif self.parameters.thinking_level is not None:
            raise ValueError(
                "The thinking_level parameter is currently supported only "
                "for supported Gemini 4 models in this adapter.",
            )
        elif self.parameters.thinking_enable is not None:
            if self.parameters.thinking_enable:
                config["thinking_config"] = {
                    "include_thoughts": True,
                    "thinking_budget": self.parameters.thinking_budget or 1024,
                }
            else:
                config["thinking_config"] = {
                    "include_thoughts": False,
                    "thinking_budget": 0,
                }

        # Normalize aliases before merging so per-call values take precedence.
        if is_gemini_4:
            for alias, name in {
                "thinkingConfig": "thinking_config",
                "maxOutputTokens": "max_output_tokens",
                "topP": "top_p",
                "topK": "top_k",
            }.items():
                if alias in config_kwargs:
                    if name in config_kwargs:
                        raise ValueError(
                            f"Cannot supply both {alias} and {name}.",
                        )
                    config_kwargs[name] = config_kwargs.pop(alias)

        # Per-call config takes precedence over model-level defaults.
        config.update(config_kwargs)
        if is_gemini_4:
            self._prepare_gemini_4_config(config, model_name)

        options_key = (
            "httpOptions" if "httpOptions" in config else "http_options"
        )
        options = HttpOptions.model_validate(config.get(options_key) or {})
        body = self._effective_extra_body(options.extra_body)
        token_keys = [
            key
            for key in body
            if key.replace("_", "").lower() == "continuationtoken"
        ]
        if token_keys:
            # A wire override would overwrite every new SDK cursor.
            config.pop("continuationToken", None)
            config["continuation_token"] = body[token_keys[-1]]
            remaining = {k: v for k, v in body.items() if k not in token_keys}
            # An empty dict also masks a cursor inherited from the client.
            options = options.model_copy(update={"extra_body": remaining})
            config[options_key] = options

        # Preserve the pre-3.0 Developer API route without changing Vertex.
        if not self.client.vertexai and not os.getenv(
            "GOOGLE_GENAI_API_VERSION",
        ):
            client_options = HttpOptions.model_validate(
                self.client_kwargs.get("http_options") or {},
            )
            if not client_options.api_version and not options.api_version:
                config[options_key] = options.model_copy(
                    update={"api_version": "v1beta"},
                )

        fmt_tools, fmt_tool_choice = self._format_tools(tools, tool_choice)

        if fmt_tools is not None:
            config["tools"] = fmt_tools

        if fmt_tool_choice is not None:
            config["tool_config"] = fmt_tool_choice

        # Validate config before formatting can read or download media.
        formatted_messages = await self.formatter.format(messages)

        kwargs: dict[str, Any] = {
            "model": model_name,
            "contents": formatted_messages,
            "config": config,
        }

        start_datetime = datetime.now()

        if self.stream:
            response = await self.client.aio.models.generate_content_stream(
                **kwargs,
            )
            return self._parse_stream_response(
                start_datetime,
                response,
            )

        response = await self.client.aio.models.generate_content(**kwargs)
        return self._parse_completion_response(start_datetime, response)

    async def _parse_stream_response(
        self,
        start_datetime: datetime,
        response: Any,
    ) -> AsyncGenerator[ChatResponse, None]:
        """Parse the Gemini streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`Any`):
                The Gemini async stream object from
                ``client.aio.models.generate_content_stream``.

        Yields:
            `ChatResponse`:
                Incremental ``ChatResponse`` objects with ``is_last=False``
                followed by a final one with ``is_last=True``.
        """

        response_id: str = _generate_id()
        text_id: str = _generate_id()
        thinking_id: str = _generate_id()
        has_output = False

        finished = False
        try:
            async for chunk in response:
                # Capture response_id from the first chunk that carries it
                delta_res = ChatResponse(
                    response_model=_response_model(chunk, "model_version"),
                    content=[],
                    is_last=False,
                    id=response_id,
                )

                # Update the response ID if exists
                response_id = (
                    getattr(chunk, "response_id", None) or response_id
                )
                delta_res.id = response_id

                if self.raise_on_content_filter:
                    blocked_error = _gemini_content_block_error(
                        chunk,
                        partial_output=has_output,
                    )
                    if blocked_error is not None:
                        if blocked_error.request_id is None:
                            blocked_error.request_id = response_id
                        raise blocked_error

                candidate = _first_candidate(chunk)
                if (
                    not finished
                    and candidate
                    and candidate.content
                    and candidate.content.parts
                ):
                    for part in candidate.content.parts:
                        if part.text:
                            # Thinking
                            if part.thought:
                                delta_res.append_thinking(
                                    block_id=thinking_id,
                                    thinking=part.text,
                                )

                            # Text
                            else:
                                delta_res.append_text(
                                    block_id=text_id,
                                    text=part.text,
                                )

                        # Tool call
                        if part.function_call:
                            if part.thought_signature:
                                # Mark signature IDs for the history formatter.
                                call_id = "gemini_ts:" + base64.b64encode(
                                    part.thought_signature,
                                ).decode("utf-8")
                            else:
                                call_id = (
                                    part.function_call.id or _generate_id()
                                )

                            delta_res.append_tool_call(
                                block_id=call_id,
                                name=part.function_call.name,
                                input=json.dumps(
                                    part.function_call.args or {},
                                    ensure_ascii=False,
                                ),
                            )

                usage = self._extract_usage(
                    chunk.usage_metadata,
                    start_datetime,
                )

                if not finished:
                    reason = _gemini_finish_reason(chunk, candidate)
                    finished = reason is not None
                    delta_res.finished_reason = (
                        reason or FinishedReason.COMPLETED
                    )
                if (
                    delta_res.content
                    or delta_res.response_model
                    or usage
                    or delta_res.finished_reason != FinishedReason.COMPLETED
                ):
                    has_output = has_output or bool(delta_res.content)
                    delta_res.usage = usage
                    yield delta_res
        finally:
            # Closing the parser does not implicitly close its delegated
            # SDK stream. Await its response cleanup before returning.
            aclose = getattr(response, "aclose", None)
            if aclose is not None:
                result = aclose()
                if inspect.isawaitable(result):
                    await result

        if not finished:
            raise EOFError(
                "Gemini stream ended without a finish reason or prompt block.",
            )

    def _parse_completion_response(
        self,
        start_datetime: datetime,
        response: GenerateContentResponse,
    ) -> ChatResponse:
        """Parse the Gemini non-streaming response.

        Args:
            start_datetime (`datetime`):
                The start datetime of the response generation.
            response (`GenerateContentResponse`):
                The Gemini generate content response object.

        Returns:
            `ChatResponse`:
                A single ``ChatResponse`` with ``is_last=True``.
        """
        if self.raise_on_content_filter:
            blocked_error = _gemini_content_block_error(response)
            if blocked_error is not None:
                raise blocked_error

        content_blocks: List[TextBlock | ToolCallBlock | ThinkingBlock] = []

        candidate = _first_candidate(response)
        reason = _gemini_finish_reason(response, candidate)
        if reason is None:
            raise EOFError("Gemini response is missing its finish reason.")
        if candidate and candidate.content and candidate.content.parts:
            for part in candidate.content.parts:
                if part.text:
                    if part.thought:
                        content_blocks.append(
                            ThinkingBlock(thinking=part.text),
                        )
                    else:
                        content_blocks.append(TextBlock(text=part.text))

                if part.function_call:
                    keyword_args = part.function_call.args or {}
                    if part.thought_signature:
                        # Mark signature IDs for the history formatter.
                        call_id = "gemini_ts:" + base64.b64encode(
                            part.thought_signature,
                        ).decode("utf-8")
                    else:
                        call_id = part.function_call.id or _generate_id()
                    content_blocks.append(
                        ToolCallBlock(
                            id=call_id,
                            name=part.function_call.name,
                            input=json.dumps(keyword_args, ensure_ascii=False),
                        ),
                    )

        usage = self._extract_usage(response.usage_metadata, start_datetime)

        return ChatResponse(
            response_model=_response_model(response, "model_version"),
            id=getattr(response, "response_id", None) or _generate_id(),
            finished_reason=reason,
            content=content_blocks,
            is_last=True,
            usage=usage,
        )

    def _extract_usage(
        self,
        usage_metadata: Any,
        start_datetime: datetime,
    ) -> ChatUsage | None:
        """Extract ChatUsage from usage_metadata.

        Args:
            usage_metadata (`Any`):
                The usage metadata object from a Gemini response.
            start_datetime (`datetime`):
                The start datetime of the response generation.

        Returns:
            `ChatUsage | None`:
                A ``ChatUsage`` object if usage data is available, otherwise
                ``None``.
        """
        if not usage_metadata:
            return None
        prompt_tokens = usage_metadata.prompt_token_count
        total_tokens = usage_metadata.total_token_count
        if prompt_tokens is not None:
            tool_use_tokens = (
                getattr(
                    usage_metadata,
                    "tool_use_prompt_token_count",
                    0,
                )
                or 0
            )
            input_tokens = prompt_tokens + tool_use_tokens
            candidates_tokens = getattr(
                usage_metadata,
                "candidates_token_count",
                None,
            )
            if candidates_tokens is not None:
                output_tokens = candidates_tokens + (
                    getattr(usage_metadata, "thoughts_token_count", 0) or 0
                )
            elif total_tokens is not None:
                # Fallback for SDK versions without the candidate count.
                output_tokens = total_tokens - input_tokens
            else:
                # Neither count can describe the generated tokens.
                return None
            return ChatUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                time=(datetime.now() - start_datetime).total_seconds(),
                cache_input_tokens=getattr(
                    usage_metadata,
                    "cached_content_token_count",
                    0,
                )
                or 0,
            )
        return None

    def _format_tools(
        self,
        tools: list[dict] | None,
        tool_choice: ToolChoice | None,
    ) -> tuple[list[dict] | None, dict | None]:
        """Validate and format tools and tool_choice for Gemini.

        Converts tool schemas to Gemini's ``function_declarations``
        format (resolving ``$ref`` references) and maps tool_choice
        modes to Gemini's ``function_calling_config``. When
        ``tool_choice.tools`` is specified the schemas list is filtered
        to only those tools. When ``tool_choice.mode`` is a specific
        tool name (str) the model is restricted via
        ``allowed_function_names`` without needing to filter the list,
        preserving prompt-cache efficiency.

        Args:
            tools (`list[dict] | None`, optional):
                The raw tool schemas.
            tool_choice (`ToolChoice | None`, optional):
                The tool choice configuration.

        Returns:
            `tuple[list[dict] | None, dict | None]`:
                A tuple of (formatted_tools, formatted_tool_config).
        """
        if tool_choice and tools:
            self._validate_tool_choice(tool_choice, tools)
            if tool_choice.tools:
                allowed = set(tool_choice.tools)
                tools = [t for t in tools if t["function"]["name"] in allowed]

        fmt_tools = None
        if tools:
            function_declarations = []
            for schema in tools:
                if "function" not in schema:
                    continue
                func = schema["function"].copy()
                if "parameters" in func:
                    func["parameters"] = _sanitize_schema_for_gemini(
                        _flatten_json_schema(func["parameters"]),
                    )
                function_declarations.append(func)
            fmt_tools = [{"function_declarations": function_declarations}]

        if not tool_choice:
            return fmt_tools, None

        mode = tool_choice.mode

        if mode not in _TOOL_CHOICE_LITERAL_MODES:
            # mode is a specific tool name — restrict to that single tool
            fmt_choice: dict = {
                "function_calling_config": {
                    "mode": "ANY",
                    "allowed_function_names": [mode],
                },
            }
            return fmt_tools, fmt_choice

        mode_mapping = {
            "auto": "AUTO",
            "none": "NONE",
            "required": "ANY",
        }
        fmt_choice = {
            "function_calling_config": {"mode": mode_mapping[mode]},
        }
        return fmt_tools, fmt_choice
