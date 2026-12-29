# -*- coding: utf-8 -*-
"""The model card class."""
import copy
from datetime import date, datetime
from typing import Literal, Self, Type

import yaml
from pydantic import BaseModel, Field


class ModelCard(BaseModel):
    """The model card class."""

    type: Literal["chat_model"] = "chat_model"
    """The model card type."""

    model_class: str = Field(
        default="",
        description="The model implementation class type (e.g. openai_chat).",
    )
    """Discriminator identifying which ChatModelBase subclass owns this card.
    Set automatically by :meth:`ChatModelBase.list_models`."""

    name: str = Field(description="The name of the model")
    """The model name."""

    label: str = Field(description="The model label.")
    """The model label used for frontend rendering."""

    status: Literal["active", "deprecated", "sunset"] = Field(
        title="Status",
        description="The model status",
    )
    """The model status."""

    deprecated_at: datetime | None = Field(
        default=None,
        description="The model deprecation date and time.",
        title="Deprecation date",
    )
    """The model deprecated at."""

    release_date: date | None = Field(
        default=None,
        description="The model release date, if known.",
    )
    """The date this model version became available from its provider."""

    input_types: list[str] = Field(
        description="The supported model input types.",
        title="Input types",
        default=["text/plain"],
    )
    """The model supported input types."""

    output_types: list[str] = Field(
        description="The supported model output types.",
        title="Output types",
        default=["text/plain"],
    )
    """The model supported output types."""

    context_size: int = Field(
        title="Context size",
        description="The context size.",
        gt=0,
    )
    """The model context size."""

    output_size: int = Field(
        title="Max output tokens",
        description="The maximum number of tokens.",
        gt=0,
    )
    """The model max output tokens."""

    parameter_schema: dict
    """The parameters schema, which will be combined with the schema from the
    DashScopeChatParameter class."""

    parameters_overrides: dict[str, dict]
    """The parameter overrides, which will be merged into the parameter schema.
    """

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str,
        parameter_class: Type[BaseModel],
        max_continuations_schema: dict | None = None,
    ) -> Self:
        """Read a model card from a YAML file, and merge the parameter schema
        with the override parameter schema in the yaml file.

        Args:
            yaml_path (`str`):
                Path to the YAML file
            parameter_class (`Type[BaseModel]`):
                The parameter class (e.g., DashScopeChatParameters)
            max_continuations_schema:
                The continuation setting for adapters that support it.

        Returns:
            `list[ModelCard]`:
                ModelCard instance with merged parameter schema
        """

        # Load YAML config
        with open(yaml_path, "r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        # Get base schema from parameter class
        base_schema = parameter_class.model_json_schema()
        properties = copy.deepcopy(base_schema.get("properties", {}))
        if max_continuations_schema is not None:
            properties["max_continuations"] = max_continuations_schema.copy()

        # Auto-filter: remove thinking parameters if not supported
        output_types = config.get("output_types", [])
        if "application/x-thinking" not in output_types:
            properties.pop("thinking_enable", None)
            properties.pop("thinking_budget", None)
            properties.pop("thinking_mode", None)
            properties.pop("thinking_display", None)

        # Auto-filter: only omni-style models that declare an ``audio/*``
        # output type expose the ``voice`` parameter to the frontend
        # popover. Defense in depth — a model yaml can also drop ``voice``
        # explicitly via ``parameter_overrides: { voice: { hidden: true } }``.
        if not any(
            isinstance(t, str) and t.startswith("audio/") for t in output_types
        ):
            properties.pop("voice", None)

        # Auto-inject: set max_tokens maximum from output_size
        if "max_tokens" in properties and "output_size" in config:
            properties["max_tokens"]["maximum"] = config["output_size"]

        # A bare YAML key means no overrides.
        overrides = config.get("parameter_overrides")
        if overrides is None:
            overrides = {}
        for param_name, override in overrides.items():
            if override is None:
                # null means remove
                properties.pop(param_name, None)
                continue

            if isinstance(override, dict):
                # Check for hidden flag
                if override.get("hidden"):
                    properties.pop(param_name, None)
                    continue

                # Simple dict merge: {**base, **override}
                if param_name in properties:
                    properties[param_name] = {
                        **properties[param_name],
                        **override,
                    }

        # Keep required fields consistent with the filtered properties.
        required = [
            name
            for name in base_schema.get("required", [])
            if name in properties
        ]
        final_schema = {
            "type": "object",
            "properties": properties,
            "required": required,
        }
        if base_schema.get("additionalProperties") is False:
            final_schema["additionalProperties"] = False
        if "$defs" in base_schema:
            final_schema["$defs"] = copy.deepcopy(base_schema["$defs"])

        # Create ModelCard instance
        return cls(
            name=config["name"],
            label=config["label"],
            status=config.get("status", "active"),
            deprecated_at=config.get("deprecated_at"),
            release_date=config.get("release_date"),
            input_types=config.get("input_types", ["text/plain"]),
            output_types=config.get("output_types", ["text/plain"]),
            context_size=config["context_size"],
            output_size=config["output_size"],
            parameter_schema=final_schema,
            parameters_overrides={
                k: v for k, v in overrides.items() if v is not None
            },
        )
