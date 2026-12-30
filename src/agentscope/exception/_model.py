# -*- coding: utf-8 -*-
"""The model related exceptions."""
from enum import StrEnum

from ._base import DeveloperOrientedException


class ModelGenerationError(RuntimeError):
    """The provider did not confirm a successful generation."""

    status_code: int | None = None
    """HTTP status or its numeric equivalent in a streaming error."""

    continuation_content: list[dict] | None = None
    """Provider content for manual resumption of a paused turn, if any."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        reason: str | None,
        request_id: str | None = None,
        partial_output: bool = False,
        retryable: bool = False,
        fallback_allowed: bool = True,
    ) -> None:
        """Record the upstream signal and permitted recovery actions.

        Args:
            message: Diagnostic message.
            provider: Model provider identifier.
            reason: Original status or finish code, if present.
            request_id: Provider request or response identifier.
            partial_output: Whether output was delivered before the error.
            retryable: Whether the agent may retry the same model.
            fallback_allowed: Whether the agent may switch models.
        """
        super().__init__(message)
        self.provider = provider
        self.reason = reason
        self.request_id = request_id
        self.partial_output = partial_output
        self.retryable = retryable
        self.fallback_allowed = fallback_allowed

    @property
    def can_retry_and_fallback(self) -> bool:
        """Whether both recovery paths remain open before any output."""
        return (
            not self.partial_output
            and self.retryable
            and self.fallback_allowed
        )


class ContentBlockedPhase(StrEnum):
    """The phase in which a model provider blocked content."""

    INPUT = "input"
    """The provider rejected the model input."""

    OUTPUT = "output"
    """The provider blocked the generated model output."""

    UNKNOWN = "unknown"
    """The provider did not identify the blocked phase."""


class ContentBlockedError(DeveloperOrientedException):
    """Raised when a model provider blocks input or output content.

    The normalized fields let agent-level recovery logic handle different
    provider protocols without depending on their SDK exception classes.
    """

    allow_agent_recovery: bool = True
    """Whether the provider permits agent retries or fallback after a block."""

    def __init__(
        self,
        message: str,
        *,
        phase: ContentBlockedPhase = ContentBlockedPhase.UNKNOWN,
        provider: str | None = None,
        original_code: str | None = None,
        request_id: str | None = None,
        partial_output: bool = False,
        requires_review: bool = False,
    ) -> None:
        """Initialize a normalized content-blocked error.

        Args:
            message (`str`):
                The provider error message.
            phase (`ContentBlockedPhase`):
                The request phase in which content was blocked.
            provider (`str | None`):
                The provider identifier.
            original_code (`str | None`):
                The original provider error or finish code.
            request_id (`str | None`):
                The provider request identifier, when available.
            partial_output (`bool`):
                Whether model output was emitted before the block signal.
            requires_review (`bool`, defaults to `False`):
                Whether the provider requires review before further actions.
                Adapters set this flag from explicit provider signals. The
                agent must not automatically retry or switch fallback models
                when it is set.
        """
        super().__init__(message)
        self.phase = phase
        self.provider = provider
        self.original_code = original_code
        self.request_id = request_id
        self.partial_output = partial_output
        self.requires_review = requires_review

    @property
    def can_recover(self) -> bool:
        """Whether the agent may consider retry or fallback for this block."""
        return (
            self.allow_agent_recovery
            and not self.partial_output
            and not self.requires_review
        )


class StructuredOutputError(DeveloperOrientedException):
    """Raised when the model fails to produce a valid structured output,
    e.g. it does not call the structured-output tool, returns an empty
    response, or the returned arguments fail JSON/schema validation."""


class _IncompleteStructuredOutputError(StructuredOutputError):
    """A filtered or unfinished response cannot use another strategy."""
