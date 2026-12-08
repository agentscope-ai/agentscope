# -*- coding: utf-8 -*-
"""The MiniMax chat model implementation."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from .._anthropic import AnthropicChatModel
from ...credential import MiniMaxCredential
from ...formatter import FormatterBase, MiniMaxChatFormatter


class MiniMaxChatModel(AnthropicChatModel):
    """Chat model for MiniMax's Anthropic-compatible API."""

    _content_block_provider = "minimax"

    type: Literal["minimax_chat"] = "minimax_chat"
    """The type of the chat model."""

    class Parameters(BaseModel):
        """The parameters for the MiniMax chat model."""

        max_tokens: int | None = Field(
            default=None,
            title="Max Tokens",
            description=(
                "The maximum number of tokens to generate in the chat "
                "completion."
            ),
            gt=0,
        )

        thinking_enable: bool | None = Field(
            default=None,
            title="Thinking",
            description=(
                "None omits the thinking configuration and uses the "
                "provider default. True sends thinking.type='adaptive'. "
                "False sends thinking.type='disabled' to MiniMax. "
                "MiniMax-M4 rejects this setting because it always thinks."
            ),
        )

    def __init__(
        self,
        credential: MiniMaxCredential,
        model: str,
        parameters: "MiniMaxChatModel.Parameters | None" = None,
        stream: bool = True,
        max_retries: int = 3,
        retry_delay: float = 1.0,
        context_size: int = 1_000_000,
        formatter: FormatterBase | None = None,
        client_kwargs: dict[str, Any] | None = None,
        raise_on_refusal: bool = False,
        *,
        max_continuations: int = 0,
    ) -> None:
        """Initialize the MiniMax chat model.

        Args:
            credential (`MiniMaxCredential`):
                The credential used to authenticate MiniMax API calls.
            model (`str`):
                The MiniMax model name, e.g. ``MiniMax-M3``.
            parameters (`MiniMaxChatModel.Parameters | None`, defaults to \
            `None`):
                The MiniMax API parameters.
            max_continuations (`int`, defaults to `0`):
                Maximum extra requests to continue length-truncated text.
            stream (`bool`, defaults to `True`):
                Whether to enable streaming output.
            max_retries (`int`, defaults to `3`):
                The maximum number of retries for the MiniMax API.
            retry_delay (`float`, defaults to `1.0`):
                Seconds to sleep between retry attempts.
            context_size (`int`, defaults to `1000000`):
                The model context size used for context compression.
            formatter (`FormatterBase | None`, defaults to `None`):
                The formatter used to serialize messages.
            client_kwargs (`dict[str, Any] | None`, defaults to `None`):
                Extra arguments forwarded to ``anthropic.AsyncAnthropic``.
            raise_on_refusal (`bool`, defaults to `False`):
                Whether an explicit MiniMax refusal should raise a
                ``ContentBlockedError`` instead of remaining normal output.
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
            formatter=formatter or MiniMaxChatFormatter(),
            client_kwargs=client_kwargs,
            raise_on_refusal=raise_on_refusal,
        )

    def _build_thinking_config(
        self,
        max_tokens: int,
    ) -> tuple[dict[str, Any] | None, int]:
        """Send adaptive or disabled thinking, without a token budget.

        MiniMax-M3 accepts disabled. M3.1-Flash and M4 reject it.
        https://platform.minimax.io/docs/api-reference/text-anthropic-api
        """
        if self.parameters.thinking_enable is False:
            return {"type": "disabled"}, max_tokens
        if self.parameters.thinking_enable:
            return {"type": "adaptive"}, max_tokens
        return None, max_tokens

    def _build_output_config(self) -> None:
        """MiniMax does not support Anthropic's output configuration."""
        return None

    def _get_disable_thinking_kwargs(self) -> dict:
        """Skip the no-thinking fallback for M4, which rejects it."""
        if self.model == "MiniMax-M4":
            return {}
        return super()._get_disable_thinking_kwargs()
