# -*- coding: utf-8 -*-
"""The realtime model base class."""
import asyncio
import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from pydantic import BaseModel

from ._events import ModelEvent
from ._model_card import RealtimeModelCard
from ..credential import CredentialBase
from ..message import Msg, ToolResultBlock


@dataclass
class _TurnCommit:
    """Coordinate an agent turn without changing public model signatures."""

    is_current: Callable[[], bool]
    # None on acceptance, otherwise the provider's rejection message.
    ack: asyncio.Future[str | None] | None = None


# Concurrent tool requests must not inherit another task's speech turn.
_turn_commit: ContextVar[_TurnCommit | None] = ContextVar(
    "realtime_turn_commit",
    default=None,
)


class ModelDisconnectedError(ConnectionError):
    """The provider closed the session; the next user audio reconnects."""


class InteractionMode(StrEnum):
    """How audio input and model output share the conversation timeline."""

    TURN_BASED = "turn_based"
    FULL_DUPLEX = "full_duplex"


class RealtimeModelBase(ABC):
    """A realtime model with audio, optional images and tool calls.

    Facts live in three places: class attributes for what the adapter
    implements, the model card for what the model is, and properties for
    what is a constant on one provider and a parameter on another.
    """

    class Parameters(BaseModel):
        """Provider-specific tuneables, surfaced to the UI through the
        card's ``parameter_schema``."""

    # ------------------------------------------------------------------
    # Adapter facts — constant across every model of this API
    # ------------------------------------------------------------------

    type: str = ""
    """Identifies the adapter; stamped onto every card it lists so a stored
    config can be mapped back to this class."""

    supports_text_input: bool = False
    """Whether a text turn can be injected mid-session."""

    supports_image_input: bool = False
    """Whether this adapter and model accept image snapshots."""

    interrupt_pending_responses: Callable[[], bool] | None = None
    """Invalidate queued replies and report whether one needs cancellation."""

    input_buffer_generation: int = 0
    """Increment when a new input buffer invalidates queued snapshots."""

    supports_history_replay: bool = False
    """Whether completed messages can seed a newly opened session."""

    interaction_mode = InteractionMode.TURN_BASED
    """Whether the adapter uses turns or a continuous full-duplex stream."""

    def __init__(
        self,
        model: str,
        credential: CredentialBase,
        parameters: "RealtimeModelBase.Parameters | None" = None,
        model_card: RealtimeModelCard | None = None,
    ) -> None:
        """Initialize the realtime model.

        Args:
            model (`str`):
                The model name, e.g. ``"qwen3-omni-flash-realtime"``.
            credential (`CredentialBase`):
                The credential used to authenticate against the provider.
            parameters (`RealtimeModelBase.Parameters | None`, optional):
                Provider-specific parameters; defaults are used if omitted.
            model_card (`RealtimeModelCard | None`, optional):
                The model card. When ``None`` it is looked up by
                *model* among the cards shipped with this class, so
                that constructing a model by name alone still yields the
                right sample rates and limits.

        Raises:
            `ValueError`: If no card is given and none matches *model*.
        """
        self.model = model
        self.credential = credential
        self.card = model_card or self._find_card(model)
        card_defaults = {
            name: override["default"]
            for name, override in self.card.parameter_overrides.items()
            if "default" in override
        }
        if parameters is None:
            self.parameters = self.Parameters(**card_defaults)
        else:
            defaults = {
                name: value
                for name, value in card_defaults.items()
                if name not in parameters.model_fields_set
            }
            self.parameters = parameters.model_copy(update=defaults)

    @classmethod
    def _find_card(cls, model: str) -> RealtimeModelCard:
        """Look up the shipped card for *model*."""
        for card in cls.list_models():
            if card.name == model:
                return card
        raise ValueError(
            f"No realtime model card found for {model!r} in "
            f"{cls.__name__}. Pass `model_card` explicitly for a model "
            f"that ships no card.",
        )

    @classmethod
    def list_models(
        cls,
        custom_yaml_dir: str | None = None,
    ) -> list[RealtimeModelCard]:
        """List the candidate models of this adapter.

        Args:
            custom_yaml_dir (`str | None`, optional):
                Directory to scan. Defaults to the ``_models`` directory
                next to the concrete subclass's source file.

        Returns:
            `list[RealtimeModelCard]`: The cards found, oldest error
                skipped with a warning.
        """
        yaml_dir = (
            Path(custom_yaml_dir)
            if custom_yaml_dir
            else Path(inspect.getfile(cls)).parent / "_models"
        )
        cards = RealtimeModelCard.list_from_directory(yaml_dir, cls.Parameters)
        for card in cards:
            if card.interaction_mode != cls.interaction_mode:
                raise ValueError(
                    f"Realtime model card {card.name!r} declares "
                    f"{card.interaction_mode!r}, but {cls.__name__} uses "
                    f"{cls.interaction_mode!r}.",
                )
            card.model_type = cls.type
        return cards

    # ------------------------------------------------------------------
    # Facts that are constant on some providers and tuneable on others
    # ------------------------------------------------------------------

    @property
    def input_sample_rate(self) -> int:
        """The PCM rate :meth:`push_audio` expects, in Hz."""
        return self.card.input_sample_rate

    @property
    def output_sample_rate(self) -> int:
        """The PCM rate of the audio in :class:`AudioDelta`, in Hz."""
        return self.card.output_sample_rate

    @property
    def input_transcription_enabled(self) -> bool:
        """Whether a settled user transcript is expected after speech."""
        return False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @abstractmethod
    async def connect(
        self,
        instructions: str,
        tools: list[dict] | None = None,
        **kwargs: Any,
    ) -> None:
        """Open the session.

        Args:
            instructions (`str`):
                System instructions.
            tools (`list[dict] | None`, optional):
                Tool JSON schemas. Ignored unless the card declares
                ``supports_tools``.
            **kwargs (`Any`):
                Extra provider fields. ``turn_detection_disabled=True``
                asks the provider not to detect turns because the caller
                runs its own VAD; a resumption handle may also be passed.
        """

    @abstractmethod
    async def close(self) -> None:
        """Close the session and release the connection."""

    @abstractmethod
    async def events(self) -> AsyncIterator[ModelEvent]:
        """Yield model events until the session ends."""
        raise NotImplementedError(f"{type(self).__name__}.events")
        yield  # pylint: disable=unreachable

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    @abstractmethod
    async def push_audio(self, pcm: bytes) -> None:
        """Feed user audio: PCM16 mono at :attr:`input_sample_rate`."""

    @property
    def image_input_delay(self) -> float | None:
        """Seconds until the next image, or None until audio arrives."""
        return 0.0

    async def push_image(
        self,
        data: bytes,
        media_type: str = "image/jpeg",
    ) -> None:
        """Append an image without committing a turn or seeking a reply.

        Args:
            data (`bytes`):
                Image file bytes, without Base64 encoding.
            media_type (`str`, optional):
                MIME type of the image. Defaults to `image/jpeg`.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support image input.",
        )

    @abstractmethod
    async def push_text(self, text: str) -> None:
        """Feed a text user turn.

        Raises:
            `NotImplementedError`: If :attr:`supports_text_input` is
                ``False``.
        """

    async def replay_history(self, messages: Sequence[Msg]) -> None:
        """Seed a newly opened session without requesting a response.

        Providers that implement this method must preserve message roles and
        must not trigger model inference. The caller invokes it after
        :meth:`connect` and before forwarding new user input.

        Args:
            messages (`Sequence[Msg]`):
                Completed conversation messages in chronological order.

        Raises:
            `NotImplementedError`: If the adapter does not support structured
                history replay.
        """
        if messages:
            raise NotImplementedError(
                f"{type(self).__name__} cannot replay conversation history.",
            )

    @abstractmethod
    async def push_tool_result(self, block: ToolResultBlock) -> None:
        """Feed the result of a tool the caller executed."""

    async def push_tool_result_silently(self, block: ToolResultBlock) -> None:
        """Feed a late result without requesting another response.

        The default delegates to :meth:`push_tool_result`, for adapters that
        require a separate :meth:`request_response`. Adapters with implicit
        generation should override this when silent delivery is supported.
        """
        await self.push_tool_result(block)

    @abstractmethod
    async def commit_turn(self) -> None:
        """Declare the user turn finished. Only called when the caller owns
        endpointing, i.e. the session was opened with turn detection off."""

    async def start_turn(self) -> None:
        """Notify the model that local VAD detected a new user turn.

        Adapters may settle pending input here even without an active reply.
        The default implementation does nothing.
        """

    # ------------------------------------------------------------------
    # Response control
    # ------------------------------------------------------------------

    @abstractmethod
    async def request_response(self) -> None:
        """Ask the model to start generating a reply."""

    @abstractmethod
    async def cancel_response(self) -> None:
        """Stop the active reply without closing the session."""

    async def interrupt_speech(self) -> None:
        """Stop speech while preserving independent backend work.

        Turn-based adapters cancel their active response. Full-duplex
        adapters should override this method when speech and backend work
        have separate lifecycles.
        """
        await self.cancel_response()

    async def send_delegation_result(
        self,
        delegation_id: str,
        content: str,
    ) -> None:
        """Return an application-managed task result to the voice model."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support client delegation.",
        )
