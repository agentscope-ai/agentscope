# -*- coding: utf-8 -*-
"""The transport base class."""
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import AsyncIterator

from pydantic import BaseModel

from .._playout import PlayoutPosition


class AudioFrame(BaseModel):
    """A chunk of upstream user audio."""

    pcm: bytes
    """PCM16 mono at the transport's :attr:`input_sample_rate`."""


class ImageFrame(BaseModel):
    """A replaceable snapshot accompanying live audio."""

    data: bytes
    """Image file bytes, without Base64 encoding or a data URL prefix."""

    media_type: str = "image/jpeg"
    """MIME type of the image. Supported formats depend on the adapter."""


class ControlFrameType(StrEnum):
    """The control messages a remote client can send.

    Each one is the wire form of a public :class:`RealtimeAgent` method,
    so that a browser can do what a Python caller does directly. Traffic
    a transport handles for itself — handshakes, playback reports — never
    reaches the agent and has no member here.
    """

    TEXT = "text"
    """A typed user turn."""

    USER_CONFIRM = "user_confirm"
    """The outcome of a tool permission prompt."""

    EXTERNAL_EXECUTION_RESULT = "external_execution_result"
    """The result returned by an external tool executor."""

    INTERRUPT = "interrupt"
    """The user pressed stop, as opposed to speaking over the reply."""


class ControlFrame(BaseModel):
    """One upstream control event."""

    type: ControlFrameType
    data: dict = {}


TransportFrame = AudioFrame | ImageFrame | ControlFrame


class TransportBase(ABC):
    """Connects a :class:`RealtimeAgent` to where audio comes from and
    goes to.

    A transport is a browser connection, a local sound card, or a queue
    the caller drives — the agent cannot tell the difference. It is owned
    by whoever created it, not by the agent; :meth:`RealtimeAgent.run`
    only borrows it.
    """

    input_sample_rate: int
    """The rate of the PCM delivered by :meth:`incoming`."""

    output_sample_rate: int
    """The rate :meth:`send_audio` expects."""

    async def __aenter__(self) -> "TransportBase":
        """Start on entry; the transport's owner is whoever entered."""
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        """Close on exit."""
        await self.close()

    @abstractmethod
    async def start(self) -> None:
        """Open the transport and begin capturing."""

    @abstractmethod
    async def close(self) -> None:
        """Release every resource held by the transport."""

    @abstractmethod
    async def incoming(self) -> AsyncIterator[TransportFrame]:
        """Yield upstream frames until the transport closes."""
        raise NotImplementedError(f"{type(self).__name__}.incoming")
        yield  # pylint: disable=unreachable

    @abstractmethod
    async def send_audio(self, pcm: bytes, item_id: str) -> None:
        """Queue assistant audio for playback.

        Args:
            pcm (`bytes`):
                PCM16 mono at :attr:`output_sample_rate`.
            item_id (`str`):
                The assistant item this audio belongs to, so that playback
                position can be attributed to it.
        """

    @abstractmethod
    async def clear_audio(self) -> PlayoutPosition:
        """Clear audio playback and return its position before the cut.

        Returns:
            `PlayoutPosition`: The playback position before audio was
            cleared.
        """

    @abstractmethod
    def playout(self) -> PlayoutPosition:
        """The current playback position, without interrupting."""
