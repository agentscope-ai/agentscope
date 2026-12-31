# -*- coding: utf-8 -*-
"""Reply audio buffer tests for streamed data-block media changes."""
import base64

from agentscope.app._service._chat import _ReplyAudioBuffer
from agentscope.event import (
    DataBlockDeltaEvent,
    DataBlockEndEvent,
    DataBlockStartEvent,
)
from agentscope.message import AssistantMsg, Base64Source, DataBlock


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def _append_audio(
    reply: AssistantMsg,
    buffer: _ReplyAudioBuffer,
    chunks: list[tuple[str, bytes]],
) -> None:
    first_media_type = chunks[0][0]
    buffer.append_event(
        reply,
        DataBlockStartEvent(
            reply_id=reply.id,
            block_id="audio",
            media_type=first_media_type,
        ),
    )
    for media_type, chunk in chunks:
        buffer.append_event(
            reply,
            DataBlockDeltaEvent(
                reply_id=reply.id,
                block_id="audio",
                media_type=media_type,
                data=_b64(chunk),
            ),
        )
    buffer.append_event(
        reply,
        DataBlockEndEvent(reply_id=reply.id, block_id="audio"),
    )


def test_audio_buffer_accumulates_matching_media_type() -> None:
    """Same-media audio deltas keep the fast byte accumulation path."""
    reply = AssistantMsg("assistant", [], id="reply")
    buffer = _ReplyAudioBuffer()

    _append_audio(
        reply,
        buffer,
        [("audio/pcm", b"head"), ("audio/pcm", b"tail")],
    )

    block = reply.content[0]
    assert isinstance(block, DataBlock)
    assert isinstance(block.source, Base64Source)
    assert block.source.media_type == "audio/pcm"
    assert base64.b64decode(block.source.data) == b"headtail"


def test_audio_buffer_replaces_source_on_media_type_change() -> None:
    """A media-type switch publishes only the new payload."""
    reply = AssistantMsg("assistant", [], id="reply")
    buffer = _ReplyAudioBuffer()

    _append_audio(
        reply,
        buffer,
        [("audio/pcm", b"head"), ("audio/wav", b"body")],
    )

    block = reply.content[0]
    assert isinstance(block, DataBlock)
    assert isinstance(block.source, Base64Source)
    assert block.source.media_type == "audio/wav"
    assert base64.b64decode(block.source.data) == b"body"


def test_audio_buffer_replaces_url_source_with_audio_data() -> None:
    """Audio data after a URL delta replaces the URL source."""
    reply = AssistantMsg("assistant", [], id="reply")
    buffer = _ReplyAudioBuffer()
    buffer.append_event(
        reply,
        DataBlockStartEvent(
            reply_id=reply.id,
            block_id="audio",
            media_type="image/png",
        ),
    )
    buffer.append_event(
        reply,
        DataBlockDeltaEvent(
            reply_id=reply.id,
            block_id="audio",
            media_type="image/png",
            url="https://example.com/a.png",
        ),
    )
    buffer.append_event(
        reply,
        DataBlockDeltaEvent(
            reply_id=reply.id,
            block_id="audio",
            media_type="audio/pcm",
            data=_b64(b"voice"),
        ),
    )

    block = reply.content[0]
    assert isinstance(block, DataBlock)
    assert isinstance(block.source, Base64Source)
    assert block.source.media_type == "audio/pcm"
    assert base64.b64decode(block.source.data) == b"voice"
