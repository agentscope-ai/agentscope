# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""Unit tests for the TTS module.

Covers:
  * ``TTSModelBase`` default no-op behaviour for ``connect`` / ``close`` /
    ``push`` (so non-realtime subclasses needn't override them).
  * ``DashScopeTTSModel`` non-streaming aggregation.
  * ``DashScopeTTSModel`` streaming: incremental deltas and ``is_last``
    placement at the final chunk only.
  * ``DashScopeCosyVoiceTTSModel`` WebSocket TTS streaming and non-streaming
    output over a mocked SDK.
  * ``DashScopeRealtimeTTSModel`` connect / close / push / synthesize
    lifecycle over a mocked WebSocket.
  * ``DashScopeCosyVoiceTTSModel`` realtime connect / close / push /
    synthesize lifecycle over a mocked SpeechSynthesizer.
"""
import asyncio
import base64
import io
import json
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, AsyncGenerator
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch
from unittest.mock import call as mock_call

import dashscope
import httpx
from dashscope.audio.tts_v2 import AudioFormat
from websocket import WebSocketConnectionClosedException

from utils import AnyString, AnyValue

from agentscope.app._service._tts_model import _resolve_tts_class
from agentscope.credential import CredentialFactory, DashScopeCredential
from agentscope.app.storage._utils import _dump_with_secrets
from agentscope.tts import (
    DashScopeCosyVoiceTTSModel,
    DashScopeVoiceCloningClient,
    DashScopeTTSModel,
    DashScopeRealtimeTTSModel,
    TTSModelBase,
    TTSResponse,
)


_MEDIA_TYPE = "audio/wav"
# DashScope TTS emits 24kHz / mono / 16-bit PCM; the WAV wrapping in the
# model layer uses the same parameters.
_TTS_SAMPLE_RATE = 24000
_TTS_CHANNELS = 1
_TTS_SAMPLE_WIDTH = 2  # bytes (= 16 bit)
_WAV_HEADER_LEN = 44
_EXPECTED_SINGLE_AUDIO_RESPONSE = {
    "content": {
        "type": "data",
        "id": AnyString(),
        "source": {
            "type": "base64",
            "data": AnyString(),
            "media_type": _MEDIA_TYPE,
        },
        "name": None,
        "created_at": AnyString(),
        "finished_at": None,
    },
    "id": AnyString(),
    "created_at": AnyString(),
    "type": "tts",
    "usage": {
        "input_tokens": 0,
        "output_tokens": 0,
        "time": AnyValue(),
        "type": "tts",
    },
    "metadata": None,
    "is_last": True,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_api_chunk(
    data_bytes: bytes | None,
    usage: Any = None,
) -> MagicMock:
    """Build a chunk shaped like what dashscope.MultiModalConversation
    yields. ``data_bytes=None`` represents a chunk with no output."""
    chunk = MagicMock()
    chunk.status_code = 200
    chunk.usage = usage
    if data_bytes is None:
        chunk.output = None
        return chunk
    chunk.output = MagicMock()
    chunk.output.audio = MagicMock()
    chunk.output.audio.data = base64.b64encode(data_bytes).decode("ascii")
    return chunk


def _make_usage(
    input_tokens: int = 0,
    output_tokens: int = 0,
    characters: int = 0,
) -> MagicMock:
    """Build a usage object shaped like what the DashScope API returns."""
    usage = MagicMock()
    usage.input_tokens = input_tokens
    usage.output_tokens = output_tokens
    usage.characters = characters
    return usage


def _make_api_generator(chunks: list[bytes | None]) -> Any:
    """Build a sync generator like ``MultiModalConversation.call`` returns.
    The last chunk carries a usage object."""

    def _gen() -> Any:
        for i, data in enumerate(chunks):
            is_last = i == len(chunks) - 1
            usage = _make_usage(characters=10) if is_last else None
            yield _make_api_chunk(data, usage=usage)

    return _gen()


# ---------------------------------------------------------------------------
# TTSModelBase — default no-op surface for non-realtime subclasses
# ---------------------------------------------------------------------------


class _DummyTTS(TTSModelBase):
    """Minimal subclass that implements only ``synthesize`` — exercises the
    base class's no-op ``connect`` / ``close`` / ``push`` defaults."""

    async def synthesize(
        self,
        text: str | None = None,
        **kwargs: Any,
    ) -> TTSResponse | AsyncGenerator[TTSResponse, None]:
        """Return an empty TTS response."""
        del text, kwargs
        return TTSResponse(content=None)


class _RealtimeDummyTTS(_DummyTTS):
    """Realtime-flavoured dummy to assert ``__aenter__`` drives the lifecycle
    hooks when ``realtime`` is True."""

    realtime = True

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.connect_calls = 0
        self.close_calls = 0

    async def connect(self) -> None:
        """Record a mock connection."""
        self.connect_calls += 1

    async def close(self) -> None:
        """Record a mock disconnection."""
        self.close_calls += 1


def _make_dummy(cls: type = _DummyTTS) -> TTSModelBase:
    return cls(
        credential=DashScopeCredential(api_key="test"),
        model="x",
        stream=False,
    )


class TestTTSModelBaseDefaults(IsolatedAsyncioTestCase):
    """The base class supplies safe no-op defaults so non-realtime subclasses
    don't need to implement realtime-only hooks."""

    async def test_default_connect_close_noop(self) -> None:
        """Default connect/close return without raising."""
        model = _make_dummy()
        await model.connect()
        await model.close()

    async def test_default_push_returns_empty(self) -> None:
        """Default push returns an empty TTSResponse rather than raising,
        so a misuse on a non-realtime model degrades gracefully."""
        model = _make_dummy()
        resp = await model.push("ignored")
        self.assertIsNone(resp.content)

    async def test_aenter_skips_hooks_for_non_realtime(self) -> None:
        """``async with`` on a non-realtime model must not invoke connect/
        close (gated by ``realtime``)."""
        model = _make_dummy(_DummyTTS)
        async with model as m:
            self.assertIs(m, model)

    async def test_aenter_invokes_hooks_for_realtime(self) -> None:
        """For ``realtime=True`` subclasses, connect/close fire on
        enter/exit exactly once."""
        model = _make_dummy(_RealtimeDummyTTS)
        async with model:
            self.assertEqual(model.connect_calls, 1)
            self.assertEqual(model.close_calls, 0)
        self.assertEqual(model.close_calls, 1)


# ---------------------------------------------------------------------------
# DashScopeTTSModel — non-streaming and streaming
# ---------------------------------------------------------------------------


def _parse_wav_payload(wav_bytes: bytes) -> bytes:
    """Decode a full WAV file and return its raw PCM frames."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
        return wav.readframes(wav.getnframes())


class TestQwenCloneEndpoints(IsolatedAsyncioTestCase):
    """Verify Qwen enrollment and real SDK request routing together."""

    async def test_implicit_endpoint_survives_serialization(self) -> None:
        """Implicit defaults follow SDK settings across serialization."""
        parameters_cls = DashScopeTTSModel.Parameters
        for global_url in (
            "https://dashscope-intl.aliyuncs.com/api/v1",
            "https://gateway.example.com/tenant/custom-api",
        ):
            with (
                patch.object(dashscope, "base_http_api_url", global_url),
                patch(
                    "agentscope.tts._dashscope._voice_cloning_client."
                    "_post_voice_request",
                    new_callable=AsyncMock,
                    return_value={"output": {"voice": "cloned-voice"}},
                ) as post,
                patch(
                    "dashscope.api_entities.api_request_factory.HttpRequest",
                ) as request,
            ):
                for explicit in (False, True):
                    options = {"api_key": "test"}
                    if explicit:
                        options[
                            "base_url"
                        ] = "https://dashscope.aliyuncs.com/compatible-mode/v1"
                    credential = DashScopeCredential(**options)
                    base_url = (
                        "https://dashscope.aliyuncs.com/api/v1"
                        if explicit
                        else global_url
                    )
                    versions = (
                        credential,
                        CredentialFactory.from_dict(credential.model_dump()),
                        CredentialFactory.from_dict(
                            _dump_with_secrets(credential),
                        ),
                        DashScopeCredential.model_validate_json(
                            credential.model_dump_json(),
                        ),
                    )
                    for index, restored in enumerate(versions):
                        for stream in (False, True):
                            with self.subTest(
                                explicit=explicit,
                                index=index,
                                stream=stream,
                            ):
                                self.assertEqual(
                                    "base_url" in restored.model_fields_set,
                                    explicit,
                                )
                                client = DashScopeVoiceCloningClient(restored)
                                voice = await client.create_voice(
                                    audio=b"sample",
                                    parameters=client.Parameters(
                                        target_model="qwen3-tts-flash",
                                    ),
                                )
                                self.assertEqual(
                                    post.call_args.args,
                                    (
                                        base_url
                                        + "/services/audio/tts/customization",
                                    ),
                                )
                                for selected_voice in ("Cherry", voice):
                                    call = request.return_value.call
                                    call.return_value = iter(())
                                    model = DashScopeTTSModel(
                                        credential=restored,
                                        parameters=parameters_cls(
                                            voice=selected_voice,
                                        ),
                                        stream=stream,
                                    )
                                    result = await model.synthesize("Hello")
                                    if stream:
                                        _ = [chunk async for chunk in result]
                                    self.assertEqual(
                                        request.call_args.kwargs["url"],
                                        base_url + "/services/aigc/"
                                        "multimodal-generation/generation",
                                    )
                                self.assertEqual(
                                    dashscope.base_http_api_url,
                                    global_url,
                                )

    async def test_clone_and_synthesis_use_credential_region(self) -> None:
        """Interleaved credentials keep their routes in both output modes."""
        origins = (
            "https://dashscope-intl.aliyuncs.com",
            "https://dashscope.aliyuncs.com",
            "https://workspace.cn-beijing.maas.aliyuncs.com",
            "http://localhost:8080/gateway",
        )
        global_url = "https://global.invalid/api/v1"
        with (
            patch.object(dashscope, "base_http_api_url", global_url),
            patch(
                "agentscope.tts._dashscope._voice_cloning_client."
                "_post_voice_request",
                new_callable=AsyncMock,
                return_value={"output": {"voice": "cloned-voice"}},
            ) as post,
            patch(
                "dashscope.api_entities.api_request_factory.HttpRequest",
            ) as request,
        ):
            for stream in (False, True):
                for suffix in ("/compatible-mode/v1/", "/api/v1", "/"):
                    models = []
                    for origin in origins:
                        credential = DashScopeCredential(
                            api_key="test",
                            base_url=origin + suffix,
                        )
                        client = DashScopeVoiceCloningClient(credential)
                        voice = await client.create_voice(
                            audio=b"sample",
                            parameters=client.Parameters(
                                target_model="qwen3-tts-flash",
                            ),
                        )
                        self.assertEqual(
                            post.call_args.args,
                            (
                                origin
                                + "/api/v1/services/audio/tts/customization",
                            ),
                        )
                        models.append(
                            DashScopeTTSModel(
                                credential=credential,
                                parameters=DashScopeTTSModel.Parameters(
                                    voice=voice,
                                ),
                                stream=stream,
                            ),
                        )
                    for index in (0, 1, 2, 3, 0):
                        with self.subTest(
                            stream=stream,
                            suffix=suffix,
                            index=index,
                        ):
                            request.return_value.call.return_value = iter(())
                            result = await models[index].synthesize("Hello")
                            if stream:
                                _ = [chunk async for chunk in result]
                            self.assertEqual(
                                (
                                    request.call_args.kwargs["url"],
                                    request.call_args.kwargs["api_key"],
                                    dashscope.base_http_api_url,
                                ),
                                (
                                    origins[index] + "/api/v1/services/aigc/"
                                    "multimodal-generation/generation",
                                    "test",
                                    global_url,
                                ),
                            )


class TestDashScopeTTSModel(IsolatedAsyncioTestCase):
    """The unittests for DashScope TTS model (non-realtime)."""

    def setUp(self) -> None:
        """Set up the test case."""
        self.patcher = patch("dashscope.MultiModalConversation")
        self.mock_mmc = self.patcher.start()

    def tearDown(self) -> None:
        """Tear down the test case."""
        self.patcher.stop()

    def _make_model(self, stream: bool = False) -> DashScopeTTSModel:
        """Create a DashScopeTTSModel with test credentials."""
        return DashScopeTTSModel(
            credential=DashScopeCredential(api_key="test"),
            model="qwen3-tts-flash",
            parameters=DashScopeTTSModel.Parameters(voice="Cherry"),
            stream=stream,
        )

    # -- non-streaming --

    # pylint: disable=missing-function-docstring
    async def test_sdk_io_keeps_event_loop_responsive(self) -> None:
        self.patcher.stop()
        loop = asyncio.get_running_loop()
        acknowledgements: list[bool] = []
        requests: list[dict] = []
        pcm = b"\x01\x00" * 512

        class _Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                requests.append(
                    json.loads(
                        self.rfile.read(int(self.headers["Content-Length"])),
                    ),
                )
                acknowledged = threading.Event()
                loop.call_soon_threadsafe(acknowledged.set)
                acknowledgements.append(acknowledged.wait(5))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                for _ in range(2):
                    acknowledged = threading.Event()
                    loop.call_soon_threadsafe(acknowledged.set)
                    acknowledgements.append(acknowledged.wait(5))
                    payload = {
                        "request_id": "loopback-test",
                        "output": {
                            "audio": {
                                "data": base64.b64encode(pcm).decode("ascii"),
                            },
                        },
                        "usage": {"input_tokens": 1, "output_tokens": 2},
                    }
                    self.wfile.write(
                        ("data: " + json.dumps(payload) + "\n\n").encode(),
                    )
                    self.wfile.flush()

        for stream in (False, True):
            with self.subTest(stream=stream):
                acknowledgements.clear()
                requests.clear()
                server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                try:
                    model = self._make_model(stream=stream)
                    result = await model.synthesize(
                        "Hello",
                        base_address=(
                            f"http://127.0.0.1:{server.server_port}/api/v1"
                        ),
                    )
                    responses = (
                        [chunk async for chunk in result]
                        if stream
                        else [result]
                    )
                    audio = b"".join(
                        base64.b64decode(chunk.content.source.data)
                        for chunk in responses
                    )
                    with wave.open(io.BytesIO(audio), "rb") as wav:
                        self.assertEqual(
                            wav.readframes(wav.getnframes()),
                            pcm * 2,
                        )
                        self.assertEqual(wav.getframerate(), _TTS_SAMPLE_RATE)
                        self.assertEqual(wav.getnchannels(), _TTS_CHANNELS)
                        self.assertEqual(wav.getsampwidth(), _TTS_SAMPLE_WIDTH)
                    self.assertEqual(
                        [chunk.is_last for chunk in responses],
                        [False, True] if stream else [True],
                    )
                    self.assertEqual(requests[0]["input"]["text"], "Hello")
                    self.assertEqual(requests[0]["input"]["voice"], "Cherry")
                    self.assertEqual(acknowledgements, [True, True, True])
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()

    # pylint: enable=missing-function-docstring

    async def test_api_errors_are_not_successful_audio(self) -> None:
        """Provider errors must propagate, including after partial audio."""
        from dashscope.api_entities.dashscope_response import (
            MultiModalConversationResponse,
        )

        for stream in (False, True):
            for status, code in ((401, "InvalidApiKey"), (429, "Throttling")):
                for partial in (False, True):
                    with self.subTest(
                        stream=stream,
                        status=status,
                        partial=partial,
                    ):
                        error = MultiModalConversationResponse(
                            status_code=status,
                            code=code,
                            message="Request rejected",
                            request_id="test-request",
                        )
                        chunks = (
                            [
                                _make_api_chunk(b"AAAA"),
                                _make_api_chunk(b"BBBB"),
                            ]
                            if partial
                            else []
                        )
                        chunks.append(error)
                        self.mock_mmc.call.return_value = iter(chunks)
                        model = self._make_model(stream=stream)
                        with self.assertRaisesRegex(RuntimeError, code):
                            result = await model.synthesize("Hello")
                            if stream:
                                async for chunk in result:
                                    self.assertFalse(chunk.is_last)

    async def test_per_call_voice_override(self) -> None:
        """A temporary voice reaches the SDK without changing the default."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                model = self._make_model(stream=stream)
                for kwargs, expected in (
                    ({"voice": "Serena"}, "Serena"),
                    ({}, "Cherry"),
                ):
                    self.mock_mmc.call.return_value = _make_api_generator(
                        [b"AAAA"],
                    )
                    result = await model.synthesize("Hello", **kwargs)
                    responses = (
                        [chunk async for chunk in result]
                        if stream
                        else [result]
                    )
                    self.assertEqual(
                        self.mock_mmc.call.call_args.kwargs,
                        {
                            "model": "qwen3-tts-flash",
                            "api_key": "test",
                            "text": "Hello",
                            "voice": expected,
                            "base_address": (
                                "https://dashscope.aliyuncs.com/api/v1"
                            ),
                            "stream": True,
                        },
                    )
                    self.assertEqual(
                        model.parameters.model_dump(),
                        {"voice": "Cherry"},
                    )
                    self.assertEqual(
                        [
                            {
                                **response,
                                "content": response.content.model_dump(),
                                "usage": dict(response.usage),
                            }
                            for response in responses
                        ],
                        [_EXPECTED_SINGLE_AUDIO_RESPONSE],
                    )

    async def test_request_options_keep_credentials_and_transport(
        self,
    ) -> None:
        """Request options preserve configured credentials and transport."""
        for stream in (False, True):
            with self.subTest(stream=stream):
                model = self._make_model(stream=stream)
                self.mock_mmc.call.return_value = _make_api_generator(
                    [b"AAAA"],
                )
                result = await model.synthesize(
                    "Hello",
                    model="qwen-tts",
                    voice="Serena",
                    language_type="English",
                    api_key="ignored",
                    stream=False,
                    base_address="https://override.invalid/api/v1",
                )
                responses = (
                    [chunk async for chunk in result] if stream else [result]
                )
                self.assertEqual(
                    self.mock_mmc.call.call_args.kwargs,
                    {
                        "model": "qwen-tts",
                        "api_key": "test",
                        "text": "Hello",
                        "voice": "Serena",
                        "language_type": "English",
                        "base_address": "https://override.invalid/api/v1",
                        "stream": True,
                    },
                )
                self.assertEqual(
                    model.parameters.model_dump(),
                    {"voice": "Cherry"},
                )
                self.assertEqual(model.model, "qwen3-tts-flash")
                self.assertEqual(model.stream, stream)
                self.assertEqual(
                    [
                        {
                            **response,
                            "content": response.content.model_dump(),
                            "usage": dict(response.usage),
                        }
                        for response in responses
                    ],
                    [_EXPECTED_SINGLE_AUDIO_RESPONSE],
                )

    async def test_aggregates_chunks(self) -> None:
        """All API chunks are aggregated into one self-contained WAV."""
        self.mock_mmc.call.return_value = _make_api_generator(
            [b"AAAA", b"BBBB", b"CCCC"],
        )
        model = self._make_model(stream=False)

        result = await model.synthesize("Hello world")

        self.assertIsInstance(result, TTSResponse)
        self.assertEqual(result.content.source.media_type, _MEDIA_TYPE)
        wav_bytes = base64.b64decode(result.content.source.data)
        with wave.open(io.BytesIO(wav_bytes), "rb") as wav:
            self.assertEqual(
                {
                    "framerate": wav.getframerate(),
                    "channels": wav.getnchannels(),
                    "sampwidth": wav.getsampwidth(),
                    "frames": wav.readframes(wav.getnframes()),
                },
                {
                    "framerate": _TTS_SAMPLE_RATE,
                    "channels": _TTS_CHANNELS,
                    "sampwidth": _TTS_SAMPLE_WIDTH,
                    "frames": b"AAAABBBBCCCC",
                },
            )
        self.assertTrue(result.is_last)

    async def test_none_short_circuits(self) -> None:
        """``synthesize(None)`` returns an empty response without touching
        the API."""
        model = self._make_model(stream=False)

        result = await model.synthesize(None)

        self.assertIsNone(result.content)
        self.mock_mmc.call.assert_not_called()

    async def test_empty_string_short_circuits(self) -> None:
        """``synthesize("")`` returns an empty response without touching
        the API."""
        model = self._make_model(stream=False)

        result = await model.synthesize("")

        self.assertIsNone(result.content)
        self.mock_mmc.call.assert_not_called()

    async def test_skips_empty_chunks(self) -> None:
        """Chunks without ``output`` are ignored during aggregation."""
        self.mock_mmc.call.return_value = _make_api_generator(
            [None, b"AAAA", None, b"BBBB"],
        )
        model = self._make_model(stream=False)

        result = await model.synthesize("Hello world")

        wav_bytes = base64.b64decode(result.content.source.data)
        self.assertEqual(_parse_wav_payload(wav_bytes), b"AAAABBBB")

    # -- streaming --

    async def test_incremental_deltas(self) -> None:
        """Each API chunk yields one TTSResponse with incremental PCM."""
        self.mock_mmc.call.return_value = _make_api_generator(
            [b"AAAA", b"BBBB", b"CCCC"],
        )
        model = self._make_model(stream=True)

        gen = await model.synthesize("Hello world")
        chunks = [c async for c in gen]

        payloads = [base64.b64decode(c.content.source.data) for c in chunks]

        self.assertTrue(payloads[0].startswith(b"RIFF"))
        self.assertEqual(payloads[0][8:12], b"WAVE")
        self.assertEqual(payloads[0][_WAV_HEADER_LEN:], b"AAAA")
        self.assertEqual(payloads[1], b"BBBB")
        self.assertEqual(payloads[2], b"CCCC")

        self.assertEqual(
            [c.is_last for c in chunks],
            [False, False, True],
        )
        self.assertEqual(
            [c.content.source.media_type for c in chunks],
            [_MEDIA_TYPE, _MEDIA_TYPE, _MEDIA_TYPE],
        )

    async def test_single_chunk_marked_last(self) -> None:
        """A lone audio chunk is flagged ``is_last=True`` with a streaming
        WAV header."""
        self.mock_mmc.call.return_value = _make_api_generator([b"ONLYCHUNK"])
        model = self._make_model(stream=True)

        gen = await model.synthesize("Hello world")
        chunks = [c async for c in gen]

        self.assertEqual(len(chunks), 1)
        self.assertTrue(chunks[0].is_last)
        payload = base64.b64decode(chunks[0].content.source.data)
        self.assertTrue(payload.startswith(b"RIFF"))
        self.assertEqual(payload[_WAV_HEADER_LEN:], b"ONLYCHUNK")

    async def test_empty_stream_yields_terminal(self) -> None:
        """When the API yields no audio, the generator emits a terminal
        sentinel so consumers can detect EOS."""
        self.mock_mmc.call.return_value = _make_api_generator([None, None])
        model = self._make_model(stream=True)

        gen = await model.synthesize("Hello world")
        chunks = [c async for c in gen]

        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0].content)
        self.assertTrue(chunks[0].is_last)


# ---------------------------------------------------------------------------
# DashScopeCosyVoiceTTSModel — WebSocket TTS streaming and aggregation
# ---------------------------------------------------------------------------


class TestDashScopeCosyVoiceTTSModel(IsolatedAsyncioTestCase):
    """The unittests for DashScope CosyVoice TTS model."""

    def setUp(self) -> None:
        """Set up the test case."""
        self.patcher = patch(
            "dashscope.audio.tts_v2.SpeechSynthesizer",
        )
        self.mock_synthesizer_class = self.patcher.start()
        self.synthesizer_instances: list[Mock] = []
        self.next_audio = b"FULL_AUDIO"
        self.next_chunks = [b"CHUNK"]
        self.mock_synthesizer_class.side_effect = self._make_synthesizer

    def tearDown(self) -> None:
        """Tear down the test case."""
        self.patcher.stop()

    def _make_synthesizer(self, **init_kwargs: Any) -> Mock:
        """Create a mocked tts_v2 SpeechSynthesizer instance."""
        synth = Mock()
        synth.init_kwargs = init_kwargs
        callback = init_kwargs.get("callback")

        if callback is None:
            synth.call = Mock(return_value=self.next_audio)
        else:

            def _call(text: str, **kwargs: Any) -> None:
                del text, kwargs
                for chunk in self.next_chunks:
                    callback.on_data(chunk)
                callback.on_complete()
                callback.on_close()

            synth.call = Mock(side_effect=_call)

        self.synthesizer_instances.append(synth)
        return synth

    def _make_model(
        self,
        stream: bool = False,
    ) -> DashScopeCosyVoiceTTSModel:
        """Create a DashScopeCosyVoiceTTSModel with test credentials."""
        return DashScopeCosyVoiceTTSModel(
            credential=DashScopeCredential(api_key="test"),
            model="cosyvoice-v3-flash",
            parameters=DashScopeCosyVoiceTTSModel.Parameters(
                voice="longanhuan",
            ),
            stream=stream,
        )

    async def test_empty_string_short_circuits(self) -> None:
        """``synthesize("")`` returns empty without touching the SDK."""
        model = self._make_model(stream=False)

        result = await model.synthesize("")

        self.assertIsNone(result.content)
        self.mock_synthesizer_class.assert_not_called()

    async def test_non_stream_returns_full_audio(
        self,
    ) -> None:
        """stream=False returns one full audio payload from the SDK."""
        self.next_audio = b"AAAABBBB"
        model = self._make_model(stream=False)

        result = await model.synthesize("Hello")

        self.assertIsInstance(result, TTSResponse)
        self.assertEqual(result.content.source.media_type, _MEDIA_TYPE)
        wav_payload = base64.b64decode(result.content.source.data)
        with wave.open(io.BytesIO(wav_payload), "rb") as wav:
            self.assertEqual(wav.getnchannels(), 1)
            self.assertEqual(wav.getframerate(), 24000)
            self.assertEqual(wav.readframes(wav.getnframes()), b"AAAABBBB")

        synth = self.synthesizer_instances[-1]
        init_kwargs = synth.init_kwargs
        self.assertEqual(init_kwargs["model"], "cosyvoice-v3-flash")
        self.assertEqual(init_kwargs["voice"], "longanhuan")
        self.assertEqual(init_kwargs["format"].format, "pcm")
        self.assertEqual(init_kwargs["format"].sample_rate, 24000)
        synth.call.assert_called_once_with(text="Hello")

    async def test_streaming_returns_callback_audio_chunks(
        self,
    ) -> None:
        """stream=True returns callback audio chunks."""
        self.next_chunks = [b"AAAA", b"BBBB"]
        model = self._make_model(stream=True)

        gen = await model.synthesize("Hello")
        chunks = [c async for c in gen]

        self.assertEqual(len(chunks), 1)
        payload = base64.b64decode(chunks[0].content.source.data)
        self.assertTrue(payload.startswith(b"RIFF"))
        self.assertTrue(payload.endswith(b"AAAABBBB"))
        self.assertEqual([c.is_last for c in chunks], [True])

        synth = self.synthesizer_instances[-1]
        self.assertIsNotNone(synth.init_kwargs["callback"])
        synth.call.assert_called_once_with(text="Hello")

    async def test_stalled_stream_times_out(self) -> None:
        """A missing terminal callback must not cause repeated waits."""
        self.mock_synthesizer_class.side_effect = None
        for partial in (False, True):
            with self.subTest(partial=partial):
                model = self._make_model(stream=True)
                stream = await model.synthesize("Hello")
                cb = self.mock_synthesizer_class.call_args.kwargs["callback"]
                if partial:
                    cb.on_data(b"PCM")
                    self.assertFalse((await anext(stream)).is_last)

                with patch.object(
                    cb.chunk_event,
                    "wait",
                    side_effect=[False, AssertionError("repeated wait")],
                ) as wait:
                    with self.assertRaisesRegex(RuntimeError, "timed out"):
                        await anext(stream)
                    wait.assert_called_once_with(30)

    async def test_callback_arriving_at_stream_timeout(self) -> None:
        """Honor completion or an error delivered as the wait expires."""
        self.mock_synthesizer_class.side_effect = None
        model = self._make_model(stream=True)
        stream = await model.synthesize("Hello")
        cb = self.mock_synthesizer_class.call_args.kwargs["callback"]

        def finish(_timeout: int) -> bool:
            cb.on_complete()
            return False

        with patch.object(cb.chunk_event, "wait", side_effect=finish):
            self.assertTrue((await anext(stream)).is_last)
        await stream.aclose()

        stream = await model.synthesize("Next")
        cb = self.mock_synthesizer_class.call_args.kwargs["callback"]

        def fail(_timeout: int) -> bool:
            cb.on_error("provider failure")
            return False

        with patch.object(cb.chunk_event, "wait", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "provider failure"):
                await anext(stream)

    async def test_model_cards_and_credential_wiring(self) -> None:
        """Cards stay isolated by adapter and route through the credential."""
        cosyvoice_cards = DashScopeCosyVoiceTTSModel.list_models()
        self.assertTrue(cosyvoice_cards)
        cosyvoice_names = {card.name for card in cosyvoice_cards}
        qwen_names = {
            card.name
            for adapter in (DashScopeTTSModel, DashScopeRealtimeTTSModel)
            for card in adapter.list_models()
        }
        self.assertEqual(cosyvoice_names & qwen_names, set())

        credential_classes = DashScopeCredential.get_tts_model_classes()
        self.assertIn(DashScopeCosyVoiceTTSModel, credential_classes)
        credential_cards = {
            card.name: card for card in DashScopeCredential.list_tts_models()
        }
        for card in cosyvoice_cards:
            with self.subTest(model=card.name):
                self.assertEqual(credential_cards[card.name], card)
                self.assertIs(
                    _resolve_tts_class(credential_classes, card.name),
                    DashScopeCosyVoiceTTSModel,
                )


# ---------------------------------------------------------------------------
# DashScopeRealtimeTTSModel — realtime push / synthesize lifecycle
# ---------------------------------------------------------------------------


class TestDashScopeRealtimeTTSModel(  # pylint: disable=too-many-public-methods
    IsolatedAsyncioTestCase,
):
    """The unittests for DashScope Realtime TTS model."""

    def setUp(self) -> None:
        self.mock_modules = self._create_mock_dashscope_modules()
        self.mock_client = self._create_mock_tts_client()
        mock_tts_class = Mock(return_value=self.mock_client)
        self.mock_modules[
            "dashscope.audio.qwen_tts_realtime"
        ].QwenTtsRealtime = mock_tts_class

    @staticmethod
    def _create_mock_dashscope_modules() -> dict:
        mock_qwen_tts_realtime = MagicMock()
        mock_qwen_tts_realtime.QwenTtsRealtime = Mock
        mock_qwen_tts_realtime.QwenTtsRealtimeCallback = Mock

        mock_audio = MagicMock()
        mock_audio.qwen_tts_realtime = mock_qwen_tts_realtime

        mock_dashscope = MagicMock()
        mock_dashscope.api_key = None
        mock_dashscope.audio = mock_audio

        return {
            "dashscope": mock_dashscope,
            "dashscope.audio": mock_audio,
            "dashscope.audio.qwen_tts_realtime": mock_qwen_tts_realtime,
        }

    @staticmethod
    def _create_mock_tts_client() -> Mock:
        client = Mock()
        client.connect = Mock()
        client.close = Mock()
        client.finish = Mock()
        client.commit = Mock()
        client.update_session = Mock()
        client.append_text = Mock()
        return client

    def _make_model(self, **kwargs: Any) -> DashScopeRealtimeTTSModel:
        defaults: dict[str, Any] = {
            "credential": DashScopeCredential(api_key="test"),
            "model": "qwen3-tts-flash-realtime",
            "stream": True,
            "max_retries": 0,
            "retry_delay": 0.0,
        }
        defaults.update(kwargs)
        return DashScopeRealtimeTTSModel(**defaults)

    def _mock_synthesize_callback(self, model: Any) -> None:
        """Set up callback mocks so ``synthesize()`` doesn't block."""
        model._callback.finish_event = Mock()
        model._callback.finish_event.wait = Mock()
        model._callback.has_audio_data = Mock(return_value=True)
        model._callback.get_audio_response = Mock(
            return_value=TTSResponse(content=None),
        )

    def _tts_client_factory(self) -> Mock:
        """Return the mocked ``QwenTtsRealtime`` constructor."""
        return self.mock_modules[
            "dashscope.audio.qwen_tts_realtime"
        ].QwenTtsRealtime

    # -- connect / close --

    async def test_async_context_manager(self) -> None:
        """``async with`` triggers connect on enter and close on exit."""
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model()
            async with model:
                self.assertTrue(model._connected)
            self.assertFalse(model._connected)

    async def test_connect_uses_credential_endpoint(self) -> None:
        """Regional hosts and standard gateways derive the realtime route."""
        origins = (
            (
                "https://dashscope.aliyuncs.com",
                "wss://dashscope.aliyuncs.com",
            ),
            (
                "https://dashscope-intl.aliyuncs.com",
                "wss://dashscope-intl.aliyuncs.com",
            ),
            (
                "https://workspace.ap-southeast-1.maas.aliyuncs.com",
                "wss://workspace.ap-southeast-1.maas.aliyuncs.com",
            ),
            (
                "https://proxy.example.test:8443/gateway/dashscope",
                "wss://proxy.example.test:8443/gateway/dashscope",
            ),
            (
                "http://localhost:8080/dashscope",
                "ws://localhost:8080/dashscope",
            ),
        )
        factory = self._tts_client_factory()
        for http_origin, ws_origin in origins:
            for suffix in ("/", "/compatible-mode/v1/", "/api/v1/"):
                with self.subTest(origin=http_origin, suffix=suffix):
                    legacy_default = (
                        http_origin == "https://dashscope.aliyuncs.com"
                        and suffix == "/compatible-mode/v1/"
                    ) or (
                        http_origin.startswith(
                            ("https://proxy.", "http://localhost"),
                        )
                        and suffix == "/"
                    )
                    factory.reset_mock()
                    with patch.dict("sys.modules", self.mock_modules):
                        model = self._make_model(
                            credential=DashScopeCredential(
                                api_key="test",
                                base_url=http_origin + suffix,
                            ),
                        )
                        async with model:
                            pass
                    kwargs = factory.call_args.kwargs
                    if legacy_default:
                        self.assertNotIn("url", kwargs)
                    else:
                        self.assertEqual(
                            kwargs["url"],
                            ws_origin + "/api-ws/v1/realtime",
                        )

    async def test_explicit_gateway_websocket_overrides_route(
        self,
    ) -> None:
        """An arbitrary gateway route can choose its own WS service."""
        credential = DashScopeCredential(
            api_key="test",
            base_url="https://gateway.test/custom/http",
            websocket_url="wss://speech.gateway.test/custom/socket",
        )
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model(credential=credential)
            async with model:
                pass
        self.assertEqual(
            self._tts_client_factory().call_args.kwargs["url"],
            credential.websocket_url,
        )

    async def test_gateway_query_survives_model_parameter(self) -> None:
        """A gateway websocket URL keeps its query alongside ``model``."""
        credential = DashScopeCredential(
            api_key="test",
            base_url="https://gateway.test/custom/http",
            websocket_url="wss://speech.gateway.test/custom/socket?tenant=1",
        )
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model(credential=credential)
            async with model:
                pass
        self.assertEqual(
            self.mock_client.url,
            "wss://speech.gateway.test/custom/socket"
            "?tenant=1&model=qwen3-tts-flash-realtime",
        )

    async def test_credential_query_survives_model_parameter(self) -> None:
        """A base URL query parameter survives the realtime route rewrite."""
        credential = DashScopeCredential(
            api_key="test",
            base_url="https://proxy.example.test/tts/compatible-mode/v1/"
            "?tenant=demo",
        )
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model(credential=credential)
            async with model:
                pass
        self.assertEqual(
            self.mock_client.url,
            "wss://proxy.example.test/tts/api-ws/v1/realtime"
            "?tenant=demo&model=qwen3-tts-flash-realtime",
        )

    # -- push --

    async def test_push_incremental_deltas(self) -> None:
        """Consecutive deltas are each forwarded verbatim."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                await model.push("Hello")
                await model.push(" world")

                self.assertEqual(
                    self.mock_client.append_text.call_count,
                    2,
                )
                self.mock_client.append_text.assert_any_call("Hello")
                self.mock_client.append_text.assert_any_call(" world")
                self.assertEqual(model._accumulated_text, "Hello world")

    async def test_push_returns_audio_when_available(self) -> None:
        """push() returns audio data from the callback when available."""
        mock_audio_data = base64.b64encode(b"PCMDATA").decode("ascii")

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(
                        content=MagicMock(
                            source=MagicMock(
                                data=mock_audio_data,
                                media_type=_MEDIA_TYPE,
                            ),
                        ),
                    ),
                )
                res = await model.push("Hello")

                self.assertIsNotNone(res.content)
                self.assertEqual(res.content.source.data, mock_audio_data)

    async def test_push_cold_start_buffers_across_deltas(self) -> None:
        """Multiple small deltas are buffered until cold_start_length is
        met, then flushed as a single ``append_text`` call."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=10) as model:
                await model.push("Hi")
                await model.push(" there")
                self.mock_client.append_text.assert_not_called()
                self.assertFalse(model._cold_start_done)

                await model.push(" friend!")
                self.mock_client.append_text.assert_called_once_with(
                    "Hi there friend!",
                )
                self.assertTrue(model._cold_start_done)

    async def test_push_after_cold_start_forwards_directly(self) -> None:
        """Once cold start is done, subsequent deltas bypass the buffer."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=3) as model:
                await model.push("Hello")
                self.mock_client.append_text.assert_called_with("Hello")

                await model.push(" world")
                self.mock_client.append_text.assert_called_with(" world")
                self.assertEqual(
                    self.mock_client.append_text.call_count,
                    2,
                )

    async def test_push_cold_start_words_buffers(self) -> None:
        """Deltas below cold_start_words are buffered."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_words=3) as model:
                await model.push("Hello")
                await model.push(" world")

                self.mock_client.append_text.assert_not_called()
                self.assertFalse(model._cold_start_done)

    # -- synthesize --

    async def test_synthesize_commits_and_finishes(self) -> None:
        """synthesize(text=...) appends text, commits, and finishes."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                self._mock_synthesize_callback(model)

                await model.synthesize(text="Hello")

                self.mock_client.append_text.assert_called_once_with("Hello")
                self.mock_client.commit.assert_called_once()
                self.mock_client.finish.assert_called_once()

    async def test_synthesize_appends_extra_text(self) -> None:
        """synthesize(text=...) after push appends the extra text."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                self.mock_client.append_text.reset_mock()

                self._mock_synthesize_callback(model)
                await model.synthesize(text=" world")

                self.mock_client.append_text.assert_called_once_with(
                    " world",
                )
                self.mock_client.commit.assert_called_once()

    async def test_synthesize_no_text_drain(self) -> None:
        """synthesize(None) after push commits without extra append."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                self.mock_client.append_text.reset_mock()

                self._mock_synthesize_callback(model)
                await model.synthesize()

                self.mock_client.append_text.assert_not_called()
                self.mock_client.commit.assert_called_once()

    async def test_synthesize_stream_returns_generator(self) -> None:
        """stream=True returns an async generator with is_last."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=True) as model:
                self._mock_synthesize_callback(model)

                async def mock_chunks() -> AsyncGenerator[TTSResponse, None]:
                    yield TTSResponse(content=None, is_last=True)

                model._callback.get_audio_chunks = mock_chunks

                gen = await model.synthesize(text="Hello")
                chunks = [c async for c in gen]

                self.assertTrue(len(chunks) >= 1)
                self.assertTrue(chunks[-1].is_last)

    async def test_synthesize_flushes_cold_start_buffer(self) -> None:
        """If cold start was never met during push, synthesize flushes the
        buffered text before committing."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=100) as model:
                await model.push("Hi")
                await model.push(" there")
                self.mock_client.append_text.assert_not_called()

                self._mock_synthesize_callback(model)
                await model.synthesize()

                self.mock_client.append_text.assert_called_once_with(
                    "Hi there",
                )
                self.mock_client.commit.assert_called_once()

    async def test_synthesize_with_zero_retries_attempts_once(self) -> None:
        """Disabling retries still sends the first synthesis request."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(max_retries=0, stream=False) as model:
                self._mock_synthesize_callback(model)
                await model.synthesize(text="Hello")

                self.mock_client.append_text.assert_called_once_with("Hello")
                self.mock_client.commit.assert_called_once()
                self.mock_client.finish.assert_called_once()

    async def test_synthesize_no_audio_raises_after_retries(self) -> None:
        """RuntimeError after max_retries with no audio received."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(
                max_retries=0,
                retry_delay=0.0,
            ) as model:
                model._callback.finish_event = Mock()
                model._callback.finish_event.wait = Mock()
                model._callback.has_audio_data = Mock(return_value=False)

                with self.assertRaises(RuntimeError):
                    await model.synthesize(text="Hello")

    # -- several utterances inside one ``async with`` --

    def _use_session_bound_clients(
        self,
        closed_error: type[Exception],
    ) -> list[Mock]:
        """Make ``QwenTtsRealtime(...)`` return a new client on every call,
        each standing for one provider session: ``finish()`` ends the session
        and its connection, and sending afterwards fails.

        Args:
            closed_error (`type[Exception]`):
                What sending on a closed connection raises.

        Returns:
            `list[Mock]`:
                The list the created clients are collected in. Setting
                ``closed`` on a client drops its connection early.
        """
        clients: list[Mock] = []

        def make_client(callback: Any, **_: Any) -> Mock:
            client = self._create_mock_tts_client()
            client.closed = False

            def send() -> None:
                if client.closed:
                    raise closed_error("the connection has been closed")

            def emit_audio() -> None:
                callback.on_event(
                    {"type": "response.audio.delta", "delta": b"\x00\x00"},
                )

            def connect() -> None:
                callback.on_event({"type": "session.created"})

            def append_text(_text: str) -> None:
                send()
                emit_audio()

            def finish() -> None:
                send()
                emit_audio()
                callback.on_event({"type": "session.finished"})
                client.closed = True

            client.connect.side_effect = connect
            client.append_text.side_effect = append_text
            client.commit.side_effect = send
            client.finish.side_effect = finish
            clients.append(client)
            return client

        self.mock_modules[
            "dashscope.audio.qwen_tts_realtime"
        ].QwenTtsRealtime.side_effect = make_client
        return clients

    async def test_each_utterance_gets_its_own_session(self) -> None:
        """A reply with several text blocks is several utterances inside one
        ``async with``. ``session.finish`` ends the provider session, so
        every utterance after the first one needs a new session."""
        # What sending on a closed connection raises: ``ConnectionError``
        # since dashscope 1.26.1, the websocket-client exception before.
        for closed_error in (
            ConnectionError,
            WebSocketConnectionClosedException,
        ):
            with self.subTest(closed_error=closed_error.__name__):
                clients = self._use_session_bound_clients(closed_error)

                with patch.dict("sys.modules", self.mock_modules):
                    async with self._make_model(stream=False) as model:
                        for first, second in (
                            ("First", " block"),
                            ("Second", " block"),
                        ):
                            await model.push(first)
                            await model.push(second)
                            res = await model.synthesize()
                            self.assertIsNotNone(res.content)

                        # An utterance may also arrive without any push.
                        res = await model.synthesize("Third block")
                        self.assertIsNotNone(res.content)

                self.assertEqual(
                    [c.append_text.call_args_list for c in clients],
                    [
                        [mock_call("First"), mock_call(" block")],
                        [mock_call("Second"), mock_call(" block")],
                        [mock_call("Third block")],
                    ],
                )

    async def test_pending_stream_survives_next_utterance(self) -> None:
        """With ``stream=True`` the audio of an utterance may still be
        unread when the next one starts. Opening the new session must not
        lose it."""
        clients = self._use_session_bound_clients(ConnectionError)

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=True) as model:
                first = await model.synthesize("First block")
                await model.push("Second block")
                second = await model.synthesize()

                for gen in (first, second):
                    chunks = [chunk async for chunk in gen]
                    self.assertEqual(
                        [chunk.is_last for chunk in chunks],
                        [True],
                    )
                    self.assertIsNotNone(chunks[0].content)

        self.assertEqual(len(clients), 2)

    async def test_utterance_after_failed_synthesize(self) -> None:
        """An utterance whose synthesis failed must not leave its dead
        session to the next one."""
        clients = self._use_session_bound_clients(ConnectionError)

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=False) as model:
                await model.push("First block")
                clients[0].closed = True
                with self.assertRaises(ConnectionError):
                    await model.synthesize()

                await model.push("Second block")
                res = await model.synthesize()
                self.assertIsNotNone(res.content)

        self.assertEqual(
            clients[1].append_text.call_args_list,
            [mock_call("Second block")],
        )

    async def test_synthesize_retries_after_connection_error(self) -> None:
        """A connection dropped in the middle of an utterance, which current
        SDK versions report as ``ConnectionError``, is retried with the whole
        text on a new session."""
        clients = self._use_session_bound_clients(ConnectionError)

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=False, max_retries=1) as model:
                await model.push("Hello")
                clients[0].closed = True
                await model.push(" world")

                res = await model.synthesize()
                self.assertIsNotNone(res.content)

        self.assertEqual(
            clients[1].append_text.call_args_list,
            [mock_call("Hello world")],
        )

    # -- callback --

    async def test_get_audio_chunks_prepends_header_without_prior_push(
        self,
    ) -> None:
        """get_audio_chunks() prepends a WAV header when push() has not
        yet consumed any bytes (_consumed == 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._realtime_model import (
                _make_callback_class,
            )

            callback_cls = _make_callback_class()
            cb = callback_cls()

            audio_b64 = base64.b64encode(b"ALLPCM").decode()
            cb.on_event({"type": "response.audio.delta", "delta": audio_b64})
            cb.on_event({"type": "session.finished"})

            chunks = [c async for c in cb.get_audio_chunks()]
            raw_payloads = [
                base64.b64decode(c.content.source.data)
                for c in chunks
                if c.content is not None
            ]

            self.assertTrue(len(raw_payloads) > 0)
            self.assertTrue(raw_payloads[0].startswith(b"RIFF"))
            self.assertTrue(raw_payloads[0].endswith(b"ALLPCM"))

    async def test_get_audio_chunks_skips_header_after_partial_push(
        self,
    ) -> None:
        """get_audio_chunks() does NOT prepend a second WAV header when
        push() already consumed and sent the first chunk with a header
        (_consumed > 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._realtime_model import (
                _make_callback_class,
            )

            callback_cls = _make_callback_class()
            cb = callback_cls()

            # Simulate push() consuming the first chunk (with WAV header)
            first_b64 = base64.b64encode(b"FIRSTPCM").decode()
            cb.on_event(
                {"type": "response.audio.delta", "delta": first_b64},
            )
            first_resp = cb.get_audio_response(block=False)
            self.assertIsNotNone(first_resp.content)
            self.assertGreater(cb._consumed, 0)

            # More data arrives and session finishes
            more_b64 = base64.b64encode(b"MOREPCM").decode()
            cb.on_event(
                {"type": "response.audio.delta", "delta": more_b64},
            )
            cb.on_event({"type": "session.finished"})

            chunks = [c async for c in cb.get_audio_chunks()]
            raw_payloads = [
                base64.b64decode(c.content.source.data)
                for c in chunks
                if c.content is not None
            ]

            self.assertTrue(len(raw_payloads) > 0)
            # No second RIFF header should appear mid-stream
            self.assertFalse(raw_payloads[0].startswith(b"RIFF"))
            self.assertEqual(raw_payloads[0], b"MOREPCM")

    async def test_get_audio_response_includes_header_without_prior_push(
        self,
    ) -> None:
        """get_audio_response() prepends a WAV header when no data has been
        consumed yet (_consumed == 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._realtime_model import (
                _make_callback_class,
            )

            callback_cls = _make_callback_class()
            cb = callback_cls()

            audio_b64 = base64.b64encode(b"ALLPCM").decode()
            cb.on_event({"type": "response.audio.delta", "delta": audio_b64})
            cb.on_event({"type": "session.finished"})

            resp = cb.get_audio_response(block=True)
            raw = base64.b64decode(resp.content.source.data)

            self.assertTrue(raw.startswith(b"RIFF"))
            self.assertTrue(raw.endswith(b"ALLPCM"))

    async def test_get_audio_response_skips_header_after_partial_push(
        self,
    ) -> None:
        """get_audio_response() does NOT prepend a second WAV header when
        push() already consumed and sent the first chunk with a header
        (_consumed > 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._realtime_model import (
                _make_callback_class,
            )

            callback_cls = _make_callback_class()
            cb = callback_cls()

            first_b64 = base64.b64encode(b"FIRSTPCM").decode()
            cb.on_event(
                {"type": "response.audio.delta", "delta": first_b64},
            )
            first_resp = cb.get_audio_response(block=False)
            self.assertIsNotNone(first_resp.content)
            self.assertGreater(cb._consumed, 0)

            more_b64 = base64.b64encode(b"MOREPCM").decode()
            cb.on_event(
                {"type": "response.audio.delta", "delta": more_b64},
            )
            cb.on_event({"type": "session.finished"})

            resp = cb.get_audio_response(block=True)
            raw = base64.b64decode(resp.content.source.data)

            self.assertFalse(raw.startswith(b"RIFF"))
            self.assertEqual(raw, b"MOREPCM")


# ---------------------------------------------------------------------------
# DashScopeCosyVoiceTTSModel — realtime push / synthesize lifecycle
# ---------------------------------------------------------------------------


# pylint: disable=too-many-public-methods
class TestDashScopeCosyVoiceRealtimeMode(
    IsolatedAsyncioTestCase,
):
    """Unit tests for CosyVoice realtime mode."""

    def setUp(self) -> None:
        self.mock_modules = self._create_mock_cosyvoice_modules()
        self.mock_synthesizer = self._create_mock_synthesizer()
        self.mock_modules["dashscope.audio.tts_v2"].SpeechSynthesizer = Mock(
            return_value=self.mock_synthesizer,
        )

    @staticmethod
    def _create_mock_cosyvoice_modules() -> dict:
        mock_result_callback = Mock
        mock_audio_format = MagicMock()
        mock_audio_format.PCM_24000HZ_MONO_16BIT = "pcm_24000hz_mono_16bit"

        mock_tts_v2 = MagicMock()
        mock_tts_v2.ResultCallback = mock_result_callback
        mock_tts_v2.AudioFormat = mock_audio_format
        mock_tts_v2.SpeechSynthesizer = Mock

        mock_audio = MagicMock()
        mock_audio.tts_v2 = mock_tts_v2

        mock_dashscope = MagicMock()
        mock_dashscope.api_key = None
        mock_dashscope.audio = mock_audio

        return {
            "dashscope": mock_dashscope,
            "dashscope.audio": mock_audio,
            "dashscope.audio.tts_v2": mock_tts_v2,
        }

    @staticmethod
    def _create_mock_synthesizer() -> Mock:
        synth = Mock()
        synth.streaming_call = Mock()
        synth.streaming_complete = Mock()
        synth.close = Mock()
        return synth

    def _make_model(
        self,
        **kwargs: Any,
    ) -> DashScopeCosyVoiceTTSModel:
        defaults: dict[str, Any] = {
            "credential": DashScopeCredential(api_key="test"),
            "model": "cosyvoice-v3-plus",
            "parameters": DashScopeCosyVoiceTTSModel.Parameters(
                voice="longanhuan",
                realtime=True,
            ),
            "stream": True,
            "max_retries": 0,
            "retry_delay": 0.0,
        }
        defaults.update(kwargs)
        return DashScopeCosyVoiceTTSModel(**defaults)

    def _mock_synthesize_callback(self, model: Any) -> None:
        """Set up callback mocks so synthesize() doesn't block."""
        model._callback.finish_event = Mock()
        model._callback.finish_event.wait = Mock(return_value=True)
        model._callback.has_audio_data = Mock(return_value=True)
        model._callback.get_audio_response = Mock(
            return_value=TTSResponse(content=None),
        )

    # -- connect / close --

    async def test_async_context_manager(self) -> None:
        """async with triggers connect on enter and close on exit."""
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model()
            async with model:
                self.assertTrue(model._connected)
            self.assertFalse(model._connected)

    async def test_async_context_skips_connect_when_not_realtime(self) -> None:
        """async with does not connect when the realtime parameter is off."""
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model(
                parameters=DashScopeCosyVoiceTTSModel.Parameters(
                    voice="longanhuan",
                    realtime=False,
                ),
            )
            async with model:
                self.assertFalse(model._connected)
            self.mock_modules[
                "dashscope.audio.tts_v2"
            ].SpeechSynthesizer.assert_not_called()

    # -- push --

    async def test_push_incremental_deltas(self) -> None:
        """Consecutive deltas are each forwarded via streaming_call."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                await model.push(" world")

                self.assertEqual(
                    self.mock_synthesizer.streaming_call.call_count,
                    2,
                )

    async def test_push_after_cold_start_retries_failed_delta_once(
        self,
    ) -> None:
        """Caller retries must not duplicate text in a full-utterance retry."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(
                cold_start_length=3,
                max_retries=1,
                stream=False,
            ) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                self.mock_synthesizer.streaming_call.side_effect = [
                    None,
                    RuntimeError("socket gone"),
                    None,
                    None,
                ]
                await model.push("Hello")

                with self.assertRaisesRegex(RuntimeError, "socket gone"):
                    await model.push(" world")
                self.assertEqual(
                    (
                        model._accumulated_text,
                        model._cold_start_buffer,
                        model._cold_start_done,
                    ),
                    ("Hello", "", True),
                )

                await model.push(" world")
                self.assertEqual(model._accumulated_text, "Hello world")

                def complete() -> None:
                    # Only the reconnected synthesis produces audio.
                    if (
                        self.mock_synthesizer.streaming_complete.call_count
                        == 2
                    ):
                        model._callback.on_data(b"\x00\x00")
                    model._callback.on_complete()

                self.mock_synthesizer.streaming_complete.side_effect = complete
                await model.synthesize()
                self.assertEqual(
                    self.mock_synthesizer.streaming_call.call_args_list,
                    [
                        mock_call("Hello"),
                        mock_call(" world"),
                        mock_call(" world"),
                        mock_call("Hello world"),
                    ],
                )

    async def test_push_returns_audio_when_available(self) -> None:
        """push() returns audio data from the callback when available."""
        mock_audio_data = base64.b64encode(b"PCMDATA").decode("ascii")

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(
                        content=MagicMock(
                            source=MagicMock(
                                data=mock_audio_data,
                                media_type=_MEDIA_TYPE,
                            ),
                        ),
                    ),
                )
                res = await model.push("Hello")

                self.assertIsNotNone(res.content)
                self.assertEqual(res.content.source.data, mock_audio_data)

    async def test_push_cold_start_buffers_across_deltas(self) -> None:
        """Multiple small deltas are buffered until cold_start_length is
        met, then flushed as a single streaming_call."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=10) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hi")
                await model.push(" there")
                self.mock_synthesizer.streaming_call.assert_not_called()
                self.assertFalse(model._cold_start_done)

                await model.push(" friend!")
                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    "Hi there friend!",
                )
                self.assertTrue(model._cold_start_done)

    async def test_push_keeps_cold_start_buffer_on_send_failure(self) -> None:
        """A failed streaming_call must not consume the buffered text."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=10) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                self.mock_synthesizer.streaming_call = Mock(
                    side_effect=RuntimeError("socket gone"),
                )

                res = await model.push("Hi there friend!")

                self.assertIsNone(res.content)
                self.assertFalse(model._cold_start_done)
                self.assertEqual(
                    model._cold_start_buffer,
                    "Hi there friend!",
                )

                # The next push retries the whole buffered text.
                self.mock_synthesizer.streaming_call = Mock()
                await model.push("!")
                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    "Hi there friend!!",
                )
                self.assertTrue(model._cold_start_done)

    async def test_push_after_cold_start_forwards_directly(self) -> None:
        """Once cold start is done, subsequent deltas bypass the buffer."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=3) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                self.mock_synthesizer.streaming_call.assert_called_with(
                    "Hello",
                )

                await model.push(" world")
                self.mock_synthesizer.streaming_call.assert_called_with(
                    " world",
                )
                self.assertEqual(
                    self.mock_synthesizer.streaming_call.call_count,
                    2,
                )

    async def test_push_cold_start_words_buffers(self) -> None:
        """Deltas below cold_start_words are buffered."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_words=3) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                await model.push(" world")

                self.mock_synthesizer.streaming_call.assert_not_called()
                self.assertFalse(model._cold_start_done)

    async def test_push_exception_returns_empty(self) -> None:
        """push() returns empty response if streaming_call raises."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                self.mock_synthesizer.streaming_call.side_effect = Exception(
                    "connection error",
                )
                res = await model.push("Hello")

                self.assertIsNone(res.content)

    # -- synthesize --

    async def test_synthesize_calls_streaming_complete(self) -> None:
        """synthesize() calls streaming_call and streaming_complete."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                self._mock_synthesize_callback(model)

                await model.synthesize(text="Hello")

                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    "Hello",
                )
                self.mock_synthesizer.streaming_complete.assert_called_once()

    async def test_synthesize_appends_extra_text(self) -> None:
        """synthesize(text=...) after push appends the extra text."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                self.mock_synthesizer.streaming_call.reset_mock()

                self._mock_synthesize_callback(model)
                await model.synthesize(text=" world")

                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    " world",
                )
                self.mock_synthesizer.streaming_complete.assert_called_once()

    async def test_synthesize_no_text_drain(self) -> None:
        """synthesize(None) after push calls streaming_complete without
        extra streaming_call."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model() as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hello")
                self.mock_synthesizer.streaming_call.reset_mock()

                self._mock_synthesize_callback(model)
                await model.synthesize()

                self.mock_synthesizer.streaming_call.assert_not_called()
                self.mock_synthesizer.streaming_complete.assert_called_once()

    async def test_synthesize_stream_returns_generator(self) -> None:
        """stream=True returns an async generator with is_last."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=True) as model:
                self._mock_synthesize_callback(model)

                async def mock_chunks() -> AsyncGenerator[TTSResponse, None]:
                    yield TTSResponse(content=None, is_last=True)

                model._callback.get_audio_chunks = mock_chunks

                gen = await model.synthesize(text="Hello")
                chunks = [c async for c in gen]

                self.assertTrue(len(chunks) >= 1)
                self.assertTrue(chunks[-1].is_last)

    async def test_synthesize_non_stream_returns_single(self) -> None:
        """stream=False returns a single TTSResponse."""
        mock_audio_data = base64.b64encode(b"PCMDATA").decode("ascii")

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=False) as model:
                self._mock_synthesize_callback(model)
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(
                        content=MagicMock(
                            source=MagicMock(
                                data=mock_audio_data,
                                media_type=_MEDIA_TYPE,
                            ),
                        ),
                    ),
                )

                res = await model.synthesize(text="Hello")

                self.assertIsInstance(res, TTSResponse)
                self.assertIsNotNone(res.content)

    async def test_synthesize_flushes_cold_start_buffer(self) -> None:
        """If cold start was never met during push, synthesize flushes the
        buffered text before calling streaming_complete."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(cold_start_length=100) as model:
                model._callback.get_audio_response = Mock(
                    return_value=TTSResponse(content=None),
                )
                await model.push("Hi")
                await model.push(" there")
                self.mock_synthesizer.streaming_call.assert_not_called()

                self._mock_synthesize_callback(model)
                await model.synthesize()

                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    "Hi there",
                )
                self.mock_synthesizer.streaming_complete.assert_called_once()

    async def test_synthesize_empty_text_short_circuits(self) -> None:
        """synthesize() with no accumulated text returns empty."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=True) as model:
                gen = await model.synthesize()
                chunks = [c async for c in gen]

                self.assertEqual(len(chunks), 1)
                self.assertIsNone(chunks[0].content)
                self.assertTrue(chunks[0].is_last)
                self.mock_synthesizer.streaming_complete.assert_not_called()

    async def test_synthesize_with_zero_retries_attempts_once(self) -> None:
        """Disabling retries still sends the first synthesis request."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(max_retries=0, stream=False) as model:
                self._mock_synthesize_callback(model)
                await model.synthesize(text="Hello")

                self.mock_synthesizer.streaming_call.assert_called_once_with(
                    "Hello",
                )
                self.mock_synthesizer.streaming_complete.assert_called_once()

    async def test_synthesize_no_audio_raises_after_retries(self) -> None:
        """RuntimeError after max_retries with no audio received."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(
                max_retries=0,
                retry_delay=0.0,
            ) as model:
                model._callback.finish_event = Mock()
                model._callback.finish_event.wait = Mock(return_value=True)
                model._callback.has_audio_data = Mock(return_value=False)

                with self.assertRaises(RuntimeError):
                    await model.synthesize(text="Hello")

    async def test_synthesize_timeout_raises(self) -> None:
        """RuntimeError when finish_event.wait times out."""
        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(
                max_retries=0,
                retry_delay=0.0,
            ) as model:
                model._callback.finish_event = Mock()
                model._callback.finish_event.wait = Mock(return_value=False)

                with self.assertRaises(RuntimeError) as ctx:
                    await model.synthesize(text="Hello")

                self.assertIn("timed out", str(ctx.exception))

    # -- several utterances inside one ``async with`` --

    async def test_each_utterance_gets_its_own_synthesizer(self) -> None:
        """A reply with several text blocks is several utterances inside one
        ``async with``. The SDK synthesizer cannot be started again once
        ``streaming_complete()`` has run, so every utterance after the first
        one needs a new synthesizer."""
        synthesizers: list[Mock] = []

        def make_synthesizer(callback: Any, **_: Any) -> Mock:
            synth = self._create_mock_synthesizer()
            synth.completed = False

            def check_usable() -> None:
                if synth.completed:
                    # The SDK raises its own ``InvalidTask`` here.
                    raise ValueError(
                        "speech synthesizer has not been started.",
                    )

            def streaming_call(_text: str) -> None:
                check_usable()
                callback.on_data(b"\x00\x00")

            def streaming_complete() -> None:
                check_usable()
                synth.completed = True
                callback.on_data(b"\x00\x00")
                callback.on_complete()

            synth.streaming_call.side_effect = streaming_call
            synth.streaming_complete.side_effect = streaming_complete
            synthesizers.append(synth)
            return synth

        self.mock_modules[
            "dashscope.audio.tts_v2"
        ].SpeechSynthesizer.side_effect = make_synthesizer

        with patch.dict("sys.modules", self.mock_modules):
            async with self._make_model(stream=False) as model:
                for first, second in (
                    ("First", " block"),
                    ("Second", " block"),
                ):
                    await model.push(first)
                    await model.push(second)
                    res = await model.synthesize()
                    self.assertIsNotNone(res.content)

                # An utterance may also arrive without any push.
                res = await model.synthesize("Third block")
                self.assertIsNotNone(res.content)

        self.assertEqual(
            [s.streaming_call.call_args_list for s in synthesizers],
            [
                [mock_call("First"), mock_call(" block")],
                [mock_call("Second"), mock_call(" block")],
                [mock_call("Third block")],
            ],
        )

    # -- callback --

    async def test_callback_on_complete_sets_finish_event(self) -> None:
        """on_complete() correctly sets finish_event and chunk_event."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            self.assertFalse(cb.finish_event.is_set())
            self.assertFalse(cb.chunk_event.is_set())

            cb.on_complete()

            self.assertTrue(cb.finish_event.is_set())
            self.assertTrue(cb.chunk_event.is_set())

    async def test_callback_on_data_accumulates(self) -> None:
        """on_data() accumulates PCM bytes and signals chunk_event."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"AAAA")
            cb.on_data(b"BBBB")

            self.assertEqual(bytes(cb._pcm_bytes), b"AAAABBBB")
            self.assertTrue(cb.chunk_event.is_set())

    async def test_callback_take_delta_incremental(self) -> None:
        """_take_delta() returns only new bytes since last call."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"AAAA")
            delta1 = cb._take_delta(header=False)
            self.assertEqual(delta1, b"AAAA")

            cb.on_data(b"BBBB")
            delta2 = cb._take_delta(header=False)
            self.assertEqual(delta2, b"BBBB")

            delta3 = cb._take_delta(header=False)
            self.assertIsNone(delta3)

    async def test_callback_take_delta_with_header(self) -> None:
        """_take_delta(header=True) prepends WAV header to first chunk."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"PCMPCM")
            delta = cb._take_delta(header=True)

            self.assertTrue(delta.startswith(b"RIFF"))
            self.assertIn(b"WAVE", delta[:12])
            self.assertTrue(delta.endswith(b"PCMPCM"))

    async def test_get_audio_chunks_prepends_header_without_prior_push(
        self,
    ) -> None:
        """get_audio_chunks() prepends a WAV header when push() has not
        yet consumed any bytes (_consumed == 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"ALLPCM")
            cb.on_complete()

            chunks = [c async for c in cb.get_audio_chunks()]
            raw_payloads = [
                base64.b64decode(c.content.source.data)
                for c in chunks
                if c.content is not None
            ]

            self.assertTrue(len(raw_payloads) > 0)
            self.assertTrue(raw_payloads[0].startswith(b"RIFF"))
            self.assertTrue(raw_payloads[0].endswith(b"ALLPCM"))

    async def test_get_audio_chunks_skips_header_after_partial_push(
        self,
    ) -> None:
        """get_audio_chunks() does NOT prepend a second WAV header when
        push() already consumed and sent the first chunk with a header
        (_consumed > 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            # Simulate push() consuming the first chunk (with WAV header)
            cb.on_data(b"FIRSTPCM")
            first_resp = cb.get_audio_response(block=False)
            self.assertIsNotNone(first_resp.content)
            self.assertGreater(cb._consumed, 0)

            # More data arrives and synthesis completes
            cb.on_data(b"MOREPCM")
            cb.on_complete()

            chunks = [c async for c in cb.get_audio_chunks()]
            raw_payloads = [
                base64.b64decode(c.content.source.data)
                for c in chunks
                if c.content is not None
            ]

            self.assertTrue(len(raw_payloads) > 0)
            # No second RIFF header should appear mid-stream
            self.assertFalse(raw_payloads[0].startswith(b"RIFF"))
            self.assertEqual(raw_payloads[0], b"MOREPCM")

    async def test_get_audio_response_includes_header_without_prior_push(
        self,
    ) -> None:
        """get_audio_response() prepends a WAV header when no data has been
        consumed yet (_consumed == 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"ALLPCM")
            cb.on_complete()

            resp = cb.get_audio_response(block=True)
            raw = base64.b64decode(resp.content.source.data)

            self.assertTrue(raw.startswith(b"RIFF"))
            self.assertTrue(raw.endswith(b"ALLPCM"))

    async def test_get_audio_response_skips_header_after_partial_push(
        self,
    ) -> None:
        """get_audio_response() does NOT prepend a second WAV header when
        push() already consumed and sent the first chunk with a header
        (_consumed > 0)."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"FIRSTPCM")
            first_resp = cb.get_audio_response(block=False)
            self.assertIsNotNone(first_resp.content)
            self.assertGreater(cb._consumed, 0)

            cb.on_data(b"MOREPCM")
            cb.on_complete()

            resp = cb.get_audio_response(block=True)
            raw = base64.b64decode(resp.content.source.data)

            self.assertFalse(raw.startswith(b"RIFF"))
            self.assertEqual(raw, b"MOREPCM")

    async def test_callback_errors_reach_audio_consumers(self) -> None:
        """Failure must not finalize empty or partial audio successfully."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            for audio in (b"", b"PCMPCM"):
                for consumer in ("stream", "blocking", "polling"):
                    with self.subTest(audio=audio, consumer=consumer):
                        cb = callback_cls()
                        cb.on_data(audio)
                        cb.on_error("synthesis failed")
                        cb.on_close()
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "^CosyVoice TTS error: synthesis failed$",
                        ):
                            if consumer == "stream":
                                _ = [c async for c in cb.get_audio_chunks()]
                            else:
                                cb.get_audio_response(
                                    block=consumer == "blocking",
                                )

    async def test_callback_new_utterance_clears_error(self) -> None:
        """Resetting or reopening must not carry a stale provider error."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            for reset_method in ("reset", "on_open"):
                with self.subTest(reset_method=reset_method):
                    cb = callback_cls()
                    cb.on_data(b"OLDPCM")
                    cb.on_error("old failure")
                    getattr(cb, reset_method)()
                    cb.on_data(b"NEWPCM")
                    cb.on_complete()
                    response = cb.get_audio_response(block=True)
                    self.assertEqual(
                        base64.b64decode(response.content.source.data)[44:],
                        b"NEWPCM",
                    )
                    self.assertTrue(response.is_last)

    async def test_callback_reset(self) -> None:
        """reset() clears all state."""
        with patch.dict("sys.modules", self.mock_modules):
            from agentscope.tts._dashscope._cosyvoice_utils import (
                _make_cosyvoice_callback_class,
            )

            callback_cls = _make_cosyvoice_callback_class()
            cb = callback_cls()

            cb.on_data(b"AAAA")
            cb.on_complete()
            cb.reset()

            self.assertFalse(cb.finish_event.is_set())
            self.assertFalse(cb.chunk_event.is_set())
            self.assertEqual(bytes(cb._pcm_bytes), b"")
            self.assertEqual(cb._consumed, 0)

    # -- reconnect --

    async def test_reconnect_recreates_synthesizer(self) -> None:
        """_reconnect() closes old synthesizer and creates a new one."""
        with patch.dict("sys.modules", self.mock_modules):
            model = self._make_model()
            await model.connect()
            old_callback = model._callback

            await model._reconnect()

            self.mock_synthesizer.close.assert_called_once()
            self.assertTrue(model._connected)
            self.assertIsNot(model._callback, old_callback)


class TestDashScopeVoiceEndpoints(IsolatedAsyncioTestCase):
    """Exercise the public clone-to-synthesis flow without network calls."""

    def setUp(self) -> None:
        """Mock provider I/O while keeping real model and callback code."""
        transport = patch("agentscope.tts._voice_utils.httpx.AsyncClient")
        client = transport.start()
        self.addCleanup(transport.stop)
        self.post = AsyncMock(
            return_value=httpx.Response(
                200,
                json={"output": {"voice_id": "cloned-voice"}},
            ),
        )
        client.return_value.__aenter__.return_value.post = self.post
        synth = patch(
            "dashscope.audio.tts_v2.SpeechSynthesizer",
            side_effect=self._make_synthesizer,
        )
        self.synth_factory = synth.start()
        self.addCleanup(synth.stop)
        for name, value in (
            ("api_key", "test"),
            ("base_websocket_api_url", "wss://global.invalid/inference"),
        ):
            setting = patch.object(dashscope, name, value)
            setting.start()
            self.addCleanup(setting.stop)

    @staticmethod
    def _make_synthesizer(**kwargs: Any) -> Mock:
        """Simulate audio completion for batch, streaming and realtime."""
        synth = Mock()
        callback = kwargs["callback"]
        if callback is None:
            synth.call.return_value = b"\x00\x00"
        else:

            def complete(**_kwargs: Any) -> None:
                """Produce PCM and signal a completed synthesis request."""
                callback.on_data(b"\x00\x00")
                callback.on_complete()

            synth.call.side_effect = complete
            synth.streaming_complete.side_effect = complete
        return synth

    async def _assert_clone_to_synthesis(
        self,
        base_url: str,
        clone_url: str,
        synthesis_url: str | None,
        *,
        name: str = "cosyvoice-v3-plus",
        stream: bool = False,
        realtime: bool = False,
    ) -> None:
        """Clone a voice and verify the synthesis request uses its endpoint."""
        self.post.reset_mock()
        self.synth_factory.reset_mock()
        credential = DashScopeCredential(api_key="test", base_url=base_url)
        client = DashScopeVoiceCloningClient(credential)
        voice = await client.create_voice(
            audio=b"sample" if name.startswith("qwen") else None,
            audio_url="https://example.com/sample.mp3"
            if name.startswith("cosyvoice")
            else None,
            parameters=client.Parameters(target_model=name),
        )
        model = DashScopeCosyVoiceTTSModel(
            credential=credential,
            model=name,
            parameters=DashScopeCosyVoiceTTSModel.Parameters(
                voice=voice,
                realtime=realtime,
            ),
            stream=stream,
        )
        async with model:
            result = await model.synthesize("Hello")
            chunks = [chunk async for chunk in result] if stream else [result]
        self.assertTrue(chunks[-1].is_last)
        self.assertIsNotNone(chunks[0].content)
        callback = self.synth_factory.call_args.kwargs["callback"]
        self.synth_factory.assert_called_once_with(
            model=name,
            voice="cloned-voice",
            format=AudioFormat.PCM_24000HZ_MONO_16BIT,
            callback=callback,
            **({"url": synthesis_url} if synthesis_url else {}),
        )
        self.post.assert_awaited_once()
        self.assertEqual(self.post.call_args.args, (clone_url,))
        self.assertEqual(
            dashscope.base_websocket_api_url,
            "wss://global.invalid/inference",
        )

    async def test_clone_and_synthesis_share_credential_endpoint(self) -> None:
        """Verify regional hosts and API suffixes without crossing modes."""
        origins = (
            (
                "https://dashscope.aliyuncs.com",
                "wss://dashscope.aliyuncs.com",
            ),
            (
                "https://dashscope-intl.aliyuncs.com",
                "wss://dashscope-intl.aliyuncs.com",
            ),
            (
                "https://workspace.ap-southeast-1.maas.aliyuncs.com",
                "wss://workspace.ap-southeast-1.maas.aliyuncs.com",
            ),
            (
                "https://proxy.example.test:8443/gateway/dashscope",
                "wss://proxy.example.test:8443/gateway/dashscope",
            ),
            (
                "http://localhost:8080/dashscope",
                "ws://localhost:8080/dashscope",
            ),
        )
        for http_origin, ws_origin in origins:
            for suffix in ("/", "/compatible-mode/v1/", "/api/v1/"):
                with self.subTest(origin=http_origin, suffix=suffix):
                    legacy_default = (
                        http_origin == "https://dashscope.aliyuncs.com"
                        and suffix == "/compatible-mode/v1/"
                    ) or (
                        http_origin.startswith(
                            ("https://proxy.", "http://localhost"),
                        )
                        and suffix == "/"
                    )
                    await self._assert_clone_to_synthesis(
                        http_origin + suffix,
                        http_origin
                        + "/api/v1/services/audio/tts/customization",
                        None
                        if legacy_default
                        else ws_origin + "/api-ws/v1/inference",
                    )

    async def test_all_synthesis_modes_use_cloned_voice_endpoint(self) -> None:
        """Both model families honor the endpoint in all synthesis modes."""
        for name in ("cosyvoice-v3-plus", "qwen-audio-3.1-tts-flash"):
            for stream, realtime in (
                (False, False),
                (True, False),
                (False, True),
                (True, True),
            ):
                with self.subTest(name=name, stream=stream, realtime=realtime):
                    await self._assert_clone_to_synthesis(
                        "https://dashscope-intl.aliyuncs.com"
                        "/compatible-mode/v1",
                        "https://dashscope-intl.aliyuncs.com/api/v1/services/"
                        "audio/tts/customization",
                        "wss://dashscope-intl.aliyuncs.com"
                        "/api-ws/v1/inference",
                        name=name,
                        stream=stream,
                        realtime=realtime,
                    )

    async def test_interleaved_reconnect_keeps_instance_endpoint(self) -> None:
        """Connecting another credential cannot redirect a reconnect."""
        models = [
            DashScopeCosyVoiceTTSModel(
                credential=DashScopeCredential(
                    api_key="test",
                    base_url=base_url,
                ),
                parameters=DashScopeCosyVoiceTTSModel.Parameters(
                    realtime=True,
                ),
            )
            for base_url in (
                "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
                "https://dashscope.aliyuncs.com/api/v1",
            )
        ]
        try:
            await models[0].connect()
            await models[1].connect()
            await models[0]._reconnect()
            self.assertEqual(
                [
                    call.kwargs.get("url")
                    for call in self.synth_factory.call_args_list
                ],
                [
                    "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference",
                    "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
                    "wss://dashscope-intl.aliyuncs.com/api-ws/v1/inference",
                ],
            )
            self.assertEqual(
                dashscope.base_websocket_api_url,
                "wss://global.invalid/inference",
            )
        finally:
            for model in models:
                await model.close()

    async def test_query_parameters_are_preserved_on_both_endpoints(
        self,
    ) -> None:
        """Proxy routing parameters survive API path and scheme conversion."""
        await self._assert_clone_to_synthesis(
            "https://proxy.example.test/tts/compatible-mode/v1/"
            "?tenant=demo#ignored",
            "https://proxy.example.test/tts/api/v1/services/audio/tts/"
            "customization?tenant=demo",
            "wss://proxy.example.test/tts/api-ws/v1/inference?tenant=demo",
        )

    async def test_explicit_gateway_websocket_overrides_inference(
        self,
    ) -> None:
        """An arbitrary gateway route can explicitly choose its WS service."""
        credential = DashScopeCredential(
            api_key="test",
            base_url="https://gateway.test/custom/http",
            websocket_url="wss://speech.gateway.test/custom/socket?tenant=1",
        )
        model = DashScopeCosyVoiceTTSModel(credential, stream=False)
        async with model:
            await model.synthesize("Hello")
        self.assertEqual(
            self.synth_factory.call_args.kwargs["url"],
            credential.websocket_url,
        )

    async def test_default_and_arbitrary_gateway_preserve_sdk_settings(
        self,
    ) -> None:
        """Existing global WebSocket overrides remain effective by default."""
        for base in (
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "https://gateway.test/custom/http",
        ):
            with self.subTest(base=base):
                credential = DashScopeCredential(api_key="test", base_url=base)
                model = DashScopeCosyVoiceTTSModel(credential, stream=False)
                async with model:
                    await model.synthesize("Hello")
                self.assertNotIn("url", self.synth_factory.call_args.kwargs)
                self.assertEqual(
                    dashscope.base_websocket_api_url,
                    "wss://global.invalid/inference",
                )
