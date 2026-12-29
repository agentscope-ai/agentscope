# -*- coding: utf-8 -*-
"""DashScope batch and realtime ASR model tests."""

import asyncio
import gc
import json
import weakref
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import AsyncMock, call as expected_call, patch

from dashscope.version import __version__ as sdk_version
from packaging.version import Version
from pydantic import SecretStr
from requests.exceptions import ReadTimeout
from websockets.asyncio.server import ServerConnection, serve

from agentscope.asr import (
    ASRResponse,
    DashScopeASRModel,
    DashScopeRealtimeASRModel,
)
from agentscope.credential import CredentialFactory, DashScopeCredential
from agentscope.message import TextBlock
from agentscope.types import JSONSerializableObject


class DashScopeASRModelTest(IsolatedAsyncioTestCase):
    """Verify DashScope request mapping and response parsing."""

    sdk_root = "https://sdk.example/api/v1"

    def setUp(self) -> None:
        """Isolate batch requests from local DashScope settings."""
        self.enterContext(patch("dashscope.base_http_api_url", self.sdk_root))

    async def test_transcribes_browser_audio(self) -> None:
        """Encode the recording and call the non-streaming native API."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
            parameters=DashScopeASRModel.Parameters(
                language_hints=["zh", "en"],
                keep_dialect=True,
                sample_rate=48000,
            ),
        )
        response = SimpleNamespace(
            status_code=200,
            output={"text": "你好，AgentScope。"},
        )

        with patch(
            "dashscope.MultiModalConversation.call",
            return_value=response,
        ) as call:
            result = await model.transcribe(
                audio=b"browser audio",
                filename="recording.webm",
            )

        self.assertEqual(result.content.text, "你好，AgentScope。")
        self.assertIsNone(result.metadata)
        call.assert_called_once_with(
            api_key="test-key",
            base_address=self.sdk_root,
            model="qwen-audio-3.1-asr-flash",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": (
                                    "data:audio/webm;base64,"
                                    "YnJvd3NlciBhdWRpbw=="
                                ),
                            },
                        },
                    ],
                },
            ],
            stream=False,
            language_hints=["zh", "en"],
            keep_dialect=True,
            speaker_diarization_enabled=False,
            sample_rate=48000,
            format="webm",
        )

    async def test_batch_request_endpoints(self) -> None:
        """Check the final URL built by the SDK before any network I/O."""
        root = "https://asr.example"
        path = "/services/aigc/multimodal-generation/generation"
        default = DashScopeCredential(api_key="test-key")
        restored = CredentialFactory.from_dict(default.model_dump())
        assert isinstance(restored, DashScopeCredential)
        for url, expected in (
            (None, self.sdk_root),
            (default.base_url, "https://dashscope.aliyuncs.com/api/v1"),
            (root, root + "/api/v1"),
            (root + "/gw/", root + "/gw/api/v1"),
            (root + "/gw/api/v1/", root + "/gw/api/v1"),
            (root + "/gw/compatible-mode/v1", root + "/gw/api/v1"),
        ):
            with (
                self.subTest(url=url),
                patch("requests.Session.send", side_effect=OSError) as send,
            ):
                credential = (
                    restored
                    if url is None
                    else DashScopeCredential(api_key="test-key", base_url=url)
                )
                with self.assertRaises(OSError):
                    await DashScopeASRModel(credential).transcribe(b"audio")
                send.assert_called_once()
                self.assertEqual(send.call_args.args[0].url, expected + path)

    async def test_batch_endpoint_query(self) -> None:
        """Append the service path before the selected endpoint's query."""
        sdk = self.sdk_root + "?tenant=sdk/"
        gateway = "https://asr.example/gw"
        override = "https://once.example/api/v1"
        implicit = DashScopeASRModel(DashScopeCredential(api_key="k"))
        explicit = DashScopeASRModel(
            DashScopeCredential(
                api_key="k",
                base_url=gateway + "?tag=a&tag=b&empty=#ignored",
            ),
        )
        for model, address, root, query in (
            (implicit, None, self.sdk_root, "tenant=sdk%2F"),
            (explicit, None, gateway + "/api/v1", "tag=a&tag=b&empty="),
            (explicit, override + "?once=1#ignored", override, "once=1"),
        ):
            with (
                self.subTest(root=root),
                patch("dashscope.base_http_api_url", sdk),
                patch("requests.Session.send", side_effect=OSError) as send,
            ):
                options = {
                    "base_address": address,
                    "extra_url_parameters": {"lang": "en"},
                }
                if Version(sdk_version) < Version("1.20.13"):
                    with self.assertRaisesRegex(ValueError, "1.20.13"):
                        await model.transcribe(b"audio", **options)
                    send.assert_not_called()
                    continue
                with self.assertRaises(OSError):
                    await model.transcribe(b"audio", **options)
                send.assert_called_once()
                self.assertEqual(
                    send.call_args.args[0].url,
                    f"{root}/services/aigc/multimodal-generation/generation"
                    f"?{query}&lang=en",
                )

    async def test_batch_query_sdk_version(self) -> None:
        """Require the final 1.20.13 release for endpoint queries."""
        model = DashScopeASRModel(
            DashScopeCredential(api_key="k", base_url="https://gw.test?a=1"),
        )
        with patch("dashscope.MultiModalConversation.call") as call:
            for version in ("1.19.9", "1.20.12", "1.20.13rc1", "1.20.13.dev1"):
                with (
                    self.subTest(version=version),
                    patch("dashscope.version.__version__", version),
                    self.assertRaisesRegex(ValueError, "1.20.13"),
                ):
                    await model.transcribe(b"audio")
            call.assert_not_called()

    async def test_base_address_override_is_local_to_one_call(self) -> None:
        """An explicit call wins and None falls back to the credential."""
        model = DashScopeASRModel(
            DashScopeCredential(api_key="k", base_url="https://asr.example"),
        )
        override = "https://once.example/api/v1"
        default = "https://asr.example/api/v1"
        assigned = "https://gw.example/custom-root"
        response = SimpleNamespace(status_code=200, output={"text": "ok"})
        with patch(
            "dashscope.MultiModalConversation.call",
            return_value=response,
        ) as call:
            await model.transcribe(b"audio", base_address=override)
            await model.transcribe(b"audio", base_address=None)
            await model.transcribe(b"audio")
            model.base_address = assigned
            await model.transcribe(b"audio", base_address="")
            await model.transcribe(b"audio", base_address=None)
            await model.transcribe(b"audio")
        self.assertEqual(
            [item.kwargs["base_address"] for item in call.call_args_list],
            [override, default, default, "", assigned, assigned],
        )

    async def test_batch_credential_snapshot(self) -> None:
        """Changing a shared credential must not redirect an existing key."""
        credential = DashScopeCredential(api_key="old-key")
        implicit = DashScopeASRModel(credential)
        credential.base_url = "https://old.example"
        explicit = DashScopeASRModel(credential)
        credential.base_url = "https://new.example"
        credential.api_key = SecretStr("new-key")
        sdk = "https://changed.example/api/v1"
        with (
            patch("dashscope.base_http_api_url", sdk),
            patch("dashscope.MultiModalConversation.call") as call,
        ):
            call.return_value = SimpleNamespace(
                status_code=200,
                output={"text": "ok"},
            )
            await implicit.transcribe(b"audio")
            await explicit.transcribe(b"audio")
        self.assertEqual(
            [
                (item.kwargs["api_key"], item.kwargs["base_address"])
                for item in call.call_args_list
            ],
            [("old-key", sdk), ("old-key", "https://old.example/api/v1")],
        )

    def test_rejects_relative_base_url(self) -> None:
        """Reject a relative endpoint before sending audio."""
        with self.assertRaisesRegex(ValueError, "absolute HTTP"):
            DashScopeASRModel(
                DashScopeCredential(api_key="k", base_url="/gateway"),
            )

    async def test_preserves_provider_metadata(self) -> None:
        """Keep provider request IDs and usage independently when present."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        usage = {"seconds": 0, "input_tokens": 12}
        cases: tuple[dict[str, JSONSerializableObject], ...] = (
            {"request_id": "dashscope-request", "usage": usage},
            {"request_id": "dashscope-request"},
            {"usage": usage},
        )
        for metadata in cases:
            with self.subTest(metadata=metadata):
                response = SimpleNamespace(
                    status_code=200,
                    output={"text": "hello"},
                    **metadata,
                )
                with patch(
                    "dashscope.MultiModalConversation.call",
                    return_value=response,
                ):
                    result = await model.transcribe(audio=b"audio")

                assert result.content is not None
                self.assertEqual(
                    result,
                    ASRResponse(
                        content=TextBlock(
                            text="hello",
                            id=result.content.id,
                            created_at=result.content.created_at,
                        ),
                        id=result.id,
                        created_at=result.created_at,
                        metadata=metadata,
                    ),
                )
                self.assertNotEqual(result.id, metadata.get("request_id"))

    async def test_rejects_invalid_audio(self) -> None:
        """Validate content and filename before contacting DashScope."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )

        with self.assertRaisesRegex(ValueError, "audio must not be empty"):
            await model.transcribe(audio=b"", filename="recording.wav")
        with self.assertRaisesRegex(
            ValueError,
            r"^Unsupported audio file format: \.txt$",
        ):
            await model.transcribe(audio=b"audio", filename="recording.txt")

    async def test_raw_pcm_requires_wav_header(self) -> None:
        """Explain how to wrap raw PCM before calling DashScope."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        with patch("dashscope.MultiModalConversation.call") as call:
            for filename in ("audio.pcm", "recording.PCM"):
                with self.subTest(filename=filename):
                    with self.assertRaisesRegex(
                        ValueError,
                        r"Unsupported audio file format: \.pcm.*WAV header"
                        r".*sample rate.*channel count.*sample width",
                    ):
                        await model.transcribe(
                            audio=bytes(320),
                            filename=filename,
                        )
            call.assert_not_called()

    async def test_omits_parameters_unsupported_by_qwen_audio_3_0(
        self,
    ) -> None:
        """Do not send the user-facing 3.1 switches to the 3.0 model."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
            model="qwen-audio-3.0-asr-flash",
            parameters=DashScopeASRModel.Parameters(
                keep_dialect=True,
                speaker_diarization_enabled=True,
            ),
        )
        response = SimpleNamespace(status_code=200, output={"text": "text"})

        with patch(
            "dashscope.MultiModalConversation.call",
            return_value=response,
        ) as call:
            await model.transcribe(audio=b"audio", filename="audio.wav")

        call.assert_called_once_with(
            api_key="test-key",
            base_address=self.sdk_root,
            model="qwen-audio-3.0-asr-flash",
            messages=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": "data:audio/wav;base64,YXVkaW8=",
                            },
                        },
                    ],
                },
            ],
            stream=False,
            format="wav",
        )

    async def test_model_override_is_local_to_one_call(self) -> None:
        """Use the effective model for dispatch and parameter filtering."""
        models = (
            "qwen-audio-3.0-asr-flash",
            "qwen-audio-3.1-asr-flash",
        )
        common_request = {
            "api_key": "test-key",
            "base_address": self.sdk_root,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": "data:audio/wav;base64,YXVkaW8=",
                            },
                        },
                    ],
                },
            ],
            "stream": False,
            "format": "wav",
        }
        model_options: dict[str, dict[str, str | bool]] = {
            models[0]: {"model": models[0]},
            models[1]: {
                "model": models[1],
                "keep_dialect": True,
                "speaker_diarization_enabled": True,
            },
        }
        for default_model, override in (models, models[::-1]):
            with self.subTest(default=default_model, override=override):
                model = DashScopeASRModel(
                    credential=DashScopeCredential(api_key="test-key"),
                    model=default_model,
                    parameters=DashScopeASRModel.Parameters(
                        keep_dialect=True,
                        speaker_diarization_enabled=True,
                    ),
                )
                response = SimpleNamespace(
                    status_code=200,
                    output={"text": "recognized"},
                )
                with patch(
                    "dashscope.MultiModalConversation.call",
                    return_value=response,
                ) as mock_call:
                    result = await model.transcribe(
                        b"audio",
                        model=override,
                        language_hints=["en"],
                    )
                    await model.transcribe(b"audio")

                self.assertEqual(result.content.text, "recognized")
                self.assertEqual(
                    {
                        "model": model.model,
                        "parameters": model.parameters.model_dump(),
                    },
                    {
                        "model": default_model,
                        "parameters": {
                            "language_hints": None,
                            "keep_dialect": True,
                            "speaker_diarization_enabled": True,
                            "vocabulary": None,
                            "sample_rate": None,
                        },
                    },
                )
                self.assertEqual(
                    mock_call.call_args_list,
                    [
                        expected_call(
                            **common_request,
                            **model_options[override],
                            language_hints=["en"],
                        ),
                        expected_call(
                            **common_request,
                            **model_options[default_model],
                        ),
                    ],
                )

    async def test_preserves_transport_errors(self) -> None:
        """Direct callers can still handle the original transport error."""
        model = DashScopeASRModel(DashScopeCredential(api_key="test-key"))
        error = ReadTimeout("timeout")
        with patch(
            "dashscope.MultiModalConversation.call",
            side_effect=error,
        ):
            with self.assertRaises(ReadTimeout) as raised:
                await model.transcribe(b"audio")
        self.assertIs(raised.exception, error)

    async def test_surfaces_provider_error(self) -> None:
        """Raise a useful error when the provider rejects the request."""
        model = DashScopeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        response = SimpleNamespace(
            status_code=400,
            output=None,
            message="bad request",
        )

        with patch(
            "dashscope.MultiModalConversation.call",
            return_value=response,
        ):
            with self.assertRaisesRegex(RuntimeError, "DashScope ASR API"):
                await model.transcribe(audio=b"audio", filename="audio.wav")


class DashScopeASRModelCardTest(TestCase):
    """Verify credential discovery for supported ASR models."""

    def test_lists_latest_model(self) -> None:
        """Expose Qwen Audio 3.0, 3.1, and streaming models."""
        cards = DashScopeCredential.list_asr_models()

        self.assertEqual(
            [card.model_dump(exclude={"parameter_schema"}) for card in cards],
            [
                {
                    "type": "asr_model",
                    "name": "qwen-audio-3.0-asr-flash",
                    "label": "Qwen Audio 3.0 ASR Flash",
                    "input_types": [
                        "audio/aac",
                        "audio/flac",
                        "audio/mpeg",
                        "audio/mp4",
                        "audio/ogg",
                        "audio/opus",
                        "audio/wav",
                        "audio/webm",
                    ],
                    "output_types": ["text/plain"],
                    "realtime": False,
                    "parameters_overrides": {
                        "language_hints": {"hidden": True},
                        "keep_dialect": {"hidden": True},
                        "speaker_diarization_enabled": {"hidden": True},
                        "vocabulary": {"hidden": True},
                        "sample_rate": {"hidden": True},
                    },
                },
                {
                    "type": "asr_model",
                    "name": "qwen-audio-3.1-asr-flash",
                    "label": "Qwen Audio 3.1 ASR Flash",
                    "input_types": [
                        "audio/aac",
                        "audio/flac",
                        "audio/mpeg",
                        "audio/mp4",
                        "audio/ogg",
                        "audio/opus",
                        "audio/wav",
                        "audio/webm",
                    ],
                    "output_types": ["text/plain"],
                    "realtime": False,
                    "parameters_overrides": {
                        "language_hints": {"hidden": True},
                        "vocabulary": {"hidden": True},
                        "sample_rate": {"hidden": True},
                    },
                },
                {
                    "type": "asr_model",
                    "name": "qwen-audio-3.1-asr-flash-streaming",
                    "label": "Qwen Audio 3.1 ASR Flash Streaming",
                    "input_types": ["audio/pcm"],
                    "output_types": ["text/plain"],
                    "realtime": True,
                    "parameters_overrides": {
                        "sample_rate": {"hidden": True},
                        "language_hints": {"hidden": True},
                        "vad_model": {"hidden": True},
                        "vocabulary_id": {"hidden": True},
                        "vocabulary": {"hidden": True},
                    },
                },
            ],
        )
        self.assertEqual(
            [list(card.parameter_schema["properties"]) for card in cards[:2]],
            [[], ["keep_dialect", "speaker_diarization_enabled"]],
        )
        self.assertEqual(
            list(cards[2].parameter_schema["properties"]),
            [
                "keep_dialect",
                "semantic_punctuation_enabled",
            ],
        )


class _FakeDashScopeWebSocket:
    """Queue-backed provider socket for realtime protocol tests."""

    def __init__(self, fail_start: bool = False) -> None:
        self.fail_start = fail_start
        self.sent: list[str | bytes] = []
        self.events: asyncio.Queue[str | None] = asyncio.Queue()
        self.close = AsyncMock(side_effect=self._close)

    def __aiter__(self) -> "_FakeDashScopeWebSocket":
        return self

    async def __anext__(self) -> str:
        event = await self.events.get()
        if event is None:
            raise StopAsyncIteration
        return event

    async def send(self, value: str | bytes) -> None:
        """Record outgoing frames and enqueue matching provider events."""
        self.sent.append(value)
        if isinstance(value, bytes):
            await self._put_event(
                "result-generated",
                {
                    "output": {
                        "sentence": {
                            "text": " Hel",
                            "sentence_end": False,
                        },
                    },
                },
            )
        else:
            action = json.loads(value)["header"]["action"]
            if action == "run-task":
                if self.fail_start:
                    await self._put_event(
                        "task-failed",
                        header={
                            "error_code": "InvalidParameter",
                            "error_message": "bad input",
                        },
                    )
                else:
                    await self._put_event("task-started")
            elif action == "finish-task":
                await self._put_event(
                    "result-generated",
                    {
                        "output": {
                            "sentence": {
                                "text": " world!\t",
                                "sentence_end": True,
                            },
                        },
                    },
                )
                await self._put_event("task-finished")
        await asyncio.sleep(0)

    async def _put_event(
        self,
        event: str,
        payload: dict | None = None,
        header: dict | None = None,
    ) -> None:
        await self.events.put(
            json.dumps(
                {
                    "header": {"event": event, **(header or {})},
                    "payload": payload or {},
                },
            ),
        )

    async def _close(self) -> None:
        await self.events.put(None)


class DashScopeRealtimeASRModelTest(IsolatedAsyncioTestCase):
    """Verify the native streaming protocol and failure mapping."""

    async def test_connect_sends_headers_with_real_client(self) -> None:
        """Exercise the installed client API against a local WebSocket."""
        received = {}

        async def handle_connection(websocket: ServerConnection) -> None:
            """Accept the recognition task and record handshake headers."""
            request = websocket.request
            event = json.loads(await websocket.recv())
            received.update(
                {
                    "path": request.path,
                    "authorization": request.headers["Authorization"],
                    "inspection": request.headers[
                        "X-DashScope-DataInspection"
                    ],
                    "action": event["header"]["action"],
                },
            )
            await websocket.send(
                json.dumps({"header": {"event": "task-started"}}),
            )
            await websocket.wait_closed()

        async with serve(handle_connection, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            model = DashScopeRealtimeASRModel(
                credential=DashScopeCredential(
                    api_key="test-key",
                    base_url=f"http://127.0.0.1:{port}",
                ),
            )
            async with asyncio.timeout(5):
                async with model:
                    self.assertEqual(
                        received,
                        {
                            "path": "/api-ws/v1/inference",
                            "authorization": "Bearer test-key",
                            "inspection": "disable",
                            "action": "run-task",
                        },
                    )

    async def test_only_latest_partial_is_retained(self) -> None:
        """A burst retains one cumulative partial before the next read."""
        # pylint: disable=protected-access
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        responses: list[weakref.ReferenceType[ASRResponse]] = []

        def record_response(
            *,
            content: TextBlock | None,
            is_last: bool,
        ) -> ASRResponse:
            """Record a reference without retaining the response."""
            response = ASRResponse(content=content, is_last=is_last)
            responses.append(weakref.ref(response))
            return response

        with patch(
            "agentscope.asr._dashscope._realtime_model.ASRResponse",
            side_effect=record_response,
        ):
            for text, sentence_end in [
                ("First. ", True),
                ("Par", False),
                ("Partial", False),
            ]:
                model._handle_result(
                    {
                        "payload": {
                            "output": {
                                "sentence": {
                                    "text": text,
                                    "sentence_end": sentence_end,
                                },
                            },
                        },
                    },
                )

            gc.collect()
            self.assertEqual(
                [result() is not None for result in responses],
                [False, False, True],
            )
            response = model._drain_latest_response()
            self.assertIs(response, responses[-1]())
            self.assertIsNotNone(response.content)
            self.assertEqual(response.content.text, "First. Partial")
            self.assertIsNone(model._drain_latest_response().content)

    async def test_partial_text_is_assembled_only_when_read(self) -> None:
        """Join only the consumed snapshot and retain empty-update behavior."""
        # pylint: disable=protected-access
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )

        def feed(text: str, *, sentence_end: bool = False) -> None:
            model._handle_result(
                {
                    "payload": {
                        "output": {
                            "sentence": {
                                "text": text,
                                "sentence_end": sentence_end,
                            },
                        },
                    },
                },
            )

        with patch.object(
            model,
            "_complete_text",
            wraps=model._complete_text,
        ) as assemble:
            feed("Uncommitted")
            feed("")
            assemble.assert_not_called()
            self.assertEqual(
                model._drain_latest_response().content.text,
                "Uncommitted",
            )

            assemble.reset_mock()
            feed("First. ", sentence_end=True)
            feed("old")
            feed("new")
            assemble.assert_not_called()
            self.assertEqual(
                model._drain_latest_response().content.text,
                "First. new",
            )
            self.assertEqual(assemble.call_count, 1)

            feed("")
            self.assertEqual(
                model._drain_latest_response().content.text,
                "First. ",
            )

    async def test_finished_sentences_are_marked_by_end_time(self) -> None:
        """Recognition marks a finished sentence with ``end_time``."""
        # pylint: disable=protected-access
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )

        for text, end_time in (("Hello. ", 1000), ("How are you?", 2000)):
            model._handle_result(
                {
                    "payload": {
                        "output": {
                            "sentence": {
                                "text": text,
                                "begin_time": end_time - 1000,
                                "end_time": end_time,
                            },
                        },
                    },
                },
            )

        self.assertEqual(model._complete_text(), "Hello. How are you?")

    async def test_heartbeat_does_not_enter_the_transcript(self) -> None:
        """A heartbeat sentence is not part of what the user said."""
        # pylint: disable=protected-access
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        model._handle_result(
            {
                "payload": {
                    "output": {"sentence": {"text": "Hi.", "end_time": 1000}},
                },
            },
        )
        model._handle_result(
            {
                "payload": {
                    "output": {
                        "sentence": {"text": " heartbeat ", "heartbeat": True},
                    },
                },
            },
        )

        self.assertEqual(model._complete_text(), "Hi.")

    async def test_streams_pcm_and_returns_partial_and_final_text(
        self,
    ) -> None:
        """Map the complete realtime task lifecycle to ASR responses."""
        # pylint: disable=protected-access
        socket = _FakeDashScopeWebSocket()
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
            parameters=DashScopeRealtimeASRModel.Parameters(
                sample_rate=48000,
                language_hints=["en"],
            ),
        )

        with patch(
            "websockets.asyncio.client.connect",
            new=AsyncMock(return_value=socket),
        ) as connect:
            async with model:
                partial = await model.push(b"pcm")
                responses = [partial]
                for text, sentence_end in [
                    (" Hello ", False),
                    (" Hello.\n", True),
                    (" wor", False),
                    (" world ", False),
                ]:
                    await socket._put_event(
                        "result-generated",
                        {
                            "output": {
                                "sentence": {
                                    "text": text,
                                    "sentence_end": sentence_end,
                                },
                            },
                        },
                    )
                    await asyncio.sleep(0)
                    responses.append(model._drain_latest_response())
                final = await model.transcribe()
                responses.append(final)

        connect.assert_awaited_once_with(
            "wss://dashscope.aliyuncs.com/api-ws/v1/inference",
            additional_headers={
                "Authorization": "Bearer test-key",
                "X-DashScope-DataInspection": "disable",
            },
        )
        run_task = json.loads(socket.sent[0])
        self.assertEqual(
            run_task["payload"],
            {
                "task_group": "audio",
                "task": "asr",
                "function": "recognition",
                "model": "qwen-audio-3.1-asr-flash-streaming",
                "parameters": {
                    "sample_rate": 48000,
                    "language_hints": ["en"],
                    "keep_dialect": False,
                    "vad_model": "far_field_meeting_16k",
                    "semantic_punctuation_enabled": True,
                    "format": "pcm",
                },
                "input": {},
            },
        )
        self.assertEqual(socket.sent[1], b"pcm")
        self.assertEqual(
            [
                (response.content.text, response.is_last)
                for response in responses
            ],
            [
                (" Hel", False),
                (" Hello ", False),
                (" Hello.\n", False),
                (" Hello.\n wor", False),
                (" Hello.\n world ", False),
                (" Hello.\n world!\t", True),
            ],
        )
        self.assertEqual(
            json.loads(socket.sent[2])["header"]["action"],
            "finish-task",
        )
        socket.close.assert_awaited_once()

    async def test_surfaces_task_start_failure(self) -> None:
        """Raise the provider's task-failed detail during connection."""
        socket = _FakeDashScopeWebSocket(fail_start=True)
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )

        with patch(
            "websockets.asyncio.client.connect",
            new=AsyncMock(return_value=socket),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "InvalidParameter.*bad input",
            ):
                await model.connect()

        socket.close.assert_awaited_once()

    async def test_cleans_up_when_initial_send_fails(self) -> None:
        """Failed context entry releases resources and preserves the error."""
        # pylint: disable=protected-access
        # Each callback completes before the next subtest starts.
        # pylint: disable=cell-var-from-loop
        for error in (OSError("send failed"), TimeoutError("send timed out")):
            with self.subTest(error=type(error).__name__):
                socket = _FakeDashScopeWebSocket()
                model = DashScopeRealtimeASRModel(
                    credential=DashScopeCredential(api_key="test-key"),
                )
                reader = None

                async def fail_send(_: str) -> None:
                    """Capture the background task before failing the send."""
                    nonlocal reader
                    reader = model._reader
                    raise error

                self.addAsyncCleanup(model.close)
                with (
                    patch(
                        "websockets.asyncio.client.connect",
                        new=AsyncMock(return_value=socket),
                    ),
                    patch.object(socket, "send", side_effect=fail_send),
                ):
                    with self.assertRaises(type(error)) as raised:
                        async with model:
                            self.fail("Context entry must fail")

                self.assertIs(raised.exception, error)
                self.assertEqual(
                    {
                        "websocket": model._websocket,
                        "reader": model._reader,
                        "reader_done": reader.done(),
                        "close_calls": socket.close.await_count,
                    },
                    {
                        "websocket": None,
                        "reader": None,
                        "reader_done": True,
                        "close_calls": 1,
                    },
                )

    async def test_cleans_up_when_initialization_is_cancelled(self) -> None:
        """Cancellation during sending or startup still releases resources."""
        # pylint: disable=protected-access
        # Each callback completes before the next subtest starts.
        # pylint: disable=cell-var-from-loop
        for phase in ("send", "startup"):
            with self.subTest(phase=phase):
                socket = _FakeDashScopeWebSocket()
                model = DashScopeRealtimeASRModel(
                    credential=DashScopeCredential(api_key="test-key"),
                )
                reached = asyncio.Event()
                pending = asyncio.Event()

                async def send_without_response(_: str) -> None:
                    """Keep the provider silent until initialization ends."""
                    if phase == "send":
                        reached.set()
                        await pending.wait()

                async def wait_for_startup() -> None:
                    """Signal that connection setup is waiting for startup."""
                    reached.set()
                    await pending.wait()

                self.addAsyncCleanup(model.close)
                with (
                    patch(
                        "websockets.asyncio.client.connect",
                        new=AsyncMock(return_value=socket),
                    ),
                    patch.object(
                        socket,
                        "send",
                        side_effect=send_without_response,
                    ),
                    patch.object(
                        model._started,
                        "wait",
                        side_effect=wait_for_startup,
                    ),
                ):
                    entering = asyncio.create_task(model.connect())
                    try:
                        await asyncio.wait_for(reached.wait(), timeout=5)
                        reader = model._reader
                        entering.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await entering
                    finally:
                        entering.cancel()
                        await asyncio.gather(entering, return_exceptions=True)

                self.assertEqual(
                    {
                        "websocket": model._websocket,
                        "reader": model._reader,
                        "reader_done": reader.done(),
                        "close_calls": socket.close.await_count,
                        "cancelled": entering.cancelled(),
                    },
                    {
                        "websocket": None,
                        "reader": None,
                        "reader_done": True,
                        "close_calls": 1,
                        "cancelled": True,
                    },
                )

    async def test_cleans_up_when_startup_times_out(self) -> None:
        """Keep the startup timeout message while closing the connection."""
        socket = _FakeDashScopeWebSocket()
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )
        self.addAsyncCleanup(model.close)
        with (
            patch(
                "websockets.asyncio.client.connect",
                new=AsyncMock(return_value=socket),
            ),
            patch.object(socket, "send", new=AsyncMock()),
            patch(
                "agentscope.asr._dashscope._realtime_model."
                "_CONNECT_TIMEOUT_SECONDS",
                0,
            ),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                "Timed out waiting for DashScope ASR task startup",
            ):
                await model.connect()

        socket.close.assert_awaited_once()

    async def test_push_after_close_reports_not_connected(self) -> None:
        """Prefer the local connection state after an intentional close."""
        socket = _FakeDashScopeWebSocket()
        model = DashScopeRealtimeASRModel(
            credential=DashScopeCredential(api_key="test-key"),
        )

        with patch(
            "websockets.asyncio.client.connect",
            new=AsyncMock(return_value=socket),
        ):
            await model.connect()
            await model.close()

        with self.assertRaisesRegex(RuntimeError, "not connected"):
            await model.push(b"pcm")

    def test_preserves_sentence_text(self) -> None:
        """Keep whitespace and punctuation without inserting separators."""
        # pylint: disable=protected-access
        cases = [
            (["Hello", "world"], "Helloworld"),
            (["Hello.", "World."], "Hello.World."),
            ([" Hello. ", " World. \n"], " Hello.  World. \n"),
            (["Really?", "Yes."], "Really?Yes."),
            (["Hello", "\t \n", "world"], "Hello\t \nworld"),
        ]
        for sentences, expected in cases:
            with self.subTest(sentences=sentences):
                model = DashScopeRealtimeASRModel(
                    credential=DashScopeCredential(api_key="test-key"),
                )
                for text in sentences:
                    model._handle_result(
                        {
                            "payload": {
                                "output": {
                                    "sentence": {
                                        "text": text,
                                        "sentence_end": True,
                                    },
                                },
                            },
                        },
                    )
                response = model._drain_latest_response()
                self.assertEqual(
                    {
                        "text": model._complete_text(),
                        "response_text": response.content.text,
                        "is_last": response.is_last,
                        "sentences": model._committed_sentences,
                        "current": model._current_sentence,
                    },
                    {
                        "text": expected,
                        "response_text": expected,
                        "is_last": False,
                        "sentences": sentences,
                        "current": "",
                    },
                )
