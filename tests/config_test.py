# -*- coding: utf-8 -*-
"""Unittests for the config module."""
import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from contextvars import Context
from typing import Any
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import Mock, call, patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import agentscope
from agentscope import _config
from agentscope.agent import AgentBase, UserAgent
from agentscope.message import Msg


result = {}


async def async_task(field: str) -> str:
    """A sample async task to demonstrate context variable usage."""
    prefix = "async_task"
    agentscope.init(
        run_id=f"{prefix}_run_id",
        project=f"{prefix}_project",
        name=f"{prefix}_name",
    )
    if field == "run_id":
        return _config.run_id
    elif field == "project":
        return _config.project
    elif field == "name":
        return _config.name
    else:
        return ""


def sync_task(field: str) -> None:
    """A sample sync task to demonstrate context variable usage."""
    prefix = "sync_task"
    agentscope.init(
        run_id=f"{prefix}_run_id",
        project=f"{prefix}_project",
        name=f"{prefix}_name",
    )
    if field == "run_id":
        result["value"] = _config.run_id
    elif field == "project":
        result["value"] = _config.project
    elif field == "name":
        result["value"] = _config.name
    else:
        result["value"] = None


class TracedAgent(AgentBase):
    """An agent with a traced reply."""

    @agentscope.tracing.trace_reply
    async def reply(self) -> Msg:
        """Return a local response."""
        return Msg("assistant", "ok", "assistant")

    async def observe(self, msg: Msg | list[Msg] | None) -> None:
        """Observation is outside this test."""
        raise NotImplementedError()

    async def handle_interrupt(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> Msg:
        """Interruption is outside this test."""
        raise NotImplementedError()


class TracingSetupTest(IsolatedAsyncioTestCase):
    """Exercise real processor registration with an in-memory exporter."""

    endpoint = "https://a.test/v1/traces"
    other = "https://b.test/v1/traces"

    def setUp(self) -> None:
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict(vars(_config)))
        stack.enter_context(patch("agentscope.setup_logger"))
        provider = TracerProvider()
        stack.callback(provider.shutdown)
        self.external = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(self.external))
        stack.enter_context(
            patch(
                "opentelemetry.trace.get_tracer_provider",
                return_value=provider,
            ),
        )
        stack.enter_context(
            patch(
                "opentelemetry.sdk.trace.export.BatchSpanProcessor",
                SimpleSpanProcessor,
            ),
        )
        self.exporter = InMemorySpanExporter()
        self.make_exporter = stack.enter_context(
            patch(
                "opentelemetry.exporter.otlp.proto.http.trace_exporter."
                "OTLPSpanExporter",
                return_value=self.exporter,
            ),
        )

    def test_tracing_is_context_local_by_default(self) -> None:
        """An independent run must not start tracing after another init."""
        other_run = Context()
        other_run.run(agentscope.init, run_id="other")
        agentscope.init(tracing_url=self.endpoint)

        self.assertTrue(_config.trace_enabled)
        self.assertFalse(other_run.run(lambda: _config.trace_enabled))
        self.assertFalse(Context().run(lambda: _config.trace_enabled))

    def test_global_tracing_requires_successful_setup(self) -> None:
        """Only a configured endpoint can enable process-wide tracing."""
        agentscope.init(global_trace_enabled=True)
        agentscope.init(tracing_url="", global_trace_enabled=True)
        self.make_exporter.assert_not_called()
        self.assertFalse(_config.trace_enabled)

        self.make_exporter.side_effect = RuntimeError("setup failed")
        with self.assertRaisesRegex(RuntimeError, "setup failed"):
            agentscope.init(
                tracing_url=self.endpoint,
                global_trace_enabled=True,
            )
        self.assertFalse(Context().run(lambda: _config.trace_enabled))
        self.make_exporter.side_effect = None
        agentscope.init(tracing_url=self.other, global_trace_enabled=True)
        self.assertTrue(Context().run(lambda: _config.trace_enabled))

    def test_init_rejects_whitespace_before_registration(self) -> None:
        """Reject whitespace before exporter or Studio registration."""
        post = self._mock_studio()
        with self.assertRaises(ValueError):
            agentscope.init(tracing_url=" ", global_trace_enabled=True)
        with self.assertRaises(ValueError):
            agentscope.init(tracing_url=" \t", studio_url="https://a.test")
        post.assert_not_called()
        self.make_exporter.assert_not_called()
        self.assertFalse(_config.trace_enabled)
        self.assertFalse(Context().run(lambda: _config.trace_enabled))

        agentscope.init(tracing_url=self.endpoint, global_trace_enabled=True)
        self.make_exporter.assert_called_once_with(endpoint=self.endpoint)
        self.assertTrue(Context().run(lambda: _config.trace_enabled))

    def test_direct_setup_rejects_blank_endpoints(self) -> None:
        """Blank endpoints must not enable tracing via OTLP defaults."""
        for endpoint in ("", " \t"):
            with self.subTest(url=endpoint), self.assertRaises(ValueError):
                agentscope.tracing.setup_tracing(
                    endpoint,
                    global_trace_enabled=True,
                )
        self.make_exporter.assert_not_called()
        self.assertFalse(Context().run(lambda: _config.trace_enabled))

    def test_global_tracing_rejects_another_endpoint(self) -> None:
        """Neither init nor direct setup may add a second collector."""
        agentscope.init(tracing_url=self.endpoint, global_trace_enabled=True)
        with self.assertRaises(ValueError):
            Context().run(agentscope.init, tracing_url=self.other)
        with self.assertRaises(ValueError):
            agentscope.tracing.setup_tracing(self.other)
        with self.assertRaises(ValueError):
            agentscope.tracing.setup_tracing("")
        with patch("agentscope.requests.post") as post:
            with self.assertRaises(ValueError):
                agentscope.init(studio_url="https://b.test")
            post.assert_not_called()
        self.make_exporter.assert_called_once_with(endpoint=self.endpoint)

    def test_provider_installation_failure_allows_retry(self) -> None:
        """A rejected provider must not leave a registered endpoint."""
        with (
            patch("opentelemetry.trace.get_tracer_provider"),
            patch("opentelemetry.trace.set_tracer_provider"),
            self.assertRaisesRegex(RuntimeError, "tracing provider"),
        ):
            agentscope.init(
                tracing_url=self.endpoint,
                global_trace_enabled=True,
            )
        self.assertFalse(Context().run(lambda: _config.trace_enabled))
        agentscope.init(tracing_url=self.other, global_trace_enabled=True)
        self.assertTrue(Context().run(lambda: _config.trace_enabled))

    def test_local_endpoints_prevent_global_tracing(self) -> None:
        """Keep local multi-endpoint support but reject global promotion."""
        agentscope.init(tracing_url=self.endpoint)
        with self.assertRaises(ValueError):
            agentscope.init(tracing_url=self.other, global_trace_enabled=True)
        agentscope.init(tracing_url=self.other)
        with self.assertRaises(ValueError):
            agentscope.init(
                tracing_url=self.endpoint,
                global_trace_enabled=True,
            )
        self.assertFalse(Context().run(lambda: _config.trace_enabled))
        self.assertEqual(
            self.make_exporter.call_args_list,
            [call(endpoint=self.endpoint), call(endpoint=self.other)],
        )

    def test_concurrent_setup_registers_one_processor(self) -> None:
        """Concurrent initialization and promotion must reuse the exporter."""
        setup = agentscope.tracing.setup_tracing
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(setup, [self.endpoint] * 8))
        agentscope.init(tracing_url=self.endpoint, global_trace_enabled=True)
        self.assertTrue(Context().run(lambda: _config.trace_enabled))
        self.make_exporter.assert_called_once_with(endpoint=self.endpoint)

    def test_concurrent_studio_registration(self) -> None:
        """Reject a competing endpoint before it changes Studio state."""
        started = threading.Event()
        resume = threading.Event()
        studio = "https://a.test"

        def register(url: str, **_kwargs: Any) -> Mock:
            if url == f"{studio}/trpc/registerRun":
                started.set()
                self.assertTrue(resume.wait(5))
            return Mock()

        with (
            patch("agentscope.requests.post", side_effect=register) as post,
            patch("socketio.Client"),
            patch.object(UserAgent, "_input_method", None),
            patch.object(AgentBase, "_class_pre_print_hooks", {}) as hooks,
            ThreadPoolExecutor(max_workers=1) as pool,
        ):
            first = pool.submit(
                agentscope.init,
                studio_url=studio,
                run_id="startup",
                global_trace_enabled=True,
            )
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaises(ValueError):
                    agentscope.init(studio_url="https://b.test")
                with self.assertRaises(ValueError):
                    agentscope.tracing.setup_tracing(self.other)
                self.assertEqual(hooks, {})
                post.assert_called_once()
            finally:
                resume.set()
            first.result(timeout=5)
            hook = hooks["as_studio_forward_message_pre_print_hook"]
            self.assertEqual(
                hook.keywords,
                {"studio_url": studio, "run_id": "startup"},
            )
            method = vars(UserAgent)["_input_method"]
            self.assertEqual(
                (method.studio_url, method.run_id),
                (studio, "startup"),
            )
            self.make_exporter.assert_called_once_with(endpoint=self.endpoint)

    def test_studio_failure_releases_endpoint(self) -> None:
        """A failed registration must leave other endpoints available."""
        with (
            patch("agentscope.requests.post", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            agentscope.init(
                studio_url="https://a.test",
                global_trace_enabled=True,
            )
        agentscope.init(tracing_url=self.other, global_trace_enabled=True)
        self.make_exporter.assert_called_once_with(endpoint=self.other)

    def test_exporter_failure_does_not_install_studio(self) -> None:
        """Disconnect the prepared input and leave existing hooks alone."""
        self.make_exporter.side_effect = RuntimeError("setup failed")
        with (
            patch("agentscope.requests.post"),
            patch("socketio.Client") as client,
            patch.object(UserAgent, "override_class_input_method") as install,
            patch("agentscope._equip_as_studio_hooks") as hooks,
        ):
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                agentscope.init(
                    studio_url="https://a.test",
                    global_trace_enabled=True,
                )
            install.assert_not_called()
            hooks.assert_not_called()
            client.return_value.disconnect.assert_called()
        self.make_exporter.side_effect = None
        agentscope.init(tracing_url=self.other, global_trace_enabled=True)
        self.assertEqual(_config.trace_endpoints, {self.other})

    async def test_tracing_in_fresh_context(self) -> None:
        """Process-wide tracing respects explicit context overrides."""
        exporter = self.exporter

        @agentscope.tracing.trace(name="request")
        async def request() -> str:
            return "ok"

        # A provider installed by another library is not an opt-in.
        await Context().run(asyncio.create_task, request())
        self.assertEqual(self.external.get_finished_spans(), ())

        agentscope.init(tracing_url=self.endpoint, global_trace_enabled=True)
        await Context().run(asyncio.create_task, request())
        self.assertEqual(len(exporter.get_finished_spans()), 1)

        _config.trace_enabled = False
        await asyncio.create_task(request())
        self.assertEqual(len(exporter.get_finished_spans()), 1)

        sibling = Context()
        sibling.run(agentscope.init, run_id="sibling")
        await sibling.run(asyncio.create_task, request())
        self.assertEqual(len(exporter.get_finished_spans()), 2)

    def _mock_studio(self) -> Mock:
        """Keep real Studio input and hooks, isolating network and state."""
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch("socketio.Client"))
        stack.enter_context(patch.object(UserAgent, "_input_method", None))
        stack.enter_context(
            patch.object(AgentBase, "_class_pre_print_hooks", {}),
        )
        return stack.enter_context(patch("agentscope.requests.post"))

    async def _assert_studio_run(self, expected: str) -> None:
        """Check the published input, message hook and a fresh agent span."""
        method = vars(UserAgent)["_input_method"]
        hooks = vars(AgentBase)["_class_pre_print_hooks"]
        hook = hooks["as_studio_forward_message_pre_print_hook"]
        self.exporter.clear()
        await Context().run(asyncio.create_task, TracedAgent().reply())
        (span,) = self.exporter.get_finished_spans()
        self.assertEqual(
            (
                method.run_id,
                hook.keywords["run_id"],
                json.loads(span.attributes["gen_ai.conversation.id"]),
            ),
            (expected, expected, expected),
        )

    async def test_concurrent_global_studio_reuses_run(self) -> None:
        """Concurrent callers must publish only one Studio run."""
        post = self._mock_studio()
        start = threading.Barrier(2)

        def initialize(run_id: str | None) -> None:
            start.wait(timeout=5)
            agentscope.init(
                studio_url="https://a.test",
                run_id=run_id,
                global_trace_enabled=True,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            explicit = pool.submit(initialize, "startup")
            implicit = pool.submit(initialize, None)
            implicit.result(timeout=5)
            post.assert_called_once()
            registered = post.call_args.kwargs["json"]["id"]
            if registered == "startup":
                explicit.result(timeout=5)
            else:
                with self.assertRaises(ValueError):
                    explicit.result(timeout=5)

        post.assert_called_once()
        self.make_exporter.assert_called_once_with(endpoint=self.endpoint)
        await self._assert_studio_run(registered)

    def test_local_studio_registrations_can_overlap(self) -> None:
        """Local setup must not hold up independent Studio connections."""
        post = self._mock_studio()
        barrier = threading.Barrier(2)

        def register(**_kwargs: Any) -> Mock:
            barrier.wait(timeout=5)
            return Mock()

        post.side_effect = register
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(agentscope.init, studio_url="https://a.test")
            agentscope.init(studio_url="https://b.test")
            first.result(timeout=5)
        self.assertEqual(_config.trace_endpoints, {self.endpoint, self.other})

    async def test_studio_run_id_in_fresh_contexts(self) -> None:
        """Repeated global setup keeps the shared ID and request overrides."""
        post = self._mock_studio()
        studio = "https://a.test"
        agentscope.init(
            studio_url=studio,
            run_id="startup",
            global_trace_enabled=True,
        )
        method = vars(UserAgent)["_input_method"]
        request = Context()
        request.run(agentscope.init, run_id="request")
        request.run(
            agentscope.init,
            studio_url=studio,
            global_trace_enabled=True,
        )
        for url in ({"studio_url": studio}, {"tracing_url": self.endpoint}):
            with self.assertRaises(ValueError):
                agentscope.init(
                    **url,
                    run_id="replacement",
                    global_trace_enabled=True,
                )
        with self.assertRaises(ValueError):
            agentscope.init(
                studio_url="https://b.test",
                tracing_url=self.endpoint,
                global_trace_enabled=True,
            )
        post.assert_called_once()
        self.assertIs(vars(UserAgent)["_input_method"], method)
        self.assertEqual(_config.run_id, "startup")
        await self._assert_studio_run("startup")
        await request.run(asyncio.create_task, TracedAgent().reply())
        self.assertEqual(
            [
                json.loads(span.attributes["gen_ai.conversation.id"])
                for span in self.exporter.get_finished_spans()
            ],
            ["startup", "request"],
        )


class ConfigTest(IsolatedAsyncioTestCase):
    """Unittests for the config module."""

    async def test_config_attributes(self) -> None:
        """Test the config attributes."""
        agentscope.init(
            project="root_project",
            name="root_name",
            run_id="root_run_id",
        )

        for field in ["project", "name", "run_id"]:
            # Test root context
            self.assertEqual(getattr(_config, field), f"root_{field}")

            # Test asynchronous task
            res = await asyncio.create_task(async_task(field))
            self.assertEqual(res, f"async_task_{field}")

            # Test synchronous task in a separate thread
            thread = threading.Thread(target=sync_task, args=(field,))
            thread.start()
            thread.join()

            self.assertEqual(result["value"], f"sync_task_{field}")
