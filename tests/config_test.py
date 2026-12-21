# -*- coding: utf-8 -*-
"""Unittests for the config module."""
import asyncio
import threading
from contextvars import Context
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import patch

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

import agentscope
from agentscope import _config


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


class ConfigTest(IsolatedAsyncioTestCase):
    """Unittests for the config module."""

    def test_tracing_is_context_local_by_default(self) -> None:
        """An independent run must not start tracing after another init."""
        other_run = Context()
        with (
            patch.dict(vars(_config)),
            patch("agentscope.tracing.setup_tracing"),
            patch("agentscope.setup_logger"),
        ):
            other_run.run(agentscope.init, run_id="other")
            agentscope.init(tracing_url="http://localhost:4318/v1/traces")

            self.assertTrue(_config.trace_enabled)
            self.assertFalse(other_run.run(lambda: _config.trace_enabled))
            self.assertFalse(Context().run(lambda: _config.trace_enabled))

    def test_global_tracing_requires_successful_setup(self) -> None:
        """Only a configured endpoint can enable process-wide tracing."""
        with (
            patch.dict(vars(_config)),
            patch("agentscope.setup_logger"),
            patch("agentscope.tracing.setup_tracing") as setup,
        ):
            agentscope.init(global_trace_enabled=True)
            setup.assert_not_called()
            self.assertFalse(_config.trace_enabled)

            setup.side_effect = RuntimeError("setup failed")
            with self.assertRaisesRegex(RuntimeError, "setup failed"):
                agentscope.init(
                    tracing_url="http://localhost:4318/v1/traces",
                    global_trace_enabled=True,
                )
            self.assertFalse(Context().run(lambda: _config.trace_enabled))

    async def test_tracing_in_fresh_context(self) -> None:
        """Process-wide tracing respects explicit context overrides."""
        exporter = InMemorySpanExporter()
        provider = TracerProvider()
        self.addCleanup(provider.shutdown)
        provider.add_span_processor(SimpleSpanProcessor(exporter))

        @agentscope.tracing.trace(name="request")
        async def request() -> str:
            return "ok"

        with (
            patch.dict(vars(_config)),
            patch(
                "opentelemetry.trace.get_tracer_provider",
                return_value=provider,
            ),
            patch("agentscope.tracing.setup_tracing"),
            patch("agentscope.setup_logger"),
        ):
            # A provider installed by another library is not an opt-in.
            await Context().run(asyncio.create_task, request())
            self.assertEqual(len(exporter.get_finished_spans()), 0)

            agentscope.init(
                tracing_url="http://localhost:4318/v1/traces",
                global_trace_enabled=True,
            )
            await Context().run(asyncio.create_task, request())
            self.assertEqual(len(exporter.get_finished_spans()), 1)

            _config.trace_enabled = False
            await asyncio.create_task(request())
            self.assertEqual(len(exporter.get_finished_spans()), 1)

            sibling = Context()
            sibling.run(agentscope.init, run_id="sibling")
            await sibling.run(asyncio.create_task, request())
            self.assertEqual(len(exporter.get_finished_spans()), 2)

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
