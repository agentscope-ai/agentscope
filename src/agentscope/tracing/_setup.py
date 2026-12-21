# -*- coding: utf-8 -*-
"""The tracing interface class in agentscope."""
from threading import Lock
from typing import TYPE_CHECKING

from .. import _config

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer
else:
    Tracer = "Tracer"


_setup_lock = Lock()


def setup_tracing(
    endpoint: str,
    *,
    global_trace_enabled: bool = False,
) -> None:
    """Set up the AgentScope tracing by configuring the endpoint URL.

    Args:
        endpoint (`str`):
            The endpoint URL for the tracing exporter.
        global_trace_enabled (`bool`):
            Enable tracing in fresh contexts using the current run ID.
    """
    with _setup_lock:
        _config.check_trace_endpoint(endpoint, global_trace_enabled)
        if endpoint not in _config.trace_endpoints:
            _register_exporter(endpoint)
            _config.trace_endpoints |= {endpoint}
        if global_trace_enabled:
            _config.default_trace_run_id = _config.run_id


def _register_exporter(endpoint: str) -> None:
    """Attach one processor to the process-wide OpenTelemetry provider."""
    # Lazy import
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
        OTLPSpanExporter,
    )

    # Prepare a span_processor
    exporter = OTLPSpanExporter(endpoint=endpoint)
    span_processor = BatchSpanProcessor(exporter)

    tracer_provider: TracerProvider = trace.get_tracer_provider()
    if isinstance(tracer_provider, TracerProvider):
        # The provider is set outside, just add the span processor
        tracer_provider.add_span_processor(span_processor)

    else:
        tracer_provider = TracerProvider()
        tracer_provider.add_span_processor(span_processor)
        trace.set_tracer_provider(tracer_provider)
        if trace.get_tracer_provider() is not tracer_provider:
            tracer_provider.shutdown()
            raise RuntimeError("Could not install the tracing provider.")


def _get_tracer() -> Tracer:
    """Get the tracer
    Returns:
        `Tracer`: The tracer with the name "agentscope" and version.
    """
    from opentelemetry import trace
    from .._version import __version__

    return trace.get_tracer("agentscope", __version__)
