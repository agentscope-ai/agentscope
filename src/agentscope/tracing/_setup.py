# -*- coding: utf-8 -*-
"""The tracing interface class in agentscope."""
from typing import TYPE_CHECKING

from .. import _config

if TYPE_CHECKING:
    from opentelemetry.trace import Tracer
else:
    Tracer = "Tracer"


def setup_tracing(
    endpoint: str,
    *,
    global_trace_enabled: bool = False,
) -> None:
    """Set up the AgentScope tracing by configuring the endpoint URL.

    Args:
        endpoint (`str`):
            A non-blank endpoint URL for the tracing exporter.
        global_trace_enabled (`bool`):
            Reuse the active Studio run or the current run when first
            enabling global tracing.
    """
    if not endpoint or not endpoint.strip():
        raise ValueError("The tracing endpoint must not be blank.")

    with _config.reserve_trace_endpoint(endpoint, global_trace_enabled):
        with _config.trace_lock:
            _ensure_exporter(endpoint)
            if global_trace_enabled and _config.default_trace_run_id is None:
                _, run_id = _config.resolve_studio_run(None, None, True)
                _config.default_trace_run_id = run_id


def _ensure_exporter(endpoint: str) -> None:
    """Register once while the caller owns the endpoint reservation."""
    if endpoint not in _config.trace_endpoints:
        _register_exporter(endpoint)
        _config.trace_endpoints |= {endpoint}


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
