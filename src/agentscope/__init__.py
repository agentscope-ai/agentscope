# -*- coding: utf-8 -*-
# flake8: noqa: E402
# pylint: disable=wrong-import-position
"""The agentscope serialization module"""
import os
import warnings
from contextvars import ContextVar
from datetime import datetime

import requests
import shortuuid

from ._run_config import _ConfigCls


def _generate_random_suffix(length: int) -> str:
    """Generate a random suffix."""
    return shortuuid.uuid()[:length]


# A thread and async safe global configuration instance
_config = _ConfigCls(
    run_id=ContextVar("run_id", default=shortuuid.uuid()),
    project=ContextVar(
        "project",
        default="UnnamedProject_At" + datetime.now().strftime("%Y%m%d"),
    ),
    name=ContextVar(
        "name",
        default=datetime.now().strftime("%H%M%S_")
        + _generate_random_suffix(4),
    ),
    created_at=ContextVar(
        "created_at",
        default=datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
    ),
    trace_enabled=ContextVar("trace_enabled"),
)

from . import exception
from . import module
from . import message
from . import model
from . import tool
from . import formatter
from . import memory
from . import agent
from . import session
from . import embedding
from . import token
from . import evaluate
from . import pipeline
from . import tracing
from . import rag
from . import a2a
from . import realtime

from ._logging import (
    logger,
    setup_logger,
)
from .hooks import _equip_as_studio_hooks
from .tracing._setup import _ensure_exporter
from ._version import __version__

# Raise each warning only once
warnings.filterwarnings("once", category=DeprecationWarning)


def init(
    project: str | None = None,
    name: str | None = None,
    run_id: str | None = None,
    logging_path: str | None = None,
    logging_level: str = "INFO",
    studio_url: str | None = None,
    tracing_url: str | None = None,
    *,
    global_trace_enabled: bool = False,
) -> None:
    """Initialize the agentscope library.

    Args:
        project (`str | None`, optional):
            The project name.
        name (`str | None`, optional):
            The name of the run.
        run_id (`str | None`, optional):
            The identity of a running instance, which can be an agent, or a
            multi-agent system. The `run_id` is used in AgentScope-Studio to
            distinguish different runs.
        logging_path (`str | None`, optional):
            The path to saving the log file. If not provided, logs will not be
            saved.
        logging_level (`str | None`, optional):
            The logging level. Defaults to "INFO".
        studio_url (`str | None`, optional):
            The URL of the AgentScope Studio to connect to.
        tracing_url (`str | None`, optional):
            The URL of the tracing endpoint, which can connect to third-party
            OpenTelemetry tracing platforms like Arize-Phoenix and Langfuse.
            If not provided and `studio_url` is provided, it will send traces
            to the AgentScope Studio's tracing endpoint.
        global_trace_enabled (`bool`, optional):
            With a tracing or Studio URL, enable tracing by default across
            the process, including requests in fresh contexts. Explicit
            context overrides take precedence. By default, tracing is
            enabled only in the current context and its descendants.
            Later calls with False do not undo a process-wide opt-in.
            Spans use the startup run ID unless a context sets its own.
            Repeating the same global setup reuses the Studio connection
            and the first successful initialization's run ID.

    Raises:
        ValueError: If the tracing URL contains only whitespace or setup
            conflicts with the global tracing endpoint, run ID or Studio URL.
    """
    endpoint = tracing_url
    if not endpoint and studio_url:
        endpoint = studio_url.rstrip("/") + "/v1/traces"
    with _config.reserve_trace_endpoint(endpoint, global_trace_enabled):
        if endpoint:
            studio_url, studio_run_id = _config.resolve_studio_run(
                studio_url,
                run_id,
                global_trace_enabled,
            )
        if project:
            _config.project = project

        if name:
            _config.name = name

        setup_logger(logging_level, logging_path)
        if not endpoint:
            if run_id:
                _config.run_id = run_id
            return

        studio_input = (
            _register_studio(studio_url, studio_run_id) if studio_url else None
        )
        try:
            with _config.trace_lock:
                _ensure_exporter(endpoint)
                if studio_input is not None and studio_url:
                    agent.UserAgent.override_class_input_method(studio_input)
                    _equip_as_studio_hooks(studio_url, studio_run_id)
                    _config.studio_run = (studio_url, studio_run_id)

                if global_trace_enabled:
                    _config.default_trace_run_id = studio_run_id
                else:
                    _config.trace_enabled = True
                if run_id:
                    _config.run_id = run_id
        except Exception:
            if studio_input is not None:
                studio_input.sio.disconnect()
            raise


def _register_studio(studio_url: str, run_id: str) -> agent.StudioUserInput:
    """Prepare the Studio connection before publishing the class hooks."""
    data = {
        "id": run_id,
        "project": _config.project,
        "name": _config.name,
        "timestamp": _config.created_at,
        "pid": os.getpid(),
        "status": "running",
        # Deprecated fields
        "run_dir": "",
    }
    response = requests.post(
        url=f"{studio_url}/trpc/registerRun",
        json=data,
    )
    response.raise_for_status()
    return agent.StudioUserInput(
        studio_url=studio_url,
        run_id=run_id,
        max_retries=3,
    )


__all__ = [
    # modules
    "exception",
    "module",
    "message",
    "model",
    "tool",
    "formatter",
    "memory",
    "agent",
    "session",
    "logger",
    "embedding",
    "token",
    "evaluate",
    "pipeline",
    "tracing",
    "rag",
    "a2a",
    # functions
    "init",
    "setup_logger",
    "__version__",
]
