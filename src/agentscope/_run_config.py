# -*- coding: utf-8 -*-
"""The run instance configuration in agentscope."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import RLock
from typing import Iterator


class _ConfigCls:
    """The run instance configuration in agentscope."""

    def __init__(
        self,
        run_id: ContextVar[str],
        project: ContextVar[str],
        name: ContextVar[str],
        created_at: ContextVar[str],
        trace_enabled: ContextVar[bool],
    ) -> None:
        """The constructor for _Config class."""
        # Copy the default context variables
        self._run_id = run_id
        self._created_at = created_at
        self._project = project
        self._name = name
        self._trace_enabled = trace_enabled
        self.trace_lock = RLock()
        self._pending_endpoints: list[tuple[str, bool]] = []
        self.trace_endpoints: frozenset[str] = frozenset()
        self.default_trace_run_id: str | None = None

    @property
    def run_id(self) -> str:
        """Get the run ID."""
        return self._run_id.get()

    @run_id.setter
    def run_id(self, value: str) -> None:
        """Set the run ID."""
        self._run_id.set(value)

    @property
    def created_at(self) -> str:
        """Get the creation time."""
        return self._created_at.get()

    @created_at.setter
    def created_at(self, value: str) -> None:
        """Set the creation time."""
        self._created_at.set(value)

    @property
    def project(self) -> str:
        """Get the project name."""
        return self._project.get()

    @project.setter
    def project(self, value: str) -> None:
        """Set the project name."""
        self._project.set(value)

    @property
    def name(self) -> str:
        """Get the run name."""
        return self._name.get()

    @name.setter
    def name(self, value: str) -> None:
        """Set the run name."""
        self._name.set(value)

    @contextmanager
    def reserve_trace_endpoint(
        self,
        endpoint: str | None,
        global_enabled: bool,
    ) -> Iterator[None]:
        """Reserve the endpoint without holding a lock during Studio I/O."""
        if not endpoint:
            yield
            return

        reservation = (endpoint, global_enabled)
        with self.trace_lock:
            self.check_trace_endpoint(endpoint, global_enabled)
            self._pending_endpoints.append(reservation)
        try:
            yield
        finally:
            with self.trace_lock:
                self._pending_endpoints.remove(reservation)

    def check_trace_endpoint(
        self,
        endpoint: str,
        global_enabled: bool,
    ) -> None:
        """Keep process-wide tracing on one AgentScope collector."""
        exclusive = global_enabled or self.default_trace_run_id is not None
        if (exclusive and self.trace_endpoints - {endpoint}) or any(
            url != endpoint and (exclusive or pending_global)
            for url, pending_global in self._pending_endpoints
        ):
            raise ValueError(
                "Process-wide tracing requires a single tracing endpoint.",
            )

    @property
    def trace_run_id(self) -> str:
        """Use the startup run for spans without a context-local run ID."""
        if self.default_trace_run_id is None:
            return self.run_id
        return self._run_id.get(self.default_trace_run_id)

    @property
    def trace_enabled(self) -> bool:
        """Use the process default unless this context overrides it."""
        return self._trace_enabled.get(self.default_trace_run_id is not None)

    @trace_enabled.setter
    def trace_enabled(self, value: bool) -> None:
        """Set whether tracing is enabled."""
        self._trace_enabled.set(value)
