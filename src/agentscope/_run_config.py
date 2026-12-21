# -*- coding: utf-8 -*-
"""The run instance configuration in agentscope."""
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Condition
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
        self.trace_lock = Condition()
        self._pending_endpoints: list[tuple[str, bool]] = []
        self.trace_endpoints: frozenset[str] = frozenset()
        self.default_trace_run_id: str | None = None
        self.studio_run: tuple[str, str] | None = None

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
        """Keep local registrations concurrent and global setup exclusive."""
        if not endpoint:
            yield
            return
        if endpoint.isspace():
            raise ValueError("The tracing endpoint must not be blank.")

        reservation = (endpoint, global_enabled)
        with self.trace_lock:
            while self._needs_exclusive_setup(global_enabled):
                if self.trace_endpoints - {endpoint} or any(
                    url != endpoint for url, _ in self._pending_endpoints
                ):
                    raise ValueError(
                        "Process-wide tracing requires a single endpoint.",
                    )
                if not self._pending_endpoints:
                    break
                self.trace_lock.wait()
            self._pending_endpoints.append(reservation)
        try:
            yield
        finally:
            with self.trace_lock:
                self._pending_endpoints.remove(reservation)
                self.trace_lock.notify_all()

    def _needs_exclusive_setup(self, global_enabled: bool) -> bool:
        """Only global tracing needs to wait for Studio registration."""
        return (
            global_enabled
            or self.default_trace_run_id is not None
            or any(enabled for _, enabled in self._pending_endpoints)
        )

    def resolve_studio_run(
        self,
        studio_url: str | None,
        run_id: str | None,
        global_enabled: bool,
    ) -> tuple[str | None, str]:
        """Reuse the first global binding without changing request IDs."""
        if not global_enabled and (
            not studio_url or self.default_trace_run_id is None
        ):
            return studio_url, run_id or self.run_id

        fixed_id = self.default_trace_run_id
        if self.studio_run is not None:
            active_url, fixed_id = self.studio_run
            if studio_url and studio_url != active_url:
                raise ValueError("Cannot change the active Studio URL.")
        if fixed_id and run_id and run_id != fixed_id:
            raise ValueError("Cannot change the global tracing run ID.")
        return (
            None if self.studio_run else studio_url,
            fixed_id or run_id or self.run_id,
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
