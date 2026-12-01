# -*- coding: utf-8 -*-
# pylint: disable=protected-access
"""The gateway closes an upstream before dropping its registration."""

import unittest

from fastapi.testclient import TestClient

from agentscope.workspace._mcp_gateway._mcp_gateway_app import (
    _State,
    _build_app,
)


class _Upstream:
    """Stand-in for a registered stateful MCP client."""

    name = "playwright"
    is_stateful = True
    is_connected = True

    def __init__(
        self,
        state: _State,
        *,
        registry_at_close: list[bool],
        error: Exception | None = None,
    ) -> None:
        """Note, from inside ``close``, whether it is still registered."""
        self.state = state
        self.registry_at_close = registry_at_close
        self.error = error

    async def close(self) -> None:
        """Record the registry state, then fail if told to."""
        self.registry_at_close.append(
            "playwright" in self.state.clients.get(("agent", "session"), {}),
        )
        if self.error is not None:
            raise self.error


def _http(state: _State) -> TestClient:
    """Build a test client that surfaces server errors as responses."""
    return TestClient(
        _build_app(state),
        raise_server_exceptions=False,
    )


class GatewayRemoveTest(unittest.TestCase):
    """State of the registry after a removal fails or succeeds."""

    def setUp(self) -> None:
        """Register one upstream under one agent/session scope."""
        self.state = _State()
        self.params = {"agent_id": "agent", "session_id": "session"}
        self.registry_at_close: list[bool] = []

    def _register(self, error: Exception | None = None) -> _Upstream:
        """Put one upstream into the gateway registry."""
        upstream = _Upstream(
            self.state,
            registry_at_close=self.registry_at_close,
            error=error,
        )
        self.state.clients[("agent", "session")] = {
            upstream.name: upstream,  # type: ignore[dict-item]
        }
        return upstream

    def _delete(self) -> int:
        """Issue the scoped DELETE and return its status code."""
        return (
            _http(self.state)
            .delete(
                "/mcps/playwright",
                params=self.params,
            )
            .status_code
        )

    def test_removal_closes_then_deregisters(self) -> None:
        """The upstream is still registered when the gateway closes it."""
        self._register()

        self.assertEqual(self._delete(), 200)

        self.assertEqual(self.registry_at_close, [True])
        self.assertNotIn(("agent", "session"), self.state.clients)

    def test_failed_close_keeps_the_registration(self) -> None:
        """A close error leaves the handle so a retry can close it."""
        upstream = self._register(RuntimeError("upstream pipe closed"))

        self.assertEqual(self._delete(), 500)

        self.assertEqual(self.registry_at_close, [True])
        self.assertIs(
            self.state.clients[("agent", "session")]["playwright"],
            upstream,
        )
