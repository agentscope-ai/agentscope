# -*- coding: utf-8 -*-
"""Tests for MCP connection cleanup and reconnection."""
import asyncio
import json
import sys
import tempfile
from contextlib import asynccontextmanager
from types import TracebackType
from typing import Any, AsyncIterator
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import anyio
import httpx2
from mcp.client import stdio
from mcp.shared.exceptions import MCPError

from agentscope.mcp import HttpMCPConfig, MCPClient, StdioMCPConfig
from agentscope.workspace import LocalWorkspace


class _OneShotTransport:
    """Minimal transport context manager that cannot be entered twice."""

    def __init__(self) -> None:
        self.enter_count = 0
        self.exit_count = 0

    async def __aenter__(self) -> tuple[object, object]:
        self.enter_count += 1
        if self.enter_count > 1:
            raise AssertionError("transport context manager was reused")
        return object(), object()

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        self.exit_count += 1
        return False


class _FakeClient:
    """Small MCP 2.x Client stand-in for lifecycle-only tests."""

    def __init__(
        self,
        transport: _OneShotTransport,
        *,
        mode: str,
        message_handler: Any = None,
    ) -> None:
        self.transport = transport
        self.mode = mode
        self.message_handler = message_handler
        self.exit_count = 0
        self._entered = False

    async def __aenter__(self) -> "_FakeClient":
        """Enter the fake client and clean partial connections on failure."""
        await self.transport.__aenter__()
        self._entered = True
        try:
            await self.connect()
        except BaseException:
            await self.transport.__aexit__(None, None, None)
            self._entered = False
            raise
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Leave the fake client context."""
        self.exit_count += 1
        if self._entered:
            await self.transport.__aexit__(exc_type, exc, traceback)
            self._entered = False
        return False

    async def connect(self) -> None:
        """Hook used by failure and cancellation tests."""
        return None


class _TaskBoundClient(_FakeClient):
    """Client that requires context entry and exit in the same task."""

    instance: "_TaskBoundClient | None" = None

    def __init__(
        self,
        transport: _OneShotTransport,
        *,
        mode: str,
        message_handler: Any = None,
    ) -> None:
        super().__init__(transport, mode=mode, message_handler=message_handler)
        self.enter_task: asyncio.Task[Any] | None = None
        self.exit_task: asyncio.Task[Any] | None = None
        _TaskBoundClient.instance = self

    async def __aenter__(self) -> "_TaskBoundClient":
        """Record the task that owns the client context."""
        self.enter_task = asyncio.current_task()
        await super().__aenter__()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Reject the AnyIO-invalid cross-task context exit."""
        self.exit_task = asyncio.current_task()
        if self.exit_task is not self.enter_task:
            raise RuntimeError(
                "Attempted to exit cancel scope in a different task",
            )
        return await super().__aexit__(exc_type, exc, traceback)


def _handshake_http_client(
    reading_body: asyncio.Event,
    deletes: list[str | None],
    delete_response: httpx2.Response,
) -> httpx2.AsyncClient:
    """Allocate a session and leave the initialize response pending."""

    class _PendingInitialize(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            # The SDK reads the session header before consuming the body.
            reading_body.set()
            await asyncio.Event().wait()
            yield b""

    async def respond(request: httpx2.Request) -> httpx2.Response:
        if request.method == "DELETE":
            await anyio.lowlevel.checkpoint()
            deletes.append(request.headers.get("Mcp-Session-Id"))
            return delete_response
        if json.loads(request.content)["method"] == "initialize":
            return httpx2.Response(
                200,
                headers={
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": "pending-session",
                },
                stream=_PendingInitialize(),
            )
        return httpx2.Response(404)

    return httpx2.AsyncClient(transport=httpx2.MockTransport(respond))


def _dripping_delete(release: asyncio.Event) -> httpx2.Response:
    """Keep a DELETE response active without completing it."""

    class _DrippingDelete(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            while not release.is_set():
                yield b"x"
                await asyncio.sleep(0.03)

    return httpx2.Response(200, stream=_DrippingDelete())


async def _close_then_reconnect(client: MCPClient) -> None:
    """Reconnect as soon as the first close returns."""
    await client.close()
    await client.connect()


class MCPClientReconnectTest(IsolatedAsyncioTestCase):
    """MCP transports must be recreated for every connection."""

    async def test_stdio_client_can_reconnect_after_close(self) -> None:
        """A stdio client must get a new transport after close()."""
        transports: list[_OneShotTransport] = []

        def create_transport(_parameters: Any) -> _OneShotTransport:
            """Create and retain a one-shot transport for assertions."""
            transport = _OneShotTransport()
            transports.append(transport)
            return transport

        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            side_effect=create_transport,
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _FakeClient,
        ):
            client = MCPClient(
                name="reconnect_stdio",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )

            await client.connect()
            await client.close()
            await client.connect()
            await client.close()

        self.assertEqual(len(transports), 2)
        self.assertTrue(all(_.enter_count == 1 for _ in transports))

    async def test_concurrent_close_preserves_replacement(self) -> None:
        """Both waiters close the old session and leave the new one usable."""
        exiting = asyncio.Event()
        second_closing = asyncio.Event()
        client = MCPClient(
            name="concurrent_close",
            is_stateful=True,
            mcp_config=StdioMCPConfig(command="unused"),
        )

        async def finish_old_session(*_args: Any) -> None:
            exiting.set()
            await second_closing.wait()

        async def second_close() -> None:
            await exiting.wait()
            second_closing.set()
            await client.close()

        old, new = AsyncMock(), AsyncMock()
        old.__aexit__.side_effect = finish_old_session
        with patch.object(
            MCPClient,
            "_create_sdk_client",
            side_effect=[old, new],
        ):
            async with asyncio.timeout(5):
                await client.connect()
                await asyncio.gather(
                    _close_then_reconnect(client),
                    second_close(),
                )
                await client.close(ignore_errors=False)

        old.__aexit__.assert_awaited_once()
        new.__aexit__.assert_awaited_once()

    async def test_concurrent_close_with_real_stdio(self) -> None:
        """A replacement STDIO server accepts tool calls and closes cleanly."""
        server = '''from uuid import uuid4
from mcp.server import MCPServer

server = MCPServer("reconnect")
instance_id = uuid4().hex

@server.tool()
def get_instance_id() -> str:
    """Return the ID generated when this server started."""
    return instance_id

server.run(transport="stdio")
'''
        client = MCPClient(
            name="reconnect_stdio",
            is_stateful=True,
            mcp_config=StdioMCPConfig(
                command=sys.executable,
                args=["-u", "-c", server],
            ),
        )

        async def instance_id() -> str:
            tool = await client.get_tool("get_instance_id")
            return (await tool()).content[0].text

        async with asyncio.timeout(60):
            await client.connect()
            try:
                old_id = await instance_id()
                await asyncio.gather(
                    _close_then_reconnect(client),
                    client.close(),
                )
                self.assertNotEqual(await instance_id(), old_id)
            finally:
                await client.close(ignore_errors=False)
            self.assertFalse(client.is_connected)

    async def test_rejects_connect_during_handshake(self) -> None:
        """The first handshake keeps ownership of the only transport."""
        handshake_started = asyncio.Event()
        finish_handshake = asyncio.Event()
        transport = _OneShotTransport()

        class _BlockingClient(_FakeClient):
            """Hold the first handshake open while another caller connects."""

            async def connect(self) -> None:
                """Wait for the test to release the first connection."""
                handshake_started.set()
                await finish_handshake.wait()

        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            return_value=transport,
        ) as create_transport, patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _BlockingClient,
        ):
            client = MCPClient(
                name="concurrent_connect",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )
            first = asyncio.create_task(client.connect())
            try:
                await asyncio.wait_for(handshake_started.wait(), timeout=5)
                with self.assertRaisesRegex(
                    RuntimeError,
                    "connection is already in progress",
                ):
                    await asyncio.wait_for(client.connect(), timeout=5)

                self.assertFalse(first.done())
                finish_handshake.set()
                await asyncio.wait_for(first, timeout=5)
            finally:
                if not first.done():
                    first.cancel()
                    await asyncio.gather(first, return_exceptions=True)
                if client.is_connected:
                    await client.close()

        create_transport.assert_called_once()
        self.assertEqual((transport.enter_count, transport.exit_count), (1, 1))

    async def test_client_context_is_closed_by_its_owner_task(self) -> None:
        """Connect and close requests may run in different caller tasks."""
        transport = _OneShotTransport()
        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            return_value=transport,
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _TaskBoundClient,
        ):
            client = MCPClient(
                name="task_bound",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )

            connect_task = asyncio.create_task(client.connect())
            await connect_task
            close_task = asyncio.create_task(client.close())
            await close_task

        sdk_client = _TaskBoundClient.instance
        assert sdk_client is not None
        self.assertIs(sdk_client.enter_task, sdk_client.exit_task)
        self.assertIsNot(sdk_client.enter_task, connect_task)
        self.assertIsNot(sdk_client.exit_task, close_task)
        self.assertEqual(
            {
                "transport_enters": transport.enter_count,
                "transport_exits": transport.exit_count,
                "client_exits": sdk_client.exit_count,
            },
            {
                "transport_enters": 1,
                "transport_exits": 1,
                "client_exits": 1,
            },
        )

    async def test_failed_connect_can_be_retried(self) -> None:
        """A failed connection must discard its one-shot transport."""
        transports: list[_OneShotTransport] = []

        def create_transport(_parameters: Any) -> _OneShotTransport:
            """Create and retain a one-shot transport for assertions."""
            transport = _OneShotTransport()
            transports.append(transport)
            return transport

        class _FailOnceClient(_FakeClient):
            """Fail the first connection, then allow a retry."""

            attempts = 0

            async def connect(self) -> None:
                _FailOnceClient.attempts += 1
                if _FailOnceClient.attempts == 1:
                    raise RuntimeError("initialization failed")

        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            side_effect=create_transport,
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _FailOnceClient,
        ):
            client = MCPClient(
                name="retry_after_failed_connect",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )

            with self.assertRaisesRegex(RuntimeError, "initialization failed"):
                await client.connect()
            await client.connect()
            await client.close()

        self.assertEqual(len(transports), 2)
        self.assertTrue(all(_.enter_count == 1 for _ in transports))

    async def test_cancelled_connect_closes_partial_connection(self) -> None:
        """Cancellation during initialization must clean up and allow retry."""
        initialize_started = asyncio.Event()
        never_finish = asyncio.Event()
        transports: list[_OneShotTransport] = []

        def create_transport(_parameters: Any) -> _OneShotTransport:
            """Create and retain one-shot transports for assertions."""
            transport = _OneShotTransport()
            transports.append(transport)
            return transport

        class _BlockingClient(_FakeClient):
            """Block connection until the test cancels it."""

            instance: "_BlockingClient | None" = None
            attempts = 0

            def __init__(
                self,
                transport: _OneShotTransport,
                *,
                mode: str,
                message_handler: Any = None,
            ) -> None:
                super().__init__(
                    transport,
                    mode=mode,
                    message_handler=message_handler,
                )
                _BlockingClient.instance = self

            async def connect(self) -> None:
                _BlockingClient.attempts += 1
                initialize_started.set()
                if _BlockingClient.attempts == 1:
                    await never_finish.wait()

        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            side_effect=create_transport,
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _BlockingClient,
        ):
            client = MCPClient(
                name="cancelled_connect",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )

            task = asyncio.create_task(client.connect())
            await initialize_started.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

            sdk_client = _BlockingClient.instance
            assert sdk_client is not None
            self.assertFalse(client.is_connected)
            self.assertEqual(transports[0].exit_count, 1)
            self.assertEqual(sdk_client.exit_count, 0)

            await client.connect()
            await client.close()

        self.assertEqual(len(transports), 2)
        self.assertTrue(all(_.enter_count == 1 for _ in transports))
        self.assertTrue(all(_.exit_count == 1 for _ in transports))

    async def test_cancelled_scope_allows_immediate_reconnect(self) -> None:
        """Cancelling a handshake completes teardown before a retry."""
        initialize_started = asyncio.Event()

        class _SlowTransport(_OneShotTransport):
            """Await while closing, the way a real stdio transport does."""

            async def __aexit__(
                self,
                exc_type: type[BaseException] | None,
                exc: BaseException | None,
                traceback: TracebackType | None,
            ) -> bool:
                # Match the real STDIO transport's shielded shutdown.
                with anyio.CancelScope(shield=True):
                    await asyncio.sleep(0)
                    await super().__aexit__(exc_type, exc, traceback)
                return False

        class _BlockingClient(_FakeClient):
            """Block only the first handshake."""

            async def connect(self) -> None:
                if not initialize_started.is_set():
                    initialize_started.set()
                    await asyncio.Event().wait()

        old, new = _SlowTransport(), _OneShotTransport()
        with patch(
            "agentscope.mcp._mcp_client.stdio_client",
            side_effect=[old, new],
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _BlockingClient,
        ):
            client = MCPClient(
                name="cancel_scope",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )

            with anyio.CancelScope() as scope:

                async def _cancel_once_started() -> None:
                    """Cancel the scope once the connect is blocked."""
                    await initialize_started.wait()
                    scope.cancel()

                canceller = asyncio.create_task(_cancel_once_started())
                await client.connect()
            self.assertTrue(scope.cancelled_caught)
            self.assertEqual(old.exit_count, 1)
            await client.connect()
            self.assertTrue(client.is_connected)
            await client.close(ignore_errors=False)
            await canceller

        self.assertEqual(
            (old.enter_count, old.exit_count, new.enter_count, new.exit_count),
            (1, 1, 1, 1),
        )
        self.assertFalse(client.is_connected)

    async def test_http_client_can_reconnect_after_close(self) -> None:
        """An HTTP client must get a new transport after close()."""
        transports: list[_OneShotTransport] = []

        def create_transport() -> _OneShotTransport:
            """Create and retain a one-shot transport for assertions."""
            transport = _OneShotTransport()
            transports.append(transport)
            return transport

        with patch.object(
            MCPClient,
            "_create_http_client",
            side_effect=create_transport,
        ), patch(
            "agentscope.mcp._mcp_client.SDKClient",
            _FakeClient,
        ):
            client = MCPClient(
                name="reconnect_http",
                is_stateful=True,
                mcp_config=HttpMCPConfig(url="http://unused"),
            )

            await client.connect()
            await client.close()
            await client.connect()
            await client.close()

        self.assertEqual(len(transports), 2)
        self.assertTrue(all(_.enter_count == 1 for _ in transports))

    async def test_close_deletes_session_during_http_handshake(self) -> None:
        """Close releases the session allocated by the initialize headers."""
        await self._assert_http_handshake_delete(cancel_connect=False)

    async def test_cancel_deletes_session_during_http_handshake(self) -> None:
        """Cancelling connect also releases the allocated HTTP session."""
        await self._assert_http_handshake_delete(cancel_connect=True)

    async def _assert_http_handshake_delete(
        self,
        *,
        cancel_connect: bool,
        timeout: float | None = 30.0,
    ) -> None:
        reading_body = asyncio.Event()
        deletes = []
        remaining = []

        class _DeleteBody(httpx2.AsyncByteStream):
            async def __aiter__(self) -> AsyncIterator[bytes]:
                remaining.append(
                    anyio.current_effective_deadline() - anyio.current_time(),
                )
                yield b""

        http = _handshake_http_client(
            reading_body,
            deletes,
            httpx2.Response(200, stream=_DeleteBody()),
        )
        client = MCPClient(
            name="interrupted_http",
            is_stateful=True,
            mcp_config=HttpMCPConfig(
                url="https://test.invalid/mcp",
                timeout=timeout,
            ),
        )
        with patch(
            "agentscope.mcp._mcp_client.create_mcp_http_client",
            return_value=http,
        ):
            async with asyncio.timeout(5):
                connecting = asyncio.create_task(client.connect())
                try:
                    await reading_body.wait()
                    if cancel_connect:
                        connecting.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await connecting
                    else:
                        await client.close(ignore_errors=False)
                        self.assertEqual(deletes, ["pending-session"])
                        with self.assertRaisesRegex(RuntimeError, "closed"):
                            await connecting
                    self.assertEqual(
                        (deletes, client.is_connected, http.is_closed),
                        (["pending-session"], False, True),
                    )
                    self.assertEqual(len(remaining), 1)
                    self.assertAlmostEqual(remaining[0], 30.0, delta=1.0)
                finally:
                    if not connecting.done():
                        connecting.cancel()
                        await asyncio.gather(
                            connecting,
                            return_exceptions=True,
                        )

    async def test_cancelled_discovery_bounds_streaming_delete(self) -> None:
        """A streaming DELETE must not hold the last caller indefinitely."""
        started = asyncio.Event()
        release = asyncio.Event()
        deletes: list[str | None] = []

        http = _handshake_http_client(
            started,
            deletes,
            _dripping_delete(release),
        )
        client = MCPClient(
            name="discovery",
            is_stateful=False,
            mcp_config=HttpMCPConfig(url="https://test.invalid", timeout=0.2),
        )
        scope = anyio.CancelScope()

        async def discover() -> None:
            with scope:
                await client.list_raw_tools()

        with patch(
            "agentscope.mcp._mcp_client.create_mcp_http_client",
            return_value=http,
        ):
            caller = asyncio.create_task(discover())
            try:
                await asyncio.wait_for(started.wait(), 5)
                # pylint: disable-next=protected-access
                discovery = client._discovery_task
                assert discovery is not None
                scope.cancel()
                _, pending = await asyncio.wait((caller, discovery), timeout=1)
                self.assertEqual(pending, set())
                await caller
                self.assertTrue(scope.cancelled_caught)
                self.assertEqual(
                    (deletes, http.is_closed),
                    (["pending-session"], True),
                )
            finally:
                release.set()
                scope.cancel()
                await asyncio.gather(caller, return_exceptions=True)

    async def test_streaming_delete_has_total_time_limit(self) -> None:
        """Frequent response chunks cannot keep the old lifecycle alive."""
        for ignore_errors in (False, True):
            with self.subTest(ignore_errors=ignore_errors):
                await self._assert_delete_timeout(ignore_errors=ignore_errors)

    async def test_unbounded_http_timeout_has_finite_cleanup(self) -> None:
        """Untimed requests still get the default session cleanup deadline."""
        for timeout in (None, float("inf")):
            with self.subTest(timeout=timeout):
                await self._assert_http_handshake_delete(
                    cancel_connect=False,
                    timeout=timeout,
                )

    async def _assert_delete_timeout(self, *, ignore_errors: bool) -> None:
        reading_body = asyncio.Event()
        release = asyncio.Event()
        deletes: list[str | None] = []

        http = _handshake_http_client(
            reading_body,
            deletes,
            _dripping_delete(release),
        )
        client = MCPClient(
            name="dripping",
            is_stateful=True,
            mcp_config=HttpMCPConfig(url="https://test.invalid", timeout=0.2),
        )
        with patch(
            "agentscope.mcp._mcp_client.create_mcp_http_client",
            return_value=http,
        ):
            connecting = asyncio.create_task(client.connect())
            tasks = [connecting]
            try:
                await asyncio.wait_for(reading_body.wait(), 5)
                closing = asyncio.create_task(
                    client.close(ignore_errors=ignore_errors),
                )
                tasks.append(closing)
                _, pending = await asyncio.wait(tasks, timeout=1)
                self.assertEqual(pending, set())
                with self.assertRaisesRegex(TimeoutError, "cleanup timed out"):
                    await connecting
                if ignore_errors:
                    await closing
                else:
                    with self.assertRaises(TimeoutError):
                        await closing
                self.assertEqual(
                    (deletes, client.is_connected, http.is_closed),
                    (["pending-session"], False, True),
                )
            finally:
                release.set()
                if len(tasks) == 1:
                    connecting.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        replacement = AsyncMock()
        with patch.object(
            MCPClient,
            "_create_sdk_client",
            return_value=replacement,
        ):
            await client.connect()
            await client.close(ignore_errors=False)
        replacement.__aexit__.assert_awaited_once()

    async def test_close_during_stdio_process_cleanup(self) -> None:
        """A concurrent close lets the SDK finish reaping the child."""
        await self._assert_stdio_cleanup(cancel_connect=False)

    async def test_cancel_connect_during_stdio_process_cleanup(self) -> None:
        """Caller cancellation also respects the SDK shutdown shield."""
        await self._assert_stdio_cleanup(cancel_connect=True)

    async def _assert_stdio_cleanup(self, *, cancel_connect: bool) -> None:
        """Interrupt a failed handshake during the child's exit grace."""
        server = """import json
import sys
import time

for line in sys.stdin:
    request = json.loads(line)
    error = {"code": -32601, "message": "handshake rejected"}
    response = {"jsonrpc": "2.0", "id": request["id"], "error": error}
    print(json.dumps(response), flush=True)
time.sleep(30)
"""
        client = MCPClient(
            name="failed_stdio",
            is_stateful=True,
            mcp_config=StdioMCPConfig(
                command=sys.executable,
                args=["-u", "-c", server],
            ),
        )
        loop = asyncio.get_running_loop()
        stopping: asyncio.Future[Any] = loop.create_future()
        # Observe the real grace period after the SDK closes stdin.
        # pylint: disable-next=protected-access
        wait_for_exit = stdio._wait_for_process_exit

        async def observe_wait(process: Any, timeout: float) -> bool:
            if not stopping.done():
                stopping.set_result(process)
            return await wait_for_exit(process, timeout)

        with patch.object(
            stdio,
            "_wait_for_process_exit",
            side_effect=observe_wait,
        ):
            connecting = asyncio.create_task(client.connect())
            tasks = [connecting]
            try:
                process = await asyncio.wait_for(asyncio.shield(stopping), 10)
                if cancel_connect:
                    connecting.cancel()
                else:
                    tasks.append(asyncio.create_task(client.close()))
                _, pending = await asyncio.wait(tasks, timeout=8)
                self.assertEqual(pending, set())
                self.assertIsNotNone(process.returncode)
                if cancel_connect:
                    with self.assertRaises(asyncio.CancelledError):
                        await connecting
                else:
                    await tasks[1]
                    with self.assertRaises(Exception) as error:
                        await connecting
                    # AnyIO may wrap the SDK error in nested groups.
                    self.assertIn(
                        "handshake rejected",
                        repr(error.exception),
                    )
            finally:
                if not stopping.done():
                    connecting.cancel()
                elif stopping.result().returncode is None:
                    stopping.result().kill()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_close_interrupts_workspace_registration(self) -> None:
        """A silent handshake is cleaned up without registering the client."""
        handshake_started = asyncio.Event()
        transport = _OneShotTransport()

        class _SilentClient(_FakeClient):
            async def connect(self) -> None:
                handshake_started.set()
                await asyncio.Event().wait()

        with tempfile.TemporaryDirectory() as directory, patch(
            "agentscope.mcp._mcp_client.stdio_client",
            return_value=transport,
        ), patch("agentscope.mcp._mcp_client.SDKClient", _SilentClient):
            workspace = LocalWorkspace(workdir=directory)
            client = MCPClient(
                name="silent",
                is_stateful=True,
                mcp_config=StdioMCPConfig(command="unused"),
            )
            async with asyncio.timeout(5):
                adding = asyncio.create_task(workspace.add_mcp(client))
                await handshake_started.wait()
                await client.close(ignore_errors=False)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    await adding
                self.assertEqual(await workspace.list_mcps(), [])

        self.assertEqual(
            (client.is_connected, transport.enter_count, transport.exit_count),
            (False, 1, 1),
        )

    async def test_close_after_sdk_entry_before_connect_returns(self) -> None:
        """Closing a newly entered session must not publish a dead client."""
        entered = asyncio.Event()
        sdk = AsyncMock()
        client = MCPClient(
            name="close_after_entry",
            is_stateful=True,
            mcp_config=StdioMCPConfig(command="unused"),
        )

        async def enter() -> Any:
            entered.set()
            return sdk

        sdk.__aenter__.side_effect = enter
        with patch.object(MCPClient, "_create_sdk_client", return_value=sdk):
            async with asyncio.timeout(5):
                connecting = asyncio.create_task(client.connect())
                await entered.wait()
                await client.close(ignore_errors=False)
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    await connecting

        sdk.__aexit__.assert_awaited_once()
        self.assertFalse(client.is_connected)

    async def test_close_before_lifecycle_starts(self) -> None:
        """Both callers settle even if the SDK task never enters its body."""
        client = MCPClient(
            name="immediate_close",
            is_stateful=True,
            mcp_config=StdioMCPConfig(command="unused"),
        )
        sdk = AsyncMock()
        with patch.object(MCPClient, "_create_sdk_client", return_value=sdk):
            async with asyncio.timeout(5):
                connecting = asyncio.create_task(client.connect())
                closing = asyncio.create_task(client.close())
                await closing
                with self.assertRaisesRegex(RuntimeError, "closed"):
                    await connecting
                await client.connect()
                await client.close(ignore_errors=False)

        self.assertEqual(
            (sdk.__aenter__.await_count, sdk.__aexit__.await_count),
            (1, 1),
        )

    async def test_concurrent_close_during_handshake_preserves_replacement(
        self,
    ) -> None:
        """A failed handshake and both closers leave a retry usable."""
        started = asyncio.Event()
        unwinding = asyncio.Event()
        finish_cleanup = asyncio.Event()
        client = MCPClient(
            name="retry",
            is_stateful=True,
            mcp_config=StdioMCPConfig(command="unused"),
        )

        async def failed_handshake() -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                with anyio.CancelScope(shield=True):
                    unwinding.set()
                    await finish_cleanup.wait()
                raise RuntimeError("handshake failed") from exc

        old, new = AsyncMock(), AsyncMock()
        old.__aenter__.side_effect = failed_handshake
        with patch.object(
            MCPClient,
            "_create_sdk_client",
            side_effect=[old, new],
        ):
            async with asyncio.timeout(5):
                connecting = asyncio.create_task(client.connect())
                await started.wait()
                retrying = asyncio.create_task(_close_then_reconnect(client))
                await unwinding.wait()
                closing = asyncio.create_task(
                    client.close(ignore_errors=False),
                )
                finish_cleanup.set()
                with self.assertRaisesRegex(RuntimeError, "handshake failed"):
                    await closing
                with self.assertRaisesRegex(RuntimeError, "handshake failed"):
                    await connecting
                await retrying
                self.assertTrue(client.is_connected)
                await client.close(ignore_errors=False)

        new.__aexit__.assert_awaited_once()


class MCPClientLifecycleErrorTest(IsolatedAsyncioTestCase):
    """Report handshake, teardown, and background failures to their callers."""

    async def test_rejected_handshake_survives_delete_timeout(self) -> None:
        """Connect reports rejection while strict close reports its timeout."""
        for strict_close in (False, True):
            with self.subTest(strict_close=strict_close):
                await self._assert_rejected_handshake(strict_close)

    async def _assert_rejected_handshake(self, strict_close: bool) -> None:
        deleting = asyncio.Event()

        async def respond(request: httpx2.Request) -> httpx2.Response:
            if request.method == "DELETE":
                deleting.set()
                await asyncio.Event().wait()
            message = json.loads(request.content)
            if message["method"] != "initialize":
                return httpx2.Response(404)
            return httpx2.Response(
                200,
                headers={"Mcp-Session-Id": "rejected-session"},
                json={
                    "jsonrpc": "2.0",
                    "id": message["id"],
                    "error": {"code": -32602, "message": "rejected"},
                },
            )

        client = MCPClient(
            name="rejected",
            is_stateful=True,
            mcp_config=HttpMCPConfig(url="https://test.invalid", timeout=0.2),
        )
        http = httpx2.AsyncClient(transport=httpx2.MockTransport(respond))
        with patch(
            "agentscope.mcp._mcp_client.create_mcp_http_client",
            return_value=http,
        ):
            async with asyncio.timeout(5):
                connecting = asyncio.create_task(client.connect())
                await deleting.wait()
                diagnostic = (
                    "MCP 'rejected' HTTP session cleanup "
                    "timed out after 0.2 seconds."
                )
                if strict_close:
                    with self.assertRaises(TimeoutError) as timeout:
                        await client.close(ignore_errors=False)
                    self.assertEqual(str(timeout.exception), diagnostic)
                with self.assertRaises(ExceptionGroup) as raised:
                    await connecting
        unmatched = raised.exception.split(
            lambda exc: isinstance(exc, MCPError) and exc.code == -32602,
        )[1]
        self.assertIsNone(unmatched)
        self.assertEqual(raised.exception.__notes__, [diagnostic])
        self.assertEqual((http.is_closed, client.is_connected), (True, False))

    async def test_background_transport_failure_is_logged(self) -> None:
        """A connected SDK failure is logged before the client is released."""
        fail = asyncio.Event()
        failure = OSError("connection lost")

        async def fail_transport() -> None:
            await fail.wait()
            raise failure

        @asynccontextmanager
        async def session() -> AsyncIterator[Any]:
            async with anyio.create_task_group() as group:
                group.start_soon(fail_transport)
                yield AsyncMock()

        client = MCPClient(
            name="lost_transport",
            is_stateful=True,
            mcp_config=StdioMCPConfig(command="unused"),
        )
        with patch.object(
            MCPClient,
            "_create_sdk_client",
            side_effect=[session(), AsyncMock()],
        ):
            async with asyncio.timeout(5):
                await client.connect()
                with self.assertLogs("as", level="ERROR") as captured:
                    fail.set()
                    while client.is_connected:
                        await asyncio.sleep(0)
                await client.connect()
                await client.close(ignore_errors=False)

        self.assertEqual(len(captured.records), 1)
        record = captured.records[0]
        self.assertIn(client.name, record.getMessage())
        assert record.exc_info is not None
        logged = record.exc_info[1]
        assert isinstance(logged, ExceptionGroup)
        self.assertEqual(logged.exceptions, (failure,))
