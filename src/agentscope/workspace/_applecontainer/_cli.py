# -*- coding: utf-8 -*-
"""Subprocess lifecycle for the Apple Container CLI."""

import asyncio


async def run_container_cli(
    *args: str,
    timeout: float | None = None,
) -> tuple[int | None, bytes, bytes]:
    """Run a container command and reap it on cancellation or timeout.

    Args:
        *args (`str`): Arguments to pass to the container CLI.
        timeout (`float | None`, optional): Seconds to wait for output.

    Returns:
        `tuple[int | None, bytes, bytes]`:
            The process return code, stdout, and stderr.
    """
    process = await asyncio.create_subprocess_exec(
        "container",
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        stdout, stderr = await asyncio.wait_for(
            process.communicate(),
            timeout=timeout,
        )
    except (asyncio.CancelledError, asyncio.TimeoutError):
        await _kill_and_drain(process)
        raise
    return process.returncode, stdout, stderr


async def _kill_and_drain(process: asyncio.subprocess.Process) -> None:
    """Reap the CLI even if cancellation is repeated during cleanup."""
    if process.returncode is None:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    cleanup = asyncio.create_task(process.communicate())
    cancelled = False
    while not cleanup.done():
        try:
            await asyncio.shield(cleanup)
        except asyncio.CancelledError:
            cancelled = True
    cleanup.result()
    if cancelled:
        raise asyncio.CancelledError
