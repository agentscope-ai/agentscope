# -*- coding: utf-8 -*-
"""Measure SDK observations with and without in-memory history."""
import asyncio
import tracemalloc
from array import array
from copy import deepcopy
from statistics import median
from time import perf_counter

from utils import MockModel

from agentscope.agent import Agent, InMemoryJournal
from agentscope.agent._metadata import copy_runtime_metadata
from agentscope.message import Base64Source, DataBlock, Msg, UserMsg
from agentscope.state import AgentState


def _agent(context: list[Msg], enabled: bool) -> Agent:
    """Start each run with an independent working context and journal."""
    return Agent(
        "assistant",
        "test",
        MockModel(),
        state=AgentState(context=list(context)),
        journal=InMemoryJournal() if enabled else None,
    )


async def _measure(context: list[Msg], enabled: bool) -> float:
    """Exclude agent construction, baseline import and two warm-up runs."""
    message = UserMsg("u", "y" * 128)
    elapsed = []
    for _ in range(9):
        agent = _agent(context, enabled)
        start = perf_counter()
        await agent.observe(message)
        elapsed.append((perf_counter() - start) * 1000)
    return median(elapsed[2:])


async def _series(context: list[Msg], count: int, enabled: bool) -> None:
    """Time consecutive writes and trace Python allocations separately."""
    messages = [UserMsg("u", "y" * 128) for _ in range(count)]
    agent = _agent(context, enabled)
    start = perf_counter()
    for message in messages:
        await agent.observe(message)
    elapsed = (perf_counter() - start) * 1000

    agent = _agent(context, enabled)
    tracemalloc.start()
    try:
        for message in messages:
            await agent.observe(message)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(
        f"{len(context)},{count},{enabled},{elapsed:.3f},"
        f"{peak / (1024 * 1024):.3f}",
    )


def _measure_buffers() -> None:
    """Compare one 1 MiB metadata copy without including buffer creation."""
    size = 1024 * 1024
    print("buffer,bytes,deepcopy_ms,metadata_copy_ms")
    for name, buffer in (
        ("bytearray", bytearray(size)),
        ("memoryview_ro", memoryview(bytes(size))),
        ("memoryview_rw", memoryview(bytearray(size))),
        ("array_B", array("B", [1]) * size),
        ("array_I", array("I", [500]) * (size // array("I").itemsize)),
    ):
        data = {"v": buffer}
        times = []
        for clone in (deepcopy, copy_runtime_metadata):
            if clone is deepcopy and isinstance(buffer, memoryview):
                times.append("n/a")
                continue
            samples = []
            for _ in range(9):
                start = perf_counter()
                result = clone(data)
                samples.append((perf_counter() - start) * 1000)
                assert result == data and result["v"] is not buffer
            times.append(f"{median(samples[2:]):.3f}")
        print(f"{name},{size},{times[0]},{times[1]}")


async def main() -> None:
    """Report single-write latency, series costs and logical payload sizes."""
    _measure_buffers()
    attachment = UserMsg(
        "u",
        [
            DataBlock(
                source=Base64Source(
                    data="A" * (1024 * 1024),
                    media_type="image/png",
                ),
            ),
        ],
    )
    print("messages,base64_mib,off_ms,on_ms")
    for size, media in ((10, 0), (100, 0), (1000, 0), (10, 1)):
        context = [UserMsg("u", "x" * 128) for _ in range(size)]
        if media:
            context.append(attachment)
        off = await _measure(context, False)
        on = await _measure(context, True)
        print(f"{size},{media},{off:.3f},{on:.3f}")

    print("messages,writes,journal,total_ms,peak_python_mib")
    for size, count in ((0, 100), (1000, 10)):
        context = [UserMsg("u", "x" * 128) for _ in range(size)]
        for enabled in (False, True):
            await _series(context, count, enabled)

    journal = InMemoryJournal()
    agent = Agent("assistant", "test", MockModel(), journal=journal)
    await agent.observe(attachment)
    for entry in journal.read_commits()[0].entries:
        print(f"{entry.kind} bytes: {len(entry.payload_json.encode())}")
    snapshot = journal.load_head().state.model_dump_json()
    print(f"head bytes: {len(snapshot.encode())}")


if __name__ == "__main__":
    asyncio.run(main())
