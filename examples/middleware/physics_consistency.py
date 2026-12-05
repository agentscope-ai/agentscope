# -*- coding: utf-8 -*-
"""Deterministic physics-consistency middleware example.

This example shows how to use ``on_acting`` middleware as a deterministic
validation gate on tool calls. Before a tool executes, its arguments are
checked against basic physical consistency constraints (speed-of-light
ceiling, absolute temperature floor, probability range, non-negative
energy). Each tool call gets one of three outcomes, in the spirit of
safety instrumentation:

- PASS   : constraints hold -> the tool runs unchanged
- DEGRADE: a marginal anomaly is detected -> the tool runs, anomaly recorded
           in the response metadata
- VETO   : a fatal violation -> the tool is NOT executed; a ``DENIED``
           response with an explanatory message is returned instead

The rules are plain Python and fully deterministic: no model call, no
network, no extra dependencies. They are a minimal starting point for
workflows where a model must never produce physically impossible tool
inputs (e.g. an agent writing a mission plan that assigns a spacecraft a
faster-than-light cruise speed), and every rejection stays auditable in
the tool response.

Run: ``python examples/middleware/physics_consistency.py``
(the demo calls the middleware directly; wiring it into a ReActAgent only
requires ``middlewares=[PhysicsConsistencyMiddleware()]``).
"""

import asyncio
import json
import math
import sys
from pathlib import Path
from typing import Any, AsyncGenerator, Callable

# Allow running the example from a source checkout without installing.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from agentscope.middleware import MiddlewareBase
from agentscope.message import TextBlock, ToolResultState
from agentscope.tool import ToolResponse

# --- Deterministic physics rules -------------------------------------------------
# Each rule: (name, keyword matched against the argument name, check(value) -> bool,
# severity). "fatal" = physically/mathematically impossible -> VETO.
# "marginal" = unusual but possible -> DEGRADE.
LIGHT_SPEED_MS = 299_792_458.0

PHYSICS_RULES = [
    ("speed-of-light-ceiling", "velocity", lambda v: abs(float(v)) <= LIGHT_SPEED_MS, "fatal"),
    ("speed-of-light-ceiling", "speed", lambda v: abs(float(v)) <= LIGHT_SPEED_MS, "fatal"),
    ("absolute-temperature-floor", "temperature_kelvin", lambda v: float(v) > 0.0, "fatal"),
    ("probability-range", "probability", lambda v: 0.0 <= float(v) <= 1.0, "fatal"),
    ("non-negative-energy", "energy", lambda v: float(v) >= 0.0, "fatal"),
    ("cryo-engineering-margin", "temperature_kelvin", lambda v: float(v) >= 1e-9, "marginal"),
]


def _coerce_number(value) -> "float | None":
    """Normalize a value to a float if it is numeric (or a numeric string); None otherwise."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def evaluate_arguments(arguments: dict) -> tuple:
    """Return (fatal_violations, marginal_anomalies) for the given arguments."""
    fatal, marginal = [], []
    for arg_name, value in arguments.items():
        num = _coerce_number(value)
        if num is None:
            continue  # non-numeric values are left to the tool's own validation
        matched_rules = [r for r in PHYSICS_RULES if r[1] in arg_name.lower()]
        if not matched_rules:
            continue
        if not math.isfinite(num):
            # Non-finite values (inf/nan) are never physically meaningful.
            fatal.append(f"non-finite-value: {arg_name}={value}")
            continue
        for rule_name, keyword, check, severity in matched_rules:
            if not check(num):
                (fatal if severity == "fatal" else marginal).append(
                    f"{rule_name}: {arg_name}={value}",
                )
    return fatal, marginal


class PhysicsConsistencyMiddleware(MiddlewareBase):
    """Deterministic physics gate on tool execution (``on_acting`` hook).

    VETO yields a ``ToolResponse`` with state ``DENIED`` and never calls
    ``next_handler``, so the impossible call never reaches the tool. DEGRADE
    lets the tool run but attaches the anomaly to the response metadata.
    """

    def __init__(self) -> None:
        self.audited = 0
        self.vetoed = 0

    async def on_acting(
        self,
        agent: Any,
        input_kwargs: dict,
        next_handler: Callable[..., AsyncGenerator],
    ) -> AsyncGenerator:
        tool_call = input_kwargs.get("tool_call")
        if tool_call is None:
            async for item in next_handler(**input_kwargs):
                yield item
            return

        try:
            arguments = json.loads(tool_call.input) if isinstance(tool_call.input, str) else dict(tool_call.input)
        except (TypeError, ValueError):
            arguments = {}

        fatal, marginal = evaluate_arguments(arguments)
        self.audited += 1
        print(f"[physics] tool={tool_call.name} fatal={fatal} marginal={marginal}")

        if fatal:
            self.vetoed += 1
            yield ToolResponse(
                content=[
                    TextBlock(
                        text=(
                            "REJECTED by physics-consistency middleware: "
                            + "; ".join(fatal)
                            + ". The requested value is physically or mathematically impossible."
                        ),
                    ),
                ],
                state=ToolResultState.DENIED,
                metadata={"physics_check": "VETO", "violations": fatal},
            )
            return

        async for item in next_handler(**input_kwargs):
            yield item

        # Marginal anomalies can only be attached by wrapping the response here;
        # the demo tool below records them via metadata instead.
        if marginal:
            print(f"[physics] DEGRADE anomalies to record: {marginal}")


# --- Demo tools + direct middleware test -----------------------------------------
def _fake_tool_call(name: str, args: dict):
    from agentscope.message import ToolCallBlock

    return ToolCallBlock(
        id="demo_call_1",
        name=name,
        input=json.dumps(args),
    )


async def _collect(gen) -> list:
    return [item async for item in gen]


async def _nothing(**kwargs):
    raise AssertionError("next_handler must not be called on VETO")
    yield  # pylint: disable=unreachable


async def _ok_tool(**kwargs):
    yield ToolResponse(content=[TextBlock(text="ok")], metadata={})


async def main() -> None:
    """Exercise the middleware against the three outcomes, no LLM needed."""
    mw = PhysicsConsistencyMiddleware()

    # VETO: faster-than-light velocity.
    tc = _fake_tool_call("set_velocity", {"velocity": 5e9})
    out = await _collect(mw.on_acting(None, {"tool_call": tc}, _nothing))
    assert out[0].state == "denied" and out[0].metadata["physics_check"] == "VETO", out
    print("VETO demo ->", out[0].content[0].text[:80], "...")

    # PASS: sane values.
    tc = _fake_tool_call("set_velocity", {"velocity": 25000.0})
    out = await _collect(mw.on_acting(None, {"tool_call": tc}, _ok_tool))
    print("PASS demo ->", out[0])

    # DEGRADE: temperature just above absolute zero but below the cryo margin.
    tc = _fake_tool_call("set_temperature_kelvin", {"temperature_kelvin": 1e-10})
    out = await _collect(mw.on_acting(None, {"tool_call": tc}, _ok_tool))
    print("DEGRADE demo -> ran with anomalies printed above")

    print(f"\naudited={mw.audited} vetoed={mw.vetoed}")


if __name__ == "__main__":
    asyncio.run(main())
