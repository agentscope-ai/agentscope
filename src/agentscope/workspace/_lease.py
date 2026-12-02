# -*- coding: utf-8 -*-
"""Lease contracts shared by remote sandbox workspaces."""


class SandboxLeaseLost(RuntimeError):
    """The sandbox was reclaimed before the operation."""

    status_code = 404


def validate_renew_interval(
    timeout_seconds: int,
    renew_interval_seconds: float | None,
) -> None:
    """An explicit renewal interval must fit within one sandbox lease."""
    if (
        renew_interval_seconds is not None
        and not 0 <= renew_interval_seconds < timeout_seconds
    ):
        raise ValueError(
            "renew_interval_seconds must be non-negative and shorter "
            "than timeout_seconds",
        )
