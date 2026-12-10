# -*- coding: utf-8 -*-
"""The error raised for skill writes on behalf of a deleted agent."""


class AgentPurgedError(LookupError):
    """The agent's skills were purged, so its partition stays gone.

    Raised by a skill install or removal that names an agent the
    workspace has already purged, including one that was in flight
    when the purge ran.
    """
