# -*- coding: utf-8 -*-
"""WebSocket endpoints shared by the OpenAI Realtime and Live adapters."""
from urllib.parse import unquote_plus, urlencode, urlsplit

_OPENAI_BASE_URL = "https://api.openai.com/v1"


def _openai_ws_url(
    base_url: str | None,
    endpoint: str,
    *,
    model: str | None = None,
) -> str:
    """Append an endpoint to the base path, preserving gateway parameters."""
    parts = urlsplit(base_url or _OPENAI_BASE_URL)
    scheme = {"http": "ws", "https": "wss"}.get(parts.scheme, parts.scheme)
    query = parts.query
    if model is not None:
        # Keep raw gateway fields, including empty ones. Replace the first
        # model in place and discard any additional model fields.
        fields = []
        encoded = urlencode({"model": model})
        replaced = False
        for field in query.split("&") if query else ():
            if unquote_plus(field.partition("=")[0]) != "model":
                fields.append(field)
            elif not replaced:
                fields.append(encoded)
                replaced = True
        if not replaced:
            fields.append(encoded)
        query = "&".join(fields)
    return parts._replace(
        scheme=scheme,
        path=parts.path.rstrip("/") + endpoint,
        query=query,
        fragment="",  # WebSocket URIs cannot include fragments.
    ).geturl()
