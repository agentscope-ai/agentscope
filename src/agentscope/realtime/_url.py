# -*- coding: utf-8 -*-
"""WebSocket URL construction helpers for realtime model adapters."""
from urllib.parse import parse_qsl, quote, urlencode, urlsplit, urlunsplit

_OPENAI_BASE_URL = "https://api.openai.com/v1"
_WS_SCHEME_MAP = {
    "http": "ws",
    "https": "wss",
    "ws": "ws",
    "wss": "wss",
}


def build_openai_websocket_url(
    base_url: str | None,
    endpoint_path: str,
    model: str | None = None,
) -> str:
    """Build an OpenAI WebSocket endpoint URL from a credential base URL.

    Converts only the URL scheme (``http`` -> ``ws``, ``https`` -> ``wss``,
    preserving ``ws``/``wss`` case-insensitively), appends ``endpoint_path``
    to the URL path before any query string, preserves gateway query
    parameters, strips fragments, and optionally appends a single encoded
    ``model`` query parameter.

    Args:
        base_url (`str | None`):
            Optional custom HTTP(S) or WS(S) base URL. Defaults to
            ``https://api.openai.com/v1`` when ``None`` or blank.
        endpoint_path (`str`):
            Endpoint path to append (for example ``"/realtime"`` or
            ``"/live/sessions"``).
        model (`str | None`, optional):
            Optional model query parameter. When provided, any existing
            ``model`` query parameter in ``base_url`` is replaced so only
            one encoded ``model`` parameter is sent.

    Returns:
        `str`:
            Normalized ``ws://`` or ``wss://`` URL without fragments.

    Raises:
        `ValueError`:
            If ``base_url`` has an unsupported scheme or no host.
    """
    raw = (
        _OPENAI_BASE_URL
        if base_url is None or not base_url.strip()
        else base_url.strip()
    )
    parsed = urlsplit(raw)
    scheme = _WS_SCHEME_MAP.get(parsed.scheme)
    if scheme is None or not parsed.netloc:
        raise ValueError(f"Invalid OpenAI base_url: {raw!r}.")

    suffix = "/" + endpoint_path.lstrip("/")
    path = f"{parsed.path.rstrip('/')}{suffix}"

    if model is not None:
        query_items = parse_qsl(parsed.query, keep_blank_values=True)
        if any(key == "model" for key, _ in query_items):
            filtered = [
                (key, value) for key, value in query_items if key != "model"
            ]
            filtered.append(("model", model))
            query = urlencode(filtered, quote_via=quote)
        else:
            model_param = urlencode({"model": model}, quote_via=quote)
            base_query = parsed.query.strip("&")
            query = (
                f"{base_query}&{model_param}" if base_query else model_param
            )
    else:
        query = parsed.query

    return urlunsplit((scheme, parsed.netloc, path, query, ""))
