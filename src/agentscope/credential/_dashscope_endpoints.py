# -*- coding: utf-8 -*-
"""Resolve native DashScope endpoints from credential URLs."""
from urllib.parse import urlsplit

from ._dashscope import _DASHSCOPE_BASE_URL, DashScopeCredential

# Hosts whose WebSocket route can be derived from the credential base URL.
_OFFICIAL_HOSTS = frozenset(
    {
        "dashscope.aliyuncs.com",
        "dashscope-intl.aliyuncs.com",
        "dashscope-us.aliyuncs.com",
    },
)


def _qwen_http_url(credential: DashScopeCredential, path: str) -> str:
    """Share Qwen enrollment/synthesis routing without changing SDK globals."""
    if "base_url" in credential.model_fields_set:
        return _dashscope_url(credential.base_url, path)

    import dashscope

    parsed = urlsplit(dashscope.base_http_api_url)
    return parsed._replace(
        path=parsed.path.rstrip("/") + path.removeprefix("/api/v1"),
        fragment="",
    ).geturl()


def _dashscope_url(
    base_url: str,
    path: str,
    *,
    websocket: bool = False,
) -> str:
    """Replace the API suffix, preserving the host and proxy path prefix."""
    parsed = urlsplit(base_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("DashScope base_url must be an absolute HTTP(S) URL")
    prefix = parsed.path.rstrip("/")
    for suffix in ("/compatible-mode/v1", "/api/v1"):
        if prefix.endswith(suffix):
            prefix = prefix[: -len(suffix)]
            break
    scheme = parsed.scheme
    if websocket:
        scheme = "wss" if scheme == "https" else "ws"
    return parsed._replace(
        scheme=scheme,
        path=prefix + path,
        fragment="",
    ).geturl()


def _dashscope_websocket_url(
    credential: DashScopeCredential,
    path: str,
) -> str | None:
    """Resolve the WebSocket endpoint selected by a DashScope credential.

    ``credential.websocket_url`` takes precedence. Non-default official
    endpoints and gateways whose base URL ends with a standard API suffix
    derive the WebSocket route from ``base_url``, keeping the host and any
    proxy path prefix. The default base URL and other gateway layouts
    return ``None`` so the caller keeps the SDK's environment/global
    WebSocket configuration.

    Args:
        credential (`DashScopeCredential`):
            The credential holding the endpoint configuration.
        path (`str`):
            The native WebSocket route on the resolved host, e.g.
            ``"/api-ws/v1/inference"``.

    Returns:
        `str | None`:
            The WebSocket URL to use explicitly, or ``None`` to leave the
            endpoint to the SDK.
    """
    if credential.websocket_url is not None:
        return credential.websocket_url

    base_url = credential.base_url.rstrip("/")
    parsed = urlsplit(base_url)
    official = parsed.hostname in _OFFICIAL_HOSTS or (
        parsed.hostname or ""
    ).endswith(".maas.aliyuncs.com")
    standard_path = parsed.path.rstrip("/").endswith(
        ("/compatible-mode/v1", "/api/v1"),
    )
    if base_url != _DASHSCOPE_BASE_URL and (official or standard_path):
        return _dashscope_url(base_url, path, websocket=True)
    return None
