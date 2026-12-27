# -*- coding: utf-8 -*-
"""Resolve native DashScope endpoints from credential URLs."""
import re
from typing import Any
from urllib.parse import parse_qsl, urlsplit

from ._dashscope import DashScopeCredential


def _split_dashscope_query(options: dict[str, Any]) -> None:
    """Move query pairs out of the SDK base address before path assembly."""
    address = options.get("base_address")
    if not address or ("?" not in address and "#" not in address):
        return

    # The SDK appends the service path to base_address verbatim.
    endpoint = urlsplit(address)
    options["base_address"] = endpoint._replace(
        query="",
        fragment="",
    ).geturl()
    if not endpoint.query:
        return

    from dashscope.version import __version__

    # Older SDKs put extra_url_parameters in the request body.
    release = re.match(r"1\.20\.(\d+)", __version__)
    if release and int(release[1]) < 13:
        raise ValueError(
            "Endpoint query parameters require dashscope>=1.20.13",
        )
    query = parse_qsl(endpoint.query, keep_blank_values=True)
    extra = options.get("extra_url_parameters") or {}
    query.extend(extra.items() if isinstance(extra, dict) else extra)
    options["extra_url_parameters"] = query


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
