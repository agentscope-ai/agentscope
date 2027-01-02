# -*- coding: utf-8 -*-
"""Unit tests for _get_bytes_from_web_url."""
from unittest.mock import MagicMock, patch
import unittest

import requests

from agentscope._utils._common import _get_bytes_from_web_url


class GetBytesFromWebUrlTest(unittest.TestCase):
    """Tests for _get_bytes_from_web_url timeout and retry behavior."""

    def test_passes_default_timeout(self) -> None:
        """requests.get receives a default timeout so calls cannot hang."""
        mock_response = MagicMock()
        mock_response.content = b"hello"
        mock_response.raise_for_status.return_value = None

        with patch("requests.get", return_value=mock_response) as mock_get:
            result = _get_bytes_from_web_url("https://example.com/file.txt")

        self.assertEqual(result, "hello")
        mock_get.assert_called_once_with(
            "https://example.com/file.txt",
            timeout=30.0,
        )

    def test_passes_custom_timeout_and_retries_on_timeout(self) -> None:
        """Custom timeout is forwarded and transient Timeout errors retry."""
        mock_response = MagicMock()
        mock_response.content = b"ok"
        mock_response.raise_for_status.return_value = None

        with patch(
            "requests.get",
            side_effect=[requests.Timeout("timed out"), mock_response],
        ) as mock_get:
            result = _get_bytes_from_web_url(
                "https://example.com/data",
                max_retries=2,
                timeout=5.0,
            )

        self.assertEqual(result, "ok")
        self.assertEqual(mock_get.call_count, 2)
        for call in mock_get.call_args_list:
            self.assertEqual(call.kwargs.get("timeout"), 5.0)
