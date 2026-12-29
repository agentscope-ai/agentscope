# -*- coding: utf-8 -*-
"""The credential module."""

from ._base import CredentialBase
from ._anthropic import AnthropicCredential
from ._atlascloud import AtlasCloudCredential
from ._dashscope import DashScopeCredential
from ._deepseek import DeepSeekCredential
from ._gemini import GeminiCredential
from ._minimax import MiniMaxCredential
from ._moonshot import MoonshotCredential
from ._ollama import OllamaCredential
from ._openai import OpenAICredential
from ._openai_oauth._credential import (
    HuggingFaceOAuthCredential,
    OAuthCredential,
    OpenAIOAuthCredential,
    OpenRouterOAuthCredential,
)
from ._typesafe import TypeSafeCredential
from ._xai import XAICredential
from ._volcengine import VolcengineCredential
from ._zhipu import ZhipuCredential
from ._factory import CredentialFactory


__all__ = [
    "CredentialBase",
    "AnthropicCredential",
    "AtlasCloudCredential",
    "DashScopeCredential",
    "DeepSeekCredential",
    "GeminiCredential",
    "MiniMaxCredential",
    "MoonshotCredential",
    "OllamaCredential",
    "OpenAICredential",
    "HuggingFaceOAuthCredential",
    "OAuthCredential",
    "OpenAIOAuthCredential",
    "OpenRouterOAuthCredential",
    "TypeSafeCredential",
    "XAICredential",
    "VolcengineCredential",
    "ZhipuCredential",
    "CredentialFactory",
]
