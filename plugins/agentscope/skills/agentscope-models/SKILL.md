---
name: agentscope-models
description: Configure AgentScope chat models and credentials (DashScope, OpenAI, Anthropic, Gemini, Ollama, and others). Use when wiring models, streaming, or provider extras.
---

# AgentScope chat models

Every chat model takes a **credential** object and a `model` id. Do not
pass formatters into `Agent`; providers pick a default formatter on the
model.

## Pattern

```python
import os

from agentscope.credential import DashScopeCredential, OpenAICredential
from agentscope.model import DashScopeChatModel, OpenAIChatModel

dash = DashScopeChatModel(
    credential=DashScopeCredential(api_key=os.environ["DASHSCOPE_API_KEY"]),
    model="qwen3.6-plus",
    stream=True,
)

openai = OpenAIChatModel(
    credential=OpenAICredential(api_key=os.environ["OPENAI_API_KEY"]),
    model="gpt-4.1",
    stream=True,
)
```

Attach to an agent with `Agent(..., model=dash)`.

## Providers (SDK exports)

| Model class | Credential | Typical env |
|---|---|---|
| `DashScopeChatModel` | `DashScopeCredential` | `DASHSCOPE_API_KEY` |
| `OpenAIChatModel` / `OpenAIResponseModel` | `OpenAICredential` | `OPENAI_API_KEY` |
| `AnthropicChatModel` | `AnthropicCredential` | `ANTHROPIC_API_KEY` |
| `GeminiChatModel` | `GeminiCredential` | needs `agentscope[model-gemini]` |
| `OllamaChatModel` | `OllamaCredential` | needs `agentscope[model-ollama]` |
| `DeepSeekChatModel` | `DeepSeekCredential` | provider key |
| `MoonshotChatModel` | `MoonshotCredential` | provider key |
| `VolcengineChatModel` | `VolcengineCredential` | provider key |
| `XAIChatModel` | `XAICredential` | needs `agentscope[model-xai]` |
| `MiniMaxChatModel` | `MiniMaxCredential` | provider key |

`CredentialFactory` can build credentials from config dicts when wiring
the service layer.

## Streaming and replies

- Set `stream=True` for console/`reply_stream` UX.
- Final text: `(await agent.reply(msg)).get_text_content()`.
- Multimodal user content uses `TextBlock` + `DataBlock` with
  `URLSource`/`Base64Source` and a `media_type`; pick a model that
  supports that media.

## Extras and routing

- Optional provider SDKs are **not** in the base install. Install the
  matching extra from `pyproject.toml` (`model-gemini`, `model-ollama`,
  `model-xai`, or `models`).
- Model routing middleware
  (`ModelRouterMiddleware` in docs / middleware package) can choose a
  model per reply when multiple models are configured.

## Where to look

- `src/agentscope/model/` — chat model implementations
- `src/agentscope/credential/` — credentials
- `examples/console/main.py` — DashScope + stream
- Docs: https://docs.agentscope.io/latest/en/building-blocks/model/overview
