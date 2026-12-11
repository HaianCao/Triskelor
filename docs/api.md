# Server API and Terminal Chat

- [Starting the Server](#starting-the-server)
- [Endpoints Overview](#endpoints-overview)
- [Quick Examples](#quick-examples)
- [Endpoint Details](#endpoint-details)
- [Reasoning Effort and Sampling](#reasoning-effort-and-sampling)
- [Images and Video](#images-and-video)
- [Prompt and Prefix Caching](#prompt-and-prefix-caching)
- [HTTP Status Codes](#http-status-codes)
- [Security](#security)
- [Terminal Chat](#terminal-chat)

---

## Starting the Server

```powershell
.\build\triskelor.exe models\triskelor\qwen4-35b-a3b --serve --npu models\triskelor\npu --mtp --max-ctx 131072
```

By default the server listens on `http://127.0.0.1:8000`. One request executes at a time; concurrent requests wait in a FIFO queue (`--max-queue`, default `16`). If a client disconnects mid-stream, generation stops immediately.

## Endpoints Overview

| Method | Path | Compatibility | Purpose |
|---|---|---|---|
| `GET` | `/` | Built-in UI | Browser chat page (text, images/video, thinking ticker, `cache_prompt`) |
| `GET` | `/health` | General | Liveness check (`{"status": "ok"}`) |
| `GET` | `/v1/models` | OpenAI / Anthropic | Active model metadata and `max_model_len` |
| `POST` | `/v1/chat/completions` | OpenAI | Chat completions (text, images, video, tools, streaming) |
| `POST` | `/v1/responses` | OpenAI | Responses API with `previous_response_id` state (last 64 kept) |
| `POST` | `/v1/messages` | Anthropic | Messages API (text, base64 images, `tool_use`, `thinking`) |
| `POST` | `/v1/messages/count_tokens` | Anthropic | Count prompt tokens for a Messages payload |

![Triskelor API request and streaming sequence](../assets/api-sequence.svg)

---

## Quick Examples

### OpenAI Chat Completions (`curl`)

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [
      {"role": "user", "content": "Explain how Gated DeltaNet differs from softmax attention."}
    ],
    "reasoning_effort": "low",
    "max_tokens": 512,
    "stream": true
  }'
```

### OpenAI Python SDK (Text + Image)

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local")

with open("photo.png", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

resp = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe what is in this image."},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
        ],
    }],
    extra_body={"reasoning_effort": "low", "cache_prompt": True},
)
print(resp.choices[0].message.content)
```

### OpenAI Responses (`curl`)

```bash
curl http://127.0.0.1:8000/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b",
    "input": "Write a one-line PowerShell command to list the 5 largest files.",
    "reasoning": {"effort": "low"},
    "max_output_tokens": 256
  }'
```

### Anthropic Messages (`curl`)

```bash
curl http://127.0.0.1:8000/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "qwen4-35b-a3b",
    "max_tokens": 512,
    "thinking": {"type": "enabled", "budget_tokens": 2048},
    "messages": [
      {"role": "user", "content": "Summarize the benefits of speculative decoding."}
    ]
  }'
```

---

## Endpoint Details

### `POST /v1/chat/completions`

| Category | Supported |
|---|---|
| Roles | `system`, `developer`, `user`, `assistant`, `tool` |
| Content types | String, or content part list: `text`, `image_url`, `video_url` |
| History fields | `reasoning_content` and `tool_calls` on previous assistant turns |
| Output fields | Split into `reasoning_content`, `content`, and schema-typed `tool_calls` |
| Tools | Function `tools` (injected into first system message) |
| Sampling | `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed` |
| Length & stop | `max_tokens`, `max_completion_tokens`, `stop` |
| Streaming | `stream`, `stream_options.include_usage` |
| Reasoning | `reasoning_effort`, or `chat_template_kwargs` (`reasoning_effort`, `enable_thinking`, `preserve_thinking`) |
| Media tuning | `mm_processor_kwargs` (`max_pixels`, `min_pixels`, `fps`, `video_max_pixels`) |
| State caching | `cache_prompt`, `cache_prefix` (mutually exclusive) |

> [!NOTE]
> **The server does not execute tools.** It returns structured `tool_calls`; the client executes them and sends results back with `"role": "tool"`.

**Not supported (HTTP 400):** `n > 1`, `logprobs`, non-text `response_format`, forced `tool_choice`, audio input/output.

### `POST /v1/responses`

| Supported | Not supported (HTTP 400) |
|---|---|
| `input` (string or list of `message`, `reasoning`, `function_call`, `function_call_output`) | Server-side / hosted tools |
| `instructions`, `tools` (functions only), `max_output_tokens` | `background` execution |
| `reasoning.effort`, `previous_response_id` (last 64 responses retained in RAM) | Files API, structured JSON schema outputs |

### `POST /v1/messages` (Anthropic)

| Supported | Not supported (HTTP 400) |
|---|---|
| Auth via `x-api-key` or `Authorization: Bearer` | Assistant prefill |
| Content blocks: `text`, `image` (base64), `tool_use`, `tool_result`, `thinking` | Server-side tools |
| `thinking.budget_tokens` and `output_config.effort` | |

---

## Reasoning Effort and Sampling

Qwen4-35B-A3B natively defines four reasoning effort levels (`off`, `low`, `high`, `xhigh`; default `high`). OpenAI and Anthropic effort names are mapped automatically:

| Client value | Qwen4 level | Default sampling (when omitted) |
|---|---|---|
| `off`, `none`, `enable_thinking: false` | `off` | `temp=0.7`, `top_p=0.8`, `top_k=20`, `presence_penalty=1.5` |
| `low`, `minimal`, Anthropic `budget_tokens < 4096` | `low` | `temp=1.0`, `top_p=0.95`, `top_k=20` |
| `high`, `medium`, Anthropic `budget_tokens < 32768` | `high` | `temp=1.0`, `top_p=0.95`, `top_k=20` |
| `xhigh`, `max`, Anthropic `budget_tokens >= 32768` | `xhigh` | `temp=1.0`, `top_p=0.95`, `top_k=20` |

Set `temperature: 0` (or `--temp 0` in terminal chat) for greedy decoding.

---

## Images and Video

- Send media as base64 data URIs: `data:<mime>;base64,...` (or Anthropic base64 `image` blocks).
- Remote HTTP/HTTPS URLs are **never** fetched by the server.
- Local filesystem paths are rejected unless the server is started with `--allow-files`.
- Vision decoding uses Windows Imaging Component (images) and Media Foundation (video) on the CPU; maximum request body size is 1 GB.

---

## Prompt and Prefix Caching

By default every request starts from a clean state so replies depend solely on the request payload. Because cached prompts are prefilled in different chunk boundaries than fresh runs (not bit-identical), state reuse is opt-in:

| Option | Best for | Behavior | Limitations |
|---|---|---|---|
| `"cache_prompt": true` | Multi-turn chat (used by the built-in `/` page) | Reuses the previous conversation state and prefills only new tokens; recovers gracefully if the client re-tokenizes the prior reply slightly differently. | Cannot be combined with `cache_prefix`. |
| `"cache_prefix": true` | Batch/agent calls sharing a long system prompt or document prefix | Keeps up to 16 snapshots (~90 MB each) at message starts, every 2,048 tokens, at divergence points, and before the last token. | Dropped whenever a non-`cache_prefix` request arrives (prevents cross-request leakage). Not used for image/video requests. |

Reused token counts are reported in the response `usage` object.

---

## HTTP Status Codes

| Status | Meaning |
|---|---|
| `200` | Request succeeded |
| `204` | CORS preflight (`OPTIONS`) succeeded |
| `400` | Invalid JSON, unsupported parameter, or conflicting `enable_thinking` / `reasoning_effort` |
| `401` | Missing or invalid API key (`--api-key` / `XE_API_KEY`) |
| `404` | Unknown route |
| `405` | Wrong HTTP method (e.g. `GET` on a `POST` endpoint) |
| `413` | Headers exceed 64 KB or body exceeds 1 GB |
| `503` | Request queue is full (`--max-queue` reached) |

---

## Security

- **Localhost only by default:** binds to `127.0.0.1` with `SO_EXCLUSIVEADDRUSE`.
- **API key:** pass `--api-key <KEY>` or set `XE_API_KEY` to require `Authorization: Bearer <KEY>` or `x-api-key: <KEY>`.
- **CORS:** disabled by default; pass `--cors <ORIGIN>` only when a browser app needs cross-origin access.

> [!WARNING]
> There is no built-in TLS. Binding to `--host 0.0.0.0` without `--api-key` prints a warning; place a reverse proxy with TLS in front if exposing the server beyond localhost.

---

## Terminal Chat

```powershell
.\build\triskelor.exe models\triskelor\qwen4-35b-a3b --chat --npu models\triskelor\npu --mtp [--effort low]
```

End a line with `\` to continue onto the next line. Press `Ctrl+C` while generating to stop the current reply (or at the prompt to exit).

| Command | Effect |
|---|---|
| `/reset` | Start a new conversation |
| `/effort off\|low\|high\|xhigh` | Change reasoning effort (starts a new conversation) |
| `/system <text>` | Set system message |
| `/think on\|off` | Show or hide reasoning output |
| `/image <file>`, `/video <file>` | Attach media to the next message |
| `/noimage` | Drop queued unsent attachments |
| `/quit` | Exit |
