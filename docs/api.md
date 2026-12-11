# Chat and server

## Terminal chat

```powershell
.\build\triskelor.exe <model> --chat --npu <designs> [--effort low] [--mtp]
```

A line ending in `\` continues on the next line. Ctrl+C stops the reply being generated (at the prompt, it exits).

| command | |
|---|---|
| `/reset` | new conversation |
| `/effort off\|low\|high\|xhigh` | reasoning effort (starts a new conversation) |
| `/system <text>` | system message |
| `/think on\|off` | show or hide the reasoning |
| `/image <file>`, `/video <file>` | attach to the next message; `/noimage` drops unsent ones |
| `/quit` | exit |

Sampling defaults follow the model card: with reasoning, temperature 1.0, top-p 0.95, top-k 20; with `effort off`, temperature 0.7, top-p 0.8, top-k 20, presence penalty 1.5. `--temp 0` is greedy.

## Server

```powershell
.\build\triskelor.exe <model> --serve --npu <designs> --mtp --max-ctx 131072
```

`http://127.0.0.1:8000` serves a chat page, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models` and `/health`. One request runs at a time; others wait in a FIFO queue (`--max-queue`, then HTTP 503). A client that disconnects stops its generation.

### Chat Completions

- Roles `system`, `developer`, `user`, `assistant`, `tool`; content as a string or parts (`text`, `image_url`, `video_url`).
- `reasoning_content` and `tool_calls` of earlier assistant turns are rendered into the prompt; `tools` go into the first system message.
- The reply is split into `reasoning_content`, `content` and `tool_calls`. Tool arguments are typed by the tool's JSON schema. **The server does not run tools**: the client runs them and sends results with role `tool`.
- Sampling: `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`. Length: `max_tokens` / `max_completion_tokens`, `stop`. Streaming: `stream`, `stream_options.include_usage`.
- Reasoning: `reasoning_effort` (`none` to `xhigh`, or `off`), or `chat_template_kwargs` (`reasoning_effort`, `enable_thinking`, `preserve_thinking`).
- Media: `mm_processor_kwargs` (`max_pixels`, `min_pixels`, `fps`, `video_max_pixels`).
- Not supported (HTTP 400): `n > 1`, `logprobs`, a `response_format` other than text, forced `tool_choice`, audio.

### Responses (`/v1/responses`)

`input` is a string or a list of `message`, `reasoning`, `function_call` and `function_call_output` items. Also `instructions`, `tools` (functions only), `max_output_tokens`, `reasoning.effort` and `previous_response_id` (the last 64 responses are kept in memory). Server-side tools, `background`, files and JSON schemas are not supported.

### Messages (`/v1/messages`, Anthropic)

`x-api-key` or `Authorization: Bearer`. Blocks `text`, `image` (base64), `tool_use`, `tool_result`, `thinking`. `thinking.budget_tokens` below 4096 selects low effort, below 32768 high, otherwise xhigh. Assistant prefill and server tools are not supported.

### Images and video

Send `data:<mime>;base64,...` URLs. Remote URLs are never fetched. Local paths are accepted only with `--allow-files`.

## Reusing state

By default every request starts from an empty state, so a reply depends only on its prompt. Reused state is computed in different chunks and is not bit-identical to a fresh run, so it is opt-in:

- **`"cache_prompt": true`** continues the last conversation: only the new tokens are prefilled. If the client sends back the previous reply tokenized differently (same text, trailing space, cut mid-character, or missing a few last tokens after a stop), the server restores its own tokens. If the history differs, it returns to the end of the previous prompt. The built-in chat page sends this.
- **`"cache_prefix": true`** is for requests that share a long fixed beginning (instructions, system prompt) followed by changing data. States are kept at message starts, every 2,048 tokens, where the prompts part and before the last token (at most 16, about 90 MB each). They survive only while `cache_prefix` requests follow one another: any other request drops them, so one request's tokens cannot reach another. Requests with images or video do not use it.

The two cannot be combined. `usage` reports the reused tokens.

## Security

The server listens on `127.0.0.1` only. `--api-key` (or `XE_API_KEY`) requires `Authorization: Bearer <key>`; opening it with `--host 0.0.0.0` without a key prints a warning. There is no TLS. `--cors ORIGIN` allows browser clients from that origin; it is off by default, because otherwise any page open in your browser could use the server.
