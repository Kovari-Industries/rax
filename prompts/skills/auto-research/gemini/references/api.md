# Gemini MCP API

`ctx.call("gemini_generate", **request)` exposes the supported subset of OpenRouter's `POST /api/v1/chat/completions` (fixed model `google/gemini-4-neon` / `gemini-4-neon`, non-streaming, strict parameter validation; no `parallel_tool_calls`, remote URLs, or server tools). See the live MCP `inputSchema` for field types and bounds.

## Request & response

- **Inputs:** `messages` (1–64; roles `system`, `user`, `assistant`, `tool`), `max_tokens` (1–16384, default 2048; includes reasoning), `temperature` (0–2), `response_format` (`text`, `json_object`, or `json_schema` with `{name, strict, schema}`), `tools` (<= 64 function declarations), `tool_choice` (`auto`, `none`, `required`, or named function), `reasoning` (OpenRouter only: `effort` or `max_tokens`, optional `enabled`/`exclude`).
- **Response JSON (`ctx.value("gemini_generate", ...)`):** `model`, `message` (complete assistant message incl. `tool_calls`, `refusal`, `reasoning_details`), `finish_reason`, `usage`, `cost_usd` (`null` if omitted by provider), `budget`.
- Always check `finish_reason == "stop"` and no `refusal` before acting; validate generated JSON types/ranges/frames in Python (the server does not validate outputs against `json_schema`).

### Spending limit

The host enforces a **$10 per-session API reservation budget** (shared across direct MCP calls and scripts). `budget` / `status.api_budget` report `session_cost_limit_usd`, `session_cost_reported_usd`, `session_cost_reserved_usd`, `session_cost_remaining_usd`, and `session_cost_blocked`. Max cost is reserved before each call and reconciled on valid provider cost (missing cost or timeout retains the reservation; Google endpoint always retains conservative reservation). The ledger persists on resume. It covers the RAX API tool only. Google does not provide a billing receipt here. For an account-wide monetary limit, configure the provider account separately. The helper never retries an ambiguous provider outcome.

## Structured output & function calling

```python
import json

def generate(ctx, **request):
    return json.loads(ctx.call("gemini_generate", **request)["content"][0]["text"])

# Structured JSON schema
res = generate(
    ctx,
    messages=[{"role": "user", "content": "Report label and visible."}],
    response_format={"type": "json_schema", "json_schema": {
        "name": "detection", "strict": True,
        "schema": {"type": "object", "properties": {"label": {"type": "string"}, "visible": {"type": "boolean"}},
                   "required": ["label", "visible"], "additionalProperties": False},
    }},
    max_tokens=1024,
)
assert res["finish_reason"] == "stop" and not res["message"].get("refusal")
assert set(json.loads(res["message"]["content"])) == {"label", "visible"}

# Client function calling: preserve assistant message (incl. reasoning_details) intact
tools = [{"type": "function", "function": {
    "name": "add", "description": "Add two integers locally.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                   "required": ["a", "b"], "additionalProperties": False},
}}]
messages = [{"role": "user", "content": "Use add to compute 2+3, then report the result."}]
first = generate(ctx, messages=messages, tools=tools, tool_choice="required", max_tokens=1024)
messages.append(first["message"])
for call in first["message"]["tool_calls"]:
    assert call["function"]["name"] == "add"  # dispatch through an explicit allowlist; never eval
    args = json.loads(call["function"]["arguments"])
    messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"answer": args["a"] + args["b"]})})
final = generate(ctx, messages=messages, tools=tools, tool_choice="none", max_tokens=1024)
assert final["finish_reason"] == "stop" and not final["message"].get("refusal")
```

## Images & wire limits

- Inline bytes only: `{"type": "image", "mimeType": "image/png"|"image/jpeg", "data": "<base64>"}` or `{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}` (no paths or remote URLs).

| Limit | Boundary |
|---|---|
| 32 blocks | Per multipart message |
| 8 images | Across all messages in a call |
| 4 MiB per image, 8 MiB combined | Decoded compressed file bytes, before base64 expansion |
| 16,777,216 pixels per image | Width times height. Neither axis has a separate 4096 px ceiling. Animated images are refused. |
| 16 KiB | Each serialized schema |
| 256 KiB | Counted text, message metadata and request options including schemas |
| 12 MiB | Serialized tool arguments. The complete JSON-RPC request on the session socket must also fit, including the envelope, base64 encoding and terminating newline. |

Pass a saved file to the Python helper. Pass encoded bytes to the MCP tool. Do not send an observation path or a remote URL as image content.
