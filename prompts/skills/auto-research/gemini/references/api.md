# Gemini MCP API

`gemini_generate` exposes a bounded subset of OpenRouter's `POST /api/v1/chat/completions`
(routed to Gemini 4 Neon via OpenRouter or Google's OpenAI-compatible endpoint). Live
request fields, bounds, and image size limits are enforced by the host MCP schema and
validator (unsupported fields fail rather than being silently dropped; `parallel_tool_calls`
is unavailable).

Unpack the MCP text block once:

```python
import json

def generate(ctx, **request):
    reply = ctx.call("gemini_generate", **request)
    result = json.loads(reply["content"][0]["text"])
    print("Gemini usage:", result["usage"], "budget:", result["budget"])
    return result
```

Responses return `model`, `message`, `finish_reason`, `usage`, `cost_usd` (`null` if
omitted), and `budget`. Requests are stateless — maintain `messages` in Python and append
`result["message"]` intact (including `reasoning_details` during tool round trips). Note
that `max_tokens` (1–16384, default 2048) includes reasoning tokens; check
`finish_reason == "stop"` and no `refusal` before consuming output. On Google endpoints,
omit `reasoning`.

## Spending limit

Session Gemini spend is capped at **$10 total** (`status.api_budget` / `result["budget"]`:
`session_cost_limit_usd`, `session_cost_reported_usd`, `session_cost_reserved_usd`,
`session_cost_remaining_usd`, `session_cost_blocked`). Maximum cost is reserved before
each call; valid reported cost refunds the difference, whereas timeouts or missing cost
keep the reservation (and never block robot control). If a large request is rejected while
balance remains, lower `max_tokens`, trim history, or downscale images.

## Structured output

```python
schema = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "visible": {"type": "boolean"},
    },
    "required": ["label", "visible"],
    "additionalProperties": False,
}
result = generate(ctx,
    messages=[{"role": "user", "content": "Report label='<object name>' and visible=true."}],
    response_format={"type": "json_schema", "json_schema": {
        "name": "object_detection", "strict": True, "schema": schema,
    }},
    max_tokens=1024,
)
assert result["finish_reason"] == "stop" and not result["message"].get("refusal")
detection = json.loads(result["message"]["content"])
assert set(detection) == {"label", "visible"}
assert isinstance(detection["label"], str) and type(detection["visible"]) is bool
```

Validate returned types, ranges, and coordinate frames in Python before motion (valid JSON
does not prove accurate perception). Schemas are capped at 16 KiB with local `$ref` only.

## Client function calling

Tool calls in `message.tool_calls` are data only — dispatch only through an explicit
allowlist of validated Python functions (never `eval`), execute robot motions sequentially,
and append every matching `tool_call_id` result:

```python
tools = [{"type": "function", "function": {
    "name": "add",
    "description": "Add two integers locally.",
    "parameters": {
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    },
}}]
messages = [{"role": "user", "content": "Use add to compute 2+3, then report the result."}]
first = generate(ctx, messages=messages, tools=tools, tool_choice="required",
                 reasoning={"effort": "low"}, max_tokens=1024)
assert first["finish_reason"] == "tool_calls" and first["message"].get("tool_calls")
messages.append(first["message"])  # Preserve ALL fields/signatures unchanged.
for call in first["message"]["tool_calls"]:
    assert call["type"] == "function" and call["function"]["name"] == "add"
    args = json.loads(call["function"]["arguments"])
    assert set(args) == {"a", "b"} and all(type(v) is int for v in args.values())
    value = {"answer": args["a"] + args["b"]}
    messages.append({"role": "tool", "tool_call_id": call["id"],
                     "content": json.dumps(value)})
final = generate(ctx, messages=messages, tools=tools, tool_choice="none", max_tokens=1024)
assert final["finish_reason"] == "stop" and not final["message"].get("refusal")
print(final["message"]["content"])
```

## Images and request limits

Pass `{type: "image", mimeType: "image/png"|"image/jpeg", data: base64}` (or inline
`data:` `image_url`; no paths or remote URLs). Enforced bounds: 32 content blocks/message,
8 images/request, 4 MiB/image, 8 MiB combined images, ≤ 4096×4096 px, PNG/JPEG only (no
animation), 256 KiB non-image text/schemas/history, 12 MiB total request.
