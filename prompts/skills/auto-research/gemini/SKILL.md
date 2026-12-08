---
name: gemini
description: Use Gemini 4 Neon through MCP for text/image prompts, structured JSON output, client function calling and API usage tracking. Use for interactive prompt testing or model calls inside Python controllers.
---

# Gemini

Use `gemini_generate` directly or via `ctx.call("gemini_generate", ...)` (`from api.runtime import Context`). It adds no perception instructions or action logic.

## Helper module (`scripts/vlm.py`)

Prefer loading [`scripts/vlm.py`](scripts/vlm.py) via `api.runtime.load_module` (do not
copy it) — it automatically handles 640 px JPEG downscaling, `max_tokens=16384`, low
reasoning effort (dropping `reasoning` on Google endpoints), `[y, x]` 0–1000 pixel
decoding, polygon coordinate ordering, budget floor checks, and `{ok, ..., why}` error
wrapping:

```python
from api.runtime import Context, load_module

vlm = load_module(".agents/skills/gemini/scripts/vlm.py")
# vlm.check(ctx, image, question)
# vlm.point(ctx, image, prompt, {name: description})
# vlm.segment(ctx, image, what)
# vlm.usage()
```

`image` accepts a file path, BGR array, or observation frame directory (with `camera=`).

## Practice and limits

- **2-D semantics via Gemini, 3-D geometry via calibrated tools:** Use Gemini for object
  identity, visibility, gross state, points, and masks (not small 3-D changes like
  "lifted?" or "touching?"). Draw a new prompt's points/polygons on the image once before
  trusting it; ask for several points or a mask rather than two sparse points.
- **Calls share the ordinary MCP lane:** Ask between robot motions so a slow call does not
  delay robot tools.
- **Treat failures as no answer:** Check `finish_reason == "stop"`, `refusal`, and
  remaining `budget`; never act on truncated (`finish_reason == "length"`) output.
{% if robot.cameras %}
- **Multi-view triangulation:** Ask for the same distinctive feature across views and
{% if camera_geometry %}
  accept only when `{{ robot.pixel }}` (or `{{ robot.ray }}` triangulation on RGB-only views) agrees in `base_link` ([object-localization](../object-localization/SKILL.md)).
{% elif robot.calibrated_rays %}
  triangulate full-resolution pixels with `{{ robot.ray }}` and check `residual_m` ([object-localization](../object-localization/SKILL.md)).
{% else %}
  confirm across views and measured motion ([object-localization](../object-localization/SKILL.md)); keep a non-Gemini fallback.
{% endif %}
{% endif %}

## Raw MCP calls

`gemini_generate` uses the OpenAI/OpenRouter chat-completions schema (see the live MCP
tool schema and [API reference](references/api.md) for structured outputs, function
calling, conversation history, and spending limits). Pass inline image blocks (or reuse
blocks returned by `ctx.call("{{ robot.observe }}")`) rather than paths or URLs; never
print large base64 payloads into agent context.
{% if robot.observe == 'evo_observe' %}
For calibrated pixel coordinates, pass the saved full-resolution RGB file to the Python helper.
Inline `evo_observe` images can have a smaller pixel grid.
{% endif %}
