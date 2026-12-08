---
name: gemini
description: Use Gemini 4 Neon through MCP for text/image prompts, structured JSON output, client function calling and API usage tracking. Use for interactive prompt testing or model calls inside Python controllers.
---
# Gemini

Call `gemini_generate` directly via MCP or from Python (`ctx.call("gemini_generate", ...)`). It uses an OpenRouter-style chat-completions schema (routed by the host over OpenRouter or Google's endpoint; credentials stay on the host). See [API reference](references/api.md) for request fields, structured output, function calling, and limits.

## Helper module (`scripts/vlm.py`)

Prefer [`scripts/vlm.py`](scripts/vlm.py) over raw calls — it enforces image sizing, drops OpenRouter-only `reasoning` on Google transport, and returns `{ok, ..., why}`:

```python
from api.runtime import load_module

vlm = load_module(".agents/skills/gemini/scripts/vlm.py", name="vlm")
# vlm.check(ctx, image, question) | vlm.point(ctx, image, prompt, {name: desc})
# vlm.segment(ctx, image, what)   | vlm.usage()
```

## Key practices

- **Use Gemini for 2-D semantics; use geometry for 3-D:** Reliable for identity, visibility, points, and masks; measure 3-D distances/contact with {% if camera_geometry %}`{{ robot.pixel }}`,{% endif %} calibrated rays, or visually checked moves.
- **Resize images & size `max_tokens`:** Downscale to ~640 px JPEG (limits: 8 images/call, 4 MiB/image, 8 MiB total, <= 4096×4096, PNG/JPEG bytes only — no paths/URLs; reuse `{{ robot.observe }}` image blocks directly). Set `max_tokens` high (up to 16384; reasoning counts against it) and never act on `finish_reason == "length"`.
- **Verify `[y, x]` coordinates:** Points, `box_2d`, and polygons typically come back as `[y, x]` normalized 0–1000; visualize a new prompt once before trusting it.
- **Calls serialize with robot tools:** Call Gemini between motions. Check `budget` ([Spending limit](references/api.md#spending-limit)) and treat failures/timeouts as no answer.
{% if robot.cameras %}
- **Multi-view triangulation:** Ask for the same distinctive feature in each view.{% if camera_geometry %} Accept points only when `{{ robot.pixel }}` agrees across views (or fall back to `{{ robot.ray }}` triangulation for RGB-only cameras).{% elif robot.calibrated_rays %} Pass captured pixels to `{{ robot.ray }}` and triangulate ([object-localization](../object-localization/SKILL.md)), checking ray residual.{% else %} Confirm every view marks the same physical feature ([object-localization](../object-localization/SKILL.md)).{% endif %}
{% endif %}
{% if robot.observe == 'evo_observe' %}
- **Use full-resolution saved RGB files for calibrated pixel coordinates:** Inline `evo_observe` previews can be downscaled; pass the saved file path from `runtime/frames/<frame_id>/` when coordinates map into rays or depth.
{% endif %}
- **Function calls are data only:** Validate and dispatch `message.tool_calls` explicitly in Python, and preserve the complete assistant `message` (including `reasoning_details`) in follow-up turns.
