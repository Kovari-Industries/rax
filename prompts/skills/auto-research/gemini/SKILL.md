---
name: gemini
description: Inspect visual evidence with Gemini in the available session mode. Verify model output against measured Evo state.
requires: [gemini_or_agy]
---
# Gemini

{% if agent_cli == 'agy' %}
## Included subscription quota

Use the signed-in host account through this managed Neon session. Inspect saved frames in the current conversation. The launcher disables additional AI credits. When included quota is exhausted, wait for it to refresh or stop. Do not launch another CLI or switch to a paid key on quota exhaustion.
{% endif %}
{% if gemini %}
## Separate API calls

Call `gemini_generate` directly via MCP or from Python (`ctx.call("gemini_generate", ...)`). It uses an OpenRouter-style chat-completions schema (routed by the host over OpenRouter or Google's endpoint; credentials stay on the host). See [API reference](references/api.md) for request fields, structured output, function calling, and limits.

## Helper module (`scripts/vlm.py`)

The [Python helper](scripts/vlm.py) sends JPEGs through the session tool and maps results back to the saved image. The host reserves API dollars before dispatch. This helper does not draw from subscription quota.

```python
from api.runtime import load_module

vlm = load_module(".agents/skills/gemini/scripts/vlm.py", name="vlm")
# vlm.check(ctx, image, question) | vlm.point(ctx, image, prompt, {name: desc})
# vlm.segment(ctx, image, what)   | vlm.usage()
```
{% endif %}

## Key practices

- Use the model to suggest labels, image points and masks. Confirm contact and distance using measured state and capture-time geometry.
- Ask for normalized `[y, x]` points. Overlay the results on the source frame before using them for a reach.
- Make visual reasoning calls between motions rather than while the robot is moving.
{% if robot.cameras %}
- **Multi-view triangulation:** Ask for the same distinctive feature in each view.{% if camera_geometry %} Accept points only when `{{ robot.pixel }}` agrees across views (or fall back to `{{ robot.ray }}` triangulation for RGB-only cameras).{% elif robot.calibrated_rays %} Pass captured pixels to `{{ robot.ray }}` and triangulate ([object-localization](../object-localization/SKILL.md)), checking ray residual.{% else %} Confirm every view marks the same physical feature ([object-localization](../object-localization/SKILL.md)).{% endif %}
{% endif %}
{% if robot.observe == 'evo_observe' %}
- **Use full-resolution saved RGB files for calibrated pixel coordinates:** Inline `evo_observe` previews can be downscaled; inspect or pass the saved full-resolution RGB file path under `{{ vocab.frames }}` and use the resulting full-resolution pixels with capture-time rays or registered depth.
{% endif %}
{% if gemini %}
- The helper encodes a JPEG with a default longest edge of 640 px. The tool also accepts single-frame PNG/JPEG image blocks from `{{ robot.observe }}`. See the [wire limits](references/api.md#images--wire-limits) before sending several views.
- Choose `max_tokens` for the expected response. Reasoning shares the output allowance. A truncated or refused response is unusable.
- Check the [remaining API budget](references/api.md#spending-limit) and treat a timeout as an unknown outcome.
- **Function calls are data only:** Validate and dispatch `message.tool_calls` explicitly in Python, and preserve the complete assistant `message` (including `reasoning_details`) in follow-up turns.
{% endif %}
