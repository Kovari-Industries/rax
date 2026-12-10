---
name: local-vision
description: Run locally staged GPU TensorRT vision models (RF-DETR detection, SAM 2.1 segmentation, DINOv3 dense correspondence) over RAX MCP or api.vision without network access.
requires: [local_vision]
---
# Local GPU vision models

When staged TensorRT engines are provisioned on the host GPU, the RAX frontend keeps them
warm and exposes `vision_status`, `vision_detect` (RF-DETR Small), `vision_segment`
(SAM 2.1 Hiera-Tiny), and `vision_dino_match` (DINOv3 ViT-S/16) with zero downloads.
Run `vision_status` (or `python -m api.vision status`) for loaded engines, cache state,
and measured host latencies, and `python -m api.vision --help` for CLI flags.

{% if vision_menu %}
## Host measurements

| Tool | Model | Input (H × W) | Warm inference and engine file size |
|---|---|---|---|
{% for row in vision_menu %}
| `{{ row.tool }}` | {{ row.model }} | {{ row.input_hw | join(' × ') if row.input_hw else 'unknown' }} | {{ row.summary }} |
{% endfor %}

Times are medians for one uncached image. `vision_status` also reports the 95th percentile.

{% endif %}
## Usage patterns

- **Replace hardcoded pixel crops:** Pair `vision_detect` or `vision_dino_match`
  (matching a reference anchor frame to a fresh observation) with `vision_segment` to
  locate cloth edges/corners, pads, and targets dynamically. A DINO search box must
  contain at least one target patch center.
- **Reuse cached embeddings:** `vision_segment` and `vision_dino_match` cache recent
  image embeddings on the host — issue multiple prompts against the same frame path to
  pay only decoder/matching cost.
- **Combine with registered depth:** Load the returned binary PNG `mask_path` (under
  `runtime/vision/` or `output/`) and pass masked pixels into
  `api.perception.backproject_depth` / `fit_dominant_plane` for 3-D clearances without
  background depth bleed.

```python
from api.runtime import Context
from api.vision import Vision

with Context() as ctx:
    v = Vision(ctx)
    det = v.detect("runtime/frames/<id>/base.jpg", score_threshold=0.3)
    seg = v.segment("runtime/frames/<id>/left_arm.jpg", points_px=[[640, 360]], point_labels=[1])
    matches = v.dino_match(
        "runtime/frames/<ref>/base.jpg",
        "runtime/frames/<live>/base.jpg",
        points_px=[[727, 510], [1156, 470]],
    )
```
