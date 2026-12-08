---
name: local-vision
description: Run locally staged GPU TensorRT vision models (RF-DETR detection, SAM 2.1 segmentation, DINOv3 dense correspondence) over RAX MCP or api.vision without network access.
---
# Local GPU vision models

When the host has staged TensorRT engines under the local vision cache, the
RAX frontend keeps them warm on the host GPU and exposes four read-only MCP tools
(and thin `api.vision` wrappers) with **pre-staged offline weights and zero downloads**
(latencies measured on Jetson Orin NX 16 GB):

| Model | MCP tool | `api.vision` CLI | Measured Orin latency | Typical use |
|---|---|---|---|---|
| **RF-DETR Small** | `vision_detect` | `python -m api.vision detect <img>` | ~66 ms wall (~33 ms GPU) | Fast object bounding boxes + COCO labels |
| **SAM 2.1 Hiera-Tiny** | `vision_segment` | `python -m api.vision segment <img> --points u,v` | ~165 ms new / ~36 ms cached | Pixel-accurate masks (towel, black jaw pads vs. table, folded flaps) |
| **DINOv3 ViT-S/16** | `vision_dino_match` | `python -m api.vision match <ref> <live> --points u,v` | ~90 ms 2-new (~15 ms GPU) / ~3 ms cached | Dense sub-patch pixel correspondence across viewpoints/poses (corners, hems, pad tips) |
| **Status** | `vision_status` | `python -m api.vision status` | < 5 ms | Check loaded engines, input sizes, and cache counts |

{% if vision_menu %}
## Host measurements

| Tool | Model | Input (H × W) | Warm inference and engine file size |
|---|---|---|---|
{% for row in vision_menu %}
| `{{ row.tool }}` | {{ row.model }} | {{ row.input_hw | join(' × ') if row.input_hw else 'unknown' }} | {{ row.summary }} |
{% endfor %}

Times are medians for one uncached image. SAM includes the encoder and decoder.
DINO runs once per uncached image in a pair. `vision_status` also gives the 95th percentile.

{% endif %}
## Usage patterns

- **Eliminate hardcoded pixel crops and ROIs:** Instead of freezing static bounding
  boxes in policy code, pair `vision_detect` or `vision_dino_match` (matching a
  reference anchor frame to a fresh observation) with `vision_segment` to locate
  tabletop patches, cloth edges/corners, and gripper pads dynamically.
- A DINO search box must contain at least one target patch center. A box with no eligible center returns an error.
- **Reuse cached embeddings:** Both `vision_segment` (SAM 2.1 encoder) and
  `vision_dino_match` (DINOv3 feature grid) cache recent image embeddings on the
  host. Issue multiple point/box prompts against the same saved frame path to pay
  only decoder or matching time.
- **Combine with registered depth:** Load the returned binary PNG `mask_path`
  (saved inside your workspace under `runtime/vision/` or `output/`) and pass the
  masked pixels into `api.perception.backproject_depth` / `fit_dominant_plane` for
  metric 3-D clearances without mixing background depth.
- **Workspace confinement:** All input image paths and optional output mask / `.npz`
  paths must stay inside your workspace.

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
