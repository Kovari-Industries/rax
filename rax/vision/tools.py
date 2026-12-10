"""Static MCP definitions for local vision."""
VISION_TOOL_NAMES = ('vision_status', 'vision_detect', 'vision_segment', 'vision_dino_match')


def _tool(name, description, properties=None, required=()):
    return {
        'name': name,
        'description': description,
        'inputSchema': {
            'type': 'object',
            'properties': properties or {},
            'required': list(required),
            'additionalProperties': False,
        },
    }


VISION_TOOLS = (
    _tool(
        'vision_status',
        'Inspect locally staged TensorRT GPU vision models (RF-DETR, DINOv3, SAM 2.1), '
        'input resolutions, cache occupancy, and measured host latencies.',
    ),
    _tool(
        'vision_detect',
        'Run local GPU RF-DETR object detection on a saved workspace image. '
        'Returns pixel bounding boxes, COCO class labels, scores, and latency.',
        {
            'image_path': {'type': 'string', 'description': 'Workspace-relative or absolute path inside the workspace.'},
            'score_threshold': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.35},
            'max_detections': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 25},
            'classes': {'type': 'array', 'items': {'type': 'string'}, 'description': 'Optional class label filter.'},
        },
        ['image_path'],
    ),
    _tool(
        'vision_segment',
        'Run local GPU SAM 2.1 segmentation on a saved workspace image using point and/or box prompts. '
        'Caches the image embedding across prompts on the same frame. '
        'Writes a binary PNG mask inside the workspace and returns mask geometry and IoU scores.',
        {
            'image_path': {'type': 'string', 'description': 'Workspace-relative or absolute path inside the workspace.'},
            'points_px': {
                'type': 'array',
                'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'maxItems': 16,
                'description': 'Prompt points [[u, v], ...] in original image pixels.',
            },
            'point_labels': {
                'type': 'array',
                'items': {'type': 'integer', 'enum': [0, 1]},
                'maxItems': 16,
                'description': '1=foreground, 0=background (defaults to all 1s).',
            },
            'box_xyxy_px': {
                'type': 'array',
                'items': {'type': 'number'},
                'minItems': 4,
                'maxItems': 4,
                'description': 'Optional prompt bounding box [x1, y1, x2, y2] in original image pixels.',
            },
            'output_mask_path': {
                'type': 'string',
                'description': 'Optional workspace-relative PNG output path (defaults to runtime/vision/sam_<hash>.png).',
            },
        },
        ['image_path'],
    ),
    _tool(
        'vision_dino_match',
        'Run local GPU DINOv3 dense patch correspondence between a source workspace image and a '
        'target workspace image (embeddings cached across calls). Maps reference '
        'pixels (e.g. towel corners, hems, pad tips) to sub-patch pixel matches in a new frame.',
        {
            'source_image_path': {'type': 'string', 'description': 'Reference image path inside the workspace.'},
            'target_image_path': {'type': 'string', 'description': 'Target image path inside the workspace.'},
            'points_px': {
                'type': 'array',
                'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'minItems': 1,
                'maxItems': 64,
                'description': 'Query pixels [[u, v], ...] in source_image_path.',
            },
            'target_box_xyxy_px': {
                'type': 'array',
                'items': {'type': 'number'},
                'minItems': 4,
                'maxItems': 4,
                'description': 'Optional pixel box [x1, y1, x2, y2]. It must contain at least one target patch center.',
            },
            'output_npz_path': {
                'type': 'string',
                'description': 'Optional workspace-relative .npz path to save the target dense feature grid.',
            },
        },
        ['source_image_path', 'target_image_path', 'points_px'],
    ),
)
