"""Static MCP definitions for local vision."""
VISION_TOOL_NAMES = ('vision_status', 'vision_detect', 'vision_segment', 'vision_dino_match')


def _tool(name, description, properties=None, required=()):
    schema = {'type': 'object', 'properties': properties or {}, 'additionalProperties': False}
    if required:
        schema['required'] = list(required)
    return {'name': name, 'description': description, 'inputSchema': schema}


VISION_TOOLS = (
    _tool('vision_status', 'List staged local TensorRT vision engines, cache state, and host latencies.'),
    _tool(
        'vision_detect',
        'Local GPU RF-DETR detection on a workspace image; returns boxes, COCO labels, and scores.',
        {
            'image_path': {'type': 'string'},
            'score_threshold': {'type': 'number', 'minimum': 0.0, 'maximum': 1.0, 'default': 0.35},
            'max_detections': {'type': 'integer', 'minimum': 1, 'maximum': 100, 'default': 25},
            'classes': {'type': 'array', 'items': {'type': 'string'}},
        },
        ['image_path'],
    ),
    _tool(
        'vision_segment',
        'Local GPU SAM 2.1 segmentation on a workspace image from point/box prompts; writes binary PNG mask.',
        {
            'image_path': {'type': 'string'},
            'points_px': {
                'type': 'array',
                'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'maxItems': 16,
            },
            'point_labels': {
                'type': 'array',
                'items': {'type': 'integer', 'enum': [0, 1]},
                'maxItems': 16,
            },
            'box_xyxy_px': {
                'type': 'array',
                'items': {'type': 'number'},
                'minItems': 4,
                'maxItems': 4,
            },
            'output_mask_path': {'type': 'string'},
        },
        ['image_path'],
    ),
    _tool(
        'vision_dino_match',
        'Local GPU DINOv3 dense patch correspondence mapping source pixels to target pixels.',
        {
            'source_image_path': {'type': 'string'},
            'target_image_path': {'type': 'string'},
            'points_px': {
                'type': 'array',
                'items': {'type': 'array', 'items': {'type': 'number'}, 'minItems': 2, 'maxItems': 2},
                'minItems': 1,
                'maxItems': 64,
            },
            'target_box_xyxy_px': {
                'type': 'array',
                'items': {'type': 'number'},
                'minItems': 4,
                'maxItems': 4,
            },
            'output_npz_path': {'type': 'string'},
        },
        ['source_image_path', 'target_image_path', 'points_px'],
    ),
)
