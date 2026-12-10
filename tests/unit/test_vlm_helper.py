"""Exercise the workspace helper on synthetic Evo-format artifacts without an API key."""
import base64
import io
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import pytest

from sdk.runtime import load_module
from rax.service.gemini.request import validate_image


@pytest.fixture
def vlm():
    return load_module(Path(__file__).resolve().parents[2] / 'prompts/skills/auto-research/gemini/scripts/vlm.py')


class Reply:
    def __init__(self, answer):
        self.answer = answer
        self.requests = []

    def call(self, tool, **kwargs):
        assert tool == 'gemini_generate'
        self.requests.append(kwargs)
        if 'reasoning' in kwargs:
            raise RuntimeError('uncertain provider outcome during reasoning')
        return {'content': [{'text': json.dumps({'message': {'content': json.dumps(self.answer)},
                                                 'finish_reason': 'stop', 'cost_usd': None,
                                                 'budget': {'session_cost_remaining_usd': .25}})}]}


def test_one_api_call_no_implicit_retry_or_stale_budget(vlm):
    ctx = Reply({'answer': 'yes'})
    for _ in range(2):
        assert vlm.ask(ctx, 'Visible?', [], {}, max_tokens=128)['answer'] == ctx.answer
    assert len(ctx.requests) == 2 and all('reasoning' not in r for r in ctx.requests)
    assert vlm.usage()['cost_usd'] is None
    result = vlm.ask(ctx, 'Visible?', [], {}, effort='low')
    assert not result['ok'] and len(ctx.requests) == 3


def test_evo_frame_and_crop_map_back_to_source(vlm, tmp_path):
    assert cv2.imwrite(str(tmp_path/'base.jpg'), np.zeros((1100, 220, 3), np.uint8))
    depth = tmp_path/'base_depth.png'
    assert cv2.imwrite(str(depth), np.zeros((1100, 220), np.uint16))
    block, size, offset = vlm.image_block(tmp_path, crop=(10, 100, 210, 1100))
    raw, mime, pixels = validate_image(block)
    assert Image.open(io.BytesIO(raw)).size == (128, 640)
    assert (pixels, mime) == (128*640, 'image/jpeg')
    assert vlm.to_px([0, 0], size, offset) == [10, 100]
    assert vlm.to_px([1000, 1000], size, offset) == [209, 1099]
    with pytest.raises(ValueError, match='RGB'):
        vlm.image_block(depth)
    with pytest.raises(ValueError, match='inside'):
        vlm.image_block(tmp_path, crop=(-1, 0, 10, 10))
    assert cv2.imwrite(str(tmp_path/'left_arm.jpg'), np.zeros((20, 30, 3), np.uint8))
    with pytest.raises(ValueError, match='camera='):
        vlm.load_image(tmp_path)
    b, _, _ = vlm.image_block(tmp_path, camera='left_arm')
    assert Image.open(io.BytesIO(base64.b64decode(b['data']))).size == (30, 20)


@pytest.mark.parametrize('pt', [[-1, 5], [1001, 0], [True, 0], [3], [float('nan'), 10]])
def test_unusable_points(vlm, pt):
    result = vlm.point(Reply({'p': pt}), np.zeros((4, 5, 3), np.uint8), 'point', {'p': 'corner'})
    assert not result['ok'] and 'px' not in result


def test_mask_order_and_bounds(vlm):
    image = np.zeros((11, 101, 3), np.uint8)
    entry = {'label': 'hem', 'box_2d': [0, 700, 500, 1000], 'mask': [[0, 700], [0, 1000], [500, 1000]]}
    result = vlm.segment(Reply({'masks': [entry]}), image, 'hem')
    assert result['ok'] and result['masks'][0]['box_px'] == [70, 0, 100, 5]
    assert result['mask'][0, 100] == 1 and result['mask'][10, 0] == 0
    entry['mask'][0] = [-30, 0]
    assert not vlm.segment(Reply({'masks': [entry]}), image, 'hem')['ok']
