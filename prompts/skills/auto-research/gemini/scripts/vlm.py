"""Inspect saved RGB frames with the session Gemini API tool. Verify image evidence against measured geometry."""

import base64
import json
import time
from pathlib import Path

import cv2
import numpy as np

WIDTH = 640                 # default longest edge of the encoded JPEG
MAX_TOKENS = 16384          # the cap; reasoning shares it
PT = {"type": "array", "items": {"type": "integer"},
      "description": "[y, x] normalized to 0-1000 over the image height and width"}
SEG_PROMPT = ('Return a JSON object with a "masks" array for {what}. Use an empty array if unseen. '
              'Each entry has a string "label", "box_2d" [ymin, xmin, ymax, xmax], and "mask", a polygon of '
              'at least three [y, x] points. Normalize every coordinate to 0 through 1000 over this image.')

calls = []                  # (seconds, cost, name) of every call in this process


def load_image(src, camera=None):
    """BGR image from an array, an image file, or an observation frame directory (`<camera>.jpg` inside;
    `camera` may be omitted when the directory holds one image)."""
    if isinstance(src, np.ndarray):
        if src.ndim != 3 or src.shape[2] != 3 or src.dtype != np.uint8 or not src.size:
            raise ValueError('Expected a nonempty uint8 BGR image')
        return src
    p = Path(str(src))
    if p.is_dir():
        names = [p / f'{camera}.jpg'] if camera else sorted(p.glob('*.jpg'))
        if len(names) != 1:
            raise ValueError(f'{p}: pass camera=, images here: {[n.name for n in names]}')
        p = names[0]
    if p.name.endswith('_depth.png'):
        raise ValueError('Use the saved RGB image for visual coordinates')
    im = cv2.imread(str(p), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if im is None:
        raise FileNotFoundError(p)
    return im


def image_block(src, width=WIDTH, crop=None, quality=85, camera=None):
    """-> (MCP image block, (w, h) of the full-size region the points refer to, (x0, y0) offset of the crop).
    crop: (x0, y0, x1, y1) in full-size pixels."""
    im = load_image(src, camera)
    if type(width) is not int or width < 1:
        raise ValueError('width is the maximum encoded edge and must be a positive integer')
    x0 = y0 = 0
    if crop is not None:
        if len(crop) != 4 or any(type(v) is not int for v in crop):
            raise ValueError('crop requires four integer pixel coordinates')
        x0, y0, x1, y1 = crop
        if not (0 <= x0 < x1 <= im.shape[1] and 0 <= y0 < y1 <= im.shape[0]):
            raise ValueError('crop must be inside the saved frame')
        im = im[y0:y1, x0:x1]
    h, w = im.shape[:2]
    if max(w, h) > width:
        scale = width / max(w, h)
        im = cv2.resize(im, (max(1, round(scale * w)), max(1, round(scale * h))), interpolation=cv2.INTER_AREA)
    if im.shape[0] * im.shape[1] > 4096**2:
        raise ValueError('Image exceeds the Gemini pixel limit')
    ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError('JPEG encoding failed')
    if buf.nbytes > 4 * 1024**2:
        raise ValueError('JPEG exceeds 4 MiB')
    block = {"type": "image", "mimeType": "image/jpeg", "data": base64.b64encode(buf.tobytes()).decode('ascii')}
    return block, (w, h), (x0, y0)


def to_px(pt, size, offset=(0, 0)):
    """[y, x] in 0-1000 -> [u, v] full-size pixels."""
    if not isinstance(pt, (list, tuple)) or len(pt) != 2 or any(
            type(v) not in (float, int) or not 0 <= v <= 1000 for v in pt):
        raise ValueError('Expected [y, x] normalized to 0 through 1000')
    return [offset[i] + round(pt[1-i] / 1000 * (size[i]-1)) for i in (0, 1)]


def _call(ctx, name, content, response_format, effort, max_tokens):
    """One gemini_generate call -> ({ok, why?, seconds}, parsed JSON answer or None). Never raises for a
    provider problem: a timeout, refusal, truncation or non-JSON reply is ok False with the reason."""
    t0 = time.monotonic()
    kwargs = {'messages': [{"role": "user", "content": content}],
              'response_format': response_format, 'max_tokens': max_tokens}
    if effort:
        kwargs['reasoning'] = {"effort": effort}
    try:
        reply = ctx.call("gemini_generate", **kwargs)
    except (RuntimeError, OSError, ValueError) as error:
        dt = round(time.monotonic() - t0, 1)
        calls.append((dt, None, name))
        return {'ok': False, 'why': f'gemini error: {error}', 'seconds': dt}, None
    r = json.loads(reply["content"][0]["text"])
    dt = round(time.monotonic() - t0, 1)
    cost = r.get('cost_usd')
    calls.append((dt, cost, name))
    meta = {'seconds': dt, 'cost_usd': cost, 'remaining_usd': (r.get('budget') or {}).get('session_cost_remaining_usd')}
    msg = r.get('message') or {}
    if r.get('finish_reason') != 'stop' or msg.get('refusal') or not isinstance(msg.get('content'), str):
        return dict(meta, ok=False, why=f"gemini finish {r.get('finish_reason')} refusal {msg.get('refusal')}"), None
    try:
        return dict(meta, ok=True), json.loads(msg['content'])
    except ValueError:
        return dict(meta, ok=False, why=f"gemini returned non-JSON: {msg['content'][:200]}"), None


def ask(ctx, question, images, schema, name='answer', effort=None, max_tokens=MAX_TOKENS, log=None):
    """One structured question about up to 8 image blocks -> {ok, answer, seconds, cost_usd, why}."""
    fmt = {"type": "json_schema", "json_schema": {"name": name, "strict": True, "schema": schema}}
    r, ans = _call(ctx, name, [{"type": "text", "text": question}] + list(images), fmt, effort, max_tokens)
    if log:
        log(f"gemini {name} {r.get('seconds')}s {_cost_label(r)}: {json.dumps(ans)[:300] if r['ok'] else r['why']}")
    return dict(r, answer=ans) if r['ok'] else r


def check(ctx, frames, question, log=None, crop=None, camera=None):
    """Yes / no question about one or more images -> {ok, yes, answer, reason, seconds}; ok False = no usable
    answer (including 'unsure')."""
    schema = {"type": "object", "additionalProperties": False, "required": ["answer", "reason"],
              "properties": {"answer": {"type": "string", "enum": ["yes", "no", "unsure"]},
                             "reason": {"type": "string", "description": "one short sentence"}}}
    frames = frames if isinstance(frames, (list, tuple)) else [frames]
    blocks = [image_block(f, crop=crop, camera=camera)[0] for f in frames]
    r = ask(ctx, question + ' Answer yes, no or unsure, with a one-sentence reason.', blocks, schema,
            name='check', log=log)
    if not r['ok']:
        return r
    a = r['answer']
    if (not isinstance(a, dict) or a.get('answer') not in ('yes', 'no', 'unsure')
            or not isinstance(a.get('reason'), str)):
        return {'ok': False, 'why': 'malformed yes/no answer', 'seconds': r['seconds']}
    return {'ok': a['answer'] != 'unsure', 'yes': a['answer'] == 'yes', 'answer': a['answer'],
            'reason': a['reason'], 'seconds': r['seconds']}


def point(ctx, frame, prompt, points, flags=None, lists=None, log=None, crop=None, camera=None):
    """Named points (and boolean flags / string lists) on one image.
    points: {name: 'description'} for one point, or {name: ('description', n)} for a list of about n points.
    -> {ok, px: {name: [u, v] or [[u, v], ...]}, flags, lists, seconds, raw}"""
    props, req = {}, []
    for k, d in points.items():
        props[k] = ({"type": "array", "items": PT, "description": f'{d[0]} (about {d[1]} points)'}
                    if isinstance(d, tuple) else dict(PT, description=f'{d}; [y, x] normalized to 0-1000'))
        req.append(k)
    for k, d in (flags or {}).items():
        props[k] = {"type": "boolean", "description": d}
        req.append(k)
    for k, d in (lists or {}).items():
        props[k] = {"type": "array", "items": {"type": "string"}, "description": d}
        req.append(k)
    schema = {"type": "object", "additionalProperties": False, "required": req, "properties": props}
    block, size, off = image_block(frame, crop=crop, camera=camera)
    r = ask(ctx, prompt + ' Points are [y, x] normalized to 0-1000.', [block], schema, name='point', log=log)
    if not r['ok']:
        return r
    a = r['answer']
    try:
        px = {k: ([to_px(p, size, off) for p in a[k]] if isinstance(d, tuple)
                  else to_px(a[k], size, off)) for k, d in points.items()}
        fs = {k: a[k] for k in (flags or {})}
        ls = {k: a[k] for k in (lists or {})}
        if (any(type(v) is not bool for v in fs.values())
                or any(not isinstance(v, list) or any(not isinstance(i, str) for i in v) for v in ls.values())):
            raise ValueError('invalid flag or list')
    except (TypeError, KeyError, ValueError) as e:
        return {'ok': False, 'why': f'malformed points: {e}', 'seconds': r['seconds']}
    return {'ok': True, 'px': px, 'flags': fs, 'lists': ls, 'seconds': r['seconds'], 'raw': a}


def segment(ctx, frame, what, effort=None, log=None, camera=None):
    """Segmentation masks of `what` in one image (Gemini's box_2d + polygon + label format).
    -> {ok, masks: [{label, box_px (u0, v0, u1, v1), poly_px [[u, v], ...]}], mask (uint8 full-size, 1 inside any
    polygon), seconds}. All polygon points use [y, x] order."""
    full = load_image(frame, camera)
    H, W = full.shape[:2]
    block, size, _ = image_block(full)
    r, ans = _call(ctx, 'segment', [{"type": "text", "text": SEG_PROMPT.format(what=what)}, block],
                   {"type": "json_object"}, effort, MAX_TOKENS)
    if not r['ok']:
        return r
    mask, masks = np.zeros((H, W), np.uint8), []
    try:
        if not isinstance(ans, dict) or not isinstance(ans.get('masks'), list):
            raise ValueError('expected a masks array')
        for m in ans['masks']:
            y0, x0, y1, x1 = m['box_2d']
            box = [*to_px([y0, x0], size), *to_px([y1, x1], size)]
            pp = np.array([to_px(p, size) for p in m['mask']], dtype=np.int32)
            if (not isinstance(m['label'], str) or box[2] <= box[0] or box[3] <= box[1]
                    or len(pp) < 3 or not cv2.contourArea(pp)):
                raise ValueError('invalid label, box or polygon')
            cv2.fillPoly(mask, [pp], 1)
            masks.append({'label': m['label'], 'box_px': box, 'poly_px': pp.tolist()})
    except (KeyError, TypeError, ValueError) as e:
        return {'ok': False, 'why': f'malformed masks: {e}', 'seconds': r['seconds']}
    if log:
        log(f"gemini segment {r['seconds']}s {_cost_label(r)}: {len(masks)} masks, {int(mask.sum())} px")
    return {'ok': bool(masks), 'masks': masks, 'mask': mask, 'seconds': r['seconds'],
            'why': '' if masks else 'no masks'}


def _cost_label(result):
    cost = result.get('cost_usd')
    return 'cost unreported' if cost is None else f'${cost}'


def usage():
    """API attempts in this process. Total cost is unknown if any is unreported."""
    return {'calls': len(calls), 'seconds': round(sum(c[0] for c in calls), 1),
            'cost_usd': None if any(c[1] is None for c in calls) else round(sum(c[1] for c in calls), 4)}
