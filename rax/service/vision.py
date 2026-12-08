"""Host-side local GPU vision service (RF-DETR, DINOv3, SAM 2.1) via TensorRT.

Runs a single warm TensorRT worker subprocess (using the host JetPack Python that
ships `tensorrt`, decoupled from the RAX/workspace Python version) and exposes
workspace-confined MCP tools (`vision_status`, `vision_detect`, `vision_segment`,
`vision_dino_match`). Zero downloads occur during a session.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import threading
import time
from uuid import uuid4

from rax.storage_root import PROJECT, vision_models_dir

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


def find_tensorrt_python() -> str | None:
    """Find a host Python interpreter that can import `tensorrt`."""
    candidates = [sys.executable, '/usr/bin/python3', '/usr/bin/python3.12', shutil.which('python3')]
    # A virtual environment can link to the host interpreter and have different site packages.
    for exe in dict.fromkeys(candidates):
        if not exe or not Path(exe).is_file():
            continue
        probe = subprocess.run(
            [exe, '-c', 'import tensorrt, numpy, cv2'],
            capture_output=True, text=True, timeout=10,
        )
        if probe.returncode == 0:
            return exe
    return None


def _manifest_models(directory: Path) -> dict:
    try:
        models = json.loads((directory / 'manifest.json').read_text())['models']
    except (OSError, ValueError, TypeError, KeyError):
        return {}
    return models if isinstance(models, dict) else {}


def staged_vision_menu(models_dir: Path | None = None) -> list[dict]:
    """Read tool costs from disk without loading a model or starting a worker."""
    directory = Path(models_dir) if models_dir is not None else vision_models_dir()
    models = _manifest_models(directory)

    def measured(value):
        return type(value) in (int, float) and 0 <= value <= sys.float_info.max

    rows = []
    dino = 'dinov3' if isinstance(models.get('dinov3'), dict) else 'dinov2'
    for key, tool in (('rfdetr', 'vision_detect'), (dino, 'vision_dino_match'), ('sam', 'vision_segment')):
        spec = models.get(key)
        if not isinstance(spec, dict):
            continue
        latency = spec.get('warm_median_ms')
        size = spec.get('engine_mb')
        if not measured(size):
            keys = ('encoder_bytes', 'decoder_bytes') if key == 'sam' else ('engine_bytes',)
            sizes = [spec.get(k) for k in keys]
            size = sum(n / 1e6 for n in sizes) if all(measured(n) for n in sizes) else None
        latency = latency if measured(latency) else None
        timing = f'~{latency:g} ms warm' if latency is not None else 'warm latency unmeasured'
        footprint = f'{size:g} MB engine' if size is not None else 'engine size unknown'
        hw = spec.get('input_hw')
        if not (isinstance(hw, list) and len(hw) == 2 and all(type(n) is int and n > 0 for n in hw)):
            hw = None
        model = spec.get('name')
        rows.append({'tool': tool, 'model': model if isinstance(model, str) else key, 'input_hw': hw,
                     'latency_ms': latency, 'engine_mb': size, 'summary': f'[{timing}, {footprint}, offline]'})
    return rows


def staged_models_ready(models_dir: Path | None = None) -> bool:
    """True when a staged manifest and at least one compiled TensorRT engine exist on disk."""
    directory = Path(models_dir) if models_dir is not None else vision_models_dir()
    for name, spec in _manifest_models(directory).items():
        if not isinstance(spec, dict):
            continue
        keys = ('encoder_engine', 'decoder_engine') if name == 'sam' else ('engine',)
        if name in ('rfdetr', 'dinov2', 'dinov3', 'sam') and all(
            isinstance(spec.get(key), str) and (directory / spec[key]).is_file() for key in keys
        ):
            return True
    return False


def _workspace_path(workspace: Path, raw: str, *, must_exist: bool) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError('Path must be a non-empty string')
    ws = workspace.resolve()
    candidate = Path(raw)
    resolved = (candidate if candidate.is_absolute() else (ws / candidate)).resolve()
    if not resolved.is_relative_to(ws):
        raise PermissionError(f'Path must stay inside the agent workspace: {raw!r}')
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f'Image not found in workspace: {raw!r}')
    return resolved


STARTUP_TIMEOUT = 60.0
REQUEST_TIMEOUT = 20.0
MAX_REPLY_BYTES = 1 << 20


def _reply(sock, deadline):
    data = bytearray()
    while len(data) < MAX_REPLY_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('reply deadline expired')
        sock.settimeout(remaining)
        chunk = sock.recv(min(65536, MAX_REPLY_BYTES - len(data)))
        if not chunk:
            raise EOFError('worker closed its control socket')
        data.extend(chunk)
        if b'\n' in chunk:
            message = json.loads(data)
            if not isinstance(message, dict):
                raise ValueError('expected an object in worker reply')
            return message
    raise ValueError('worker reply too large')


class LocalVisionService:
    """Thread-safe host proxy to the warm TensorRT worker subprocess."""

    def __init__(self, workspace: Path, models_dir: Path | None = None, *, worker_python: str | None = None):
        self.workspace = Path(workspace).resolve()
        self.models_dir = (Path(models_dir) if models_dir is not None else vision_models_dir()).resolve()
        self._worker_python = worker_python or find_tensorrt_python()
        if not self._worker_python:
            raise RuntimeError('No host Python with tensorrt, numpy, and cv2 is available')
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._sock: socket.socket | None = None
        self._closed = False

    @classmethod
    def try_create(cls, workspace: Path, models_dir: Path | None = None) -> 'LocalVisionService | None':
        directory = Path(models_dir) if models_dir is not None else vision_models_dir()
        if not staged_models_ready(directory):
            return None
        py = find_tensorrt_python()
        if not py:
            return None
        return cls(workspace, directory, worker_python=py)

    def _ensure_worker(self):
        if self._closed:
            raise RuntimeError('Local vision service is closed')
        if self._proc is not None and self._proc.poll() is None:
            return
        self._discard_worker()
        self._sock, child = socket.socketpair()
        env = {**os.environ, 'PYTHONPATH': str(PROJECT), 'PYTHONDONTWRITEBYTECODE': '1'}
        with child:
            self._proc = subprocess.Popen(
                [self._worker_python, '-m', 'rax.service.vision_worker',
                 str(self.models_dir), str(self.workspace), str(child.fileno())],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL, stdout=2,
                cwd=str(PROJECT), env=env,
            )
        if not _reply(self._sock, time.monotonic() + STARTUP_TIMEOUT).get('ready'):
            raise ValueError('worker did not report ready')

    def _request(self, op: str, args: dict | None = None) -> dict:
        payload = (json.dumps({'op': op, 'args': args or {}}) + '\n').encode()
        with self._lock:
            try:
                self._ensure_worker()
                assert self._sock is not None
                deadline = time.monotonic() + REQUEST_TIMEOUT
                self._sock.settimeout(REQUEST_TIMEOUT)
                self._sock.sendall(payload)
                reply = _reply(self._sock, deadline)
                if reply.get('ok') is True and isinstance(reply.get('result'), dict):
                    return reply['result']
                if reply.get('ok') is not False:
                    raise ValueError('invalid worker result')
            except (OSError, EOFError, ValueError) as exc:
                self._discard_worker()
                raise RuntimeError(f'Local vision worker failed during {op}: {exc}') from exc
            raise RuntimeError(reply.get('error') or f'vision {op} failed')

    def _rel(self, path: str) -> str:
        return str(Path(path).relative_to(self.workspace))

    def call(self, name: str, arguments: dict) -> dict:
        if name == 'vision_status':
            if arguments:
                raise ValueError('vision_status takes no arguments')
            return self._request('status')
        if name == 'vision_detect':
            extra = set(arguments) - {'image_path', 'score_threshold', 'max_detections', 'classes'}
            if extra:
                raise ValueError(f'Unexpected arguments for vision_detect: {sorted(extra)}')
            img = _workspace_path(self.workspace, arguments.get('image_path'), must_exist=True)
            payload = {'image_path': str(img)}
            for k in ('score_threshold', 'max_detections', 'classes'):
                if k in arguments and arguments[k] is not None:
                    payload[k] = arguments[k]
            return self._request('detect', payload)
        if name == 'vision_segment':
            extra = set(arguments) - {'image_path', 'points_px', 'point_labels', 'box_xyxy_px', 'output_mask_path'}
            if extra:
                raise ValueError(f'Unexpected arguments for vision_segment: {sorted(extra)}')
            img = _workspace_path(self.workspace, arguments.get('image_path'), must_exist=True)
            out_mask = None
            if arguments.get('output_mask_path'):
                out_mask = str(_workspace_path(self.workspace, arguments['output_mask_path'], must_exist=False))
            if out_mask is None:
                out_mask = str(self.workspace / 'runtime' / 'vision' / f'sam_{uuid4().hex}.png')
            payload = {
                'image_path': str(img),
                'points_px': arguments.get('points_px'),
                'point_labels': arguments.get('point_labels'),
                'box_xyxy_px': arguments.get('box_xyxy_px'),
                'output_mask_path': out_mask,
            }
            res = self._request('segment', payload)
            if 'mask_path' in res:
                res['mask_path'] = self._rel(res['mask_path'])
            return res
        if name == 'vision_dino_match':
            extra = set(arguments) - {
                'source_image_path', 'target_image_path', 'points_px', 'target_box_xyxy_px', 'output_npz_path',
            }
            if extra:
                raise ValueError(f'Unexpected arguments for vision_dino_match: {sorted(extra)}')
            src = _workspace_path(self.workspace, arguments.get('source_image_path'), must_exist=True)
            tgt = _workspace_path(self.workspace, arguments.get('target_image_path'), must_exist=True)
            out_npz = None
            if arguments.get('output_npz_path'):
                out_npz = str(_workspace_path(self.workspace, arguments['output_npz_path'], must_exist=False))
            payload = {
                'source_image_path': str(src),
                'target_image_path': str(tgt),
                'points_px': arguments.get('points_px'),
                'target_box_xyxy_px': arguments.get('target_box_xyxy_px'),
                'output_npz_path': out_npz,
            }
            res = self._request('dino_match', payload)
            if 'features_npz' in res:
                res['features_npz'] = self._rel(res['features_npz'])
            return res
        raise KeyError(f'Unknown vision tool: {name!r}')

    def _discard_worker(self):
        if self._sock is not None:
            self._sock.close()
            self._sock = None
        proc, self._proc = self._proc, None
        if proc is not None:
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2)

    def close(self):
        with self._lock:
            self._closed = True
            self._discard_worker()
