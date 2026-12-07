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
import subprocess
import sys
import threading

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
        'Run local GPU RF-DETR object detection on a saved workspace image (<100 ms warm). '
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
        'Caches the image embedding across prompts on the same frame so repeat prompts take <15 ms. '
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
        'target workspace image (<100 ms warm; embeddings cached across calls). Maps reference '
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
                'description': 'Optional search ROI [x1, y1, x2, y2] in target_image_path pixels.',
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
    candidates = [sys.executable, '/usr/bin/python3.12', shutil.which('python3') or '']
    seen = set()
    for exe in candidates:
        if not exe:
            continue
        resolved = str(Path(exe).resolve())
        if resolved in seen or not Path(exe).is_file():
            continue
        seen.add(resolved)
        probe = subprocess.run(
            [exe, '-c', 'import tensorrt, numpy, cv2'],
            capture_output=True, text=True, timeout=10,
        )
        if probe.returncode == 0:
            return exe
    return None


def staged_models_ready(models_dir: Path | None = None) -> bool:
    """True when a staged manifest and at least one compiled TensorRT engine exist on disk."""
    directory = Path(models_dir) if models_dir is not None else vision_models_dir()
    manifest_path = directory / 'manifest.json'
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, ValueError):
        return False
    models = manifest.get('models') or {}
    for spec in models.values():
        if not isinstance(spec, dict):
            continue
        for key in ('engine', 'encoder_engine'):
            rel = spec.get(key)
            if rel and (directory / rel).is_file():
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
        if self._proc is not None and self._proc.poll() is None:
            return
        env = {**os.environ, 'PYTHONPATH': str(PROJECT), 'PYTHONDONTWRITEBYTECODE': '1'}
        proc = subprocess.Popen(
            [self._worker_python, '-m', 'rax.service.vision_worker', str(self.models_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            cwd=str(PROJECT),
            env=env,
        )
        ready_line = proc.stdout.readline() if proc.stdout else ''
        if not ready_line:
            err = proc.stderr.read().strip() if proc.stderr else 'worker exited during startup'
            proc.wait(timeout=5)
            raise RuntimeError(f'Local vision worker failed to start: {err}')
        ready = json.loads(ready_line)
        if not ready.get('ready'):
            raise RuntimeError(f'Local vision worker startup error: {ready}')
        self._proc = proc

    def _request(self, op: str, args: dict | None = None) -> dict:
        with self._lock:
            self._ensure_worker()
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            self._proc.stdin.write(json.dumps({'op': op, 'args': args or {}}) + '\n')
            self._proc.stdin.flush()
            line = self._proc.stdout.readline()
            if not line:
                err = self._proc.stderr.read().strip() if self._proc.stderr else 'worker closed stdout'
                self.close()
                raise RuntimeError(f'Local vision worker died during {op}: {err}')
            reply = json.loads(line)
            if not reply.get('ok'):
                raise RuntimeError(reply.get('error') or f'vision {op} failed')
            return reply['result']

    def _rel(self, path: str | None) -> str | None:
        if not path:
            return None
        p = Path(path).resolve()
        if p.is_relative_to(self.workspace):
            return str(p.relative_to(self.workspace))
        return str(p)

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
            mask_dir = str(self.workspace / 'runtime' / 'vision')
            payload = {
                'image_path': str(img),
                'points_px': arguments.get('points_px'),
                'point_labels': arguments.get('point_labels'),
                'box_xyxy_px': arguments.get('box_xyxy_px'),
                'output_mask_path': out_mask,
                'mask_dir': mask_dir,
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

    def close(self):
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({'op': 'shutdown'}) + '\n')
                proc.stdin.flush()
                proc.wait(timeout=3)
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=3)
