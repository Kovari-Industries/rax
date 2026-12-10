"""Host-side local GPU vision service (RF-DETR, DINOv3, SAM 2.1) via TensorRT.

Runs a single warm TensorRT worker subprocess (using the host JetPack Python that
ships `tensorrt`, decoupled from the RAX/workspace Python version) and exposes
workspace-confined MCP tools (`vision_status`, `vision_detect`, `vision_segment`,
`vision_dino_match`). Zero downloads occur during a session.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from uuid import uuid4

from rax.storage_root import PROJECT, vision_models_dir

from .discovery import find_tensorrt_python, staged_models_ready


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
                [self._worker_python, '-m', 'rax.vision.worker',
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
