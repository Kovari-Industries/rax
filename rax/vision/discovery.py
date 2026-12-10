"""Discover staged models and the interpreter used by the host worker."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

from rax.storage_root import vision_models_dir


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
