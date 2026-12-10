"""Resident TensorRT 10.x vision worker for RF-DETR, DINOv3, and SAM 2.1.

Runs cleanly under JetPack's system Python (e.g. /usr/bin/python3.12 with tensorrt,
numpy, cv2, libcudart) or in-process whenever `tensorrt` is importable, keeping
engines warm in GPU memory so each call completes in tens of milliseconds with zero
network access and zero PyTorch runtime overhead.
"""
from __future__ import annotations

import ctypes
import json
import os
import platform
import socket
import sys
from pathlib import Path

from .engine import LocalVisionEngine


def _serve(models_dir, workspace, stream):
    engine = LocalVisionEngine(models_dir, workspace)
    stream.write(json.dumps({'ready': True, 'status': engine.status()}) + '\n')
    stream.flush()
    try:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
                op = req.get('op')
                args = req.get('args') or {}
                if op == 'status':
                    res = engine.status()
                elif op == 'detect':
                    res = engine.detect(**args)
                elif op == 'segment':
                    res = engine.segment(**args)
                elif op == 'dino_match':
                    res = engine.dino_match(**args)
                elif op == 'shutdown':
                    stream.write(json.dumps({'ok': True, 'result': {'stopped': True}}) + '\n')
                    stream.flush()
                    break
                else:
                    raise ValueError(f'Unknown vision op: {op!r}')
                stream.write(json.dumps({'ok': True, 'result': res}) + '\n')
            except Exception as exc:
                stream.write(json.dumps({'ok': False, 'error': f'{type(exc).__name__}: {exc}'}) + '\n')
            stream.flush()
    finally:
        engine.close()


def benchmark_models(root, selected, warmup, iterations):
    engine = LocalVisionEngine(root, root, selected=selected, warmup=warmup, iterations=iterations)
    try:
        missing = set(selected) - engine._measurements.keys()
        if missing:
            raise FileNotFoundError(f"Missing engines for {sorted(missing)}")
        # The CUDA driver returns the active device name on discrete and integrated GPUs.
        gpu_name = None
        try:
            driver = ctypes.CDLL('libcuda.so.1')
            name = ctypes.create_string_buffer(256)
            device = ctypes.c_int()
            if driver.cuCtxGetDevice(ctypes.byref(device)) == 0 and driver.cuDeviceGetName(name, len(name), device) == 0:
                gpu_name = name.value.decode()
        except (AttributeError, OSError):
            pass
        host = {'platform': platform.system(), 'machine': platform.machine(), 'gpu_name': gpu_name,
                'memory_gib': round(os.sysconf('SC_PHYS_PAGES') * os.sysconf('SC_PAGE_SIZE') / 2**30, 2),
                'tensorrt_version': engine._trt.__version__}
        return {'host': host, 'models': engine._measurements}
    finally:
        engine.close()


if __name__ == '__main__':
    if sys.argv[1:2] == ['--benchmark']:
        result = benchmark_models(Path(sys.argv[2]), sys.argv[5:], int(sys.argv[3]), int(sys.argv[4]))
        print(json.dumps(result, allow_nan=False))
        raise SystemExit(0)
    if len(sys.argv) != 4:
        raise SystemExit('usage: python -m rax.vision.worker <models_dir> <workspace> <control_fd>')
    with socket.socket(fileno=int(sys.argv[3])) as sock, sock.makefile('rw', encoding='utf-8') as stream:
        _serve(Path(sys.argv[1]), Path(sys.argv[2]), stream)
