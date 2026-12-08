"""Resident TensorRT 10.x vision worker for RF-DETR, DINOv3, and SAM 2.1.

Runs cleanly under JetPack's system Python (e.g. /usr/bin/python3.12 with tensorrt,
numpy, cv2, libcudart) or in-process whenever `tensorrt` is importable, keeping
engines warm in GPU memory so each call completes in tens of milliseconds with zero
network access and zero PyTorch runtime overhead.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import os
import platform
import socket
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from rax.service.vision_files import open_image, write_output

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _load_cudart():
    for candidate in (
        '/usr/local/cuda/lib64/libcudart.so',
        'libcudart.so',
        'libcudart.so.13',
        'libcudart.so.12',
    ):
        try:
            lib = ctypes.CDLL(candidate)
            break
        except OSError:
            continue
    else:
        raise RuntimeError('CUDA runtime library (libcudart.so) not found')
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int
    return lib


class _DeviceBuffer:
    def __init__(self, cudart):
        self._cudart = cudart
        self.ptr = ctypes.c_void_p(0)
        self.capacity = 0

    def ensure(self, nbytes: int) -> int:
        needed = max(1, int(nbytes))
        if needed <= self.capacity and self.ptr.value:
            return int(self.ptr.value)
        self.free()
        ptr = ctypes.c_void_p(0)
        rc = self._cudart.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(needed))
        if rc != 0:
            raise RuntimeError(f'cudaMalloc({needed}) failed with CUDA error {rc}')
        self.ptr = ptr
        self.capacity = needed
        return int(self.ptr.value)

    def free(self):
        if self.ptr.value:
            self._cudart.cudaFree(self.ptr)
            self.ptr = ctypes.c_void_p(0)
            self.capacity = 0


class TrtRunner:
    """Thin TensorRT 10 execute_async_v3 runner with reusable device buffers."""

    def __init__(self, engine_path: Path, trt_mod, cudart, runtime):
        self.path = Path(engine_path)
        self._trt = trt_mod
        self._cudart = cudart
        self._engine = runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f'Failed to deserialize TensorRT engine {self.path}')
        self._context = self._engine.create_execution_context()
        if self._context is None:
            raise RuntimeError(f'Failed to create execution context for {self.path}')
        self._stream = ctypes.c_void_p(0)
        rc = self._cudart.cudaStreamCreate(ctypes.byref(self._stream))
        if rc != 0:
            raise RuntimeError(f'cudaStreamCreate failed with error {rc}')
        self.inputs = []
        self.outputs = []
        self._dtypes = {}
        self._buffers = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            self._dtypes[name] = np.dtype(trt_mod.nptype(self._engine.get_tensor_dtype(name)))
            self._buffers[name] = _DeviceBuffer(cudart)
            if mode == trt_mod.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)

    @property
    def io_buffer_bytes(self):
        """Bytes reserved on the device for tensor inputs and outputs."""
        return sum(buffer.capacity for buffer in self._buffers.values())

    def infer(self, feed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        for name in self.inputs:
            if name not in feed:
                raise KeyError(f'Missing engine input {name!r}')
            arr = np.ascontiguousarray(feed[name], dtype=self._dtypes[name])
            if not self._context.set_input_shape(name, tuple(arr.shape)):
                raise RuntimeError(f'Invalid shape {arr.shape} for input {name!r}')
            addr = self._buffers[name].ensure(arr.nbytes)
            if arr.nbytes > 0:
                rc = self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(addr),
                    ctypes.c_void_p(arr.ctypes.data),
                    ctypes.c_size_t(arr.nbytes),
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                    self._stream,
                )
                if rc != 0:
                    raise RuntimeError(f'cudaMemcpyAsync H2D failed ({rc}) for {name!r}')
            self._context.set_tensor_address(name, addr)

        host_outputs = {}
        for name in self.outputs:
            shape = tuple(int(d) for d in self._context.get_tensor_shape(name))
            if any(d < 0 for d in shape):
                raise RuntimeError(f'Unresolved output shape {shape} for {name!r}')
            out = np.empty(shape, dtype=self._dtypes[name])
            addr = self._buffers[name].ensure(out.nbytes)
            self._context.set_tensor_address(name, addr)
            host_outputs[name] = (out, addr)

        if not self._context.execute_async_v3(int(self._stream.value)):
            raise RuntimeError(f'TensorRT execute_async_v3 failed for {self.path.name}')

        result = {}
        for name, (out, addr) in host_outputs.items():
            if out.nbytes > 0:
                rc = self._cudart.cudaMemcpyAsync(
                    ctypes.c_void_p(out.ctypes.data),
                    ctypes.c_void_p(addr),
                    ctypes.c_size_t(out.nbytes),
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                    self._stream,
                )
                if rc != 0:
                    raise RuntimeError(f'cudaMemcpyAsync D2H failed ({rc}) for {name!r}')
            result[name] = out

        rc = self._cudart.cudaStreamSynchronize(self._stream)
        if rc != 0:
            raise RuntimeError(f'cudaStreamSynchronize failed ({rc})')
        return result

    def close(self):
        for buf in self._buffers.values():
            buf.free()
        if self._stream.value:
            self._cudart.cudaStreamDestroy(self._stream)
            self._stream = ctypes.c_void_p(0)


def _file_key(image):
    st = os.fstat(image.fileno())
    return (st.st_dev, st.st_ino, st.st_ctime_ns, st.st_size)


def _read_rgb(image) -> np.ndarray:
    bgr = cv2.imdecode(np.frombuffer(image.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Unable to decode image')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _preprocess_rgb(rgb: np.ndarray, size_hw: tuple[int, int], *, normalize: bool) -> np.ndarray:
    h, w = size_hw
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    tensor = resized.astype(np.float32) * (1.0 / 255.0)
    tensor = np.transpose(tensor, (2, 0, 1))[None, ...]
    if normalize:
        tensor = (tensor - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(tensor, dtype=np.float32)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class LocalVisionEngine:
    """Warm GPU TensorRT host engine serving RF-DETR, DINOv3, and SAM 2.1."""

    def __init__(self, models_dir: Path, workspace: Path, *, selected=None, warmup=1, iterations=None):
        import tensorrt as trt
        self.workspace = workspace
        self.models_dir = Path(models_dir).resolve()
        manifest_path = self.models_dir / 'manifest.json'
        if not manifest_path.is_file():
            raise FileNotFoundError(f'Missing vision manifest: {manifest_path}')
        self.manifest = json.loads(manifest_path.read_text())
        if selected is not None:
            self.manifest['models'] = {k: self.manifest['models'][k] for k in selected}
        self._trt = trt
        self._cudart = _load_cudart()
        self._logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(self._logger)
        self._runners: dict[str, TrtRunner] = {}
        self._dino_key: str | None = None
        self._sam_cache: OrderedDict[tuple[int, int, int, int], tuple[tuple[int, int], dict[str, np.ndarray]]] = OrderedDict()
        self._dino_cache: OrderedDict[tuple[int, int, int, int], tuple[tuple[int, int], np.ndarray]] = OrderedDict()
        self._labels: dict[int, str] = {}
        try:
            self._load_all(benchmark=selected is not None)
            self._measurements = self._warmup(warmup, iterations)
        except Exception:
            self.close()
            raise

    def _warmup(self, warmup=1, iterations=None):
        """Time synchronized inference with a fixed input. Exclude allocation and cold runs."""
        if warmup < 1 or (iterations is not None and iterations < 1):
            raise ValueError("warmup and iterations must be positive")
        measurements = {}
        for key, spec in self.manifest['models'].items():
            names = ('sam_encoder', 'sam_decoder') if key == 'sam' else (key,)
            if not all(name in self._runners for name in names):
                continue
            runners = [self._runners[name] for name in names]
            default_size = {'rfdetr': 512, 'sam': 1024}.get(key, 576)
            h, w = spec.get('input_hw', (default_size, default_size))
            feed = {'pixel_values': np.zeros((1, 3, h, w), dtype=np.float32)}
            prompt = {
                'input_points': np.zeros((1, 1, 1, 2), dtype=np.float32),
                'input_labels': np.ones((1, 1, 1), dtype=np.int64),
                'input_boxes': np.zeros((1, 0, 4), dtype=np.float32),
            } if key == 'sam' else None
            required = ['warm_median_ms', 'warm_p95_ms']
            if prompt is not None:
                required += ['encoder_median_ms', 'decoder_median_ms']
            samples = iterations
            if samples is None:
                staged = [spec.get(k) for k in required]
                complete = all(type(v) in (int, float) and np.isfinite(v) and v >= 0 for v in staged)
                samples = 0 if complete else 3
            totals, encoder, decoder = [], [], []
            for i in range(warmup + samples):
                start = time.perf_counter()
                out = runners[0].infer(feed)
                split = time.perf_counter()
                if prompt is not None:
                    runners[1].infer({**prompt, **out})
                end = time.perf_counter() if prompt is not None else split
                if i >= warmup:
                    totals.append((end - start) * 1000)
                    if prompt is not None:
                        encoder.append((split - start) * 1000)
                        decoder.append((end - split) * 1000)
            stats = {
                'engine_mb': sum(r.path.stat().st_size for r in runners) / 1e6,
                'device_io_mb': sum(r.io_buffer_bytes for r in runners) / 1e6,
            }
            if totals:
                stats.update(warm_median_ms=round(float(np.median(totals)), 3),
                             warm_p95_ms=round(float(np.percentile(totals, 95)), 3))
                if encoder:
                    stats.update(encoder_median_ms=round(float(np.median(encoder)), 3),
                                 decoder_median_ms=round(float(np.median(decoder)), 3))
            measurements[key] = stats
        return measurements

    def _load_all(self, *, benchmark=False):
        models = self.manifest.get('models', {})
        if 'rfdetr' in models:
            spec = models['rfdetr']
            eng = self.models_dir / spec['engine']
            if eng.is_file():
                self._runners['rfdetr'] = TrtRunner(eng, self._trt, self._cudart, self._runtime)
                raw_labels = spec.get('id2label') or {}
                self._labels = {int(k): str(v) for k, v in raw_labels.items()}
        for dino_key in ('dinov3', 'dinov2'):
            if dino_key in models:
                spec = models[dino_key]
                eng = self.models_dir / spec['engine']
                if eng.is_file():
                    self._runners[dino_key] = TrtRunner(eng, self._trt, self._cudart, self._runtime)
                    self._dino_key = self._dino_key or dino_key
                    if not benchmark:
                        break
        if 'sam' in models:
            spec = models['sam']
            enc = self.models_dir / spec['encoder_engine']
            dec = self.models_dir / spec['decoder_engine']
            if enc.is_file() and dec.is_file():
                self._runners['sam_encoder'] = TrtRunner(enc, self._trt, self._cudart, self._runtime)
                self._runners['sam_decoder'] = TrtRunner(dec, self._trt, self._cudart, self._runtime)

    def status(self) -> dict:
        return {
            'models_dir': str(self.models_dir),
            'tensorrt_version': self._trt.__version__,
            'loaded': sorted(self._runners.keys()),
            **({'host': self.manifest['host']} if 'host' in self.manifest else {}),
            'models': {
                name: {**{k: v for k, v in spec.items() if k != 'id2label'}, **self._measurements.get(name, {})}
                for name, spec in self.manifest.get('models', {}).items()
            },
            'sam_cache_entries': len(self._sam_cache),
            'dino_cache_entries': len(self._dino_cache),
        }

    def detect(
        self,
        image_path: str,
        *,
        score_threshold: float = 0.35,
        max_detections: int = 25,
        classes: list[str] | None = None,
    ) -> dict:
        if 'rfdetr' not in self._runners:
            raise RuntimeError('RF-DETR engine is not loaded')
        t0 = time.perf_counter()
        spec = self.manifest['models']['rfdetr']
        size_hw = tuple(spec.get('input_hw', [512, 512]))
        normalize = bool(spec.get('normalize', True))
        with open_image(self.workspace, Path(image_path)) as image:
            rgb = _read_rgb(image)
        orig_h, orig_w = rgb.shape[:2]
        inp = _preprocess_rgb(rgb, size_hw, normalize=normalize)
        t_inf = time.perf_counter()
        out = self._runners['rfdetr'].infer({'pixel_values': inp})
        infer_ms = (time.perf_counter() - t_inf) * 1000.0

        boxes = out['pred_boxes'][0]  # (300, 4) cx, cy, w, h normalized [0, 1]
        probs = _sigmoid(out['logits'][0])  # (300, 91)
        class_ids = np.argmax(probs, axis=1)
        scores = probs[np.arange(len(probs)), class_ids]
        allowed = {c.lower() for c in classes} if classes else None
        order = np.argsort(-scores)
        detections = []
        for idx in order:
            score = float(scores[idx])
            if score < score_threshold:
                break
            cid = int(class_ids[idx])
            label = self._labels.get(cid, f'class_{cid}')
            if allowed is not None and label.lower() not in allowed:
                continue
            cx, cy, bw, bh = [float(v) for v in boxes[idx]]
            x1 = max(0.0, min(float(orig_w), (cx - bw / 2.0) * orig_w))
            y1 = max(0.0, min(float(orig_h), (cy - bh / 2.0) * orig_h))
            x2 = max(0.0, min(float(orig_w), (cx + bw / 2.0) * orig_w))
            y2 = max(0.0, min(float(orig_h), (cy + bh / 2.0) * orig_h))
            detections.append({
                'label': label,
                'class_id': cid,
                'score': round(score, 4),
                'box_xyxy_px': [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
            if len(detections) >= max_detections:
                break
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            'model': spec.get('name', 'rfdetr_small'),
            'image_hw': [orig_h, orig_w],
            'detections': detections,
            'inference_ms': round(infer_ms, 2),
            'latency_ms': round(total_ms, 2),
        }

    def _dino_grid(self, path: Path) -> tuple[tuple[int, int], np.ndarray, bool, float]:
        assert self._dino_key is not None
        with open_image(self.workspace, path) as image:
            key = _file_key(image)
            if key in self._dino_cache:
                self._dino_cache.move_to_end(key)
                hw, grid = self._dino_cache[key]
                return hw, grid, True, 0.0
            spec = self.manifest['models'][self._dino_key]
            size_hw = tuple(spec.get('input_hw', [576, 576]))
            patch = int(spec.get('patch_size', 16))
            n_reg = int(spec.get('num_register_tokens', 4))
            rgb = _read_rgb(image)
        orig_hw = (rgb.shape[0], rgb.shape[1])
        inp = _preprocess_rgb(rgb, size_hw, normalize=True)
        t_inf = time.perf_counter()
        out = self._runners[self._dino_key].infer({'pixel_values': inp})
        infer_ms = (time.perf_counter() - t_inf) * 1000.0
        tokens = out['last_hidden_state'][0]  # (1 + n_reg + gh*gw, dim)
        gh, gw = size_hw[0] // patch, size_hw[1] // patch
        patches = tokens[1 + n_reg:1 + n_reg + gh * gw].astype(np.float32)
        norms = np.linalg.norm(patches, axis=-1, keepdims=True)
        patches = patches / np.maximum(norms, 1e-8)
        grid = patches.reshape(gh, gw, -1)
        self._dino_cache[key] = (orig_hw, grid)
        while len(self._dino_cache) > 16:
            self._dino_cache.popitem(last=False)
        return orig_hw, grid, False, infer_ms

    def dino_match(
        self,
        source_image_path: str,
        target_image_path: str,
        points_px: list[list[float]],
        *,
        target_box_xyxy_px: list[float] | None = None,
        output_npz_path: str | None = None,
    ) -> dict:
        if not self._dino_key or self._dino_key not in self._runners:
            raise RuntimeError('DINO engine is not loaded')
        t0 = time.perf_counter()
        src_path = Path(source_image_path)
        tgt_path = Path(target_image_path)
        (src_h, src_w), src_grid, src_cached, src_ms = self._dino_grid(src_path)
        (tgt_h, tgt_w), tgt_grid, tgt_cached, tgt_ms = self._dino_grid(tgt_path)
        gh, gw, dim = src_grid.shape

        roi_mask = np.ones((gh, gw), dtype=bool)
        x_min, y_min, x_max, y_max = 0., 0., float(tgt_w), float(tgt_h)
        if target_box_xyxy_px is not None:
            x_min, y_min, x_max, y_max = map(float, target_box_xyxy_px)
            if not np.isfinite([x_min, y_min, x_max, y_max]).all() or x_min >= x_max or y_min >= y_max:
                raise ValueError('Expected a finite target box with positive area')
            xs = (np.arange(gw) + 0.5) * tgt_w / gw
            ys = (np.arange(gh) + 0.5) * tgt_h / gh
            roi_mask = ((ys >= y_min) & (ys <= y_max))[:, None] & ((xs >= x_min) & (xs <= x_max))
            if not roi_mask.any():
                raise ValueError('Target box contains no target patch centers')

        matches = []
        for pt in points_px:
            u, v = float(pt[0]), float(pt[1])
            gx = np.clip(u / src_w * gw - 0.5, 0.0, gw - 1.0)
            gy = np.clip(v / src_h * gh - 0.5, 0.0, gh - 1.0)
            x0, y0 = int(np.floor(gx)), int(np.floor(gy))
            x1, y1 = min(gw - 1, x0 + 1), min(gh - 1, y0 + 1)
            wx, wy = gx - x0, gy - y0
            feat = (
                (1 - wx) * (1 - wy) * src_grid[y0, x0]
                + wx * (1 - wy) * src_grid[y0, x1]
                + (1 - wx) * wy * src_grid[y1, x0]
                + wx * wy * src_grid[y1, x1]
            )
            feat = feat / max(float(np.linalg.norm(feat)), 1e-8)
            sim = np.tensordot(tgt_grid, feat, axes=([-1], [0]))  # (gh, gw)
            masked = np.where(roi_mask, sim, -np.inf)
            flat_idx = int(np.argmax(masked))
            br, bc = divmod(flat_idx, gw)
            # 3x3 temperature-weighted sub-patch refinement
            r_lo, r_hi = max(0, br - 1), min(gh, br + 2)
            c_lo, c_hi = max(0, bc - 1), min(gw, bc + 2)
            patch_sim = masked[r_lo:r_hi, c_lo:c_hi]
            weights = np.exp((patch_sim - float(patch_sim.max())) * 20.0)
            weights /= float(weights.sum())
            rs = np.arange(r_lo, r_hi, dtype=np.float32)[:, None]
            cs = np.arange(c_lo, c_hi, dtype=np.float32)[None, :]
            ref_r = float((weights * rs).sum())
            ref_c = float((weights * cs).sum())
            tu = (ref_c + 0.5) * tgt_w / gw
            tv = (ref_r + 0.5) * tgt_h / gh
            matches.append({
                'source_px': [round(u, 2), round(v, 2)],
                'target_px': [max(x_min, min(x_max, round(tu, 2))), max(y_min, min(y_max, round(tv, 2)))],
                'similarity': round(float(sim[br, bc]), 4),
                'grid_rc': [br, bc],
            })

        saved_npz = None
        if output_npz_path:
            out_p = Path(output_npz_path)
            with write_output(self.workspace, out_p) as output:
                np.savez_compressed(
                    output, target_features=tgt_grid.astype(np.float16),
                    target_hw=np.array([tgt_h, tgt_w], dtype=np.int32),
                )
            saved_npz = str(out_p)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            'model': self.manifest['models'][self._dino_key].get('name', self._dino_key),
            'grid_hw': [gh, gw],
            'feature_dim': dim,
            'source_cached': src_cached,
            'target_cached': tgt_cached,
            'inference_ms': round(src_ms + tgt_ms, 2),
            'latency_ms': round(total_ms, 2),
            'matches': matches,
            **({'features_npz': saved_npz} if saved_npz else {}),
        }

    def _sam_embed(self, path: Path) -> tuple[tuple[int, int], dict[str, np.ndarray], bool, float]:
        with open_image(self.workspace, path) as image:
            key = _file_key(image)
            if key in self._sam_cache:
                self._sam_cache.move_to_end(key)
                hw, embeds = self._sam_cache[key]
                return hw, embeds, True, 0.0
            spec = self.manifest['models']['sam']
            size_hw = tuple(spec.get('input_hw', [1024, 1024]))
            rgb = _read_rgb(image)
        orig_hw = (rgb.shape[0], rgb.shape[1])
        inp = _preprocess_rgb(rgb, size_hw, normalize=True)
        t_inf = time.perf_counter()
        embeds = self._runners['sam_encoder'].infer({'pixel_values': inp})
        enc_ms = (time.perf_counter() - t_inf) * 1000.0
        self._sam_cache[key] = (orig_hw, embeds)
        while len(self._sam_cache) > 4:
            self._sam_cache.popitem(last=False)
        return orig_hw, embeds, False, enc_ms

    def segment(
        self,
        image_path: str,
        *,
        points_px: list[list[float]] | None = None,
        point_labels: list[int] | None = None,
        box_xyxy_px: list[float] | None = None,
        output_mask_path: str | None = None,
    ) -> dict:
        if 'sam_encoder' not in self._runners or 'sam_decoder' not in self._runners:
            raise RuntimeError('SAM engines are not loaded')
        if not points_px and box_xyxy_px is None:
            raise ValueError('Provide points_px and/or box_xyxy_px')
        t0 = time.perf_counter()
        spec = self.manifest['models']['sam']
        in_h, in_w = spec.get('input_hw', [1024, 1024])
        path = Path(image_path)
        (orig_h, orig_w), embeds, cached, enc_ms = self._sam_embed(path)
        sx, sy = float(in_w) / float(orig_w), float(in_h) / float(orig_h)

        if points_px:
            if len(points_px) > 16:
                raise ValueError('At most 16 points are supported per SAM call')
            labels = list(point_labels) if point_labels is not None else [1] * len(points_px)
            if len(labels) != len(points_px):
                raise ValueError('point_labels length must match points_px')
            pts = np.array([[[float(u) * sx, float(v) * sy] for u, v in points_px]], dtype=np.float32)
            pts = pts[:, None, :, :] if pts.ndim == 3 else pts
            lbls = np.array([[labels]], dtype=np.int64)
        else:
            # Box-only prompt: supply a padding point with label -1.
            pts = np.zeros((1, 1, 1, 2), dtype=np.float32)
            lbls = np.full((1, 1, 1), -1, dtype=np.int64)

        if box_xyxy_px is not None:
            x1, y1, x2, y2 = [float(v) for v in box_xyxy_px]
            boxes = np.array([[[x1 * sx, y1 * sy, x2 * sx, y2 * sy]]], dtype=np.float32)
        else:
            boxes = np.zeros((1, 0, 4), dtype=np.float32)

        feed = {
            'input_points': pts,
            'input_labels': lbls,
            'input_boxes': boxes,
            'image_embeddings.0': embeds['image_embeddings.0'],
            'image_embeddings.1': embeds['image_embeddings.1'],
            'image_embeddings.2': embeds['image_embeddings.2'],
        }
        t_dec = time.perf_counter()
        out = self._runners['sam_decoder'].infer(feed)
        dec_ms = (time.perf_counter() - t_dec) * 1000.0

        iou_scores = [round(float(x), 4) for x in out['iou_scores'].reshape(-1)]
        best_idx = int(np.argmax(out['iou_scores'].reshape(-1)))
        mask_logits = out['pred_masks'][0, 0, best_idx]  # (256, 256)
        obj_score = float(out['object_score_logits'].reshape(-1)[0])
        upsampled = cv2.resize(mask_logits.astype(np.float32), (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        binary = (upsampled > 0.0).astype(np.uint8) * 255

        ys, xs = np.nonzero(binary)
        area_px = int(len(xs))
        if area_px > 0:
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
            centroid = [round(float(xs.mean()), 2), round(float(ys.mean()), 2)]
        else:
            bbox = None
            centroid = None

        mask_path = None
        if output_mask_path:
            dest = Path(output_mask_path)
            ok, encoded = cv2.imencode('.png', binary)
            if not ok:
                raise ValueError('Unable to encode mask')
            with write_output(self.workspace, dest) as output:
                output.write(encoded.tobytes())
            mask_path = str(dest)

        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            'model': spec.get('name', 'sam2.1_hiera_tiny'),
            'image_hw': [orig_h, orig_w],
            'encoder_cached': cached,
            'encoder_ms': round(enc_ms, 2),
            'decoder_ms': round(dec_ms, 2),
            'latency_ms': round(total_ms, 2),
            'iou_scores': iou_scores,
            'best_index': best_idx,
            'best_iou': iou_scores[best_idx],
            'object_score_logit': round(obj_score, 4),
            'area_px': area_px,
            'area_fraction': round(area_px / float(orig_h * orig_w), 5),
            'bbox_xyxy_px': bbox,
            'centroid_px': centroid,
            **({'mask_path': mask_path} if mask_path else {}),
        }

    def close(self):
        for runner in self._runners.values():
            runner.close()
        self._runners.clear()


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
        raise SystemExit('usage: python -m rax.service.vision_worker <models_dir> <workspace> <control_fd>')
    with socket.socket(fileno=int(sys.argv[3])) as sock, sock.makefile('rw', encoding='utf-8') as stream:
        _serve(Path(sys.argv[1]), Path(sys.argv[2]), stream)
