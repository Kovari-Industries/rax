"""CUDA device buffers and TensorRT execution contexts for the vision worker."""
from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

CUDA_MEMCPY_HOST_TO_DEVICE = 1
CUDA_MEMCPY_DEVICE_TO_HOST = 2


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
