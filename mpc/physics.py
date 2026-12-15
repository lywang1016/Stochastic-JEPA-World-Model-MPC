"""Exact reference E. Infer the posterior from the observed five-frame history."""

import ctypes as ct
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


def masks(a):
    if a.shape[-1] != 64 or not np.isin(a, [0, 1]).all():
        raise ValueError("Expect binary maps")
    return (
        np.ascontiguousarray(np.packbits(a, axis=-1, bitorder="little"))
        .view("<u8")
        .astype(np.uint64)
    )


@lru_cache(maxsize=1)
def library():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "filter.so"
        command = [
            os.environ.get("CXX", "g++"),
            "-O3",
            "-std=c++17",
            "-shared",
            "-fPIC",
            str(Path(__file__).with_suffix(".cpp")),
            "-o",
            str(path),
        ]
        if not shutil.which(command[0]):
            raise RuntimeError("Install g++ with C++17 support or set CXX to your compiler.")
        try:
            subprocess.run(command + ["-fopenmp"], check=True)
        except subprocess.CalledProcessError:
            subprocess.run(command, check=True)
        lib = ct.CDLL(str(path))
    ptr, cint = ct.c_void_p, ct.c_int
    lib.allocate_cache.argtypes, lib.allocate_cache.restype = [cint], ptr
    lib.free_cache.argtypes, lib.free_cache.restype = [ptr], None
    lib.predict.argtypes = [ptr, cint, cint, cint] + [ptr] * 5
    lib.predict.restype = cint
    return lib


class Physics:
    def __init__(self, maps, threads=6):
        self.lib = library()
        self.handle = self.lib.allocate_cache(maps)
        if not self.handle:
            raise MemoryError()
        self.threads, self.maps = max(1, threads), maps

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.lib.free_cache(self.handle)
        self.handle = None

    def __call__(self, ids, walls, history, elapsed):
        """Increasing elapsed times. History N x 5 x 64; no true heading or order."""
        if (
            not self.handle
            or not 0 <= elapsed < 32
            or ids.ndim != 1
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= self.maps
        ):
            raise ValueError("Invalid call")
        if walls.shape != (len(ids), 64) or history.shape != (len(ids), 5, 64):
            raise ValueError("Incorrect dimensions")
        order = ids.argsort(kind="stable")
        mid = np.ascontiguousarray(ids[order], dtype=np.int32)
        first = np.r_[0, 1 + np.flatnonzero(np.diff(mid)), len(mid)].astype(np.int32)
        w, x = masks(walls[order]), masks(history[order])
        out = np.zeros((len(ids), 10, 64, 5), np.float64)
        rc = self.lib.predict(
            self.handle,
            len(first) - 1,
            3 + elapsed,
            self.threads,
            *(a.ctypes.data for a in (first, mid, w, x, out)),
        )
        if rc:
            raise RuntimeError(f"E could not compute posterior for {rc} maps")
        out = out[order.argsort()]
        p = out.sum(-1)
        if not (
            np.isfinite(p).all()
            and out.min() >= 0
            and p.max() <= 1 + 1e-9
            and np.max(abs(p.sum(-1) - history[:, -1].sum(-1, keepdims=True))) < 1e-8
            and (p * walls[:, None]).max() == 0
        ):
            raise ArithmeticError("E probability check failed")
        return out
