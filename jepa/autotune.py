"""Shared device detection and memory probes for training and comparison."""

import gc
import os
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from time import perf_counter

import torch

GIB = 1024**3


def device_for(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a CUDA build of PyTorch or use --device cpu."
        )
    return torch.device(name)


def host_threads():
    """Respect Linux CPU affinity and cgroup v2 quotas."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    count = count or 1
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            count = min(count, int(quota) // int(period))
    except (OSError, ValueError, ZeroDivisionError):
        pass
    return max(1, count)


def host_budget(reserve):
    """Leave room for other processes. A host OOM may kill Python before it can retry."""
    free = []
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                free.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError):
        pass
    for limit, usage in (
        ("memory.max", "memory.current"),
        ("memory/memory.limit_in_bytes", "memory/memory.usage_in_bytes"),
    ):
        try:
            root = Path("/sys/fs/cgroup")
            free.append(int((root / limit).read_text()) - int((root / usage).read_text()))
        except (OSError, ValueError):
            pass
    return max(0, min(free, default=6 * GIB)) * (1 - reserve) / GIB


def release():
    gc.collect()
    torch.cuda.empty_cache()


def cuda_trial(device, reserve, label, run):
    """Test a real workload. Only CUDA allocation failures count as capacity failures."""
    release()
    torch.cuda.synchronize(device)
    free, _ = torch.cuda.mem_get_info(device)
    initial = torch.cuda.memory_reserved(device)
    torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    try:
        run()
        torch.cuda.synchronize(device)
    except torch.cuda.OutOfMemoryError:
        print(f"Probe | {label} | CUDA OOM", flush=True)
    else:
        peak = torch.cuda.max_memory_reserved(device)
        # Include allocator slack, existing live allocations and external users.
        remaining = min(free + initial - peak, torch.cuda.mem_get_info(device)[0])
        ok = remaining >= free * reserve
        print(
            f"Probe | {label} | {perf_counter() - start:.2f}s | peak reserved {peak / GIB:.2f} GiB"
            f" | headroom {remaining / GIB:.2f} GiB | {'ok' if ok else 'below reserve'}",
            flush=True,
        )
        return ok
    finally:
        # Free trial graphs after unwinding the callback, including OOM tracebacks.
        release()
    return False


def largest_batch(limit, accept, start=32):
    """Grow exponentially then refine to one sample under a monotone capacity limit."""
    if limit < 1 or start < 1:
        raise ValueError("Batch limits must be positive")
    lo, hi = 0, min(start, limit)
    while accept(hi):
        lo = hi
        if lo == limit:
            return lo
        hi = min(limit, 2 * hi)
    while hi - lo > 1:
        mid = (hi + lo) // 2
        if accept(mid):
            lo = mid
        else:
            hi = mid
    if not lo:
        raise RuntimeError("No safe inference batch fits, even with one sample.")
    return lo


@dataclass(frozen=True)
class Plan:
    micro: int
    chunk: int
    recompute: bool

    def __str__(self):
        return f"micro={self.micro} EMA={self.chunk} recompute={'on' if self.recompute else 'off'}"


def training_plans(micro=None, chunk=None, recompute=None):
    """Largest legal microbatch first, then avoid recomputation, then maximize EMA chunk."""
    for size in (micro,) if micro else (64, 32, 16, 8):
        for checkpoint in (recompute,) if recompute is not None else (False, True):
            for blocks in (chunk,) if chunk else range(10 * size, 0, -1):
                yield Plan(size, blocks, checkpoint)


def choose_training(plans, accept):
    """Each group has descending EMA chunks. Test its endpoints before intermediate sizes."""
    for _, group in groupby(plans, key=lambda p: (p.micro, p.recompute)):
        options = list(group)
        if accept(options[0]):
            return options[0]
        if len(options) < 2 or not accept(options[-1]):
            continue
        # Chunk size only affects the frozen target encoder. As in inference,
        # assume memory demand increases with batch size and refine the boundary.
        failed, passed = 0, len(options) - 1
        while passed - failed > 1:
            middle = (passed + failed) // 2
            if accept(options[middle]):
                passed = middle
            else:
                failed = middle
        return options[passed]
    raise RuntimeError(
        "No safe K1 training plan fits. Free memory or remove manual constraints. "
        "A microbatch below 8 would change the regularizer."
    )


def host_plan(plans, reserve):
    # Conservative FP32 estimates for the shipped architecture, in GiB. Bound peak
    # activations and EMA independently. Host RAM cannot be safely probed to exhaustion.
    budget = host_budget(reserve)

    def estimate(p):
        return 2.0 + max(
            p.micro * (0.40 if p.recompute else 1.15), min(p.chunk, 10 * p.micro) * 0.012
        )

    print(f"CPU | available budget {budget:.2f} GiB | using RAM estimates", flush=True)
    return choose_training(plans, lambda p: estimate(p) <= budget)
