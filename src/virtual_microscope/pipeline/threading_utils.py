"""Shared lazy thread pool for GIL-releasing Numba kernels.

Replaces Numba's ``parallel=True`` / ``prange`` threading layer (which requires
``NUMBA_THREADING_LAYER=workqueue`` on macOS to avoid OpenMP/TBB conflicts)
with ``@njit(nogil=True, cache=True)`` range kernels dispatched over a single
lazily-created :class:`~concurrent.futures.ThreadPoolExecutor`.

Configuration
-------------
``VM_NUM_WORKERS``
    Optional environment variable overriding the worker count. Defaults to
    ``min(4, os.cpu_count() or 1)``. Values ``<= 1`` execute inline on the
    calling thread without creating a thread pool (ideal for multi-process
    rollouts).
"""

from __future__ import annotations

import atexit
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None


def get_num_workers() -> int:
    """Return the configured worker count (``>= 1``).

    Reads ``VM_NUM_WORKERS`` if set; otherwise defaults to
    ``min(4, os.cpu_count() or 1)``.
    """
    default = min(4, os.cpu_count() or 1)
    raw = os.environ.get("VM_NUM_WORKERS")
    if raw is None or not raw.strip():
        return default
    try:
        n = int(raw.strip())
    except ValueError:
        return default
    return max(1, n)


def get_worker_pool() -> ThreadPoolExecutor | None:
    """Return the shared worker pool, creating it lazily on first use.

    Returns ``None`` when ``get_num_workers() <= 1`` without spawning any
    threads.
    """
    global _POOL
    n_workers = get_num_workers()
    if n_workers <= 1:
        return None
    pool = _POOL
    if pool is not None and not getattr(pool, "_shutdown", False):
        return pool
    with _LOCK:
        pool = _POOL
        if pool is None or getattr(pool, "_shutdown", False):
            pool = ThreadPoolExecutor(
                max_workers=n_workers,
                thread_name_prefix="vm-worker",
            )
            atexit.register(pool.shutdown, wait=False)
            _POOL = pool
        return pool


def parallel_ranges(
    total: int,
    fn: Callable[..., Any],
    *args: Any,
    min_per_worker: int = 1,
    align: int = 1,
) -> None:
    """Partition ``[0, total)`` into balanced chunks and call ``fn(start, end, *args)``.

    Executes inline without touching the thread pool when ``get_num_workers() <= 1``,
    when ``total <= min_per_worker``, or when only one non-empty chunk exists.

    Parameters
    ----------
    total:
        Total number of items (e.g. cells or image rows).
    fn:
        Callable with signature ``fn(start, end, *args)`` (typically a
        ``@njit(nogil=True, cache=True)`` kernel).
    *args:
        Forwarded to ``fn`` after ``(start, end)``.
    min_per_worker:
        Minimum items per chunk before fanning out across worker threads.
    align:
        Optional boundary alignment (e.g. ``16`` for tile-aligned image strips).
    """
    if total <= 0:
        return

    n_workers = get_num_workers()
    min_chunk = max(1, int(min_per_worker))
    if n_workers <= 1 or total <= min_chunk:
        fn(0, total, *args)
        return

    n_chunks = min(n_workers, total // min_chunk)
    if n_chunks <= 1:
        fn(0, total, *args)
        return

    step_align = max(1, int(align))
    if step_align > 1:
        bounds = [
            min(total, step_align * round(total * k / (step_align * n_chunks)))
            for k in range(n_chunks)
        ] + [total]
    else:
        bounds = [(total * k) // n_chunks for k in range(n_chunks)] + [total]

    ranges = [(a, b) for a, b in zip(bounds[:-1], bounds[1:]) if b > a]
    if len(ranges) <= 1:
        fn(0, total, *args)
        return

    # Warm-load/compile an uncompiled Numba dispatcher once on the calling
    # thread with an empty range so worker threads never contend on JIT init.
    sigs = getattr(fn, "signatures", None)
    if sigs is not None and len(sigs) == 0:
        fn(0, 0, *args)

    pool = get_worker_pool()
    if pool is None:
        fn(0, total, *args)
        return

    futures = [pool.submit(fn, a, b, *args) for a, b in ranges[1:]]
    first_exc: BaseException | None = None
    try:
        a0, b0 = ranges[0]
        fn(a0, b0, *args)
    finally:
        for fut in futures:
            try:
                fut.result()
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
    if first_exc is not None:
        raise first_exc
