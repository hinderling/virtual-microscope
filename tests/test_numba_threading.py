"""Tests for Numba threading-layer elimination, caching, and lazy worker pool.

Verifies that:
1. No ``parallel=True`` or ``prange`` remains anywhere in ``src/virtual_microscope/``.
2. Every ``@njit`` / ``@_njit`` / ``@jit`` decorator in ``src/virtual_microscope/``
   enables ``cache=True``.
3. ``threading_utils`` and ``cleavage_furrow.tissue`` spawn zero worker threads at
   import time, and ``VM_NUM_WORKERS=1`` executes inline without creating a pool.
4. All Numba-accelerated backends (``optogenetic``, ``erk_ktr``, ``cleavage_furrow``,
   ``microfluidics``, ``reaction_diffusion``, ``dictyostelium``) import, step, and
   snap cleanly in a single subprocess with ``NUMBA_THREADING_LAYER`` explicitly
   unset.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src" / "virtual_microscope"
SCRIPTS_DIR = REPO_ROOT / "scripts"

_JIT_DECORATOR_NAMES = {"njit", "_njit", "jit"}


def _iter_python_files(root: Path):
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        yield path


def _decorator_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def test_no_numba_parallel_and_all_njit_cached():
    """Static AST audit: zero parallel=True/prange, and cache=True on all @njit."""
    parallel_violations: list[str] = []
    cache_violations: list[str] = []
    prange_violations: list[str] = []
    found_kernels = 0

    for path in _iter_python_files(SRC_DIR):
        rel = path.relative_to(REPO_ROOT)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(rel))

        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and "numba" in node.module:
                for alias in node.names:
                    if alias.name == "prange":
                        prange_violations.append(f"{rel}:{node.lineno} imports prange")
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "prange":
                    prange_violations.append(f"{rel}:{node.lineno} calls prange()")
                elif isinstance(node.func, ast.Attribute) and node.func.attr == "prange":
                    prange_violations.append(f"{rel}:{node.lineno} calls .prange()")

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for dec in node.decorator_list:
                    dname = _decorator_name(dec)
                    if dname not in _JIT_DECORATOR_NAMES:
                        continue
                    found_kernels += 1
                    if not isinstance(dec, ast.Call):
                        cache_violations.append(
                            f"{rel}:{dec.lineno} @{dname} on {node.name} missing cache=True"
                        )
                        continue
                    kw = {k.arg: k.value for k in dec.keywords if k.arg is not None}
                    par = kw.get("parallel")
                    if isinstance(par, ast.Constant) and par.value is True:
                        parallel_violations.append(
                            f"{rel}:{dec.lineno} @{dname}(parallel=True) on {node.name}"
                        )
                    cache_val = kw.get("cache")
                    if not (isinstance(cache_val, ast.Constant) and cache_val.value is True):
                        cache_violations.append(
                            f"{rel}:{dec.lineno} @{dname} on {node.name} missing cache=True"
                        )

    assert found_kernels >= 30, f"Expected >=30 Numba kernels in audit, found {found_kernels}"
    assert not prange_violations, f"Found prange usages: {prange_violations}"
    assert not parallel_violations, f"Found parallel=True kernels: {parallel_violations}"
    assert not cache_violations, f"Found uncached @njit kernels: {cache_violations}"


def test_no_workqueue_workaround_in_scripts():
    """scripts/ should not need NUMBA_THREADING_LAYER workarounds anymore."""
    hits: list[str] = []
    for path in _iter_python_files(SCRIPTS_DIR):
        text = path.read_text(encoding="utf-8")
        if "NUMBA_THREADING_LAYER" in text:
            hits.append(str(path.relative_to(REPO_ROOT)))
    assert not hits, f"Unexpected NUMBA_THREADING_LAYER in scripts: {hits}"


def _clean_env(**extra: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    env.update(extra)
    return env


def test_lazy_pool_no_threads_at_import():
    """Importing threading_utils and cleavage_furrow.tissue spawns zero worker threads."""
    code = r"""
import threading
import virtual_microscope.pipeline.threading_utils as tu
import virtual_microscope.backends.cleavage_furrow.tissue as tissue

assert tu._POOL is None, f"Pool was eagerly created at import: {tu._POOL}"
worker_threads = [
    t.name for t in threading.enumerate()
    if "vm-worker" in t.name or "furrow-raster" in t.name or "ThreadPoolExecutor" in t.name
]
assert not worker_threads, f"Unexpected worker threads at import: {worker_threads}"
print("LAZY_IMPORT_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "LAZY_IMPORT_OK" in proc.stdout


def test_vm_num_workers_one_runs_inline_without_pool():
    """VM_NUM_WORKERS=1 executes parallel_ranges and backends inline with zero pool creation."""
    code = r"""
import threading
import numpy as np
import virtual_microscope.pipeline.threading_utils as tu
from virtual_microscope.backends.cleavage_furrow import create_sim as create_cf
from virtual_microscope.backends.erk_ktr import create_sim as create_erk

assert tu.get_num_workers() == 1
assert tu.get_worker_pool() is None

seen = []
tu.parallel_ranges(64, lambda a, b: seen.append((a, b)), min_per_worker=8, align=16)
assert seen == [(0, 64)], f"Expected single inline chunk, got {seen}"
assert tu._POOL is None

erk = create_erk(seed=0)
erk.step()
assert tu._POOL is None, "erk_ktr created pool under VM_NUM_WORKERS=1"

cf = create_cf(seed=0)
cf.step()
img = cf.snap_frame(mask=None, exposure=50.0, intensity=100.0)
assert img.shape == (512, 512)
assert tu._POOL is None, "cleavage_furrow created pool under VM_NUM_WORKERS=1"

worker_threads = [t.name for t in threading.enumerate() if "vm-worker" in t.name]
assert not worker_threads, f"Unexpected worker threads: {worker_threads}"
print("INLINE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(VM_NUM_WORKERS="1"),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "INLINE_OK" in proc.stdout


def test_parallel_ranges_partitioning_and_exceptions(monkeypatch):
    """Verify aligned partitioning, zero/small totals, and exception propagation."""
    from virtual_microscope.pipeline import threading_utils as tu

    monkeypatch.setenv("VM_NUM_WORKERS", "4")

    # Zero total is a no-op
    called = []
    tu.parallel_ranges(0, lambda a, b: called.append((a, b)))
    assert called == []

    # Aligned 16-row strips on height=512 match [0, 128, 256, 384, 512]
    chunks: list[tuple[int, int]] = []
    tu.parallel_ranges(
        512,
        lambda a, b: chunks.append((a, b)),
        min_per_worker=16,
        align=16,
    )
    assert sorted(chunks) == [(0, 128), (128, 256), (256, 384), (384, 512)]

    # Worker exception propagates cleanly
    def _boom(a: int, b: int) -> None:
        if a > 0:
            raise ValueError("worker boom")

    with pytest.raises(ValueError, match="worker boom"):
        tu.parallel_ranges(128, _boom, min_per_worker=16)


def test_deterministic_parallel_vs_inline(monkeypatch):
    """1-worker inline and 4-worker parallel produce bit-identical physics."""
    from virtual_microscope.sims.cell.cell import update_all_cells_parallel

    def _run(workers: str):
        monkeypatch.setenv("VM_NUM_WORKERS", workers)
        rng = np.random.RandomState(123)
        n, nv = 96, 24
        centers = rng.uniform(0.0, 600.0, (n, 2))
        velocities = np.zeros((n, 2))
        base_radii = rng.uniform(14.0, 22.0, n)
        radii = np.repeat(base_radii[:, None], nv, axis=1)
        angles = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
        areas = np.pi * base_radii ** 2
        for step_idx in range(3):
            update_all_cells_parallel(
                centers, velocities, radii, angles, base_radii, areas,
                600.0, 600.0, 0.05, step_count=step_idx,
            )
        return centers, velocities, radii

    c1, v1, r1 = _run("1")
    c4, v4, r4 = _run("4")
    assert np.array_equal(c1, c4)
    assert np.array_equal(v1, v4)
    assert np.array_equal(r1, r4)


def test_all_numba_backends_without_numba_threading_layer():
    """All 6 Numba backends run cleanly together with NUMBA_THREADING_LAYER unset."""
    code = r"""
import importlib
import os
import numpy as np

assert "NUMBA_THREADING_LAYER" not in os.environ

backends = [
    "optogenetic",
    "erk_ktr",
    "cleavage_furrow",
    "microfluidics",
    "reaction_diffusion",
    "dictyostelium",
]
for name in backends:
    mod = importlib.import_module(f"virtual_microscope.backends.{name}")
    sim = mod.create_sim(seed=0)
    sim.step()
    frame = sim.snap_frame(mask=None, exposure=50.0, intensity=100.0)
    assert isinstance(frame, np.ndarray) and frame.size > 0, f"{name}: bad frame"
    print(f"OK:{name}:{frame.shape}")

# Also exercise ScatteredCellSim(cell_type="normal") to hit update_all_cells_parallel
from virtual_microscope.sims.cell.sim import ScatteredCellSim
sc = ScatteredCellSim(width=600, height=600, n_cells=64, cell_type="normal", seed=0)
sc.step()
sc_frame = sc.snap_frame(mask=None, exposure=50.0, intensity=100.0)
assert isinstance(sc_frame, np.ndarray) and sc_frame.size > 0
print(f"OK:scattered_normal:{sc_frame.shape}")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    for name in (
        "optogenetic",
        "erk_ktr",
        "cleavage_furrow",
        "microfluidics",
        "reaction_diffusion",
        "dictyostelium",
        "scattered_normal",
    ):
        assert f"OK:{name}:" in proc.stdout, f"Missing {name} in output:\n{proc.stdout}"
