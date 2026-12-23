"""Geometry templates of a Volvox spheroid: cell lattice, matrix compartments, embryo.

All coordinates are unit vectors in the body frame; +z is the anterior pole (the pole that
swims ahead), so gonidia and daughters lie at -z.

* :func:`make_template` relaxes random points on the sphere into the locally hexagonal but
  defect-ridden lattice of a real spheroid (a Fibonacci spiral is visible as a spiral), and
  derives the extracellular-matrix compartment of every cell from its Voronoi polygon.
* The *cleavage tree* splits the finished lattice recursively in halves.  Read backwards it is
  the embryo: 1, 2, 4, 8 ... blastomeres, each generation gliding smoothly into the next, and
  the last one landing exactly on the somatic cells of the juvenile.  As in the alga, a
  spheroid never gains cells after cleavage; it only grows by secreting matrix.
* :func:`inversion_profile` is the embryo turning itself inside out through its opening (type A
  inversion of V. carteri).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numba import njit
from scipy.spatial import SphericalVoronoi


@dataclass
class Template:
    cells: np.ndarray          # (n, 3) unit vectors, sorted from the posterior to the anterior pole
    spacing: float             # mean neighbour distance on the unit sphere
    comp_start: np.ndarray     # (n + 1,) index into comp_vertex
    comp_vertex: np.ndarray    # polygon corners of every compartment, in order
    vertices: np.ndarray       # (2n - 4, 3) unit vectors
    tree_offset: np.ndarray    # (g + 2,) start of each cleavage generation in the tree arrays
    tree_pos: np.ndarray       # node positions inside the unit ball
    tree_parent: np.ndarray    # index of the mother node
    tree_radius: np.ndarray    # blastomere radius per generation, embryo radius = 1


@njit(cache=True, nogil=True, fastmath=True)
def _relax(p, n_iter, reach, push):
    """Short-range repulsion on the sphere; stops early enough to leave lattice defects."""
    n = len(p)
    f = np.zeros_like(p)
    for _ in range(n_iter):
        order = np.argsort(p[:, 2])
        p[:] = p[order]
        f[:] = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                dz = p[j, 2] - p[i, 2]
                if dz > reach:
                    break
                dx, dy = p[j, 0] - p[i, 0], p[j, 1] - p[i, 1]
                d = np.sqrt(dx * dx + dy * dy + dz * dz)
                if 1e-9 < d < reach:
                    g = (1.0 - d / reach) ** 2 / d
                    f[i, 0] -= g * dx
                    f[i, 1] -= g * dy
                    f[i, 2] -= g * dz
                    f[j, 0] += g * dx
                    f[j, 1] += g * dy
                    f[j, 2] += g * dz
        for i in range(n):
            s = 0.0
            for k in range(3):
                p[i, k] += push * f[i, k]
                s += p[i, k] ** 2
            s = 1.0 / np.sqrt(s)
            for k in range(3):
                p[i, k] *= s


def _cleavage_tree(cells: np.ndarray):
    """Halve the lattice recursively; generation g holds the centroids of 2**g patches."""
    n = len(cells)
    groups = [np.arange(n)]
    offsets, pos, parent = [0], [np.zeros((1, 3))], [np.zeros(1, np.int32)]
    radius = [1.0]
    while max(len(g) for g in groups) > 1:
        nxt, par = [], []
        for ig, g in enumerate(groups):
            if len(g) == 1:                      # this blastomere is done dividing
                nxt.append(g)
                par.append(ig)
                continue
            c = cells[g] - cells[g].mean(0)
            axis = np.linalg.svd(c, full_matrices=False)[2][0]
            o = np.argsort(np.einsum("ij,j->i", c, axis), kind="stable")
            h = len(g) // 2
            nxt += [g[o[:h]], g[o[h:]]]
            par += [ig, ig]
        m = len(nxt)
        # cells fill the ball at first and form a one-layered hollow sphere later on
        r = min(1.02 * m ** (-1.0 / 3.0), 1.95 / np.sqrt(m))
        c = np.array([cells[g].mean(0) for g in nxt])
        c /= np.linalg.norm(c, axis=1, keepdims=True) + 1e-9
        offsets.append(offsets[-1] + len(groups))
        pos.append(c * (1.0 - r))
        parent.append(np.array(par, np.int32) + offsets[-1] - len(groups))
        radius.append(r)
        groups = nxt
    # put the leaves in the order of the lattice so that they turn into the somatic cells
    leaf = np.array([g[0] for g in groups])
    inv = np.argsort(leaf)
    pos[-1], parent[-1] = pos[-1][inv], parent[-1][inv]
    offsets.append(offsets[-1] + len(groups))
    return np.array(offsets, np.int64), np.concatenate(pos), np.concatenate(parent), np.array(radius)


@lru_cache(maxsize=64)
def make_template(n: int, index: int = 0) -> Template:
    """Deterministic template number ``index`` for spheroids with ``n`` somatic cells."""
    rng = np.random.default_rng((n, index, 5))
    p = rng.normal(size=(max(n, 4), 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    spacing = np.sqrt(4 * np.pi / len(p) * 2 / np.sqrt(3))
    _relax(p, 70, 1.7 * spacing, 0.22 * spacing)
    # cells stand wider apart in the anterior half
    th = np.arccos(np.clip(p[:, 2], -1, 1))
    th2 = th + 0.13 * np.sin(th)
    s = np.sin(th2) / np.maximum(np.sin(th), 1e-9)
    p = np.column_stack([p[:, 0] * s, p[:, 1] * s, np.cos(th2)])
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    p = p[np.argsort(p[:, 2])]

    sv = SphericalVoronoi(p, radius=1.0)
    sv.sort_vertices_of_regions()
    start = np.concatenate([[0], np.cumsum([len(r) for r in sv.regions])]).astype(np.int64)
    corner = np.concatenate([np.asarray(r) for r in sv.regions]).astype(np.int64)
    off, tpos, tpar, trad = _cleavage_tree(p)
    if n < 4:
        p = p[:n]
        start = start[: n + 1]
    return Template(p, float(spacing), start, corner, sv.vertices.copy(), off, tpos, tpar, trad)


@lru_cache(maxsize=1)
def inversion_profile(n_time: int = 33, n_arc: int = 65) -> np.ndarray:
    """Meridian curves ``(r, z)`` of an embryo during inversion, shape (n_time, n_arc, 2).

    The arc coordinate runs from the closed pole (0) to the lips of the opening (1).  A sharply
    bent hinge starts at the lips and travels towards the closed pole; the sheet behind it has
    already flipped its curvature.  Halfway the embryo looks like a mushroom, then like a cup.
    """
    out = np.zeros((n_time, n_arc, 2))
    s = np.linspace(0.0, 1.0, 401)
    for it, t in enumerate(np.linspace(0.0, 1.0, n_time)):
        hinge = 1.12 - 1.24 * t
        flipped = 1.0 / (1.0 + np.exp(-(s - hinge) / 0.045))
        open_ = np.sin(np.pi * t) ** 0.7                        # the sheet flattens while it moves
        curv = np.pi * (1.0 - 0.38 * open_) * (1.0 - 2.0 * flipped)
        curv -= 2.6 * open_ * np.exp(-(((s - hinge) / 0.075) ** 2))
        ang = np.concatenate([[0.0], np.cumsum(0.5 * (curv[1:] + curv[:-1]) * np.diff(s))])
        r = np.concatenate([[0.0], np.cumsum(np.cos(ang[:-1]) * np.diff(s))]) * np.pi
        z = np.concatenate([[0.0], np.cumsum(np.sin(ang[:-1]) * np.diff(s))]) * np.pi
        r = np.abs(r) * (1.0 - 0.42 * open_)                    # the cells crowd in the hinge
        z -= np.trapezoid(z * (r + 0.05), s) / np.trapezoid(r + 0.05, s)
        out[it, :, 0] = np.interp(np.linspace(0, 1, n_arc), s, r)
        out[it, :, 1] = np.interp(np.linspace(0, 1, n_arc), s, z)
    return out
