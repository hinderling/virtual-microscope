"""2D Y-junction microfluidic geometry, Stokes/Poiseuille streamfunction velocity
solver, and Numba-accelerated advection-diffusion PDE engine.

Physics:
  - Smoothly filleted PDMS Y-junction geometry with two angled diagonal inlet
    arms (top = clear buffer C=0, bottom = fluorescein chemoattractant C=1)
    merging cleanly into a horizontal main observation chamber.
  - Exact divergence-free 2D velocity basis (u_top, v_top) and (u_bot, v_bot)
    solved once at initialization via linear Poisson streamfunction PDE with
    exact Poiseuille parabolic profiles at inlets/outlet and no-slip walls.
  - By Stokes linearity, any pump combination (Q_top, Q_bot) yields exact
    incompressible flow u = Q_top * u_top + Q_bot * u_bot in O(N) time with
    dividing-streamline fraction f_bot = Q_bot / (Q_top + Q_bot).
  - Unconditionally stable 2nd-order clamped BFECC semi-Lagrangian advection +
    strictly mass-conserving Neumann-wall Fickian diffusion (dC/dt = D lap(C)).
  - Pump settings do not reach the channel at once: tubing and PDMS are elastic and
    store pressure, so the flow approaches a new rate with ``FLOW_LAG_S``. A running
    syringe pump also pulses very slightly with the turns of its lead screw.
  - When both pumps are Off, the flow runs down to exactly zero, advection vanishes
    identically and remaining fluorescein diffuses smoothly via Fick's 2nd law.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit
import scipy.ndimage as ndi
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from virtual_microscope.backends.microfluidics.bubble import air_depth, air_depth_map, trap_bubbles


FLOW_LAG_S = 1.5             # compliance of tubing and elastomer (time constant)
PULSE_DEPTH = (0.065, 0.055)   # relative flow ripple of a stepper-driven syringe
PULSE_PERIOD_S = (4.7, 6.1)    # top, bottom pump: one turn of the lead screw
BIND_S, RELEASE_S = 22.0, 85.0  # dye uptake and release by protein film and PDMS
CREEP = 0.42                   # speed of the medium near floor and roof, relative to the mean
CREEP_MIX_S = 7.0              # diffusion across the depth joins both layers
CREEP_SHARE = 0.40             # share of the depth that belongs to the slow layers
BLEACH = 0.13                  # dye that stands still in the light loses this much


# ── Exact analytic Y-junction signed distance field ──────────────────────────


def _smin_np(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Polynomial smooth minimum (soft-lithography fillet of radius ~k/4)."""
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smin_scalar(a: float, b: float, k: float) -> float:
    h = 0.5 + 0.5 * (b - a) / k
    if h < 0.0:
        h = 0.0
    elif h > 1.0:
        h = 1.0
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


class YJunctionGeometry:
    """Single source of truth for the micromachined PDMS Y-junction chip.

    Signed distance convention:
      sdf(x, y) > 0  inside aqueous fluid channel
      sdf(x, y) == 0 on PDMS wall
      sdf(x, y) < 0  inside solid PDMS elastomer
    """

    def __init__(
        self,
        world_size: int = 512,
        channel_width: float = 152.0,
        x_merge: float = 148.0,
        arm_angle_deg: float = 41.0,
        arm_width_ratio: float = 0.56,
        fillet_nose: float = 15.0,
        fillet_outer: float = 14.0,
        bubble_seed: int | None = None,
    ) -> None:
        self.world_size = int(world_size)
        self.cy = 0.5 * float(world_size)
        self.channel_width = float(np.clip(channel_width, 84.0, 224.0))
        self.h_main = 0.5 * self.channel_width
        self.y_top = self.cy - self.h_main
        self.y_bot = self.cy + self.h_main

        self.x_merge = float(x_merge)
        self.arm_angle = math.radians(float(arm_angle_deg))
        self.cos_a = math.cos(self.arm_angle)
        self.sin_a = math.sin(self.arm_angle)
        self.tan_a = math.tan(self.arm_angle)
        self.h_arm = float(arm_width_ratio) * self.h_main

        # Position diagonal arm centerlines so their outer walls meet the main
        # channel top/bottom walls cleanly at x = x_merge, and extend each arm's
        # end cap safely inside the main channel so the union is 100% seamless
        # with a crisp rounded PDMS wedge nose at x_nose < x_merge.
        v_half = self.h_arm / max(self.cos_a, 0.25)
        y_center_offset = max(0.0, self.h_main - v_half)
        self.p_top_x = self.x_merge
        self.p_top_y = self.cy - y_center_offset
        self.p_bot_x = self.x_merge
        self.p_bot_y = self.cy + y_center_offset
        # End-cap extension along each arm axis (safely buried inside main channel)
        self._arm_s_end = 0.55 * self.h_main

        self.fillet_nose = float(fillet_nose)
        self.fillet_outer = float(fillet_outer)

        self.bubbles = []       # air that clings to a wall
        # Approximate X coordinate of the rounded PDMS apex nose tip
        self.x_nose = self._find_nose_x()
        # Observation chamber X range where chemotactic cells reside
        self.chamber_x_min = self.x_merge + 10.0
        self.chamber_x_max = float(world_size) - 10.0
        self.bubble_seed = bubble_seed
        self.fill()

    def fill(self) -> None:
        """Fill the dry chip with medium: the same air as at the start stays behind."""
        if self.bubble_seed is not None:
            self.bubbles = trap_bubbles(self, np.random.default_rng(self.bubble_seed))

    def _find_nose_x(self) -> float:
        xs = np.linspace(40.0, self.x_merge + 20.0, 400, dtype=np.float64)
        ys = np.full_like(xs, self.cy)
        s = self.sdf_array(xs, ys)
        pos = np.where(s > 0.0)[0]
        return float(xs[pos[0]]) if len(pos) > 0 else self.x_merge - 24.0

    def sdf_array(self, x: np.ndarray, y: np.ndarray, bubble: bool = True) -> np.ndarray:
        """Vectorized fluid signed distance (>0 fluid, <0 PDMS or trapped air)."""
        xf = np.asarray(x, dtype=np.float32)
        yf = np.asarray(y, dtype=np.float32)

        # 1. Main horizontal observation channel: x >= x_merge - 12, |y - cy| <= h_main
        dx_m = np.float32(self.x_merge - 8.0) - xf
        dy_m = np.abs(yf - np.float32(self.cy)) - np.float32(self.h_main)
        phi_main = np.hypot(np.maximum(dx_m, 0.0), np.maximum(dy_m, 0.0)) + np.minimum(
            np.maximum(dx_m, dy_m), 0.0
        )

        # 2. Top diagonal inlet arm (entering from top-left into junction)
        rx_t = xf - np.float32(self.p_top_x)
        ry_t = yf - np.float32(self.p_top_y)
        s_t = rx_t * np.float32(self.cos_a) + ry_t * np.float32(self.sin_a) - np.float32(self._arm_s_end)
        t_t = -rx_t * np.float32(self.sin_a) + ry_t * np.float32(self.cos_a)
        dt_t = np.abs(t_t) - np.float32(self.h_arm)
        phi_top = np.hypot(np.maximum(s_t, 0.0), np.maximum(dt_t, 0.0)) + np.minimum(
            np.maximum(s_t, dt_t), 0.0
        )

        # 3. Bottom diagonal inlet arm (entering from bottom-left into junction)
        rx_b = xf - np.float32(self.p_bot_x)
        ry_b = yf - np.float32(self.p_bot_y)
        s_b = rx_b * np.float32(self.cos_a) - ry_b * np.float32(self.sin_a) - np.float32(self._arm_s_end)
        t_b = rx_b * np.float32(self.sin_a) + ry_b * np.float32(self.cos_a)
        dt_b = np.abs(t_b) - np.float32(self.h_arm)
        phi_bot = np.hypot(np.maximum(s_b, 0.0), np.maximum(dt_b, 0.0)) + np.minimum(
            np.maximum(s_b, dt_b), 0.0
        )

        # Smooth filleted union: first join arms (rounds PDMS nose), then join main channel
        phi_arms = _smin_np(phi_top, phi_bot, self.fillet_nose)
        phi = _smin_np(phi_main, phi_arms, self.fillet_outer)
        if bubble and self.bubbles:
            xm, ym = np.atleast_2d(xf), np.atleast_2d(yf)
            for b in self.bubbles:
                phi = np.maximum(phi, air_depth_map(xm, ym, b.shape).reshape(phi.shape))
        return (-phi).astype(np.float32)

    def sdf_scalar(self, x: float, y: float) -> float:
        """Fast scalar fluid signed distance (>0 fluid, <0 PDMS or trapped air)."""
        d = self.wall_scalar(x, y)
        for b in self.bubbles:
            d = min(d, -air_depth(x, y, b.shape))
        return d

    def wall_scalar(self, x: float, y: float) -> float:
        """Signed distance to the walls alone, without trapped air."""
        dx_m = (self.x_merge - 8.0) - x
        dy_m = abs(y - self.cy) - self.h_main
        phi_main = math.hypot(max(dx_m, 0.0), max(dy_m, 0.0)) + min(max(dx_m, dy_m), 0.0)

        rx_t = x - self.p_top_x
        ry_t = y - self.p_top_y
        s_t = rx_t * self.cos_a + ry_t * self.sin_a - self._arm_s_end
        t_t = -rx_t * self.sin_a + ry_t * self.cos_a
        dt_t = abs(t_t) - self.h_arm
        phi_top = math.hypot(max(s_t, 0.0), max(dt_t, 0.0)) + min(max(s_t, dt_t), 0.0)

        rx_b = x - self.p_bot_x
        ry_b = y - self.p_bot_y
        s_b = rx_b * self.cos_a - ry_b * self.sin_a - self._arm_s_end
        t_b = rx_b * self.sin_a + ry_b * self.cos_a
        dt_b = abs(t_b) - self.h_arm
        phi_bot = math.hypot(max(s_b, 0.0), max(dt_b, 0.0)) + min(max(s_b, dt_b), 0.0)

        phi_arms = _smin_scalar(phi_top, phi_bot, self.fillet_nose)
        return -_smin_scalar(phi_main, phi_arms, self.fillet_outer)

    def sdf_and_normal(self, x: float, y: float) -> tuple[float, float, float]:
        """Return (sdf, nx, ny) where (nx, ny) points inward into fluid."""
        return self._with_normal(self.sdf_scalar, x, y)

    def wall_and_normal(self, x: float, y: float) -> tuple[float, float, float]:
        """The same for the walls alone, without trapped air."""
        return self._with_normal(self.wall_scalar, x, y)

    def _with_normal(self, sdf, x, y):
        d = sdf(x, y)
        eps = 0.5
        gx = sdf(x + eps, y) - sdf(x - eps, y)
        gy = sdf(x, y + eps) - sdf(x, y - eps)
        norm = math.hypot(gx, gy)
        if norm > 1e-6:
            return d, gx / norm, gy / norm
        return d, 0.0, 1.0 if y < self.cy else -1.0

    def top_arm_center_y(self, x: float) -> float:
        return self.p_top_y + (x - self.p_top_x) * self.tan_a

    def bot_arm_center_y(self, x: float) -> float:
        return self.p_bot_y - (x - self.p_bot_x) * self.tan_a


# ── Numba-accelerated 2D Advection-Diffusion PDE kernels ─────────────────────


@njit(cache=True)
def _sample_fluid_bilinear(
    field: np.ndarray,
    fluid: np.ndarray,
    gx: float,
    gy: float,
) -> float:
    """Bilinear sample on the fluid grid, normalizing over fluid neighbors only.

    Normalizing by fluid weights guarantees that solid PDMS neighbors (outside
    the wall) never bleed C=0 into wall-adjacent fluid cells.
    """
    ny, nx = field.shape
    if gx < 0.0:
        gx = 0.0
    elif gx > nx - 1.0001:
        gx = nx - 1.0001
    if gy < 0.0:
        gy = 0.0
    elif gy > ny - 1.0001:
        gy = ny - 1.0001

    i0 = int(gx)
    j0 = int(gy)
    i1 = i0 + 1
    j1 = j0 + 1
    fx = gx - i0
    fy = gy - j0

    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    acc = 0.0
    wsum = 0.0
    if fluid[j0, i0]:
        acc += w00 * field[j0, i0]
        wsum += w00
    if fluid[j0, i1]:
        acc += w10 * field[j0, i1]
        wsum += w10
    if fluid[j1, i0]:
        acc += w01 * field[j1, i0]
        wsum += w01
    if fluid[j1, i1]:
        acc += w11 * field[j1, i1]
        wsum += w11

    if wsum > 1e-6:
        return acc / wsum
    return field[j0, i0]


@njit(cache=True)
def _advect_sl_rk2(
    src: np.ndarray,
    dst: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    fluid: np.ndarray,
    dt_grid: float,
    sign: float,
) -> None:
    """One semi-Lagrangian RK2 advection pass (sign=-1 backward, +1 forward)."""
    ny, nx = src.shape
    for j in range(ny):
        for i in range(nx):
            if not fluid[j, i]:
                dst[j, i] = 0.0
                continue
            u0 = u[j, i]
            v0 = v[j, i]
            xm = i + 0.5 * sign * dt_grid * u0
            ym = j + 0.5 * sign * dt_grid * v0
            um = _sample_fluid_bilinear(u, fluid, xm, ym)
            vm = _sample_fluid_bilinear(v, fluid, xm, ym)
            xs = i + sign * dt_grid * um
            ys = j + sign * dt_grid * vm

            # If backtrace exited left inlet, sample inlet edge directly
            if xs < 0.0:
                xs = 0.0
            elif xs > nx - 1.0001:
                xs = nx - 1.0001
            if ys < 0.0:
                ys = 0.0
            elif ys > ny - 1.0001:
                ys = ny - 1.0001

            # If backtrace hit solid PDMS wall, pull halfway back toward cell center
            ix = int(xs + 0.5)
            iy = int(ys + 0.5)
            if ix < 0:
                ix = 0
            elif ix >= nx:
                ix = nx - 1
            if iy < 0:
                iy = 0
            elif iy >= ny:
                iy = ny - 1
            if not fluid[iy, ix]:
                xs = 0.5 * (xs + i)
                ys = 0.5 * (ys + j)

            dst[j, i] = _sample_fluid_bilinear(src, fluid, xs, ys)


@njit(cache=True)
def _apply_inlet_outlet_bc(
    c: np.ndarray,
    fluid: np.ndarray,
    top_inlet_mask: np.ndarray,
    bot_inlet_mask: np.ndarray,
    q_top: float,
    q_bot: float,
) -> None:
    """Apply physical Dirichlet inlet BCs when pumps are active, Neumann when off."""
    ny, nx = c.shape
    for j in range(ny):
        if top_inlet_mask[j, 0]:
            if q_top > 1e-6:
                c[j, 0] = 0.0
                if fluid[j, 1]:
                    c[j, 1] = 0.0
            elif fluid[j, 1]:
                c[j, 0] = c[j, 1]
        elif bot_inlet_mask[j, 0]:
            if q_bot > 1e-6:
                c[j, 0] = 1.0
                if fluid[j, 1]:
                    c[j, 1] = 1.0
            elif fluid[j, 1]:
                c[j, 0] = c[j, 1]
        # Right outlet: zero-gradient Neumann outflow
        if fluid[j, nx - 1] and fluid[j, nx - 2]:
            c[j, nx - 1] = c[j, nx - 2]


@njit(cache=True)
def _step_advect_bfecc(
    c: np.ndarray,
    c1: np.ndarray,
    c2: np.ndarray,
    c_corr: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    fluid: np.ndarray,
    top_inlet_mask: np.ndarray,
    bot_inlet_mask: np.ndarray,
    dt_grid: float,
    q_top: float,
    q_bot: float,
) -> None:
    """Monotone clamped BFECC 2nd-order semi-Lagrangian advection step.

    Eliminates artificial numerical smearing so high-Péclet laminar streams stay
    razor sharp while strictly preserving bounds [0, 1] with zero oscillations.
    """
    ny, nx = c.shape
    # 1. Forward transport (backtrace -dt)
    _advect_sl_rk2(c, c1, u, v, fluid, dt_grid, -1.0)
    _apply_inlet_outlet_bc(c1, fluid, top_inlet_mask, bot_inlet_mask, q_top, q_bot)

    # 2. Reverse transport (+dt) to estimate advection truncation error
    _advect_sl_rk2(c1, c2, u, v, fluid, dt_grid, 1.0)

    # 3. Error-compensated source field
    for j in range(ny):
        for i in range(nx):
            if fluid[j, i]:
                val = c[j, i] + 0.5 * (c[j, i] - c2[j, i])
                if val < 0.0:
                    val = 0.0
                elif val > 1.0:
                    val = 1.0
                c_corr[j, i] = val
            else:
                c_corr[j, i] = 0.0

    # 4. Second transport from compensated field
    _advect_sl_rk2(c_corr, c2, u, v, fluid, dt_grid, -1.0)

    # 5. Monotone clamp against local neighborhood of c around departure point
    for j in range(ny):
        for i in range(nx):
            if not fluid[j, i]:
                c[j, i] = 0.0
                continue
            # Local bounds around 1st-order result & cell neighborhood
            lo = c1[j, i]
            hi = c1[j, i]
            if c[j, i] < lo:
                lo = c[j, i]
            if c[j, i] > hi:
                hi = c[j, i]
            for dj in (-1, 0, 1):
                jj = j + dj
                if jj < 0 or jj >= ny:
                    continue
                for di in (-1, 0, 1):
                    ii = i + di
                    if ii < 0 or ii >= nx or not fluid[jj, ii]:
                        continue
                    v1 = c1[jj, ii]
                    if v1 < lo:
                        lo = v1
                    if v1 > hi:
                        hi = v1
            val = c2[j, i]
            if val < lo:
                val = lo
            elif val > hi:
                val = hi
            c[j, i] = val

    _apply_inlet_outlet_bc(c, fluid, top_inlet_mask, bot_inlet_mask, q_top, q_bot)


@njit(cache=True)
def _diffuse_neumann(
    c: np.ndarray,
    tmp: np.ndarray,
    fluid: np.ndarray,
    top_inlet_mask: np.ndarray,
    bot_inlet_mask: np.ndarray,
    alpha: float,
    n_sub: int,
    q_top: float,
    q_bot: float,
) -> None:
    """Strictly conservative Fickian diffusion with exact zero-flux PDMS walls."""
    ny, nx = c.shape
    for _ in range(n_sub):
        for j in range(ny):
            for i in range(nx):
                if not fluid[j, i]:
                    tmp[j, i] = 0.0
                    continue
                center = c[j, i]
                lap = 0.0
                if i > 0 and fluid[j, i - 1]:
                    lap += c[j, i - 1] - center
                if i + 1 < nx and fluid[j, i + 1]:
                    lap += c[j, i + 1] - center
                if j > 0 and fluid[j - 1, i]:
                    lap += c[j - 1, i] - center
                if j + 1 < ny and fluid[j + 1, i]:
                    lap += c[j + 1, i] - center
                val = center + alpha * lap
                if val < 0.0:
                    val = 0.0
                elif val > 1.0:
                    val = 1.0
                tmp[j, i] = val

        # Swap back into c and re-enforce active inlet BCs
        for j in range(ny):
            for i in range(nx):
                c[j, i] = tmp[j, i]
        if q_top > 1e-6 or q_bot > 1e-6:
            _apply_inlet_outlet_bc(c, fluid, top_inlet_mask, bot_inlet_mask, q_top, q_bot)


@njit(cache=True)
def _bend_around(c, bodies, dx):
    """Shift the dye pattern around bodies on the floor, as streamlines part around them.

    What is found at the distance ``s`` across the stream was at ``s0`` upstream, with
    ``s^2 = s0^2 + a^2`` for a cylinder; ``a`` is smaller here because bodies fill only the
    lower part of the channel.
    """
    ny, nx = c.shape
    out = c.copy()
    shift = np.zeros((ny, nx), np.float32)
    for q in range(bodies.shape[0]):
        bx = bodies[q, 0] / dx - 0.5
        by = bodies[q, 1] / dx - 0.5
        a = 0.62 * bodies[q, 2] / dx
        rad = 4.0 * a + 1.0
        for j in range(max(0, int(by - rad)), min(ny, int(by + rad) + 2)):
            for i in range(max(0, int(bx - rad)), min(nx, int(bx + rad) + 2)):
                x = i - bx
                y = j - by
                s = math.sqrt(x * x + y * y)
                if s > rad:
                    continue
                fade = (1.0 - (s / rad) ** 2) ** 2
                shift[j, i] += fade * a * a * y / (s * s + a * a)
    for j in range(1, ny - 2):
        for i in range(nx):
            if shift[j, i] != 0.0:
                y = min(ny - 1.001, max(0.0, j - float(shift[j, i])))
                k = int(y)
                f = y - k
                out[j, i] = (1.0 - f) * c[k, i] + f * c[k + 1, i]
    return out


# ── Main 2D Fluidics PDE Solver Class ────────────────────────────────────────


class YJunctionFluidicsPDE:
    """2D Stokes/Poiseuille velocity + advection-diffusion concentration solver."""

    def __init__(
        self,
        geom: YJunctionGeometry,
        grid_n: int = 128,
        diffusion_coeff: float = 24.0,
        velocity_scale: float = 11.5,
    ) -> None:
        self.geom = geom
        self.grid_n = int(grid_n)
        self.dx = float(geom.world_size) / float(self.grid_n)
        self.diffusion_coeff = float(diffusion_coeff)  # world px^2 / s
        self.velocity_scale = float(velocity_scale)    # world px / s per unit Q

        # Cell-centered grid coordinates in world pixels
        coords = (np.arange(self.grid_n, dtype=np.float32) + 0.5) * self.dx
        self.gx_world, self.gy_world = np.meshgrid(coords, coords)
        self.sdf = geom.sdf_array(self.gx_world, self.gy_world)
        self.fluid = self.sdf > 0.0

        # Inlet masks along left border (x = 0)
        self.top_inlet_mask = np.zeros((self.grid_n, self.grid_n), dtype=np.bool_)
        self.bot_inlet_mask = np.zeros((self.grid_n, self.grid_n), dtype=np.bool_)
        mid_j = self.grid_n // 2
        self.top_inlet_mask[:mid_j, 0] = self.fluid[:mid_j, 0]
        self.bot_inlet_mask[mid_j:, 0] = self.fluid[mid_j:, 0]

        # Solve exact Stokes/Poiseuille basis velocity fields once
        self.u_top, self.v_top, self.u_bot, self.v_bot = self._solve_velocity_basis()

        # Pump settings, the flow that has actually built up, and its velocity field
        # (in world px / s)
        self.q_top = 1.8
        self.q_bot = 1.8
        self.flow_top = 1.8
        self.flow_bot = 1.8
        self.time = 0.0
        self.u = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self.v = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self._u_grid = np.zeros_like(self.u)
        self._v_grid = np.zeros_like(self.v)

        # Concentration field C in [0, 1] and reusable scratch arrays
        self.conc = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self.bound = np.zeros_like(self.conc)  # dye held by protein film and PDMS
        self.creeping = np.zeros_like(self.conc)  # dye in the slow layers at floor and roof
        self._tmp1 = np.zeros_like(self.conc)
        self._tmp2 = np.zeros_like(self.conc)
        self._tmp3 = np.zeros_like(self.conc)

        self.set_pump_rates(self.q_top, self.q_bot, settle=True)

    def _label_solid_islands(self) -> np.ndarray:
        """Classify solid PDMS into 3 regions: 1=top, 2=left wedge, 3=bottom."""
        n = self.grid_n
        solid = ~self.fluid
        labels = np.zeros((n, n), dtype=np.int32)

        def _flood(seed_j: int, seed_i: int, label_id: int) -> None:
            if not solid[seed_j, seed_i] or labels[seed_j, seed_i] != 0:
                return
            stack = [(seed_j, seed_i)]
            labels[seed_j, seed_i] = label_id
            while stack:
                j, i = stack.pop()
                if j > 0 and solid[j - 1, i] and labels[j - 1, i] == 0:
                    labels[j - 1, i] = label_id
                    stack.append((j - 1, i))
                if j + 1 < n and solid[j + 1, i] and labels[j + 1, i] == 0:
                    labels[j + 1, i] = label_id
                    stack.append((j + 1, i))
                if i > 0 and solid[j, i - 1] and labels[j, i - 1] == 0:
                    labels[j, i - 1] = label_id
                    stack.append((j, i - 1))
                if i + 1 < n and solid[j, i + 1] and labels[j, i + 1] == 0:
                    labels[j, i + 1] = label_id
                    stack.append((j, i + 1))

        _flood(0, n - 1, 1)           # Top PDMS elastomer
        _flood(n // 2, 0, 2)          # Left PDMS Y-apex wedge
        _flood(n - 1, n - 1, 3)       # Bottom PDMS elastomer
        # Air that touches its wall only between two grid points belongs to that wall too
        loose = solid & (labels == 0)
        if loose.any():
            j, i = ndi.distance_transform_edt(labels == 0, return_indices=True)[1]
            labels[loose] = labels[j[loose], i[loose]]
        return labels

    def follow_bubbles(self) -> None:
        """Take over the present outline of the trapped air: walls, flow and dye.

        Grid cells that the air leaves are filled by the medium around them, those it
        enters give their dye to their neighbours, so no dye appears or gets lost.
        """
        self.sdf = self.geom.sdf_array(self.gx_world, self.gy_world)
        fluid = self.sdf > 0.0
        changed = np.argwhere(fluid != self.fluid)
        if not len(changed):
            return
        n = self.grid_n
        for j, i in changed:
            near = [(a, b) for a in range(max(0, j - 1), min(n, j + 2))
                    for b in range(max(0, i - 1), min(n, i + 2))
                    if (a, b) != (j, i) and fluid[a, b] and self.fluid[a, b]]
            for field in (self.conc, self.creeping, self.bound):
                if fluid[j, i] and near:
                    share = sum(field[p] for p in near) / (len(near) + 1)
                    for p in near:
                        field[p] *= len(near) / (len(near) + 1)
                    field[j, i] = share
                elif near:
                    for p in near:
                        field[p] += field[j, i] / len(near)
                    field[j, i] = 0.0
        self.fluid = fluid
        self.u_top, self.v_top, self.u_bot, self.v_bot = self._solve_velocity_basis()
        self._update_velocity()

    def _solve_velocity_basis(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Solve exact divergence-free streamfunction basis (psi_top, psi_bot).

        Uses Stokes/Hele-Shaw linear superposition with exact Poiseuille
        cumulative flux profiles P(s) = 3 s^2 - 2 s^3 at inlets & outlet plus
        smooth parabolic vorticity in the main observation chamber.
        """
        n = self.grid_n
        dx = self.dx
        fluid = self.fluid
        islands = self._label_solid_islands()

        def poiseuille(rows):
            s = np.linspace(0.0, 1.0, len(rows) + 2)[1:-1]
            return 3.0 * s * s - 2.0 * s * s * s

        # Dirichlet values (unit flux from the top inlet, unit flux from the bottom one).
        # Solid walls carry a constant: the flux that passes between them.
        psi_bc = np.zeros((2, n, n), dtype=np.float64)
        fixed = islands > 0
        psi_bc[0][islands == 2] = 1.0
        psi_bc[:, islands == 3] = 1.0
        top_js = np.where(self.top_inlet_mask[:, 0])[0]
        bot_js = np.where(self.bot_inlet_mask[:, 0])[0]
        out_js = np.where(fluid[:, n - 1])[0]
        psi_bc[0, top_js, 0] = poiseuille(top_js)
        psi_bc[0, bot_js, 0] = 1.0
        psi_bc[1, bot_js, 0] = poiseuille(bot_js)
        psi_bc[:, out_js, n - 1] = poiseuille(out_js)
        fixed[top_js, 0] = fixed[bot_js, 0] = fixed[out_js, n - 1] = True

        # Unknown interior fluid nodes
        unk_j, unk_i = np.where(fluid & ~fixed)
        n_unk = len(unk_j)
        idx_map = np.full((n + 2, n + 2), -1, dtype=np.int64)
        idx_map[unk_j + 1, unk_i + 1] = np.arange(n_unk)
        inside = np.zeros((n + 2, n + 2), dtype=bool)
        inside[1:-1, 1:-1] = True
        padded = np.pad(psi_bc, ((0, 0), (1, 1), (1, 1)))

        # Smooth Poiseuille vorticity RHS in the main channel (x > x_merge)
        # For P(s) = 3s^2 - 2s^3 with s = (y - y_top) / W,
        # d^2 P / dy^2 = 6(1 - 2s) / W^2  => discrete laplacian = dx^2 * d^2P/dy^2.
        # A weight of 0.75 gives Poiseuille curvature while preserving strict
        # monotonicity everywhere near the curved Y-junction.
        w_ch = self.geom.channel_width
        blend = np.clip((self.gx_world[unk_j, unk_i] - self.geom.x_merge) / 36.0, 0.0, 1.0)
        blend = blend * blend * (3.0 - 2.0 * blend)
        s_y = np.clip((self.gy_world[unk_j, unk_i] - self.geom.y_top) / w_ch, 0.0, 1.0)
        forcing = -0.75 * blend * (dx * dx) * 6.0 * (1.0 - 2.0 * s_y) / (w_ch * w_ch)
        rhs = np.stack([forcing, forcing], 1).astype(np.float64)

        diag = np.zeros(n_unk)
        rows, cols = [np.arange(n_unk)], [np.arange(n_unk)]
        vals = []
        for dj, di in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            jj, ii = unk_j + 1 + dj, unk_i + 1 + di
            there = inside[jj, ii]
            diag += there
            nb = idx_map[jj, ii]
            free = nb >= 0
            rows.append(np.flatnonzero(free))
            cols.append(nb[free])
            vals.append(np.full(int(free.sum()), -1.0))
            known = there & ~free
            rhs[known] += padded[:, jj[known], ii[known]].T
        vals.insert(0, diag)
        A = sp.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n_unk, n_unk))
        sol = spla.splu(A).solve(rhs)
        psi_top, psi_bot = psi_bc[0].copy(), psi_bc[1].copy()
        psi_top[unk_j, unk_i] = sol[:, 0]
        psi_bot[unk_j, unk_i] = sol[:, 1]

        # Compute exact divergence-free velocities: u = +d(psi)/dy, v = -d(psi)/dx
        # Normalize so mean velocity in main channel for unit Q equals velocity_scale.
        u_t = np.zeros((n, n), dtype=np.float32)
        v_t = np.zeros((n, n), dtype=np.float32)
        u_b = np.zeros((n, n), dtype=np.float32)
        v_b = np.zeros((n, n), dtype=np.float32)

        # Central differences inside grid; one-sided at borders
        dpsi_t_dy = np.gradient(psi_top, dx, axis=0)
        dpsi_t_dx = np.gradient(psi_top, dx, axis=1)
        dpsi_b_dy = np.gradient(psi_bot, dx, axis=0)
        dpsi_b_dx = np.gradient(psi_bot, dx, axis=1)

        # Flux across main channel is Delta(psi) = 1.0, so mean dpsi/dy = 1 / channel_width.
        # Scale by (channel_width * velocity_scale) so mean main-channel speed == velocity_scale * Q.
        scale = float(w_ch * self.velocity_scale)
        u_t[fluid] = (dpsi_t_dy[fluid] * scale).astype(np.float32)
        v_t[fluid] = (-dpsi_t_dx[fluid] * scale).astype(np.float32)
        u_b[fluid] = (dpsi_b_dy[fluid] * scale).astype(np.float32)
        v_b[fluid] = (-dpsi_b_dx[fluid] * scale).astype(np.float32)

        return u_t, v_t, u_b, v_b

    def set_pump_rates(self, q_top: float, q_bot: float, settle: bool = False) -> None:
        """Set the pumps. The flow follows during the next steps, or at once if ``settle``."""
        self.q_top = max(0.0, float(q_top))
        self.q_bot = max(0.0, float(q_bot))
        if settle:
            self.flow_top, self.flow_bot = self.q_top, self.q_bot
            self._update_velocity()

    def _update_velocity(self) -> None:
        """Live velocity field by exact Stokes linear superposition.

        The two pumps pulse independently, so the interface between the streams sways by a
        few microns and carries the waves downstream: a slow one for each turn of the lead
        screw and a short one from the gear.
        """
        ripple = []
        for depth, period, phase in zip(PULSE_DEPTH, PULSE_PERIOD_S, (0.4, 2.1)):
            turn = 2.0 * math.pi * self.time / period + phase
            ripple.append(1.0 + depth * (math.sin(turn) + 0.75 * math.sin(3.1 * turn + 1.0)
                                         + 0.6 * math.sin(0.231 * turn)))
        qt = np.float32(self.flow_top * ripple[0])
        qb = np.float32(self.flow_bot * ripple[1])
        np.multiply(self.u_top, qt, out=self.u)
        self.u += qb * self.u_bot
        np.multiply(self.v_top, qt, out=self.v)
        self.v += qb * self.v_bot
        inv_dx = np.float32(1.0 / self.dx)
        np.multiply(self.u, inv_dx, out=self._u_grid)
        np.multiply(self.v, inv_dx, out=self._v_grid)

    def _advance_flow(self, dt: float) -> None:
        """Let the flow approach the pump settings (mid-step value of an exponential)."""
        keep = math.exp(-dt / FLOW_LAG_S)
        self.time += dt
        self.flow_top = self.q_top + (self.flow_top - self.q_top) * keep
        self.flow_bot = self.q_bot + (self.flow_bot - self.q_bot) * keep
        # Below a few thousandths of a pump step the residual pressure is gone
        if abs(self.flow_top - self.q_top) < 4e-3:
            self.flow_top = self.q_top
        if abs(self.flow_bot - self.q_bot) < 4e-3:
            self.flow_bot = self.q_bot
        self._update_velocity()

    def initialize_steady_state(self, n_steps: int = 38, dt: float = 0.65) -> None:
        """Seed bottom inlet + lower stream and converge PDE to clean steady state."""
        self.conc.fill(0.0)
        q_tot = self.q_top + self.q_bot
        f_bot = self.q_bot / q_tot if q_tot > 1e-6 else 0.5
        y_split = self.geom.y_bot - f_bot * self.geom.channel_width

        # Initial analytical seed so convergence is super fast and clean
        bottom_half = self.fluid & (
            (self.gx_world < self.geom.x_merge) & (self.gy_world > self.geom.cy)
            | (self.gx_world >= self.geom.x_merge) & (self.gy_world >= y_split)
        )
        self.conc[bottom_half] = 1.0
        self.creeping[:] = self.conc
        for _ in range(n_steps):
            self.step(dt=dt, diffusion_scale=1.0)
        self.bound[:] = 0.8 * self.conc

    def step(self, dt: float = 1.0, diffusion_scale: float = 1.0) -> None:
        """Advance flow and concentration by dt seconds."""
        dt = float(dt)
        if dt <= 0.0:
            return
        n = max(1, int(math.ceil(dt / 0.34)))      # resolves pump pulses and flow changes
        for _ in range(n):
            self._advance_flow(dt / n)
            self._transport(self.conc, 1.0, dt / n, diffusion_scale)
            # Near floor and roof the medium creeps and dye has more time to cross the
            # interface, so the mixing zone is wider there ("butterfly effect"). This
            # layer follows the middle one, which sees it only as a correction.
            self._transport(self.creeping, CREEP, dt / n, 1.6 * diffusion_scale)
            join = 1.0 - math.exp(-dt / n / CREEP_MIX_S)
            self.creeping += np.float32(join) * (self.conc - self.creeping)
        # Binding is slow; released dye leaves more slowly than it came
        rate = np.where(self.conc > self.bound, 1.0 / BIND_S, 1.0 / RELEASE_S)
        self.bound += ((self.conc - self.bound) * (1.0 - np.exp(-dt * rate))).astype(np.float32)

    def _transport(self, conc: np.ndarray, pace: float, dt: float, diffusion_scale: float) -> None:
        """Move and spread the dye ``conc`` in a layer that flows at ``pace`` times the mean."""
        q_tot = self.flow_top + self.flow_bot

        # 1. Advection (only when at least one pump is running)
        if q_tot > 1e-6:
            # Semi-Lagrangian BFECC is unconditionally stable; substep at CFL<=4.5
            max_u = max(float(np.abs(self._u_grid).max()), float(np.abs(self._v_grid).max()), 1e-6)
            n_adv = max(1, min(8, int(math.ceil(pace * max_u * dt / 4.5))))
            dt_adv = pace * dt / n_adv
            for _ in range(n_adv):
                _step_advect_bfecc(
                    conc,
                    self._tmp1,
                    self._tmp2,
                    self._tmp3,
                    self._u_grid,
                    self._v_grid,
                    self.fluid,
                    self.top_inlet_mask,
                    self.bot_inlet_mask,
                    dt_adv,
                    self.flow_top,
                    self.flow_bot,
                )

        # 2. Strictly conservative Neumann-wall Fickian diffusion
        eff_d = max(0.0, self.diffusion_coeff * float(diffusion_scale))
        if eff_d > 1e-6:
            alpha_tot = eff_d * dt / (self.dx * self.dx)
            # Explicit stability requires alpha <= 0.25; use <= 0.20 for safety
            n_diff = max(1, int(math.ceil(alpha_tot / 0.20)))
            alpha = alpha_tot / n_diff
            _diffuse_neumann(
                conc,
                self._tmp1,
                self.fluid,
                self.top_inlet_mask,
                self.bot_inlet_mask,
                alpha,
                n_diff,
                self.flow_top,
                self.flow_bot,
            )

    def camera_maps(self, cells=None) -> tuple[np.ndarray, np.ndarray]:
        """Free dye summed over the depth, as a camera sees it, and bound dye, on the grid.

        ``cells`` is an optional array (x, y, radius) of bodies on the floor. The lower
        layers of the medium part around them, so a front that passes close by is bent.
        Values are continued into the PDMS so that the wall itself, not the coarse grid,
        limits the dye in the image.
        """
        column = self.conc + CREEP_SHARE * (self.creeping - self.conc)
        # Dye that stands in the light bleaches; the stream brings fresh dye all the time
        speed = np.hypot(self.u, self.v)
        column *= 1.0 - BLEACH * np.exp(-speed / 22.0)
        fluid = self.fluid.astype(np.float32)
        column = np.where(self.fluid, column, self._spread(column, fluid, 1.4)).astype(np.float32)
        if cells is not None and len(cells):
            column = _bend_around(column, np.asarray(cells, np.float64), self.dx)
        return column, self._spread(self.bound, fluid, 1.6)

    @staticmethod
    def _spread(field: np.ndarray, fluid: np.ndarray, sigma: float) -> np.ndarray:
        """Gaussian blur over the liquid only (no dilution by the empty PDMS)."""
        num = cv2.GaussianBlur(field * fluid, (0, 0), sigma)
        return num / np.maximum(cv2.GaussianBlur(fluid, (0, 0), sigma), 1e-4)

    def sample_velocity(self, x: float, y: float) -> tuple[float, float]:
        """Bilinear sample of live velocity (u, v) in world px/s at (x, y)."""
        gx = x / self.dx - 0.5
        gy = y / self.dx - 0.5
        ux = _sample_fluid_bilinear(self.u, self.fluid, gx, gy)
        vy = _sample_fluid_bilinear(self.v, self.fluid, gx, gy)
        return float(ux), float(vy)

    def sample_concentration(self, x: float, y: float) -> float:
        """Bilinear sample of fluorescein concentration C in [0, 1] at (x, y)."""
        gx = x / self.dx - 0.5
        gy = y / self.dx - 0.5
        return float(_sample_fluid_bilinear(self.conc, self.fluid, gx, gy))

    def sample_conc_and_gradient(
        self, x: float, y: float, span: float = 6.0
    ) -> tuple[float, float, float]:
        """Sample concentration C and spatial gradient (dC/dx, dC/dy) across span."""
        c0 = self.sample_concentration(x, y)
        cx_p = self.sample_concentration(x + span, y)
        cx_m = self.sample_concentration(x - span, y)
        cy_p = self.sample_concentration(x, y + span)
        cy_m = self.sample_concentration(x, y - span)
        inv2s = 0.5 / max(span, 1e-3)
        return c0, (cx_p - cx_m) * inv2s, (cy_p - cy_m) * inv2s
