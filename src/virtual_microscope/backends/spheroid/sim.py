"""SpheroidSim -- a living multicellular tumour spheroid under the microscope.

The biology lives in :mod:`.tissue` (3D particles that divide at the oxygenated rim, creep
inwards, die in the core and shed from the surface), the optics in :mod:`.optics` (soft
Voronoi sections with analytic defocus).  This class connects both to the microscope:
channels, stage, focus, rotation, exposure, drugs and ground truth.

Channels
    0 brightfield       dense dark ball, paler towards the rim, refractile surface cells, debris
    1 Calcein-AM        cytosol of live cells; loose cells, haze from out-of-focus layers
    2 propidium-iodide  nuclei of dead cells: condensed, breaking up, dissolving

Focus: the objective looks up from below (negative z).  The lower cap is crisp; the deeper the
focus lies inside the tissue, the dimmer and blurrier the image becomes.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.backends.spheroid import optics
from virtual_microscope.backends.spheroid.optics import SectionRenderer, blur
from virtual_microscope.backends.spheroid.tissue import (
    LYSIS, T_RESPREAD, T_ROUND, T_SEP, Tissue, rotate, smooth,
)
from virtual_microscope.pipeline.image_utils import hot_pixels
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

# Per objective: finest useful sampling (px/um), lateral blur (um), axial half depth of focus
# (um), growth of the blur circle with defocus (um/um), contrast of fine detail and lamp level
# in brightfield (the condenser is set up anew for every objective)
_LENS = {
    10: (1.5, 0.55, 3.6, 0.17, 1.0, 208.0),
    20: (2.0, 0.42, 2.3, 0.26, 1.0, 208.0),
    40: (2.7, 0.27, 1.3, 0.42, 1.3, 222.0),
    100: (4.5, 0.20, 0.8, 0.62, 2.1, 246.0),
}

# Out-of-focus layers: distance from the focus (um), thickness they stand for (um)
_LAYERS = ((6.5, 6.0), (15.0, 11.0), (31.0, 21.0), (58.0, 34.0))


class _Grid:
    """Pixel grid in the specimen plane: sample (i, j) sits at ``x0 + i * px, y0 + j * px``."""

    __slots__ = ("x0", "y0", "px", "w", "h")

    def __init__(self, x0, y0, px, w, h):
        self.x0, self.y0, self.px, self.w, self.h = float(x0), float(y0), float(px), int(w), int(h)

    @property
    def shape(self):
        return self.h, self.w

    def zeros(self):
        return np.zeros((self.h, self.w), np.float32)

    def around(self, c: dict, px: float, margin: float) -> "_Grid | None":
        """Coarser grid over the tissue visible in this field, with a margin for blurring."""
        px = max(px, self.px)
        x0, x1 = max(self.x0, c["lo"][0]) - margin, min(self.x0 + self.w * self.px, c["hi"][0]) + margin
        y0, y1 = max(self.y0, c["lo"][1]) - margin, min(self.y0 + self.h * self.px, c["hi"][1]) + margin
        if x1 - x0 < 2.5 * margin or y1 - y0 < 2.5 * margin:
            return None
        return _Grid(x0, y0, px, (x1 - x0) / px + 1, (y1 - y0) / px + 1)

    def resample(self, field, other: "_Grid", border=cv2.BORDER_CONSTANT):
        a = other.px / self.px
        m = np.array([[a, 0, (other.x0 - self.x0) / self.px], [0, a, (other.y0 - self.y0) / self.px]], np.float32)
        return cv2.warpAffine(field, m, (other.w, other.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=border)

    def shrink(self, field):
        return cv2.resize(field, (self.w, self.h), interpolation=cv2.INTER_AREA)


class _View:
    """The camera field with two canvases: ``A`` for sharp things, ``B`` (4x coarser) for blurred ones."""

    def __init__(self, x, y, s, w, h, objective):
        res, sxy, self.sz, self.tan, self.contrast, self.lamp = _LENS[objective]
        self.x, self.y, self.s, self.w, self.h = x, y, s, w, h
        f = min(1.0, res / s)
        self.A = _Grid(0, 0, 1.0 / (s * f), round(w * f), round(h * f))
        self.A.x0, self.A.y0 = x + 0.5 * self.A.px, y + 0.5 * self.A.px
        q = 4 if s > 1.0 else 2
        self.B = _Grid(0, 0, q / s, w // q, h // q)
        self.B.x0, self.B.y0 = x + 0.5 * self.B.px, y + 0.5 * self.B.px
        self.sxy = max(sxy, 0.40 * self.A.px)
        # Sections soften their edges analytically with one half of this blur and pass through a
        # real point spread with the other, which also hides the pixels where three cells meet
        self.half = math.sqrt(0.5) * self.sxy

    def to_fine(self, field, plane=None):
        """Coarse canvas -> fine canvas (or only the part covered by ``plane``)."""
        full = cv2.resize(field, (self.A.w, self.A.h), interpolation=cv2.INTER_LINEAR)
        return full if plane is None else full[plane.slice]

    def split(self, fine, coarse, sig):
        """Route bodies to the canvas that resolves them; yields (image, grid, indices, weights).

        The two canvases overlap, so a body that drifts out of focus never switches abruptly.
        """
        u = smooth((sig / self.B.px - 0.8) / 0.6)
        for img, g, share in ((fine, self.A, 1.0 - u), (coarse, self.B, u)):
            k = np.flatnonzero(share > 0.0)
            if len(k):
                yield img, g, k, share[k].astype(np.float32)

    def compose(self, fine, coarse, gain):
        """Sum of both canvases at camera resolution, times a coarse ``gain`` map."""
        if gain is None:
            out = fine + self.to_fine(coarse)
        else:
            out = fine * self.to_fine(gain) + self.to_fine(coarse * gain)
        if out.shape != (self.h, self.w):
            out = cv2.resize(out, (self.w, self.h), interpolation=cv2.INTER_CUBIC)
        return out


MU_LIVE = 0.0052         # extinction of living tissue in transmitted light (1/um)
LOOSE_FADE = 6.0         # s over which a detached cell is handed from the tissue to the loose cells


class SpheroidSim(SimBase):
    """Tumour spheroid with turnover, drug response and true optical sectioning."""

    continuous = True

    def __init__(
        self,
        radius: float = 80,
        n_cells: int = 2000,
        necrotic_fraction: float = 0.45,
        quiescent_fraction: float = 0.20,
        world_size: int = 512,
        seed: int = 42,
        viewport_width: int = 512,
        viewport_height: int = 512,
        internal_scale: int = 1,
    ):
        """
        Parameters:
            radius: initial spheroid radius in world pixels (= um)
            n_cells: initial number of cells
            necrotic_fraction: fraction of the initial radius taken by the necrotic core
            quiescent_fraction: fraction of the initial radius that is alive but does not divide
            world_size: size of the world in pixels
            seed: random seed
            viewport_width: camera sensor width in pixels
            viewport_height: camera sensor height in pixels
            internal_scale: resolution of the full-world image used by generic tools
        """
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale,
            fixed_dt=1.0, auto_step=False, snaps_per_step=1,
            mode_map={
                ("TagGFP2(483/506)", "BLUE"): 1,
                ("mCherry(587/610)", "GREEN"): 2,
            },
        )
        self._init_params = dict(
            radius=radius, n_cells=n_cells, necrotic_fraction=necrotic_fraction,
            quiescent_fraction=quiescent_fraction, world_size=world_size, seed=seed,
            viewport_width=viewport_width, viewport_height=viewport_height,
            internal_scale=internal_scale,
        )
        self.necrotic_fraction = float(necrotic_fraction)
        self.quiescent_fraction = float(quiescent_fraction)
        self._initial_radius = float(radius)
        self._initial_cells = int(n_cells)
        self._seed = int(seed)
        self._dof_table = {10: 6.5, 20: 3.5, 40: 1.8, 100: 0.9}
        self._dof = self._dof_table[10]
        self._max_radius = float(min(self.width, self.height) * 0.42)
        self._max_cells = max(4000, int(2.5 * n_cells))

        # Only bleaching state and lens magnification are read from these pipelines
        self._pipeline = {
            m: OpticalPipeline(rng_seed=self._seed + 500 + m) for m in (0, 1, 2)
        }
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 156.0
        self._sample_fluorophores = [
            SampleFluorophore("calcein", 1, "Calcein"),
            SampleFluorophore("pi", 2, "PI"),
        ]

        # Drugs: kill = rate (1/s) for cycling / resting cells, depth = how far it penetrates (um)
        self._drug_profiles = {
            "cisplatin": dict(kill=0.028, kill_quiet=0.005, growth_inhibit=0.95,
                              onset_rate=0.12, washout_rate=0.06, penetration_depth=80.0),
            "doxorubicin": dict(kill=0.040, kill_quiet=0.018, growth_inhibit=0.90,
                                onset_rate=0.15, washout_rate=0.08, penetration_depth=26.0),
            "staurosporine": dict(kill=0.075, kill_quiet=0.060, growth_inhibit=1.0,
                                  onset_rate=0.20, washout_rate=0.04, penetration_depth=120.0),
        }

        # Orientation of the specimen (radians) and extended-depth view
        self._rot_yaw = self._rot_pitch = self._rot_roll = 0.0
        self._volumetric_3d = False
        self._well_boundary = None
        self._grow_specimen()

    def _grow_specimen(self) -> None:
        """(Re)create the biology from the seed."""
        self._cx, self._cy = self.width * 0.5, self.height * 0.5
        self._noise_rng = np.random.default_rng(self._seed + 13371)
        self._noise_pool = self._noise_rng.standard_normal((900, 900)).astype(np.float32)
        self.tissue = Tissue(self._initial_radius, self._initial_cells, self.necrotic_fraction,
                             self.quiescent_fraction, self._max_cells, self._seed)
        self.tissue.arena = 0.5 * min(self.width, self.height)
        self.tissue.confine = self._confine_to_well
        self._sections = SectionRenderer(self._seed)
        self._optics_dirt: dict = {}
        self._time = 0.0
        self._growth_enabled = False
        self._drug_active = False
        self._drug_name = None
        self._drug_effect = 0.0
        self._drug_washing_out = False
        self._drug_age = 0.0
        self._last_perfusion_label = None
        self._geom_version = 0
        self._spec_key = None
        self._spec = None

    # ── Quantities other code reads ──────────────────────────────────────

    @property
    def radius(self) -> float:
        """Radius of a ball with the volume of the spheroid (um)."""
        return min(float(self.tissue.radius_now()), self._max_radius)

    @property
    def n_cells(self) -> int:
        return self.tissue.n_attached()

    @property
    def _necrotic_r(self) -> float:
        return max(0.0, self.radius - self.tissue.viable_depth)

    @property
    def _quiescent_r(self) -> float:
        return max(self._necrotic_r, self.radius - self.tissue.prolif_depth)

    def _attached(self, k: int, origin: float) -> np.ndarray:
        t = self.tissue
        return (t.pos[t.det < 0.0, k] + origin).astype(np.float32)

    def _loose(self, k: int, origin: float) -> np.ndarray:
        t = self.tissue
        return (t.pos[t.det >= 0.0, k] + origin).astype(np.float32)

    _cell_x = property(lambda self: self._attached(0, self._cx))
    _cell_y = property(lambda self: self._attached(1, self._cy))
    _cell_z = property(lambda self: self._attached(2, 0.0))
    _shed_x = property(lambda self: self._loose(0, self._cx))
    _shed_y = property(lambda self: self._loose(1, self._cy))
    _shed_z = property(lambda self: self._loose(2, 0.0))

    def _confine_to_well(self, x, y):
        wb = self._well_boundary
        if wb is None:
            return x, y
        nx, ny, *_ = wb.confine_points(x + self._cx, y + self._cy, margin=8.0)
        return nx - self._cx, ny - self._cy

    # ── Orientation ──────────────────────────────────────────────────────

    rot_yaw = property(lambda self: self._rot_yaw,
                       lambda self, v: self.set_rotation(v, self._rot_pitch, self._rot_roll),
                       doc="Rotation about the vertical image axis (radians).")
    rot_pitch = property(lambda self: self._rot_pitch,
                         lambda self, v: self.set_rotation(self._rot_yaw, v, self._rot_roll),
                         doc="Rotation about the horizontal image axis (radians).")
    rot_roll = property(lambda self: self._rot_roll,
                        lambda self, v: self.set_rotation(self._rot_yaw, self._rot_pitch, v),
                        doc="Rotation about the optical axis (radians).")

    @property
    def volumetric_3d(self) -> bool:
        """If True, fluorescence shows the rendered volume instead of one optical section."""
        return self._volumetric_3d

    @volumetric_3d.setter
    def volumetric_3d(self, enabled: bool):
        self._volumetric_3d = bool(enabled)

    def set_volumetric_3d(self, enabled: bool = True) -> None:
        self._volumetric_3d = bool(enabled)

    def set_rotation(self, yaw=0.0, pitch=0.0, roll=0.0, degrees: bool = False) -> None:
        """Set the specimen orientation (yaw about Y, pitch about X, roll about Z)."""
        f = math.pi / 180.0 if degrees else 1.0
        self._rot_yaw, self._rot_pitch, self._rot_roll = float(yaw) * f, float(pitch) * f, float(roll) * f

    def rotate(self, dyaw=0.0, dpitch=0.0, droll=0.0, degrees: bool = False) -> None:
        """Increment the specimen orientation."""
        f = math.pi / 180.0 if degrees else 1.0
        self.set_rotation(self._rot_yaw + dyaw * f, self._rot_pitch + dpitch * f, self._rot_roll + droll * f)

    def _rotation_matrix(self) -> np.ndarray:
        """Body -> view.  The rotation stage turns the sample about its vertical axis, as in a
        light-sheet microscope, so the shaded far side can be brought to the front."""
        yaw = self._rot_yaw + self._active_rotation_angle_rad()
        cy, sy = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(self._rot_pitch), math.sin(self._rot_pitch)
        cr, sr = math.cos(self._rot_roll), math.sin(self._rot_roll)
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1.0]])
        return np.einsum("ij,jk,kl->il", rz, rx, ry)

    def _apply_sample_rotation(self, img: np.ndarray) -> np.ndarray:
        return img                                    # done in 3D, see ``_rotation_matrix``

    # ── From biology to appearance ───────────────────────────────────────

    def _specimen(self) -> dict:
        """Everything the renderer needs, in view coordinates (cached until something changes)."""
        R = self._rotation_matrix()
        key = (self._geom_version, tuple(np.round(R.ravel(), 7)))
        if self._spec_key == key:
            return self._spec
        t = self.tissue
        f32 = np.float32
        dead = t.dead >= 0.0
        td = np.maximum(t.dead, 0.0)
        gone = np.where(dead, smooth((td - t.life) / LYSIS), 0.0)           # dissolving
        rnd = t.roundness()
        rad = t.radii()
        size = np.linalg.norm(t.normal, axis=1, keepdims=True)
        nn = t.normal / np.maximum(size, 1e-6)

        # Shape = own wobble + flattening of surface cells + squeezing by the neighbours
        A = 0.105 * t.shp * np.array([1.0, 1.0, 1.0, 0.75, 0.75, 0.75])
        A -= np.where(np.arange(6) < 3, A[:, :3].mean(axis=1, keepdims=True), 0.0)
        flat = 0.32 * t.expo[:, None]
        A[:, :3] += flat * (nn ** 2 - 1.0 / 3.0)
        A[:, 3:] += flat * nn[:, [0, 0, 1]] * nn[:, [1, 2, 2]]
        A += np.clip(0.55 * t.stress, -0.22, 0.22)
        A *= (1.0 - rnd)[:, None]
        T = np.empty((t.n, 3, 3))
        T[:, 0, 0], T[:, 1, 1], T[:, 2, 2] = 1 + A[:, 0], 1 + A[:, 1], 1 + A[:, 2]
        T[:, 0, 1] = T[:, 1, 0] = A[:, 3]
        T[:, 0, 2] = T[:, 2, 0] = A[:, 4]
        T[:, 1, 2] = T[:, 2, 1] = A[:, 5]
        T = np.einsum("ij,njk,lk->nil", R, T, R)
        M = np.stack([T[:, 0, 0], T[:, 1, 1], T[:, 2, 2], T[:, 0, 1], T[:, 0, 2], T[:, 1, 2]], 1)

        # Blebs: a burst during apoptosis, gentle ruffles on every free surface
        burst = np.where(dead & t.apop, smooth(td / 4.0) * (1.0 - 0.65 * smooth((td - 14.0) / 20.0)), 0.0)
        bleb = 0.16 * (1.0 - rnd) + 0.34 * t.expo * (1.0 - rnd) + 1.05 * burst + np.where(dead, 0.45 * smooth(td / 20.0), 0.0)

        k = self.tissue.spacing / 11.0
        reach = k * (2.35 - 1.15 * rnd - 0.9 * np.where(dead, smooth(td / 30.0), 0.0))
        mitotic = np.where(t.mit >= 0.0, smooth(t.mit / T_ROUND), 0.0)
        young = t.ts < T_SEP + T_RESPREAD
        mitotic = np.where(young, 1.0 - smooth((t.ts - T_SEP) / T_RESPREAD), mitotic)
        plate = np.where(t.mit >= 0.0, smooth((t.mit - 0.55 * T_ROUND) / (0.45 * T_ROUND)), 0.0)
        plate = np.where(young, 1.0 - smooth((t.ts - 0.75 * T_SEP) / (0.5 * T_RESPREAD)), plate)
        nucv = np.where(t.mit >= 0.0, 1.0 - smooth(t.mit / (0.7 * T_ROUND)), 1.0)
        nucv = np.where(young, smooth((t.ts - T_SEP) / (0.6 * T_RESPREAD)), nucv)
        starving = smooth((t.depth - 0.75 * t.prolif_depth) / max(t.viable_depth - 0.6 * t.prolif_depth, 1.0))
        leak = np.where(dead, 1.0 - smooth(td / np.where(t.apop, 15.0, 9.0)), 1.0)
        cal = 104.0 * t.cal0 * (1.0 - 0.50 * starving) * (1.0 + 0.50 * mitotic)    # a round cell is a thick cell
        cal = cal / np.sqrt(1.0 + (cal / 250.0) ** 2) * leak
        pi = np.where(dead, smooth((td - 3.0) / 9.0) * (1.0 - gone), 0.0) * t.pi0 / np.sqrt(1.0 + (t.pi0 / 1.7) ** 2)
        # Dead nuclei fall apart: quickly and thoroughly in apoptosis, late and partly in necrosis
        crumbs = np.where(t.apop, 0.25 + 0.75 * t.crumble, 0.55 * t.crumble)
        spread = np.where(dead, crumbs * smooth((td - 12.0) / np.where(t.apop, 40.0, 110.0)), 0.0)
        pyknotic = np.where(t.apop, 0.22, 0.27) * t.spacing * (t.nrad / 0.6) * (0.55 + 0.45 * t.pi0)

        # A cell that let go is drawn with the tissue while it still touches it, then on its own
        loose = np.where(t.det >= 0.0, smooth(t.det / LOOSE_FADE) * (1.0 - smooth(t.touch)), 0.0)

        alpha = (1.0 - loose) * (1.0 - 0.85 * gone)
        self._spec = dict(
            R=R.astype(f32), t=f32(t.clock), n=t.n,
            pos=rotate(t.pos, R).astype(f32), M=M.astype(f32), rad=rad.astype(f32), reach=reach.astype(f32),
            # How far the outline can reach, bent contacts and blebs included; packed cells need less
            zone=(rad + reach + 1.6 + 2.0 * smooth(3.0 * np.maximum(t.expo, rnd)) + 1.6 * bleb).astype(f32),
            bleb=bleb.astype(f32), sis=t.sis.astype(np.int32),
            link=np.where(t.sis >= 0, smooth((t.ts - 0.35 * T_SEP) / (0.75 * T_SEP)), 1.0).astype(f32),
            alpha=alpha.astype(f32),
            # Two sisters start as two bodies in the same place: together they count as one
            share=(alpha * np.where(t.ts < T_SEP, 0.5 + 0.5 * smooth(t.ts / T_SEP), 1.0)).astype(f32),
            loose=loose.astype(f32),
            cal=cal.astype(f32),
            dens=(1.0 + 0.07 * t.tone + 0.22 * mitotic - np.where(dead, 0.12 * smooth(td / 20.0), 0.0)).astype(f32),
            grain=(1.0 + 0.25 * t.tone.clip(-1.5, 1.5) + np.where(dead, 2.0 * smooth(td / 15.0), 0.0)).astype(f32),
            toff=(t.toff + t.tvel * t.clock).astype(f32),
            noff=rotate(t.noff * rad[:, None], R).astype(f32),
            nrad=(t.nrad * rad).astype(f32), nucv=(nucv * leak).astype(f32), plate=plate.astype(f32),
            axis=rotate(t.axis, R).astype(f32),
            sep=np.where(young, 2.1 * smooth(t.ts / (0.45 * T_SEP)), 0.0).astype(f32),
            pi=pi.astype(f32), spread=spread.astype(f32),
            pin=(pyknotic * (1.0 + 0.25 * gone)).astype(f32),
            frag=np.einsum("ij,nkj->nki", R, t.frag).astype(f32), fsize=t.fsize.astype(f32),
            seed=((t.seed % 6007) * 0.0107).astype(f32),
            mu0=MU_LIVE,
            mu=np.where(dead, MU_LIVE + 0.0150 * smooth(td / 25.0) * (1.0 - 0.7 * gone), MU_LIVE).astype(f32),
            dox=t.drug.astype(f32) if self._drug_name == "doxorubicin" else None,
            dead=dead, decay=np.where(dead, smooth(td / 20.0), 0.0).astype(f32),
        )
        b = t.bits
        age = t.time - b[:, 4]
        self._spec["bits"] = dict(
            pos=rotate(b[:, :3], R).astype(f32), r=b[:, 3].astype(f32),
            vis=(smooth(age / 8.0) * (1.0 - smooth((age - b[:, 5] + 60.0) / 60.0))).astype(f32),
            cal=b[:, 6].astype(f32), pi=b[:, 7].astype(f32), dens=b[:, 8].astype(f32), seed=b[:, 9].astype(f32))
        att = t.det < 0.0
        p = self._spec["pos"][att]
        self._spec["lo"], self._spec["hi"] = (p.min(axis=0) - 13.0, p.max(axis=0) + 13.0) if len(p) else (np.zeros(3), np.zeros(3))
        self._spec_key = key
        return self._spec

    # ── Viewport geometry ────────────────────────────────────────────────

    def _view(self) -> "_View":
        vb = self._viewport_bounds(clamp=False)
        return _View(vb.x0 - self._cx, vb.y0 - self._cy, vb.scale, self.viewport_width, self.viewport_height,
                     self.current_objectiv)

    def _light_path(self, c: dict, v: "_View", z0: float) -> dict:
        """Coarse maps of what the light crosses: tissue below the focus, total optical depth."""
        tau, path, height = v.B.zeros(), v.B.zeros(), v.B.zeros()
        optics.project(tau, path, height, v.B.x0, v.B.y0, v.B.px, z0, c["pos"], c["rad"], c["mu"], c["share"], 4.0)
        return dict(tau=tau, path=blur(path, 3.0 / v.B.px), height=blur(height, 3.0 / v.B.px))

    # ── Fluorescence ─────────────────────────────────────────────────────

    def _calcein(self, c: dict, v: "_View", z0: float) -> np.ndarray:
        fine, coarse = v.A.zeros(), v.B.zeros()
        path = self._light_path(c, v, z0)["path"]
        p = self._sections.cut(c, v.A, z0, v.half, v.sz, margin=3.0)
        if p is not None:
            sharp = blur(self._sections.shade(c, p, True), v.half / p.px)
            # Scattering on the way out turns part of the sharp image into a blurred one
            half = cv2.resize(sharp, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            soft = cv2.resize(blur(half, 0.95 / v.A.px), (p.w, p.h), interpolation=cv2.INTER_LINEAR)
            mix = v.to_fine(0.90 * (1.0 - np.exp(-path * (1.0 / 46.0))), p)
            sharp += (soft - sharp) * mix
            sharp *= v.to_fine(self._sheet(c, v, z0), p)
            fine[p.slice] += sharp
        self._haze(coarse, c, v, z0)
        loose = np.flatnonzero((c["loose"] > 0.01) & (c["cal"] > 1.0))
        self._splat_loose(fine, coarse, v, z0, c["pos"][loose], c["rad"][loose] * 1.12,
                          (c["cal"] * c["loose"])[loose] * 1.15, c["seed"][loose], c["t"], 0.07)
        b = c["bits"]
        self._splat_loose(fine, coarse, v, z0, b["pos"], b["r"], 120.0 * b["cal"] * b["vis"], b["seed"], c["t"], 0.22)
        return v.compose(fine, coarse, np.exp(-path * (1.0 / 95.0)))

    def _haze(self, out, c, v: "_View", z0) -> None:
        """Light of the layers above and below the focus."""
        for dz, thick in _LAYERS:
            sig = v.tan * dz + 0.6
            weight = 0.043 * thick * math.exp(-dz / 26.0)
            for z in (z0 - dz, z0 + dz):
                if c["lo"][2] < z < c["hi"][2]:
                    g = v.B.around(c, sig / 1.6, 2.5 * sig)
                    q = self._sections.cut(c, g, z, 0.45 * g.px, 3.0) if g else None
                    if q is not None:
                        out += weight * g.resample(blur(q.paste(self._sections.shade(c, q, True)), sig / g.px), v.B)

    def _sheet(self, c, v: "_View", z0) -> np.ndarray:
        """Stripes and side-to-side shading of the light sheet inside the tissue."""
        px = 3.0
        lo, hi = c["lo"], c["hi"]
        g = _Grid(lo[0], lo[1], px, int((hi[0] - lo[0]) / px) + 1, int((hi[1] - lo[1]) / px) + 1)
        q = self._sections.cut(c, g, z0, 1.4, 1.5)
        if q is None:
            return np.ones(v.B.shape, np.float32)
        i = q.i1
        mu = np.where((i >= 0) & (q.f1 < 2.5), 0.0045 * c["dens"][i] ** 3 + 0.10 * (c["mu"][i] - c["mu0"]), 0.0)
        T = blur(optics.sheet_transmission(q.paste(mu.astype(np.float32)), px, 0.60, 0.52), 0.7)
        return g.resample(T, v.B, cv2.BORDER_REPLICATE)

    def _splat_loose(self, fine, coarse, v: "_View", z0, pos, r, amp, seed, t, rough) -> None:
        if not len(pos):
            return
        dz = np.abs(pos[:, 2] - z0)
        sig = np.sqrt(v.sxy ** 2 + (0.55 * v.tan * np.maximum(dz - 0.5 * r, 0.0)) ** 2).astype(np.float32)
        amp = (amp * np.exp(-dz / 60.0)).astype(np.float32)
        for img, g, k, share in v.split(fine, coarse, sig):
            optics.splat_bodies(img, g.x0, g.y0, g.px, pos[k, 0], pos[k, 1], r[k], amp[k] * share, sig[k], seed[k],
                                np.full(len(k), rough, np.float32), self._sections.tex_vol, t)

    def _propidium(self, c: dict, v: "_View", z0: float) -> np.ndarray:
        fine, coarse = v.A.zeros(), v.B.zeros()
        path = self._light_path(c, v, z0)["path"]
        k0 = np.flatnonzero(c["pi"] > 0.01)
        if len(k0):
            pos = c["pos"][k0] + c["noff"][k0]
            dz = np.abs(pos[:, 2] - z0)
            deep = np.interp(z0, [c["lo"][2], c["hi"][2]], [0.0, 1.0]) * 0.9
            sig = np.sqrt((1.1 * v.sxy) ** 2 + (0.55 * v.tan * np.maximum(dz - 1.5, 0.0)) ** 2
                          + (deep * (1.0 - c["loose"][k0])) ** 2).astype(np.float32)
            amp = (178.0 * c["pi"][k0] * np.exp(-dz / 30.0)).astype(np.float32)
            rad, frag, fs, sp, seed = c["pin"][k0], c["frag"][k0], c["fsize"][k0], c["spread"][k0], c["seed"][k0]
            for img, g, k, share in v.split(fine, coarse, sig):
                optics.splat_nuclei(img, g.x0, g.y0, g.px, pos[k, 0], pos[k, 1], amp[k] * share, sig[k], rad[k], frag[k],
                                    fs[k], sp[k], seed[k], self._sections.tex_vol, c["t"], 0.8 * v.B.px if g is v.A else 0.0)
        if c["dox"] is not None:
            self._doxorubicin(fine, coarse, c, v, z0)
        b = c["bits"]
        self._splat_loose(fine, coarse, v, z0, b["pos"], b["r"] * 0.8, 130.0 * b["pi"] * b["vis"], b["seed"], c["t"], 0.25)
        # DNA set free by lysis and light scattered in the core form a soft glow
        glow = blur(v.B.shrink(fine) + coarse, 5.5 / v.B.px)
        return v.compose(fine, coarse + 0.45 * glow, np.exp(-path * (1.0 / 150.0)))

    def _doxorubicin(self, fine, coarse, c, v: "_View", z0) -> None:
        """Doxorubicin fluoresces red by itself: it lights up the nuclei it has reached so far."""
        k = np.flatnonzero((c["dox"] > 0.01) & (c["pi"] < 0.5) & (np.abs(c["pos"][:, 2] - z0) < 14.0))
        if not len(k):
            return
        pos = c["pos"][k] + c["noff"][k]
        dz = np.abs(pos[:, 2] - z0)
        sig = np.sqrt((1.3 * v.sxy) ** 2 + (0.55 * v.tan * np.maximum(dz - 2.0, 0.0)) ** 2 + 0.36).astype(np.float32)
        amp = (36.0 * c["dox"][k] * (1.0 - c["pi"][k].clip(0.0, 1.0)) * np.exp(-dz / 14.0)).astype(np.float32)
        still = np.zeros(len(k), np.float32)
        for img, g, j, share in v.split(fine, coarse, sig):
            i = k[j]
            optics.splat_nuclei(img, g.x0, g.y0, g.px, pos[j, 0], pos[j, 1], amp[j] * share, sig[j], c["nrad"][i],
                                0.15 * c["frag"][i], c["fsize"][i], still[j], c["seed"][i], self._sections.tex_vol,
                                c["t"], 0.8 * v.B.px if g is v.A else 0.0)

    # ── Transmitted light ────────────────────────────────────────────────

    def _bright_layers(self, c: dict, v: "_View", z0: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Log-intensity detail (fine, coarse), phase and absorption of the focal stack."""
        fine, coarse, phase, dark = v.A.zeros(), v.B.zeros(), v.A.zeros(), v.A.zeros()
        p = self._sections.cut(c, v.A, z0, v.half, 1.3 * v.sz, margin=6.0)
        if p is not None:
            ph, dk = (blur(f, v.half / p.px) for f in self._sections.shade(c, p, False))
            phase[p.slice], dark[p.slice] = ph, dk
            # Refraction: a slight defocus turns edges of the refractive index into bright / dark lines
            wide = cv2.resize(ph, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            wide = cv2.resize(blur(wide, 0.8 / p.px), (p.w, p.h), interpolation=cv2.INTER_LINEAR)
            fine[p.slice] = v.contrast * (0.36 * (blur(ph, 0.25 / p.px) - wide) - 0.8 * dk)
        # The condenser aperture is small, so brightfield looks through a thick slab: neighbouring
        # layers overlap and no single clean outline of the cells emerges
        for dz in (3.2, 7.5, 16.0, 32.0):
            sig = 0.50 * v.tan * dz + 0.35
            g = v.A.around(c, max(sig / 1.3, 0.72), 3.0 * sig)
            if g is None:
                break
            for side in (-1.0, 1.0):
                z = z0 + side * dz
                if not c["lo"][2] < z < c["hi"][2]:
                    continue
                q = self._sections.cut(c, g, z, 0.45 * g.px, 3.0)
                if q is None:
                    continue
                ph, dk = (q.paste(f) for f in self._sections.shade(c, q, False))
                w = 0.44 * (side if side > 0 else 0.75 * side) * math.exp(-dz / 24.0)
                near = blur(ph, sig / g.px)
                layer = w * (near - blur(near, 2.0 * sig / g.px)) - 0.9 * math.exp(-dz / 22.0) * blur(dk, sig / g.px)
                if sig < 0.75 * v.B.px and p is not None:
                    fine[p.slice] += g.resample(layer, p)
                else:
                    coarse += g.resample(layer, v.B)
        return fine, coarse, phase, dark

    def _brightfield(self, c: dict, v: "_View", z0: float) -> np.ndarray:
        """Transmitted intensity relative to the empty field."""
        fine, coarse, _, _ = self._bright_layers(c, v, z0)
        maps = self._light_path(c, v, z0)
        px = v.B.px
        # The bulk of the ball blurs as the focus leaves its equator
        tau = blur(maps["tau"], (4.0 + 0.35 * v.tan * abs(z0)) / px)
        h = maps["height"]
        gx, gy = (cv2.Sobel(h, cv2.CV_32F, *d, scale=1 / (8 * px)) for d in ((1, 0), (0, 1)))
        g2 = gx * gx + gy * gy
        # Steep flanks bend light out of the objective's aperture
        lost = blur(0.34 * g2 / (g2 + 7.0), (2.0 + 0.30 * v.tan * abs(z0)) / px)
        coarse = coarse * np.exp(-maps["path"] * (1.0 / 80.0)) - tau - lost
        fine *= v.to_fine(np.exp(-maps["path"] * (1.0 / 42.0)))
        # Loose bodies that lie behind the ball are hidden by it
        hide = np.exp(-2.2 * maps["tau"])
        loose = np.flatnonzero(c["loose"] > 0.01)
        b = c["bits"]
        for pos, r, amp, ab, seed, rough in (
            (c["pos"][loose], c["rad"][loose] * 1.12, 0.55 * c["loose"][loose] * c["dens"][loose],
             c["loose"][loose] * (0.06 + 0.24 * c["decay"][loose]), c["seed"][loose],
             0.05 + 0.15 * c["decay"][loose]),
            (b["pos"], b["r"], 0.26 * b["dens"] * b["vis"], 0.30 * b["vis"], b["seed"], np.full(len(b["r"]), 0.28)),
        ):
            if not len(pos):
                continue
            seen = cv2.remap(hide, ((pos[:, 0] - v.B.x0) / px).astype(np.float32),
                             ((pos[:, 1] - v.B.y0) / px).astype(np.float32), cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)[:, 0]
            amp, ab = amp * seen, ab * seen
            dz = (pos[:, 2] - z0).astype(np.float32)
            wide = 0.45 * v.tan * np.abs(dz)
            for img, g, k, share in v.split(fine, coarse, wide):
                optics.splat_refractile(
                    img, g.x0, g.y0, g.px, pos[k, 0], pos[k, 1], dz[k], r[k].astype(np.float32),
                    (amp[k] * share).astype(np.float32), (ab[k] * share).astype(np.float32), seed[k], rough[k].astype(np.float32), self._sections.tex_vol, c["t"], v.tan,
                    max(v.sxy, 0.5 * g.px))
        out = v.compose(fine, coarse, None)
        return np.exp(np.minimum(out, 0.30, out=out), out=out)

    # ── Volumetric view ──────────────────────────────────────────────────

    def _render_volume(self, mode: int) -> np.ndarray:
        """The whole spheroid at once, as a light-sheet stack shown by a volume renderer.

        Planes are composited from the far to the near side; living tissue veils what lies
        behind it, so the dead core glows through the translucent shell.
        """
        c, v = self._specimen(), self._view()
        px = max(v.A.px, 0.9)
        g = _Grid(v.A.x0, v.A.y0, px, int(v.A.w * v.A.px / px), int(v.A.h * v.A.px / px))
        out = g.zeros()
        dz = 4.0
        reach = float(np.abs(c["pos"][:, 2]).max()) + dz
        zs = np.arange(reach, -reach - dz, -dz)
        zmid, half = 0.5 * (zs[0] + zs[-1]), 0.5 * (zs[0] - zs[-1]) + 1e-3
        dead = np.flatnonzero(c["pi"] > 0.01)
        npos = c["pos"][dead] + c["noff"][dead]
        loose = np.flatnonzero((c["loose"] > 0.01) & (c["cal"] > 1.0))
        below = None
        for z in zs:
            p = self._sections.cut(c, g, z, 0.45 * px, 1.4, margin=2.0)
            shading = 0.72 + 0.28 * (zmid - z) / half              # depth cue: the near side is brighter
            if p is not None:
                cal = p.paste(self._sections.shade(c, p, True))
                solid = np.clip(p.paste((p.f1 < 2.2).astype(np.float32)), 0.0, 1.0)
                if mode == 1:
                    # Relief: light falls from the upper left on the living surface
                    lit = 1.0
                    if below is not None:
                        gx = cv2.Sobel(below, cv2.CV_32F, 1, 0, scale=0.125)
                        gy = cv2.Sobel(below, cv2.CV_32F, 0, 1, scale=0.125)
                        lit = np.clip(1.0 + 1.1 * blur(gx + gy, 1.0), 0.55, 1.6)
                    veil = np.exp(-0.17 * dz * blur(np.minimum(cal / 90.0, 1.3), 0.6))
                    out = out * veil + 1.05 * shading * lit * (1.0 - veil) * cal
                    below = solid
                else:
                    out *= np.exp(-0.0085 * dz * solid)
            if mode == 1:
                k = loose[np.abs(c["pos"][loose, 2] - z) <= 0.5 * dz]
                if len(k):
                    optics.splat_bodies(out, g.x0, g.y0, g.px, c["pos"][k, 0], c["pos"][k, 1], c["rad"][k] * 1.12,
                                        (0.75 * shading * c["cal"] * c["loose"])[k].astype(np.float32),
                                        np.full(len(k), 0.7 * px, np.float32), c["seed"][k],
                                        np.full(len(k), 0.07, np.float32), self._sections.tex_vol, c["t"])
            if mode == 2:
                k = np.flatnonzero(np.abs(npos[:, 2] - z) <= 0.5 * dz)
                if len(k):
                    i = dead[k]
                    optics.splat_nuclei(out, g.x0, g.y0, g.px, npos[k, 0], npos[k, 1], (150.0 * shading * c["pi"][i]).astype(np.float32),
                                        np.full(len(k), 0.55 * px + 0.25, np.float32), c["pin"][i], c["frag"][i], c["fsize"][i],
                                        c["spread"][i], c["seed"][i], self._sections.tex_vol, c["t"], 3.0)
        if mode == 2:
            out += 0.35 * blur(out, 5.0 / px)
        return cv2.resize(out, (v.w, v.h), interpolation=cv2.INTER_CUBIC).clip(0.0, None)

    def render_3d_view(self, mode: int = 0, yaw: float | None = None, pitch: float | None = None,
                       roll: float | None = None, degrees: bool = False, exposure: float = 50.0,
                       intensity: float = 1.0, apply_optics: bool = True) -> np.ndarray:
        """Volume view of one channel from any side, without disturbing the state of the microscope."""
        saved = self._rot_yaw, self._rot_pitch, self._rot_roll, self._volumetric_3d, self.mode
        unit = math.pi / 180.0 if degrees else 1.0
        try:
            self._volumetric_3d, self.mode = True, int(mode)
            self.set_rotation(*(old if new is None else new * unit for new, old in zip((yaw, pitch, roll), saved)))
            view = self._render_viewport(self.mode)
            if apply_optics:
                return self._apply_optics_and_exposure(view, exposure, intensity)
            return np.clip(view * (exposure / 50.0 * intensity), 0.0, 255.0).astype(np.uint8)
        finally:
            self._rot_yaw, self._rot_pitch, self._rot_roll, self._volumetric_3d, self.mode = saved

    def render_3d_live_dead(self, yaw: float | None = None, pitch: float | None = None, roll: float | None = None,
                            degrees: bool = False, exposure: float = 52.0, intensity: float = 1.0,
                            apply_optics: bool = True) -> np.ndarray:
        """RGB volume view: living cells (calcein) green, dead nuclei (propidium iodide) red."""
        cal, pi = (self.render_3d_view(m, yaw, pitch, roll, degrees, exposure, intensity, apply_optics)
                   .astype(np.float32) / 255.0 for m in (1, 2))
        rgb = cal[..., None] * np.float32([26, 232, 58]) + pi[..., None] * np.float32([250, 30, 24])
        # soft shoulder instead of flat clipped patches
        rgb = np.minimum(rgb, 218.0) + 37.0 * np.tanh(np.maximum(rgb - 218.0, 0.0) / 37.0)
        return np.clip(rgb, 0, 255).astype(np.uint8)

    # ── Dispatch ─────────────────────────────────────────────────────────

    def _render_viewport(self, mode: int) -> np.ndarray:
        """Noise-free image of one channel at camera resolution (float32)."""
        extra = self._extra_channels.get(mode)
        if extra is not None:
            img = extra.get("image")
            if img is None and callable(extra.get("render_fn")):
                img = extra["render_fn"]()
            if img is not None:
                return self._crop_fov(img).astype(np.float32)
        if self._volumetric_3d and mode in (1, 2):
            return self._render_volume(mode) + 4.0
        c, view, z0 = self._specimen(), self._view(), float(self.focal_plane - self.tissue_z)
        if mode == 1:
            return self._calcein(c, view, z0) + 4.5            # dye in the medium
        if mode == 2:
            return self._propidium(c, view, z0) + 2.5
        return view.lamp * self._brightfield(c, view, z0)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        """Full-world image for generic tools (BGR)."""
        saved = self.camera_offset.copy(), self.current_objectiv, self.viewport_width, self.viewport_height
        try:
            self.viewport_width, self.viewport_height = self.width, self.height
            self.camera_offset = np.zeros(2)
            self.current_objectiv = 10
            fov = self._FOV_MAP
            self._FOV_MAP = {**fov, 10: self.width}
            gray = self._render_viewport(mode)
        finally:
            self.camera_offset, self.current_objectiv, self.viewport_width, self.viewport_height = saved
            del self._FOV_MAP
        u8 = np.clip(gray, 0.0, 255.0).astype(np.uint8)
        if self.internal_scale > 1:
            u8 = cv2.resize(u8, (self._iw, self._ih), interpolation=cv2.INTER_LINEAR)
        return cv2.cvtColor(u8, cv2.COLOR_GRAY2BGR)

    # ── Camera ───────────────────────────────────────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        return img                                    # the focal stack already contains defocus

    def _sample_noise(self, h: int, w: int) -> np.ndarray:
        ph, pw = self._noise_pool.shape
        if h <= ph and w <= pw:
            oy, ox = (int(self._noise_rng.integers(0, n + 1)) for n in (ph - h, pw - w))
            return self._noise_pool[oy:oy + h, ox:ox + w]
        return self._noise_rng.standard_normal((h, w)).astype(np.float32)

    def _illumination(self, h: int, w: int, mode: int) -> np.ndarray:
        """Uneven field and dust in the light path.  Fixed to the camera, not to the sample."""
        key = (h, w, min(mode, 1), self.current_objectiv)
        if key not in self._optics_dirt:
            rng = np.random.default_rng(self._seed + 31 * min(mode, 1) + self.current_objectiv)
            y, x = np.mgrid[:h, :w].astype(np.float32)
            u, v = x / w * 2 - 1, y / h * 2 - 1
            if mode == 0:
                f = 1.0 - 0.075 * ((u - 0.18) ** 2 + (v + 0.12) ** 2) + 0.022 * u - 0.016 * v
                f += 0.006 * optics.blur(rng.standard_normal((h, w)).astype(np.float32), 60.0) * 60.0
                for _ in range(5):                    # dust far from the image plane: faint rings
                    cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(9, 26) * w / 512
                    d = np.hypot(x - cx, y - cy)
                    f -= rng.uniform(0.008, 0.022) * (np.exp(-((d - r) / (0.22 * r)) ** 2) - 0.5 * np.exp(-((d - 0.55 * r) / (0.3 * r)) ** 2))
            else:
                f = 1.0 - 0.13 * ((u + 0.10) ** 2 + (v - 0.08) ** 2) + 0.03 * u
            if len(self._optics_dirt) > 12:
                self._optics_dirt.clear()
            self._optics_dirt[key] = f.astype(np.float32)
        return self._optics_dirt[key]

    def _apply_optics_and_exposure(self, viewport: np.ndarray, exposure: float, intensity: float) -> np.ndarray:
        """Illumination field, exposure, bleaching, camera offset, shot and read noise."""
        h, w = viewport.shape[:2]
        scale = max(0.0, (float(exposure) / 50.0) * float(intensity))
        noise = self._sample_noise(h, w)
        if scale <= 1e-6:
            return np.clip(2.0 + noise * 1.35, 0.0, 255.0).astype(np.uint8)
        pipe = self._pipeline.get(self.mode)
        if pipe is not None and self.mode > 0 and pipe.photobleach_rate > 0:
            pipe._total_exposure += float(exposure)
            scale *= math.exp(-pipe.photobleach_rate * pipe._total_exposure * 0.02)
        f = viewport * (self._illumination(h, w, self.mode) * np.float32(scale))
        if self.mode > 0:
            idx, amp = hot_pixels((h, w), fraction=1.0e-4, seed=self._seed + 20260924 + h, intensity=(6.0, 20.0))
            f.reshape(-1)[idx] += amp * np.float32(exposure / 50.0)
            f += np.float32(4.0)
            sigma = np.float32(1.5) + np.float32(0.30) * np.sqrt(np.maximum(f, 0.0))
        else:
            sigma = np.float32(1.0) + np.float32(0.13) * np.sqrt(np.maximum(f, 0.0))
        f += noise * sigma
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def snap_frame(self, mask=None, exposure: float = 50.0, intensity: float = 1.0, **kwargs) -> np.ndarray:
        """Capture a monochrome (H, W) uint8 camera frame."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure
        modular = self._try_modular_snap(exposure, intensity)
        if modular is not None:
            return modular
        img = self._render_viewport(self.mode)
        img = self._apply_off_axis_lateral_shift(img)
        img = self._apply_lightsheet_envelope(img)
        img = self._apply_sim_pattern(img)
        img = self._apply_optics_and_exposure(img, exposure, intensity)
        return self._finalize_output(img)

    # ── Modular rig hooks ────────────────────────────────────────────────

    def _render_transmitted_fields(self) -> OpticalPathField:
        """Optical path, absorption and scatter for condenser modalities of a modular rig."""
        c, v, z0 = self._specimen(), self._view(), float(self.focal_plane - self.tissue_z)
        _, layers, phase, dark = self._bright_layers(c, v, z0)
        maps = self._light_path(c, v, z0)
        # Many cell layers scramble the wavefront: single outlines are lost a few cells deep
        fade = np.exp(-maps["path"] * (1.0 / 26.0))
        fine, coarse = v.A.zeros(), v.B.zeros()
        k = np.flatnonzero(c["loose"] > 0.01)
        b = c["bits"]
        for pos, r, amp, seed in ((c["pos"][k], c["rad"][k] * 1.12, 0.55 * c["loose"][k], c["seed"][k]),
                                  (b["pos"], b["r"], 0.30 * b["vis"], b["seed"])):
            self._splat_loose(fine, coarse, v, z0, pos, r, amp, seed, c["t"], 0.16)
        loose = v.compose(fine, coarse, None)
        body, tau = blur(maps["height"], 1.0) * (0.45 / max(self.radius, 1.0)), blur(maps["tau"], 1.0)
        dark = v.compose(dark, v.B.zeros(), fade)
        return OpticalPathField(
            opd=v.compose(0.55 * phase * v.to_fine(fade), body + 1.2 * layers, None) + loose,
            absorb=np.maximum(v.compose(v.A.zeros(), tau, None) + dark + 0.12 * loose, 0.0),
            scatter=np.maximum(v.compose(v.A.zeros(), 0.35 * tau, None) + 0.9 * dark + 0.45 * loose, 0.0),
            scale=float(v.s),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        return self._render_viewport(mode_id).astype(np.float32, copy=False)

    def _spectral_state_key(self) -> tuple:
        return (self._geom_version, round(float(self.focal_plane - self.tissue_z), 4),
                tuple(np.round(self.camera_offset, 3)), int(self.current_objectiv), self._volumetric_3d,
                tuple(np.round(self._rotation_matrix().ravel(), 6)))

    def _effective_modular_defocus_um(self) -> float:
        return 0.0                                    # the focal stack already contains defocus

    # ── Dynamics ─────────────────────────────────────────────────────────

    def enable_growth(self, growth_rate: float = 1.5, rim_thickness: float | None = None):
        """Speed up proliferation.

        ``growth_rate`` multiplies the division rate of the untreated culture (1 = as on opening);
        ``rim_thickness`` sets how deep (um) cells still divide.  Growth levels off when the
        culture reaches its carrying capacity.
        """
        self._growth_enabled = True
        self.tissue.growth_rate = float(np.clip(growth_rate, 0.0, 6.0))
        self.tissue.carrying = self._max_cells
        if rim_thickness is not None:
            self.tissue.prolif_depth = float(rim_thickness)

    def _sync_perfusion_device(self):
        """An optional perfusion device switches drugs by label."""
        perf = self.state_devices.get("Perfusion") if hasattr(self, "state_devices") else None
        if not perf:
            return
        label = (perf.get("label") or perf.get("Label") or "").strip().lower()
        if not label or label == self._last_perfusion_label:
            return
        self._last_perfusion_label = label
        if label in self._drug_profiles:
            self.apply_drug(label)
        elif label in ("drug", "drug_b"):
            self.apply_drug("staurosporine" if label == "drug" else "cisplatin")
        elif label in ("pbs", "control", "media", "medium", "none", "off", "wash", "washout"):
            self.remove_drug()

    def step(self, dt: float = 1.0):
        """Advance the culture by ``dt`` simulated seconds."""
        dt = float(dt)
        self._sync_perfusion_device()
        self._accumulate_z_drift(dt)
        if dt <= 0.0:
            return
        self._update_drug_effect(dt)
        treatment = None
        if self._drug_effect > 0.0 and self._drug_name is not None:
            p = self._drug_profiles[self._drug_name]
            self._drug_age += dt
            treatment = dict(conc=self._drug_effect, depth=p["penetration_depth"], age=self._drug_age,
                             kill=p["kill"], kill_quiet=p["kill_quiet"], inhibit=p["growth_inhibit"])
        temp = self._get_temperature()
        self.tissue.step(dt, self._temp_q10_factor(), treatment, heat=max(0.0, temp - 42.0))
        self._time += dt
        self._geom_version += 1

    def fast_forward(self, lag: float) -> None:
        """Catch up after a long pause (well plates) without freezing the microscope."""
        lag = float(lag)
        fine = min(lag, 90.0)
        n = max(1, int(math.ceil(fine / 0.5)))
        for _ in range(n):
            self.step(fine / n)
        self._time += lag - fine

    # ── Drugs ────────────────────────────────────────────────────────────

    def apply_drug(self, name: str):
        """Add a drug to the medium: 'cisplatin', 'doxorubicin' or 'staurosporine'."""
        name = name.lower()
        if name not in self._drug_profiles:
            raise ValueError(f"Unknown drug: {name}. Available: {list(self._drug_profiles)}")
        self._drug_active = True
        self._drug_name = name
        self._drug_effect = 0.0
        self._drug_age = 0.0
        self._drug_washing_out = False

    def remove_drug(self):
        """Wash the drug out; the effect fades gradually."""
        if self._drug_active:
            self._drug_active = False
            self._drug_washing_out = True

    def _update_drug_effect(self, dt: float) -> None:
        if not (self._drug_active or self._drug_washing_out):
            return
        p = self._drug_profiles.get(self._drug_name, {})
        if self._drug_washing_out:
            self._drug_effect = max(0.0, self._drug_effect - p.get("washout_rate", 0.05) * dt)
            if self._drug_effect <= 0.0:
                self._drug_washing_out = False
                self._drug_name = None
        else:
            self._drug_effect = min(1.0, self._drug_effect + p.get("onset_rate", 0.1) * dt)

    # ── Extra channels and reset ─────────────────────────────────────────

    def add_channel(self, mode_id, name, led, filt, render_fn):
        """Register an extra fluorescence channel."""
        self._extra_channels[mode_id] = {"name": name, "led": led, "filter": filt, "render_fn": render_fn, "image": None}

    def reset_sample(self, seed_override: int | None = None) -> None:
        """Fresh specimen; stage, focus, objective and devices stay as they are."""
        self.reset(seed_override)

    def reset(self, seed: int | None = None):
        """Reset the culture (optionally with a new seed)."""
        super().reset(seed)
        if seed is not None:
            self._seed = int(seed)
            self._init_params["seed"] = int(seed)
        self._snap_count = 0
        self._rot_yaw = self._rot_pitch = self._rot_roll = 0.0
        self._volumetric_3d = False
        self._grow_specimen()

    # ── Ground truth ─────────────────────────────────────────────────────

    def _slice_counts(self, z: float) -> tuple[int, int]:
        t = self.tissue
        att = t.det < 0.0
        zv = rotate(t.pos, self._rotation_matrix())[:, 2]
        near = att & (np.abs(zv - z) <= self._dof / 2.0)
        return int(near.sum()), int((near & (t.dead < 0.0)).sum())

    def get_ground_truth(self) -> dict:
        """Measurements for quantitative evaluation (lengths in um)."""
        t = self.tissue
        z = float(self.focal_plane - self.tissue_z)
        R, Rn = self.radius, self._necrotic_r
        att = t.det < 0.0
        alive = att & (t.dead < 0.0)
        cycling = alive & (t.depth < t.prolif_depth)
        n, n_dead = int(att.sum()), int((att & (t.dead >= 0.0)).sum())
        n_vis, n_live = self._slice_counts(z)
        gt = {
            "spheroid_radius": round(R, 1),
            "spheroid_diameter": round(2 * R, 1),
            "necrotic_core_radius": round(Rn, 1),
            "necrotic_core_diameter": round(2 * Rn, 1),
            "quiescent_outer_radius": round(self._quiescent_r, 1),
            "n_cells_total": n,
            "n_necrotic": n_dead,
            "n_quiescent": int((alive & ~cycling).sum()),
            "n_proliferating": int(cycling.sum()),
            "n_mitotic": int((alive & ((t.mit >= 0.0) | (t.ts < T_SEP))).sum()),
            "n_shed": t.n_free(),
            "overall_viability": round(1.0 - n_dead / max(1, n), 3),
            "current_z": round(z, 1),
            "slice_radius": round(math.sqrt(max(0.0, R * R - z * z)), 1),
            "necrotic_slice_radius": round(math.sqrt(max(0.0, Rn * Rn - z * z)), 1),
            "n_visible": n_vis,
            "n_visible_live": n_live,
            "n_visible_dead": n_vis - n_live,
            "slice_viability": round(n_live / max(1, n_vis), 3),
            "rot_yaw_rad": round(float(self._rot_yaw), 4),
            "rot_pitch_rad": round(float(self._rot_pitch), 4),
            "volumetric_3d": bool(self._volumetric_3d),
            "time": round(self._time, 1),
            "initial_radius": round(self._initial_radius, 1),
        }
        if self._growth_enabled:
            gt["growth_rate"] = round(t.growth_rate, 2)
        if self._drug_active or self._drug_washing_out:
            gt["drug"] = {
                "name": self._drug_name,
                "effect": round(self._drug_effect, 3),
                "active": self._drug_active,
                "washing_out": self._drug_washing_out,
                "total_killed": int(t.killed_by_drug),
                "penetration_depth": round(self._drug_profiles[self._drug_name]["penetration_depth"], 1),
            }
        return gt

    def get_section_labels(self, living_only: bool = False) -> np.ndarray:
        """True outlines of the cells in the current optical section, as an int32 label image.

        Same field of view and pixel size as the camera image, 0 = background.  A cell keeps its
        label for life, so the labels can also score tracking; daughters get new ones.
        """
        c, v, z0 = self._specimen(), self._view(), float(self.focal_plane - self.tissue_z)
        labels = np.zeros(v.A.shape, np.int32)
        p = self._sections.cut(c, v.A, z0, v.sxy, 0.3, margin=3.0)
        if p is not None:
            inside = (p.i1 >= 0) & (p.f1 < c["reach"][p.i1])
            if living_only:
                inside &= ~c["dead"][p.i1]
            labels[p.slice] = np.where(inside, self.tissue.uid[p.i1], 0)
        return cv2.resize(labels, (v.w, v.h), interpolation=cv2.INTER_NEAREST)

    def get_z_profile(self, n_slices: int = 20) -> list[dict]:
        """Viability per optical section from the bottom to the top of the spheroid."""
        out = []
        for z in np.linspace(-self.radius, self.radius, n_slices):
            n, live = self._slice_counts(float(z))
            out.append({"z": round(float(z), 1), "n_visible": n, "viability": round(live / max(1, n), 3)})
        return out
