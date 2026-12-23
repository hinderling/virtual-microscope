"""OrganoidSim: living intestinal organoids in a drop of Matrigel.

The epithelium itself (cells, crypts, lumen, turnover) lives in :mod:`.tissue`; the optics that
turn it into an image of one focal plane live in :mod:`.render`.  This class connects both to
the microscope: view, channels, camera, drugs, temperature and ground truth.

What can be watched at the default speed:

* mitoses in the crypts (the nucleus rises to the lumen side, the cell rounds up, divides, and
  both daughters stretch back into the sheet), about one new one every few seconds;
* villus cells that are squeezed out into the lumen, round up, fall to pieces and add to the
  dark content that gives old organoids their black centre;
* crypts that bulge, elongate and bend, while the cyst between them shrinks;
* slow inflation of the lumen and sudden partial collapse.

Perfusion ``Drug`` is forskolin (CFTR opens, the lumen swells, the wall is stretched thin; after
wash-out it folds back and new crypts appear), ``Drug_B`` is an inflammatory cytokine (villus
cells die and are shed), ``Fix`` stops all life.

Channels: 0 brightfield, 1 DAPI, 2 E-cadherin.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from virtual_microscope.base import SimBase
from virtual_microscope.pipeline.image_utils import fast_blur
from virtual_microscope.pipeline.optical_pipeline import OpticalPipeline
from virtual_microscope.pipeline.spectral import SampleFluorophore
from virtual_microscope.pipeline.transmitted_optics import OpticalPathField

from . import render as rd
from . import tissue as ts
from .tissue import Organoids, across, chromatin_level, nucleus_axes, smooth01

# objective -> (axial half width of the optical section, blur per um of defocus in transmitted light,
# width of the smallest visible spot), um
OPTICS = {10: (2.6, 0.13, 0.42), 20: (1.7, 0.17, 0.26), 40: (0.95, 0.25, 0.17), 100: (0.65, 0.36, 0.11)}
GEL_PERIOD = 1500.0            # the gel around the organoids repeats after this distance (um)


class OrganoidSim(SimBase):
    """Budding intestinal organoid with its neighbours, in three dimensions."""

    continuous = True
    _default_temperature = 20.0

    def __init__(self, outer_radius=120, wall_thickness=20, n_cells=400,
                 n_buds=0, world_size=512, seed=42,
                 viewport_width=512, viewport_height=512,
                 internal_scale: int = 1,
                 lumen_opacity: float = 0.6):
        super().__init__(
            width=world_size, height=world_size,
            viewport_width=viewport_width, viewport_height=viewport_height,
            seed=seed, internal_scale=internal_scale, fixed_dt=1.0,
            auto_step=False, snaps_per_step=1,
            mode_map={
                ("SCFP2(434/474)", "UV"): 1,
                ("TagGFP2(483/506)", "BLUE"): 2,
            },
        )
        self._init_params = dict(
            outer_radius=outer_radius, wall_thickness=wall_thickness, n_cells=n_cells, n_buds=n_buds,
            world_size=world_size, seed=seed, viewport_width=viewport_width, viewport_height=viewport_height,
            internal_scale=internal_scale, lumen_opacity=lumen_opacity,
        )
        self._seed = int(seed)
        self.n_buds = int(n_buds)
        self.lumen_opacity = float(np.clip(lumen_opacity, 0.0, 1.0))

        rng = np.random.default_rng([self._seed, 77])
        self.tissue = Organoids(self._seed, float(outer_radius), float(wall_thickness), int(n_cells), self.n_buds,
                                (0.5 * world_size, 0.5 * world_size, 0.0), lumen_fill=self.lumen_opacity)

        # drug, heat and fixation act with a delay
        self._swell_rate, self._swell_max, self._shrink_rate = 1.6, 34.0, 0.5
        self._swell_enabled = True
        self._lumen_delta = 0.0
        self._folds_due = 0                    # crypts that will fold out of a collapsing wall
        self._drug_active = False
        self._cytokine = 0.0
        self._alive = 1.0
        self._warmth = None
        self._sag = 0.0
        self._version = 0                      # counts changes of the sample, for the render caches

        self._make_gel(rng)
        self._make_optics()

    # ── construction ──────────────────────────────────────────────────────

    def _make_gel(self, rng) -> None:
        """What else lies in the gel: single and dead cells, clumps, debris, at all heights."""
        n1, n2, n3 = 260, 120, 1500
        p = [rng.uniform(0, GEL_PERIOD, (n1, 2))]                       # single cells left from splitting
        r = [rng.uniform(3.2, 5.4, n1)]
        solid = [rng.uniform(0.25, 0.8, n1)]
        dna = [np.where(rng.random(n1) < 0.45, rng.uniform(0.3, 0.9, n1), 0.0)]
        z = [rng.uniform(-90, 90, n1)]
        for _ in range(n2):                                              # clumps of two to seven dead cells
            m = int(rng.integers(2, 8))
            c = rng.uniform(0, GEL_PERIOD, 2)
            p.append(c + rng.normal(0, 1.8 + 1.2 * math.sqrt(m), (m, 2)))
            r.append(rng.uniform(2.2, 4.8, m))
            solid.append(rng.uniform(0.4, 0.9, m))
            dna.append(np.where(rng.random(m) < 0.35, rng.uniform(0.2, 0.8, m), 0.0))
            z.append(np.full(m, rng.uniform(-80, 80)) + rng.normal(0, 3, m))
        p.append(rng.uniform(0, GEL_PERIOD, (n3, 2)))                   # specks
        r.append(0.35 + rng.gamma(2.0, 0.28, n3))
        solid.append(rng.uniform(0.4, 1.0, n3))
        dna.append(np.zeros(n3))
        z.append(rng.uniform(-100, 100, n3))
        n = sum(len(v) for v in r)
        self._gel = {
            "pos": np.concatenate([np.concatenate(p), np.concatenate(z)[:, None]], 1), "rad": np.concatenate(r),
            "solid": np.concatenate(solid), "dna": np.concatenate(dna), "rnd": rng.random((n, 8)),
            "spin": rng.uniform(0, 2 * np.pi, n),
        }
        # keep the space of the organoids free of debris: they grew there and pushed it aside
        t = self.tissue
        keep = np.ones(n, bool)
        for k in range(t.ncr):
            for s in range(ts.N_NODE):
                d = np.sqrt(((self._gel["pos"] - t.node[k, s]) ** 2).sum(1))
                keep &= d > t.nrad[k, s] + t.wall + 10
        for o in range(t.n_org):
            d = np.sqrt(((self._gel["pos"] - t.cen[o]) ** 2).sum(1))
            keep &= d > t.rad[o] * 1.22 + t.wall
        self._gel = {k: v[keep] for k, v in self._gel.items()}

    def _make_optics(self) -> None:
        rng = np.random.default_rng([self._seed, 78])
        self._cyto = rd.cytoplasm_tile(rng), rd.cytoplasm_tile(rng)
        self._chromatin = rd.chromatin_volume(rng)
        self._vesicles = rd.vesicle_tile(np.random.default_rng([self._seed, 79]))
        self._grain = cv2.GaussianBlur(np.tile(rng.normal(0, 1, (256, 256)).astype(np.float32), (3, 3)),
                                       (0, 0), 2.2)[256:512, 256:512]
        self._grain = np.tile(self._grain / self._grain.std(), (4, 4))       # periodic, no wrapping needed
        h, w = self.viewport_height, self.viewport_width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u, v = xx / w - 0.5, yy / h - 0.5
        a = rng.uniform(0, 2 * np.pi)
        tilt = math.cos(a) * u + math.sin(a) * v
        lamp = 1.0 + 0.055 * tilt - 0.17 * ((u - 0.05) ** 2 + (v + 0.04) ** 2)
        for _ in range(7):                                 # dust near the camera: faint, soft rings
            x, y = rng.uniform(0, w), rng.uniform(0, h)
            r0, soft = rng.uniform(4, 13), rng.uniform(1.6, 3.5)
            q = np.hypot(xx - x, yy - y)
            lamp -= rng.uniform(0.010, 0.030) * np.exp(-0.5 * ((q - r0) / soft) ** 2)
            lamp += 0.008 * np.exp(-0.5 * (q / (0.7 * r0)) ** 2)
        self._lamp = lamp.astype(np.float32)
        self._epi = (1.0 - 0.36 * ((u + 0.03) ** 2 + (v - 0.05) ** 2)).astype(np.float32)

        chromatic = {"objective_type": "fluorite", "reference_wavelength": 550, "magnification": 40}
        self._pipeline = {                                 # holds the photobleaching state per channel
            0: OpticalPipeline(psf_sigma=0.45, rng_seed=self._seed + 600),
            1: OpticalPipeline(psf_sigma=0.72, chromatic=dict(chromatic), rng_seed=self._seed + 601),
            2: OpticalPipeline(psf_sigma=0.62, chromatic=dict(chromatic), rng_seed=self._seed + 602),
        }
        self._cam_rng = np.random.default_rng(self._seed + 1600)
        self._default_transmitted_modality = "brightfield"
        self._transmitted_bg_level = 152.0
        self._sample_fluorophores = [
            SampleFluorophore("dapi", 1, "DAPI", relative_brightness=1.65),
            SampleFluorophore("ecad", 2, "TagGFP2"),
        ]
        self._cache: dict = {}

    # ── view ──────────────────────────────────────────────────────────────

    def _view(self) -> tuple[float, float, float, int, int, float, float]:
        """Corner of the field, pixels per um of the calculation, its size, focus, camera scale."""
        b = self._viewport_bounds(clamp=False)
        out_h, out_w = int(self.viewport_height), int(self.viewport_width)
        full = out_w / (b.x1 - b.x0)
        ppu = min(full, 4.0)                               # 1/4 um resolves everything there is
        return (b.x0, b.y0, ppu, int(round(out_h * ppu / full)), int(round(out_w * ppu / full)),
                float(self.focal_plane - self.tissue_z) + self._sag, full)

    def _optics(self) -> tuple[float, float, float]:
        return OPTICS.get(int(self.current_objectiv), OPTICS[20])

    def _cached(self, name: str, make, view=None):
        """Keeps the last result of ``make`` for as long as sample and view stay the same."""
        key = (self._version, view)
        hit = self._cache.get(name)
        if hit is None or hit[0] != key:
            hit = key, make()
            self._cache[name] = hit
        return hit[1]

    def _to_camera(self, img: np.ndarray) -> np.ndarray:
        size = (int(self.viewport_width), int(self.viewport_height))
        return img if img.shape == size[::-1] else cv2.resize(img, size, interpolation=cv2.INTER_CUBIC)

    # ── the sample as the optics see it ───────────────────────────────────

    def _scene(self) -> dict:
        return self._cached("scene", self._build_scene)

    def _build_scene(self) -> dict:
        t = self.tissue
        n = t.n
        f = {k: v[:n] for k, v in t.f.items()}
        i = {k: v[:n] for k, v in t.i.items()}
        mit = f["mit"]
        busy = mit >= 0
        up = smooth01((mit + 0.5) / 5.0) * (1.0 - smooth01((mit - ts.T_CUT + 1.0) / (ts.T_END - ts.T_CUT)))
        ball = np.where(busy, up, 0.0)
        pair = np.full(n, -1, np.int64)
        sis = np.nonzero(i["sis"] >= 0)[0]
        where = {int(u): int(j) for u, j in zip(i["uid"][sis], sis)}
        for j in sis:
            pair[j] = where.get(int(i["sis"][j]), -1)
        cut = np.where(busy, smooth01((mit - ts.T_ANA) / (ts.T_CUT - ts.T_ANA)), 1.0)
        # sisters start as one cell: together they weigh as much as their mother
        weight = f["mass"] * np.where(pair >= 0, 0.5 + 0.5 * cut, 1.0)
        nrm = f["nrm"]
        t1, t2 = across(nrm)
        s = dict(f, n=n, ball=ball, pair=pair, cut=cut, weight=weight, t1=t1, t2=t2,
                 nuc=nucleus_axes(f["h"], f["c"], f["d"], f["rnd"]), uid=i["uid"], sis=i["sis"], tag=i["tag"],
                 org=i["org"])
        s["geo"] = rd.pack_cells(s)
        s["chromatin"] = self._chromatin_bodies(s)
        return s

    def _chromatin_bodies(self, s: dict) -> dict:
        """Nuclei, chromosomes of dividing cells and the fragments of dead ones."""
        t = self.tissue
        live = np.nonzero(s["die"] < 0)[0]
        mit = s["mit"][live]
        nrm = s["nrm"][live]
        rnd = s["rnd"][live]
        m = len(live)
        # interphase -> metaphase plate -> two plates -> two small round nuclei -> interphase
        busy = mit >= 0
        plate = np.where(busy, smooth01((mit - 1.5) / (ts.T_PLATE - 1.5))
                         * (1.0 - smooth01((mit - ts.T_CUT + 4.0) / (ts.T_END - ts.T_CUT + 4.0))), 0.0)
        split = np.where(busy & (mit >= ts.T_ANA), smooth01((mit - ts.T_ANA) / 6.0), 0.0)
        # both halves start as the one plate they were, and get their own shape while they part
        half = np.where(busy & (mit >= ts.T_ANA), smooth01((mit - ts.T_ANA) / 2.2), 0.0)
        light = np.where(busy & (mit >= ts.T_ANA), 0.58 + 0.42 * half, 1.0)
        ax = s["nuc"][live]
        thin = 1.35 - 0.65 * half + 0.35 * split
        goal = np.stack([np.full(m, 3.7) - 0.7 * split, thin, np.full(m, 3.6) - 0.8 * split], 1)
        ax = ax + plate[:, None] * (goal - ax)
        spin = s["axm"][live] - nrm * (s["axm"][live] * nrm).sum(1, keepdims=True)
        w = plate[:, None]
        # the spindle axis was chosen on the side of t1; the younger sister looks the other way
        side = np.where(s["uid"][live] > s["sis"][live], np.where(s["sis"][live] >= 0, -1.0, 1.0), 1.0)[:, None]
        e1 = (1 - w) * s["t1"][live] + w * side * spin
        e1 -= nrm * (e1 * nrm).sum(1, keepdims=True)
        e1 /= np.sqrt((e1 * e1).sum(1, keepdims=True)) + 1e-9
        fr = np.stack([nrm, e1, np.cross(nrm, e1)], 1)
        cen = s["pos"][live] + nrm * s["sn"][live, None] + s["axm"][live] * (0.6 * half * plate + 1.6 * split * plate)[:, None]
        cond = np.where(busy, smooth01(mit / 4.0) * (1.0 - smooth01((mit - ts.T_CUT + 3.0) / (ts.T_END - ts.T_CUT))), 0.0)
        amp = chromatin_level(s["clk"][live], s["pan"][live], rnd)
        amp = (amp * (1 - cond) + 1.75 * cond) * light
        wob = s["wob"][live]

        # dead cells: the nucleus shrinks, gets bright and smooth, and falls apart
        k = t.nb_
        q = {key: v[:k] for key, v in t.b.items()}
        dead = np.nonzero(q["dna"] > 0.02)[0]
        parts = []
        if len(dead):
            age = q["age"][dead]
            burst = smooth01((age - 25.0) / 60.0)[:, None]
            fade = np.clip(q["mass"][dead], 0, 1) * q["dna"][dead] * np.exp(-age / 260.0)
            shrink = smooth01(age / 14.0)
            nd = q["nrm"][dead]
            d1, d2 = across(nd)
            frd = np.stack([nd, d1, d2], 1)
            for part in range(3):
                g = 2 * np.pi * (part / 3.0 + q["rnd"][dead, 6]) + q["spin"][dead]
                away = (np.cos(g)[:, None] * d1 + np.sin(g)[:, None] * d2 + (q["rnd"][dead, 2 + part, None] - 0.5) * nd)
                size = 1.0 - burst * (0.30 + 0.25 * q["rnd"][dead, 3 + part, None])
                # the pieces start as one nucleus: only the first carries the light until they part
                share = 1.0 if part == 0 else burst[:, 0]
                parts.append((q["pos"][dead] + away * burst * 0.52 * q["rad"][dead, None], frd,
                              np.maximum(q["nuc"][dead] * size, 0.35), (q["amp"][dead] * (1 - shrink) + 2.6 * shrink) * fade * share,
                              shrink, q["tex"][dead]))
        n2 = sum(len(p[0]) for p in parts)
        out = {
            "cen": np.concatenate([cen] + [p[0] for p in parts]),
            "fr": np.concatenate([fr] + [p[1] for p in parts]),
            "ax": np.concatenate([ax] + [p[2] for p in parts]),
            "amp": np.concatenate([amp] + [p[3] for p in parts]),
            "cond": np.concatenate([cond] + [p[4] for p in parts]),
            "rnd": np.concatenate([rnd] + [p[5] for p in parts]),
            "wob": np.concatenate([wob, np.zeros((n2, 6))]),
        }
        out["m"] = len(out["cen"])
        return out

    def _gel_bodies(self, x0, y0, wide) -> dict:
        """The debris of the gel around the field of view (the gel repeats far outside)."""
        g = self._gel
        margin = 60.0
        p = g["pos"].copy()
        # the gel is soft: everything in it trembles and creeps by a fraction of a micrometre
        tt = 0.02 * self._time
        p[:, 0] += 0.5 * np.sin(tt * (1 + g["rnd"][:, 0]) + 6.28 * g["rnd"][:, 1])
        p[:, 1] += 0.5 * np.sin(tt * (1 + g["rnd"][:, 2]) + 6.28 * g["rnd"][:, 3])
        p[:, 0] = np.mod(p[:, 0] - x0 + margin, GEL_PERIOD) + x0 - margin
        p[:, 1] = np.mod(p[:, 1] - y0 + margin, GEL_PERIOD) + y0 - margin
        k = np.nonzero((p[:, 0] < x0 + wide + margin) & (p[:, 1] < y0 + wide + margin))[0]
        return {"pos": p[k], **{key: g[key][k] for key in ("rad", "solid", "dna", "rnd", "spin")}}

    # ── the focal plane ───────────────────────────────────────────────────

    def _section(self, view):
        """Which cells meet the focal plane where, on a grid coarser than the image."""
        def make():
            x0, y0, ppu, h, w, z, _ = view
            s = self._scene()
            res = max(0.5, 0.5 * ppu)
            hh, ww = int(math.ceil(h / ppu * res)), int(math.ceil(w / ppu * res))
            ids, surf = np.empty((hh, ww, rd.NEAR), np.int32), np.empty((hh, ww, 4), np.float32)
            # contacts are pulled about by the cytoskeleton: displace them by about half a um
            shift = 9.0 * math.sin(0.02 * self._time) + 1.7 * z
            warp = cv2.merge([0.42 * self._sample_grain(x0 + a, y0 + b, res, hh, ww, 0.95)
                              + 0.8 * self._sample_grain(x0 + b, y0 + a, res, hh, ww, 0.32)
                              for a, b in ((shift, 31.0), (57.0, -shift))])
            rd.section(s["n"], s["geo"], s["pair"], x0, y0, z, res, warp, ids, surf)
            return warp, ids, surf, res
        return self._cached("section", make, view)

    def _grid(self, view, res: float) -> tuple[int, int]:
        """Size of a map of the field with ``res`` pixels per um."""
        return int(math.ceil(view[3] / view[2] * res)), int(math.ceil(view[4] / view[2] * res))

    def _debris(self) -> dict:
        """Dead cells in the lumen as they are seen: with age each takes one of several ways."""
        return self._cached("debris", self._make_debris)

    def _make_debris(self) -> dict:
        t = self.tissue
        k = t.nb_
        b = {key: v[:k] for key, v in t.b.items()}
        r = b["rnd"]
        late = smooth01((b["age"] - 12.0) / 70.0)
        kind = r[:, 5]
        swollen, ghost, smear = kind < 0.26, (kind >= 0.26) & (kind < 0.44), (kind >= 0.44) & (kind < 0.64)
        clump = kind >= 0.64
        size = np.exp(1.1 * (r[:, 0] - 0.5)) * np.select([swollen, ghost, smear], [1.05, 1.35, 0.85], 0.95)
        out = {
            "pos": b["pos"], "rad": b["rad"] * (1.0 + late * (size - 1.0)),
            "mass": b["mass"] * (0.15 + 0.85 * b["out"]),
            "solid": ((0.45 + 0.5 * r[:, 7]) * (1 - late)
                      + late * np.select([swollen, ghost, smear], [0.22, 0.10, 0.45], 1.0)),
            "asp": 1.0 + late * np.where(smear, 1.2 + 1.8 * r[:, 6], 0.25 * r[:, 6]),
            "glow": np.where(swollen, 0.35 + 0.65 * late, 0.30 * (1 - late)) * b["out"],
            "rnd": r, "spin": b["spin"], "age": b["age"], "ecad": b["ecad"], "out": b["out"],
        }
        # clumps: crumbs of all sizes stick to the remains of a cell
        c = np.nonzero(clump & (late > 0.02))[0]
        parts = [out]
        for g in range(4):
            e = np.modf(r[c] * (3.7 + 2.3 * g) + 0.31 * g)[0]
            f = 2 * np.pi * e[:, 0] + b["spin"][c]
            way = out["rad"][c] * (0.75 + 0.75 * e[:, 1])
            q = {key: v[c] for key, v in out.items()}
            q["pos"] = b["pos"][c] + np.stack([way * np.cos(f), way * np.sin(f), way * (e[:, 2] - 0.5)], 1)
            q["rad"] = late[c] * (0.5 + 2.1 * e[:, 3] ** 2)
            q["rnd"], q["ecad"] = e, np.zeros(len(c))
            parts.append(q)
        return {key: np.concatenate([q[key] for q in parts]) for key in out}

    def _fields(self, view):
        """Optical path, absorption and contrast of everything the light passes."""
        return self._cached("fields", lambda: self._make_fields(view), view)

    def _make_fields(self, view):
        x0, y0, ppu, h, w, z, _ = view
        s = self._scene()
        depth, blur, _ = self._optics()
        mix = 0.5 + 0.5 * math.sin(0.11 * self._time)
        # in focus: optical path, absorption, contrast in full resolution
        opd, dark, lens = (np.zeros((h, w), np.float32) for _ in range(3))
        warp, ids, surf, res = self._section(view)
        rd.shade_wall(opd, dark, lens, warp, ids, surf, s["geo"], x0, y0, z, ppu, res, *self._cyto, self._vesicles,
                      mix, 0.07 * self._time, depth)
        rd.draw_granules(opd, dark, lens, s["n"], s["geo"], x0, y0, z, ppu, depth)

        # Everything else is blurred: maps at 1/2 um and 1/4 um per pixel hold it, added up from
        # coarse to fine.  First the cells: light crosses the whole organoid, not just its section.
        coarse = [[np.zeros(self._grid(view, q), np.float32) for _ in range(3)] for q in (0.25, 0.5)]
        opaque = 0.0024 + 0.0064 * s["c"] + 0.0050 * s["pan"]
        for (lo, hi, q), m in zip(((5.5, 1e9, 0.25), (0.0, 5.5, 0.5)), coarse):
            rd.spread_layers(*m, lo, hi, s["n"], s["pos"], s["nrm"], s["d"], s["h"], s["weight"], opaque,
                             x0, y0, z, q, blur)
        for m in coarse:
            m[2] *= 0.0075

        # shed cells in the lumen and debris in the gel
        b, g = self._debris(), self._gel_bodies(x0, y0, w / ppu)
        one = np.ones(len(g["rad"]))
        b = {key: np.concatenate([b[key], v]) for key, v in dict(
            pos=g["pos"], rad=g["rad"], mass=one, solid=g["solid"], rnd=g["rnd"], spin=g["spin"],
            asp=one + 0.8 * g["rnd"][:, 6] ** 2, glow=np.where(g["rad"] > 3.0, 0.6 * g["rnd"][:, 7] ** 2, 0.0)).items()}
        soft = blur * np.abs(b["pos"][:, 2] - z)
        for lo, hi, q, m in ((0.0, 1.1, ppu, (opd, dark, lens)), (1.1, 2.4, min(1.0, ppu), None),
                             (2.4, 6.0, 0.5, coarse[1]), (6.0, 1e9, 0.25, coarse[0])):
            k = np.nonzero((soft >= lo) & (soft < hi))[0]
            if not len(k):
                continue
            full = m is not None or q == ppu
            o = m or ((opd, dark, lens) if full else [np.zeros(self._grid(view, q), np.float32) for _ in range(3)])
            path = np.zeros_like(o[0]) if q < 1.0 else o[0]       # far out of focus its path is of no use
            rd.draw_bodies(path, o[1], o[2], path, 0, len(k), b["pos"][k], b["rad"][k], b["mass"][k], one[:0],
                           b["solid"][k], b["rnd"][k], b["spin"][k], b["asp"][k], b["glow"][k], x0, y0, z, q, blur,
                           depth, self._cyto[0], 6.0 * mix)
            if not full:
                for a, part in zip((opd, dark, lens), o):
                    a += cv2.resize(part, (w, h), interpolation=cv2.INTER_CUBIC)

        # slime and crumbs hold the dead cells together in a dark, lumpy cloud
        phase, low, bend = (cv2.resize(m, coarse[1][0].shape[::-1], interpolation=cv2.INTER_CUBIC) for m in coarse[0])
        phase, low, bend = phase + coarse[1][0], low + coarse[1][1], bend + coarse[1][2]
        cloud = np.zeros_like(low)
        t = self.tissue
        k = t.nb_
        if k:
            amount = t.b["mass"][:k] * t.b["out"][:k] * np.minimum(t.b["rad"][:k] / 3.0, 1.3)
            rd.spread_haze(cloud, k, t.b["pos"][:k], amount, x0, y0, z, 0.5, -9.0, 90.0)

        # curved borders between gel, tissue and lumen refract light out of the aperture
        gx = cv2.Sobel(phase, cv2.CV_32F, 1, 0, ksize=3, scale=0.0625)
        gy = cv2.Sobel(phase, cv2.CV_32F, 0, 1, ksize=3, scale=0.0625)
        rim = gx * gx + gy * gy
        uneven = 1.0 + 0.45 * self._sample_grain(x0, y0, 0.5, *low.shape, 0.33)
        low += 0.030 * rim / (1.0 + 0.05 * rim) * np.maximum(uneven, 0.1)
        # fine grain of the gel
        gel = self._matrigel_integrity()
        if gel > 0.01:
            bend += 0.010 * gel * self._sample_grain(x0, y0, 0.5, *low.shape, 0.9)
        rest = cv2.resize(cv2.merge([low, bend, cloud, phase]), (w, h), interpolation=cv2.INTER_CUBIC)
        return opd, dark, lens, rest

    def _sample_grain(self, x0, y0, ppu, h, w, scale) -> np.ndarray:
        """Noise fixed to the sample, ``scale`` tile pixels per um (features of about 2 / scale um),
        for a map with ``ppu`` pixels per um."""
        q = scale / ppu
        m = np.array([[q, 0, scale * (x0 + 0.5 / ppu) % 256], [0, q, scale * (y0 + 0.5 / ppu) % 256]], np.float32)
        return cv2.warpAffine(self._grain, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    # ── channels ──────────────────────────────────────────────────────────

    def _render_bright(self, view) -> np.ndarray:
        opd, dark, lens, rest = self._fields(view)
        x0, y0, ppu, h, w, _, _ = view
        psf = max(0.42, self._optics()[2] * ppu)
        # partially coherent light: detail in focus is seen through its small-scale lens effect
        a = cv2.GaussianBlur(opd, (0, 0), psf)
        near = cv2.GaussianBlur(a, (0, 0), max(0.9, 0.75 * ppu))
        half = cv2.resize(near, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        wide = cv2.resize(cv2.GaussianBlur(half, (0, 0), max(0.8, 0.98 * ppu)), (w, h))
        img = np.empty((h, w), np.float32)
        rd.compose(img, a, near, wide, dark, lens, rest, self._cyto[1], self._vesicles, x0, y0, view[5], ppu,
                   0.95 * self.lumen_opacity, 190.0)
        return self._to_camera(cv2.GaussianBlur(img, (0, 0), psf))

    def _haze(self, view, cen, amp, near, far, img) -> None:
        """Adds light from cells out of focus; it is smooth, so 2 um pixels are enough."""
        x0, y0, ppu, h, w, z, _ = view
        res = min(0.5, ppu)
        a = np.zeros((int(math.ceil(h / ppu * res)), int(math.ceil(w / ppu * res))), np.float32)
        rd.spread_haze(a, len(cen), cen, amp, x0, y0, z, res, near, far)
        img += cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC)

    def _render_dapi(self, view) -> np.ndarray:
        x0, y0, ppu, h, w, z, _ = view
        c = self._scene()["chromatin"]
        depth, _, _ = self._optics()
        img = np.zeros((h, w), np.float32)
        fine = min(1.0, 0.45 + 0.2 * ppu)
        rd.draw_nuclei(img, c["m"], c["cen"], c["fr"], c["ax"], c["amp"], c["cond"], c["rnd"], c["wob"],
                       x0, y0, z, ppu, depth, self._chromatin, fine)
        g = self._gel_bodies(x0, y0, w / ppu)
        k = np.nonzero(g["dna"] > 0)[0]
        if len(k):
            size = 0.55 * g["rad"][k]
            fr = np.tile(np.eye(3), (len(k), 1, 1))
            rd.draw_nuclei(img, len(k), g["pos"][k], fr, np.stack([size, 0.85 * size, 0.9 * size], 1),
                           0.7 * g["dna"][k], np.ones(len(k)), np.concatenate([g["rnd"][k], g["rnd"][k][:, :4]], 1),
                           np.zeros((len(k), 6)), x0, y0, z, ppu, depth, self._chromatin, fine)
        self._haze(view, c["cen"], 0.16 * c["amp"] * np.minimum(1.0, c["ax"].prod(1) / 40.0), 2.0 + depth, 30.0, img)
        img = cv2.GaussianBlur(img, (0, 0), max(0.5, 0.24 * ppu))
        return self._to_camera(146.0 * img + 2.0)

    def _render_ecad(self, view) -> np.ndarray:
        x0, y0, ppu, h, w, z, _ = view
        s, t = self._scene(), self.tissue
        depth, _, _ = self._optics()
        img = np.zeros((h, w), np.float32)
        mix = 3.0 * math.sin(0.05 * self._time)
        warp, ids, surf, res = self._section(view)
        rd.shade_junctions(img, warp, ids, surf, s["geo"], x0, y0, z, ppu, res, depth, self._cyto[1], mix)
        k = t.nb_
        if k:
            b = {key: v[:k] for key, v in self._debris().items()}
            level = 0.55 * b["ecad"] * b["out"] * np.exp(-b["age"] / 200.0)
            far = np.abs(b["pos"][:, 2] - z) > 7.0          # blurred ones need fewer pixels
            for m, r in ((~far, ppu), (far, min(1.0, ppu))):
                hh, ww = int(math.ceil(h / ppu * r)), int(math.ceil(w / ppu * r))
                part = img if r == ppu else np.zeros((hh, ww), np.float32)
                rd.draw_bodies(part, part, part, part, 1, int(m.sum()), b["pos"][m], b["rad"][m], t.b["mass"][:k][m],
                               level[m], b["out"][m], b["rnd"][m], b["spin"][m], b["asp"][m], b["glow"][m], x0, y0, z,
                               r, 0.3, depth, self._cyto[0], mix)
                if part is not img:
                    img += cv2.resize(part, (w, h), interpolation=cv2.INTER_CUBIC)
        self._haze(view, s["pos"], 0.085 * s["weight"], 1.0 + depth, 34.0, img)
        img = cv2.GaussianBlur(img, (0, 0), max(0.45, 0.20 * ppu))
        return self._to_camera(162.0 * img + 2.0)

    def _clean_image(self, mode: int) -> np.ndarray:
        """Noise-free image of a channel, camera pixels, float32."""
        view = self._view()
        extra = self._extra_channels.get(mode)
        if extra is not None and extra.get("image") is not None:
            img = extra["image"].astype(np.float32)
            return self._to_camera(img.mean(2) if img.ndim == 3 else img)
        make = {1: self._render_dapi, 2: self._render_ecad}.get(mode, self._render_bright)
        return self._cached(f"image{mode}", lambda: make(view), (view, self.lumen_opacity))

    def _render_transmitted_fields(self) -> OpticalPathField:
        """The same sample for the condenser optics of a modular rig (phase, DIC, darkfield)."""
        view = self._view()
        opd, dark, lens, rest = self._fields(view)
        cloud = rest[..., 2]
        dark = dark + rest[..., 0] + 0.35 * self.lumen_opacity * cloud / (1.0 + 0.45 * cloud)
        lens = np.clip(lens + rest[..., 1], -0.6, 0.6)
        return OpticalPathField(
            opd=self._to_camera(opd + 0.045 * rest[..., 3]),
            absorb=np.maximum(self._to_camera(1.2 * dark - 0.7 * lens), 0.0),
            scatter=np.maximum(self._to_camera(0.6 * dark), 0.0),
            scale=float(view[-1]),
        )

    def _render_raw_fluo_channel(self, mode_id: int) -> np.ndarray:
        if mode_id not in (1, 2) and mode_id not in self._extra_channels:
            return np.zeros((int(self.viewport_height), int(self.viewport_width)), np.float32)
        return np.clip(self._clean_image(mode_id), 0.0, 255.0).astype(np.float32)

    def _spectral_state_key(self) -> tuple:
        return (self._version, *np.round(self._view(), 4), int(self.current_objectiv))

    def _effective_modular_defocus_um(self) -> float:
        """Focusing moves the section through the tissue; only a drifted sample is blurred."""
        return -float(self.tissue_z)

    def _render_for_mode(self, mode: int) -> np.ndarray:
        gray = np.clip(self._clean_image(mode), 0.0, 255.0).astype(np.uint8)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    # ── camera ────────────────────────────────────────────────────────────

    def _apply_defocus(self, img: np.ndarray) -> np.ndarray:
        """The section is already optically correct: nothing to blur a second time."""
        return img

    def _expose(self, img: np.ndarray, mode: int, exposure: float, intensity: float) -> np.ndarray:
        """Illumination, bleaching, camera offset, shot and read noise."""
        modality = self._active_modality_profile()
        if modality.get("channels_allowed") is not None:
            fw = self.state_devices.get("Filter Wheel") or {}
            if (fw.get("label") or fw.get("Label") or "") not in modality["channels_allowed"]:
                return np.zeros(img.shape, np.uint8)
        psf = float(modality.get("psf_sigma_mult", 1.0))
        if psf > 1.0:
            img = cv2.GaussianBlur(img, (0, 0), 0.8 * math.sqrt(psf * psf - 1.0) * math.sqrt(self._view()[-1]))
        limit = float(modality.get("exposure_ceiling_ms", float("inf")))
        exposure = min(float(exposure), limit)
        gain = exposure / 50.0 * float(intensity)
        pipe = self._pipeline.get(mode)
        if mode > 0 and pipe is not None and pipe.photobleach_rate > 0:
            rate = pipe.photobleach_rate * modality.get("bleach_rate_mult", 1.0)
            fluor = self._active_fluorophore()
            if fluor is not None:
                rate *= float(fluor.bleach_kx)
            pipe._total_exposure += exposure
            gain *= math.exp(-rate * pipe._total_exposure)
        f = img * (np.float32(gain) * (self._lamp if mode == 0 else self._epi))
        f += 1.0 if mode == 0 else 4.2
        read, shot = (1.0, 0.14) if mode == 0 else (1.5, 0.24)
        f += self._cam_rng.standard_normal(f.shape, dtype=np.float32) * (read + shot * np.sqrt(np.maximum(f, 0.0)))
        return np.clip(f, 0.0, 255.0).astype(np.uint8)

    def snap_frame(self, mask=None, exposure=50.0, intensity=1.0, **kwargs) -> np.ndarray:
        """One camera frame of the current channel, focus and field."""
        self._update_mode()
        self._update_objectif()
        if mask is not None:
            self._handle_mask(mask)
        self._auto_step_tick()
        self._snap_count += 1
        self._current_exposure = exposure
        out = self._try_modular_snap(exposure, intensity)
        if out is not None:
            return out
        img = self._clean_image(self.mode)
        for hook in (self._apply_off_axis_lateral_shift, self._apply_sample_rotation,
                     self._apply_lightsheet_envelope, self._apply_sim_pattern):
            img = hook(img)
        return self._finalize_output(self._expose(img, self.mode, exposure, intensity))

    # ── life ──────────────────────────────────────────────────────────────

    def _temp_factor(self) -> float:
        """Speed of life.  Time is compressed so far that the unheated stage (20 C) already shows
        divisions within the first minute; warming to 37 C doubles the pace, cold stops it."""
        temp = self._get_temperature()
        rate = 1.6 ** ((temp - 20.0) / 10.0) * float(smooth01((temp - 5.0) / 13.0))
        if temp > 40.0:                                     # heat shock
            rate *= max(0.1, 1.0 - 0.2 * (temp - 40.0))
        return max(0.03, float(rate))

    def _matrigel_integrity(self) -> float:
        """Matrigel is a liquid on ice and a gel above about 15 C."""
        return float(np.clip((self._get_temperature() - 4.0) / 11.0, 0.0, 1.0))

    def enable_swelling(self, swell_rate=2.0, max_expansion=40.0, shrink_rate=0.5):
        """Sets rate (um per time unit) and extent (um) of the forskolin response."""
        self._swell_enabled = True
        self._swell_rate = float(swell_rate)
        self._swell_max = float(max_expansion)
        self._shrink_rate = float(shrink_rate)

    def _perfusion(self) -> str:
        dev = self.state_devices.get("Perfusion", {})
        return str(dev.get("label", "Off") if isinstance(dev, dict) else dev)

    def step(self, dt=1.0):
        """Advances the culture by ``dt`` time units (seconds at the default speed)."""
        dt = float(dt)
        if dt <= 0:
            return
        self._accumulate_z_drift(dt)
        label = self._perfusion()
        t = self.tissue
        m = max(1, int(math.ceil(dt / t.STEP - 1e-9)))
        for _ in range(m):
            self._advance(dt / m, label)
        self._version += 1

    def _advance(self, dt: float, label: str) -> None:
        t = self.tissue
        self._time += dt
        target = self._temp_factor()
        self._warmth = target if self._warmth is None else self._warmth + (target - self._warmth) * min(1.0, dt / 4.0)
        if label == "Fix":                                  # crosslinked within seconds, for good
            self._alive = max(0.0, self._alive - dt / 4.0)
        elif self._alive < 1.0:
            self._alive = max(0.0, self._alive - dt / 4.0)
        # a cold gel melts and the organoids slowly sink
        self._sag = min(16.0, self._sag + 0.4 * dt * (1.0 - self._matrigel_integrity()))
        if self._alive <= 0.0:
            return
        tf = self._warmth
        self._drug_active = label == "Drug" and self._swell_enabled
        if self._drug_active:
            left = 1.0 - self._lumen_delta / max(self._swell_max, 1e-6)
            self._lumen_delta += self._swell_rate * dt * tf * min(1.0, 3.0 * max(left, 0.0))
            if self._lumen_delta > 0.5 * self._swell_max:
                self._folds_due = 2
        else:
            self._lumen_delta *= math.exp(-dt * tf * self._shrink_rate / 8.0)
            # the wall that collapses is too large for its lumen and folds out new crypts
            if self._folds_due and self._lumen_delta < 0.25 * self._swell_max * self._folds_due:
                self._folds_due -= 1
                t.bud_somewhere(0)
        t.secrete[:t.n_org] = self._lumen_delta / t.rad0[0]
        self._cytokine += dt * ((1.0 if label == "Drug_B" else 0.0) - self._cytokine) / 8.0
        heat = float(np.clip((self._get_temperature() - 40.0) / 2.0, 0.0, 1.0))
        t.kill = self._cytokine / 70.0 + heat / 350.0
        t.step(dt * self._alive, tf)

    def step_autonomous(self, dt=1.0):
        self.step(dt)

    def fast_forward(self, lag: float) -> None:
        """Catches up after a pause; a culture nobody watched changes slowly, so cap the work."""
        self.step(min(float(lag), 25.0))

    def add_channel(self, mode_id, name, led, filt, render_fn):
        self._extra_channels[mode_id] = {"name": name, "led": led, "filter": filt, "render_fn": render_fn,
                                         "image": None}

    def reset_sample(self, seed_override: int | None = None) -> None:
        """A fresh sample (ResetDevice); devices, stage, focus and objective stay as they are."""
        keep = {k: getattr(self, k) for k in ("state_devices", "focal_plane", "current_objectiv", "mode")}
        offset = self.camera_offset.copy()
        version = self._version
        params = dict(self._init_params)
        if seed_override is not None:
            params["seed"] = seed_override
        self.__init__(**params)
        for k, v in keep.items():
            setattr(self, k, v)
        self.camera_offset = offset
        self._version = version + 1
        self._update_objectif()
        self._update_mode()

    # ── ground truth ──────────────────────────────────────────────────────

    def _radii(self) -> tuple[float, float]:
        """Outer and inner radius of a sphere with the volume of the organoid and of its lumen."""
        t = self.tissue
        t._volumes()
        own = t.i["org"][:t.n] == 0
        wall = float(np.average(t.f["h"][:t.n][own], weights=t.f["mass"][:t.n][own] + 1e-9))
        mid = (3.0 * max(float(t.vol[0]), 1.0) / (4.0 * np.pi)) ** (1.0 / 3.0)
        return mid + 0.5 * wall, max(mid - 0.5 * wall, 0.0)

    @property
    def outer_radius(self) -> float:
        return self._cached("radii", self._radii)[0]

    @property
    def inner_radius(self) -> float:
        return self._cached("radii", self._radii)[1]

    @property
    def wall_thickness(self) -> float:
        return self.outer_radius - self.inner_radius

    @property
    def n_cells(self) -> int:
        """Living epithelial cells of the organoid under study."""
        t = self.tissue
        return int(np.sum((t.i["org"][:t.n] == 0) & (t.f["die"][:t.n] < 0)))

    def _crypts(self) -> int:
        """Crypts of the organoid under study that stick out visibly."""
        t = self.tissue
        k = t.ncr
        return int(np.sum((t.cr_org[:k] == 0) & (t.cr["len"][:k] > 22.0)))

    @property
    def morphology(self) -> str:
        return "budded" if self._crypts() else "cystic"

    def get_morphology(self):
        return self.morphology

    def _slice(self, z: float) -> tuple[float, float, int]:
        """Radii of circles with the area of tissue and lumen cut at height ``z``; nuclei in focus."""
        t = self.tissue
        own = np.nonzero(t.i["org"][:t.n] == 0)[0]
        p = t.f["pos"][own]
        step = 4.0
        gx, gy = (np.arange(p[:, a].min() - 16, p[:, a].max() + 16, step) for a in (0, 1))
        q = np.stack(np.meshgrid(gx, gy), -1).reshape(-1, 2)
        dist = t._surface(np.column_stack([q, np.full(len(q), z)]), 0)[0]
        half = 0.5 * float(t.f["h"][own].mean())
        r_out, r_in = (math.sqrt(np.count_nonzero(dist < lim) * step * step / np.pi) for lim in (half, -half))
        c = self._scene()["chromatin"]
        live = self._scene()["die"] < 0
        m = int(live.sum())
        reach = np.sqrt(((c["ax"][:m, :, None] * c["fr"][:m]) ** 2).sum(1))[:, 2]
        seen = (np.abs(c["cen"][:m, 2] - z) < reach) & (self._scene()["org"][live] == 0)
        return r_out, r_in, int(seen.sum())

    def _plane(self) -> float:
        return float(self.focal_plane - self.tissue_z) + self._sag

    def get_swelling_state(self):
        r_out, r_in = self.outer_radius, self.inner_radius
        return {
            "enabled": self._swell_enabled,
            "drug_active": self._drug_active,
            "lumen_delta": round(float(self._lumen_delta), 1),
            "current_inner_radius": round(r_in, 1),
            "current_outer_radius": round(r_out, 1),
            "current_wall_thickness": round(r_out - r_in, 1),
            "expansion_fraction": round(self._lumen_delta / self._swell_max if self._swell_max > 0 else 0.0, 3),
        }

    def get_ground_truth(self):
        z = self._plane()
        r_out, r_in, seen = self._slice(z)
        t = self.tissue
        mit = t.f["mit"][:t.n]
        return {
            "outer_radius": round(self.outer_radius, 1),
            "inner_radius": round(self.inner_radius, 1),
            "wall_thickness": round(self.wall_thickness, 1),
            "n_cells": self.n_cells,
            "morphology": self.morphology,
            "n_buds": self._crypts(),
            "lumen_diameter": round(2 * self.inner_radius, 1),
            "current_z": round(float(self.focal_plane - self.tissue_z), 1),
            "slice_outer_radius": round(r_out, 1),
            "slice_inner_radius": round(r_in, 1),
            "lumen_visible": bool(r_in > 0),
            "n_visible_cells": seen,
            "n_mitotic": int(np.sum((t.i["org"][:t.n] == 0) & (mit >= 0) & (mit < ts.T_CUT))),
            "n_divisions": int(t.n_div),
            "n_shed": int(t.n_shed),
            "temperature_C": round(self._get_temperature(), 1),
            "matrigel_integrity": round(self._matrigel_integrity(), 2),
        }

    def get_z_profile(self, n_slices=20):
        t = self.tissue
        z = t.f["pos"][:t.n, 2][t.i["org"][:t.n] == 0]
        out = []
        for v in np.linspace(z.min() - 0.5 * t.wall, z.max() + 0.5 * t.wall, n_slices):
            r_out, r_in, seen = self._slice(float(v))
            out.append({"z": round(float(v) - self._sag, 1), "outer_radius": round(r_out, 1),
                        "inner_radius": round(r_in, 1), "lumen_visible": bool(r_in > 0), "n_visible": seen})
        return out

    def get_nuclei(self) -> dict[str, np.ndarray]:
        """Position (um), identity and state of every living nucleus, for tracking exercises."""
        s = self._scene()
        live = s["die"] < 0
        p = s["chromatin"]["cen"][:int(live.sum())].copy()
        p[:, 2] -= self._sag
        return {"position": p, "id": s["uid"][live].copy(), "organoid": s["org"][live].copy(),
                "mitotic": (s["mit"][live] >= 0) & (s["mit"][live] < ts.T_CUT), "crypt": s["c"][live] > 0.5}

    def get_cell_labels(self) -> np.ndarray:
        """Label image (camera pixels) of the cells cut by the focal plane; 0 is background."""
        view = self._view()
        x0, y0, ppu, h, w, z, _ = view
        warp, ids, surf, res = self._section(view)
        own = np.empty((h, w), np.int32)
        rd.owners(own, warp, ids, surf, self._scene()["geo"], x0, y0, z, ppu, res)
        lab = np.where(own >= 0, self._scene()["uid"][np.maximum(own, 0)] + 1, 0).astype(np.int32)
        size = (int(self.viewport_width), int(self.viewport_height))
        return lab if lab.shape == size[::-1] else cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST)
