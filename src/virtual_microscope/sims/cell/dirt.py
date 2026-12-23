"""What else is in a real dish: specks on the glass, things adrift in the medium, dust in the optics.

Every position is a smooth function of time, so rendering needs no state and never moves
anything.  Specks on the glass travel with the stage, dust in the optics does not.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

BLOCK = 128             # world px: settled dirt is generated block by block, without end


class Dirt:
    def __init__(self, width: int, height: int, seed: int):
        self.W, self.H, self.seed = int(width), int(height), int(seed)
        self.time = 0.0
        self._blocks: dict[tuple[int, int], list] = {}
        rng = np.random.default_rng(seed + 501)
        n = max(5, int(round(11 * width * height / 600.0 ** 2)))
        # adrift: x, y, height, radius, path, heading, speed, wander phase
        self.adrift = np.stack([
            rng.uniform(0, width, n), rng.uniform(0, height, n),
            rng.choice([-1.0, 1.0], n, p=[0.12, 0.88]) * rng.uniform(7.0, 55.0, n),
            0.5 + rng.gamma(2.0, 0.42, n), rng.uniform(0.7, 2.0, n),
            rng.normal(0.8, 0.5, n), rng.uniform(0.5, 1.8, n), rng.uniform(0, 6.28, n)], -1)
        self._field: dict[tuple[int, int], np.ndarray] = {}

    # ── on the glass ──────────────────────────────────────────────────

    def _block(self, bx: int, by: int) -> list:
        key = (bx, by)
        if key not in self._blocks:
            rng = np.random.default_rng([self.seed + 77, bx + 100000, by + 100000])
            items = []
            for _ in range(rng.poisson(1.5)):
                x, y = rng.uniform(0, BLOCK, 2) + (bx * BLOCK, by * BLOCK)
                size = 0.28 + rng.gamma(1.4, 0.24)
                loose = rng.random() < 0.4
                items.append(("speck", x, y, size, rng.uniform(0.35, 1.3), loose, rng.uniform(0, 6.28)))
                if rng.random() < 0.22:         # crumbs come in clumps
                    for _ in range(rng.integers(2, 6)):
                        dx, dy = rng.normal(0, 2.2, 2)
                        items.append(("speck", x + dx, y + dy, rng.uniform(0.25, 0.7), rng.uniform(0.3, 1.0), False, 0.0))
            if rng.random() < 0.020:            # a lint fibre
                p = np.cumsum(np.vstack([rng.uniform(0, BLOCK, 2) + (bx * BLOCK, by * BLOCK), self._curl(rng)]), 0)
                items.append(("lint", p, rng.uniform(0.3, 0.55), rng.uniform(0.35, 0.8)))
            if len(self._blocks) > 4000:
                self._blocks.clear()
            self._blocks[key] = items
        return self._blocks[key]

    @staticmethod
    def _curl(rng) -> np.ndarray:
        n = int(rng.integers(9, 60))
        a = rng.uniform(0, 6.28) + np.cumsum(np.cumsum(rng.normal(0, 0.07, n)))
        return 2.4 * np.stack([np.cos(a), np.sin(a)], -1)

    def draw_glow(self, img: np.ndarray, view, amp: float, channel: int) -> None:
        """A few specks fluoresce by themselves, not equally in every channel."""
        from virtual_microscope.sims.cell.renderer import draw_spot
        s = view.scale
        x1, y1 = view.x0 + view.W / s, view.y0 + view.H / s
        for by in range(math.floor(view.y0 / BLOCK), math.floor(y1 / BLOCK) + 1):
            for bx in range(math.floor(view.x0 / BLOCK), math.floor(x1 / BLOCK) + 1):
                for it in self._block(bx, by):
                    if it[0] != "speck":
                        continue
                    _, x, y, size, a, _, ph = it
                    glow = (7.13 * a + 3.7 * size + 0.41 * channel) % 1.0       # fixed by the speck's own numbers
                    if glow > 0.62:
                        draw_spot(img, (x - view.x0) * s, (y - view.y0) * s, max(size * s, 0.4), amp * (glow - 0.55))

    def draw_settled(self, path: np.ndarray, scat: np.ndarray, view) -> None:
        from virtual_microscope.sims.cell.renderer import draw_line, draw_spot
        s, t = view.scale, self.time
        x1, y1 = view.x0 + view.W / s, view.y0 + view.H / s
        pad = 60
        for by in range(math.floor((view.y0 - pad) / BLOCK), math.floor((y1 + pad) / BLOCK) + 1):
            for bx in range(math.floor((view.x0 - pad) / BLOCK), math.floor((x1 + pad) / BLOCK) + 1):
                for it in self._block(bx, by):
                    if it[0] == "speck":
                        _, x, y, size, amp, loose, ph = it
                        if loose:       # hangs on the glass by one corner and trembles
                            x += 0.20 * math.sin(3.1 * t + ph) + 0.16 * math.sin(7.3 * t + 2 * ph)
                            y += 0.20 * math.sin(3.7 * t + 3 * ph) + 0.16 * math.sin(6.1 * t + ph)
                        sig = math.hypot(size * s, 0.35)
                        a = amp * (size * s / sig) ** 2
                        draw_spot(path, (x - view.x0) * s, (y - view.y0) * s, sig, a)
                        draw_spot(scat, (x - view.x0) * s, (y - view.y0) * s, sig, a)
                    else:
                        _, p, size, amp = it
                        sig = math.hypot(size * s, 0.35)
                        for a, b in zip(p[:-1], p[1:]):
                            draw_line(path, (a[0] - view.x0) * s, (a[1] - view.y0) * s, (b[0] - view.x0) * s,
                                      (b[1] - view.y0) * s, sig, amp * size * s / sig, 0.0)

    # ── in the medium ─────────────────────────────────────────────────

    def draw_floating(self, path: np.ndarray, view, blur_per_um: float, defocus: float) -> None:
        from virtual_microscope.sims.cell.renderer import draw_spot
        s, t = view.scale, self.time
        w, h = view.W / s, view.H / s
        for x, y, z, r, amp, head, speed, ph in self.adrift:
            x = (x + speed * t * math.cos(head) + 5.0 * math.sin(0.11 * t + ph) + 1.2 * math.sin(0.47 * t + 2 * ph)) % self.W
            y = (y + speed * t * math.sin(head) + 5.0 * math.sin(0.13 * t + 2 * ph) + 1.2 * math.sin(0.53 * t + ph)) % self.H
            z = z + 2.5 * math.sin(0.09 * t + 3 * ph)
            sig = math.hypot(r * s, min(abs(defocus - z) * blur_per_um, 40.0))
            a = amp * (r * s / sig) ** 1.5
            if a < 0.004:
                continue
            pad = 3.0 * sig / s
            for sx in range(math.ceil((view.x0 - pad - x) / self.W), math.floor((view.x0 + w + pad - x) / self.W) + 1):
                for sy in range(math.ceil((view.y0 - pad - y) / self.H), math.floor((view.y0 + h + pad - y) / self.H) + 1):
                    draw_spot(path, (x + sx * self.W - view.x0) * s, (y + sy * self.H - view.y0) * s, sig, a)

    # ── in the microscope ─────────────────────────────────────────────

    def lamp(self, h: int, w: int) -> np.ndarray:
        """Illumination of the empty field: a slightly off-centre lamp and dust near the camera."""
        if (h, w) not in self._field:
            rng = np.random.default_rng(self.seed + 909)
            y, x = np.mgrid[:h, :w].astype(np.float32)
            u, v = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
            a, b = rng.uniform(-0.25, 0.25, 2)
            f = 1.025 - 0.055 * ((u - a) ** 2 + (v - b) ** 2) + 0.018 * (u * math.cos(9 * a) + v * math.sin(9 * a))
            low = cv2.resize(rng.normal(0, 1, (6, 6)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
            f += 0.007 * low
            dust = np.zeros((h, w), np.float32)
            for _ in range(6):          # shadows of dust far from an image plane: faint soft discs
                cx, cy, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(7, 20)
                d = np.hypot((x - cx) * rng.uniform(0.9, 1.1), y - cy)
                k = rng.uniform(0.007, 0.020)
                dust -= k * np.clip((r - d) / 2.5 + 0.5, 0, 1)
                dust += 0.8 * k * np.exp(-0.5 * ((d - r - 1.5) / 1.6) ** 2)
            for _ in range(3):          # and grains close to the sensor
                cx, cy = rng.uniform(0, w), rng.uniform(0, h)
                e = rng.uniform(0.6, 1.5)
                dust -= rng.uniform(0.03, 0.08) * np.exp(-0.5 * (((x - cx) / (1.5 * e)) ** 2 + ((y - cy) / 1.5) ** 2))
            self._field[(h, w)] = f + dust
        return self._field[(h, w)]
