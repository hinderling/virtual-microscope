"""From dye amounts to a camera picture of a stained slide.

Beer-Lambert absorption alone gives a flat, water-colour look. What makes a
micrograph look like one happens afterwards and lives here:

* focus acts on absorption *and* on refraction: cell edges, granules and dust
  carry a bright or dark line that flips when the focus passes through them
  (Becke line, transport of intensity);
* the objective brings red and blue to slightly different heights and sizes;
* the field is a little curved, the lamp a little off-centre, and dust on the
  camera window casts faint shadows that stay put while the slide moves;
* a colour camera interpolates its pixels, so noise comes in small tinted specks.
"""

from __future__ import annotations

import cv2
import numpy as np
from numba import njit

from virtual_microscope.pipeline.image_utils import fast_blur

# Per objective: resolution (px), defocus blur (px per um), refraction gain,
# height offset of the red and blue image (um)
LENS = {
    10: dict(psf=0.62, blur=0.26, fringe=0.050, colour=(-0.55, 0.70)),
    20: dict(psf=0.66, blur=0.48, fringe=0.10, colour=(-0.35, 0.45)),
    40: dict(psf=0.74, blur=1.05, fringe=0.32, colour=(-0.16, 0.20)),
    100: dict(psf=0.92, blur=2.0, fringe=0.95, colour=(-0.07, 0.09)),
}


@njit(cache=True, nogil=True)
def expose(img, gain, noise, oy, ox, out):
    """Photon shot noise + read noise of a colour camera; img in counts at gain 1."""
    H, W, C = img.shape
    for y in range(H):
        for x in range(W):
            for c in range(C):
                v = img[y, x, c] * gain
                if v < 0.0:
                    v = 0.0
                v += noise[oy + y, ox + x, c] * (0.75 + 0.090 * np.sqrt(v)) + 0.5
                out[y, x, c] = 0 if v <= 0.0 else (255 if v >= 255.0 else int(v))


@njit(cache=True, nogil=True)
def refract(t, near, far, swing):
    """Becke line: light bends towards the denser side of an edge."""
    H, W = near.shape
    for y in range(H):
        for x in range(W):
            d = near[y, x] - far[y, x]
            for c in range(3):
                t[y, x, c] *= min(1.9, max(0.25, 1.0 + swing[c] * d))


@njit(cache=True, nogil=True)
def develop(t, soft, corner, lamp, glass):
    """Camera sharpening, softer field corners (curved field), stray light, lamp."""
    H, W = corner.shape
    for y in range(H):
        for x in range(W):
            k = 0.30 - 1.05 * min(1.0, corner[y, x])
            for c in range(3):
                v = t[y, x, c]
                v += k * (v - soft[y, x, c])
                t[y, x, c] = (0.975 * v + 0.022) * lamp[y, x, c] * glass[c]


@njit(cache=True, nogil=True)
def halve(a):
    """2 x 2 mean of a supersampled dye field."""
    H, W, C = a.shape[0] // 2, a.shape[1] // 2, a.shape[2]
    out = np.empty((H, W, C), a.dtype)
    for y in range(H):
        for x in range(W):
            for c in range(C):
                out[y, x, c] = 0.25 * (a[2 * y, 2 * x, c] + a[2 * y + 1, 2 * x, c]
                                       + a[2 * y, 2 * x + 1, c] + a[2 * y + 1, 2 * x + 1, c])
    return out


def bayer_noise(rng, h, w):
    """Unit-variance camera noise with the colour correlations of a demosaiced sensor."""
    raw = rng.standard_normal((h, w)).astype(np.float32)
    yy, xx = np.mgrid[:h, :w]
    masks = ((yy % 2 == 0) & (xx % 2 == 0), (yy + xx) % 2 == 1, (yy % 2 == 1) & (xx % 2 == 1))
    k = np.array([[0.25, 0.5, 0.25], [0.5, 1.0, 0.5], [0.25, 0.5, 0.25]], np.float32)
    out = np.empty((h, w, 3), np.float32)
    for c, m in enumerate(masks):
        m = m.astype(np.float32)
        ch = cv2.filter2D(raw * m, -1, k) / cv2.filter2D(m, -1, k)
        out[..., c] = 0.72 * ch / ch.std() + 0.45 * rng.standard_normal((h, w))
    return out / out.std()


class Lightpath:
    """Lamp, objective and camera of one microscope. Fixed while the slide moves."""

    def __init__(self, seed: int, shape: tuple[int, int]):
        self.shape = shape
        rng = np.random.default_rng([seed, 4242])
        # White balance never lands on neutral: slightly rosy, creamy or cool glass
        self.glass = np.array([241.0, 235.0, 233.0]) + rng.normal(0, 1, 3) * (1.5, 1.3, 2.4)
        h, w = shape
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        self._u, self._v = xx / w * 2 - 1, yy / h * 2 - 1
        cx, cy = rng.uniform(-0.28, 0.28, 2)
        r2 = (self._u - cx) ** 2 + (self._v - cy) ** 2
        lamp = np.stack([1 - f * r2 for f in (0.040, 0.047, 0.058)], -1)  # corners fall off, a bit warmer
        slope = rng.normal(0, 0.012, 2)
        lamp *= (1 + slope[0] * self._u + slope[1] * self._v)[..., None]
        self.lamp = (lamp * self._dust(rng)[..., None]).astype(np.float32)
        self.corner = ((self._u - 0.12) ** 2 + (self._v + 0.08) ** 2).astype(np.float32) * 0.5
        self.noise = bayer_noise(rng, h + 64, w + 64).astype(np.float32)

    def _dust(self, rng):
        """Shadows of dust on the camera window: faint, soft discs with a rim."""
        h, w = self.shape
        out = np.ones((h, w), np.float32)
        yy, xx = np.mgrid[:h, :w]
        for _ in range(int(rng.integers(3, 7))):
            x, y, r = rng.uniform(0, w), rng.uniform(0, h), rng.uniform(5, 15)
            d = np.hypot((xx - x) * rng.uniform(0.85, 1.15), yy - y)
            a = rng.uniform(0.008, 0.022)
            out -= a * (1 / (1 + np.exp((d - r) / 1.6)) + 0.5 * np.exp(-(((d - r) / 1.8) ** 2)))
        return out

    # -- focus --------------------------------------------------------------------

    def _through_focus(self, dye, lens, dz):
        """RGB transmittance of a dye layer lying dz micrometres out of focus."""
        z = [dz + lens["colour"][0], dz, dz + lens["colour"][1]]
        sigma = np.hypot(lens["psf"], lens["blur"] * np.array(z))
        t = cv2.exp(-dye[..., :3])
        if sigma.max() - sigma.min() < 0.04:
            t = fast_blur(t, float(sigma[1]))
        else:
            t = cv2.merge([fast_blur(c, float(q)) for c, q in zip(cv2.split(t), sigma)])
        # A thin fringe hugs every edge; further out of focus it dissolves
        swing = 1.45 * np.tanh(np.array(z) * lens["fringe"] * 1.6) / (1.0 + (sigma / 5.0) ** 2)
        if np.abs(swing).max() > 0.004:
            opd = np.ascontiguousarray(dye[..., 3])
            near = fast_blur(opd, max(0.6, 0.85 * float(sigma[1])))
            far = fast_blur(near, 1.1 * float(sigma[1]) + 0.7)
            refract(t, near, far, swing.astype(np.float32))
        return t

    def brightfield(self, dye, over, over_height, mag, dz):
        """Noise-free colour picture in counts (glass ~ 240) before exposure."""
        lens = LENS[mag]
        t = self._through_focus(dye, lens, dz)
        if over is not None:  # stain grains and dust above the cells
            t *= self._through_focus(over, lens, dz - over_height)
        h, w = self.shape
        planes = list(cv2.split(t))
        for c, k in ((0, 1.0010), (2, 0.9989)):  # red and blue images differ in size
            m = np.array([[k, 0, (1 - k) * w / 2], [0, k, (1 - k) * h / 2]], np.float32)
            planes[c] = cv2.warpAffine(planes[c], m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        t = cv2.merge(planes)
        soft = cv2.GaussianBlur(t, (0, 0), 1.3)
        develop(t, soft, self.corner, self.lamp, self.glass.astype(np.float32))
        return t

    def glow(self, field, mag, dz, floor):
        """Fluorescence-style picture of one dye: blur, haze, uneven excitation."""
        lens = LENS[mag]
        sigma = float(np.hypot(lens["psf"], lens["blur"] * dz))
        a = fast_blur(field, sigma)
        a = 0.93 * a + 0.09 * fast_blur(field, 14.0) + floor
        return (a * self.lamp[..., 1]).astype(np.float32)

    def camera(self, img, gain, rng):
        """uint8 RGB frame with fresh noise."""
        if img.ndim == 2:
            img = img[..., None]
        h, w = img.shape[:2]
        out = np.empty(img.shape, np.uint8)
        oy, ox = int(rng.integers(0, 64)), int(rng.integers(0, 64))
        expose(img, float(gain), self.noise, oy, ox, out)
        return np.repeat(out, 3, 2) if out.shape[2] == 1 else out
