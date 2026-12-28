"""The outline of the head: measured on every frame, and brought back onto the photo's.

Why (2026-12-28). A smile was drawn with a larger head: on happy frames the outline stood 5.8 px to the left and the head was 0.6 % bigger
than on neutral ones, so an emotion change looked as if the whole head was swapped. No check saw it, because they compared brows, eyes
and nose, never the edge of the head. A skull does not change with an emotion: every frame must have the photo's outline.

    displacement  how far the edge of the head stands outside (+) or inside (-) of the photo's, in px along the outline's normal, at 72 points
    summary       the shift, growth and chin movement that explain it
    lock          moves the outline of a training frame onto the photo's: a dropped jaw is brought up with the whole lower face, and where the
                  bones of the face stand somewhere else too (identity_lock.py, own head), the inside is brought back with them. What is left at
                  the edge fades out towards the inside of the face
    still         [H,W] 0..1: 0 on and outside of the outline, 1 from 10 px inside. The live renderer can not draw where it is 0
                  (student/renderer.py), so whatever it was taught, the head keeps its place, size and edge

Needs a photo on a plain background (as all avatars here have). On the 1390 happy, surprise and mixed training frames the lock leaves 0.26 px of
the edge's displacement on average and at most 2.5 at a single point; `closed` then takes the photo itself on and outside of the outline.
"""
from __future__ import annotations

import numpy as np

REACH, HALF = 56, 42           # px: the edge profile is searched HALF px to both sides in a strip of +- REACH px. The chin of the widest open
                               # surprise is 33 px lower; with 24 px it was "found" somewhere else, and the lip was drawn out to a point
LEAP = 0.04                    # the outline is one line: what a leap of 1 px between neighbours costs (1 = a place that shows no edge at all)
DEPTH = 40.0                   # px: how deep a shift of the edge alone reaches into the face, at least
BORDER, SOFT = 1.5, 9.0        # px inside the outline where `still` starts to rise, and over how many it does


def _smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


class HeadOutline:
    def __init__(self, ref_u8, points: int = 72):
        """ref_u8 [H,W,3] RGB = the avatar's photo."""
        import cv2
        ref = np.asarray(ref_u8, np.float32)
        self.ref, (h, w) = ref, ref.shape[:2]
        f = cv2.GaussianBlur(ref, (0, 0), 1.5)
        band = np.concatenate([f[:h // 32].reshape(-1, 3), f[:, :w // 20].reshape(-1, 3), f[:, -(w // 20):].reshape(-1, 3)])
        fg = (np.abs(f - np.median(band, 0)).max(-1) > 9).astype(np.uint8)
        k = np.ones((9, 9), np.uint8)
        fg = cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k), cv2.MORPH_OPEN, k)
        found = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        if not found:
            raise ValueError("no head found: the photo needs a plain background")
        c = max(found, key=cv2.contourArea)[:, 0].astype(np.float32)
        n = self.len = len(c)
        near = np.stack([np.convolve(np.r_[c[-20:, i], c[:, i], c[:20, i]], np.ones(41) / 41, "valid") for i in (0, 1)], 1)[:n]
        t = np.roll(near, -6, 0) - np.roll(near, 6, 0)
        t /= np.linalg.norm(t, axis=1, keepdims=True) + 1e-6
        out = np.stack([t[:, 1], -t[:, 0]], 1)
        self.center = c.mean(0)
        out *= np.sign(((c - self.center) * out).sum(1))[:, None]
        i = np.linspace(0, n, points, endpoint=False).astype(int)
        self.p, self.n, tan, self.pos = c[i], out[i], t[i], i.astype(np.float64)

        # -- the profile of the photo's edge at every point, 13 px wide along the outline
        u, v = np.arange(-REACH, REACH + 1), np.arange(-6, 7)
        at = lambda k: (self.p[:, None, None, k] + u[None, :, None] * self.n[:, None, None, k] + v[None, None, :] * tan[:, None, None, k]).astype(np.float32)      # noqa: E731
        self.X, self.Y = at(0), at(1)
        self.q = self._profile(ref)
        self.weight = np.abs(self.q[:, HALF:-HALF]).max(1).max(1)                                    # contrast of the edge
        self.ok = self.weight > np.percentile(self.weight, 12)                                       # the faintest places do not count
        self.energy = np.maximum((self.q[:, HALF:-HALF] ** 2).sum((1, 2)), 1e-3)
        self.trust = np.where(self.ok, np.minimum(self.weight / np.median(self.weight), 1.0), 0.0)
        a = np.arctan2(self.p[:, 1] - self.center[1], self.p[:, 0] - self.center[0])
        self.chin = (np.abs(a) <= 3 * np.pi / 4) & (np.abs(a) >= np.pi / 4) & (a > 0)

        # -- every pixel's distance to the outline (+ inside) and the outline place next to it
        m = np.ones((h, w), np.uint8)
        q = c.astype(int)
        m[q[:, 1], q[:, 0]] = 0
        dist, lab = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [q.reshape(-1, 1, 2)], 1)
        self.t = np.where(inside > 0, dist, -dist).astype(np.float32)
        idx = np.zeros(lab.max() + 1, int)
        idx[lab[q[:, 1], q[:, 0]]] = np.arange(n)
        self.near, self.edge = idx[lab], q                                                           # edge [len,2]: the outline itself, x y
        self.nx, self.ny = (np.interp(np.arange(n), self.pos, self.n[:, k], period=n) for k in (0, 1))
        self.still = _smooth((self.t - BORDER) / SOFT).astype(np.float32)
        self.around = (self.t < -3) & (self.t > -26)                                                 # plain background next to the head
        self.yy, self.xx = np.mgrid[0:h, 0:w].astype(np.float32)
        top, low = float(c[:, 1].min()), float(c[:, 1].max())                                        # 0 above the upper lip .. 1 at the chin
        self.lower = cv2.GaussianBlur(np.clip((self.yy - low) / (0.3 * (low - top)) + 1.0, 0, 1), (0, 0), 8)
        self.tip = self.ok & (self.n[:, 1] > 0.9)

    def _profile(self, frame):
        import cv2
        f = cv2.GaussianBlur(np.asarray(frame, np.float32), (0, 0), 1.0)
        n = len(self.p)
        z = cv2.remap(f, self.X.reshape(n, -1), self.Y.reshape(n, -1), cv2.INTER_LINEAR).reshape(*self.X.shape, 3).mean(2)              # mean across the strip
        return np.gradient(z, axis=1)

    def displacement(self, frame) -> np.ndarray:
        """[H,W,3] RGB 0..255 -> [points] px, + = the head's edge stands further out than on the photo. The best places of all points together:
        what looks like the edge but lies far from the neighbours' places is something else (a jaw line, a shadow)."""
        g, want = self._profile(frame), self.q[:, HALF:-HALF]
        win = np.lib.stride_tricks.sliding_window_view(g, want.shape[1], axis=1)                     # [points, places, 3, strip]
        cost = (win ** 2).sum((2, 3)) - 2 * np.einsum("npcs,nsc->np", win, want) + (want ** 2).sum((1, 2))[:, None]
        i, j = self._line(np.minimum(cost / self.energy[:, None], 1.5) * self.trust[:, None]), np.arange(len(cost))
        a, b, c = cost[j, np.maximum(i - 1, 0)], cost[j, i], cost[j, np.minimum(i + 1, 2 * HALF)]
        fine = (i > 0) & (i < 2 * HALF) & (b <= a) & (b <= c)
        return i - HALF + np.where(fine, 0.5 * (a - c) / (a - 2 * b + c + 1e-9), 0.0)

    @staticmethod
    def _line(cost) -> np.ndarray:
        """[points, places] -> the place of every point on the closed line with the least cost (dynamic programming, once and a half around)."""
        n, k = cost.shape
        leap = LEAP * np.abs(np.arange(k)[:, None] - np.arange(k)[None])                              # [from, to]
        order, best, back = np.arange(-n // 4, n + n // 4) % n, np.zeros(k), []
        for p in order:
            z = best[:, None] + leap
            back.append(z.argmin(0))
            best = z[back[-1], np.arange(k)] + cost[p]
        i, place = int(best.argmin()), np.zeros(n, int)
        for s in range(len(order) - 1, -1, -1):
            if n // 4 <= s < n // 4 + n:
                place[order[s]] = i
            i = int(back[s][i])
        return place

    def summary(self, d) -> dict:
        """What the displacements d mean: shift of the head in px (+ = right / down), growth in %, how far the chin stands lower."""
        o = self.ok
        A = np.c_[self.n, ((self.p - self.center) * self.n).sum(1) / 100.0]
        W = np.sqrt(self.weight[o])[:, None]
        x = np.linalg.lstsq(A[o] * W, d[o] * W[:, 0], rcond=None)[0]
        return {"right": float(x[0]), "down": float(x[1]), "bigger_pct": float(x[2]), "chin": float(np.median(d[o & self.chin])),
                "mean_px": float(np.abs(d[o]).mean()), "max_px": float(np.abs(d[o]).max())}

    # -- lock ---------------------------------------------------------------------------------------------------------------------
    def smooth(self, d) -> np.ndarray:
        """Displacements without outliers: faint places from their neighbours, median and mean of three."""
        n = len(d)
        i = np.arange(n)
        d = np.interp(i, i[self.ok], np.asarray(d, np.float64)[self.ok], period=n)
        d = np.median(np.stack([np.roll(d, k) for k in (-1, 0, 1)]), 0)
        return np.clip((np.roll(d, 1) + 2 * d + np.roll(d, -1)) / 4, -HALF, HALF)

    def tinted(self, frame) -> np.ndarray:
        """float32 frame whose plain background next to the head has the photo's colour (one constant offset)."""
        f = np.asarray(frame, np.float32)
        return f + (self.ref - f)[self.around].mean(0)

    def with_jaw(self, inside, drop: float) -> np.ndarray:
        """[2,H,W] px: how far every part of the head stands from its place, the jaw `drop` px lower than `inside` (see field()) says."""
        u = np.zeros((2, *self.lower.shape), np.float32) if inside is None else np.array(inside, np.float32)
        u[1] += drop * self.lower
        return u

    def edge_shift(self, rest) -> tuple[np.ndarray, np.ndarray]:
        """Smoothed displacements -> at every outline place: the shift along the normal and how deep it reaches into the face, px (the further
        the edge is moved, the longer the way it gets)."""
        d = np.interp(np.arange(self.len), self.pos, rest, period=self.len)
        return d, np.maximum(DEPTH, 2.6 * np.abs(d) + 22.0)

    def field(self, rest, inside=None, drop: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """What measure() found -> (ux, uy) [H,W]: the locked frame shows frame(x + ux, y + uy). inside [2,H,W]: how far the bones of the face
        stand from their place. Head and jaw move as a whole; only the rest at the edge fades out towards the inside. (With all of it fading out
        from the edge, the shift of a dropped jaw reached the lower lip from its left and right side differently and bent it, 2026-12-28.)"""
        import cv2
        d, depth = self.edge_shift(rest)
        k = 1.0 - _smooth(self.t / depth[self.near])
        u = [v[self.near] * k + g for v, g in zip((d * self.nx, d * self.ny), self.with_jaw(inside, drop))]
        return tuple(cv2.GaussianBlur(v.astype(np.float32), (0, 0), 3) for v in u)

    def moved(self, z, u) -> np.ndarray:
        import cv2
        return cv2.remap(z, self.xx + u[0], self.yy + u[1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    def measure(self, z, inside=None) -> tuple[np.ndarray, float]:
        """tinted frame -> (smoothed displacements that are left when head and jaw are in their place, how many px lower the jaw stands)."""
        x, y = self.p[self.tip].astype(int).T
        drop = float(np.median(self.smooth(self.displacement(z))[self.tip] - (0.0 if inside is None else inside[1, y, x])))
        return self.smooth(self.displacement(self.moved(z, self.with_jaw(inside, drop)))), drop

    def lock(self, frame, inside=None) -> np.ndarray:
        """float32 frame with the photo's outline (and with `inside`, see field(), the photo's place of the bones)."""
        z = self.tinted(frame)
        rest, drop = self.measure(z, inside)
        return self.moved(z, self.field(rest, inside, drop))

    def closed(self, frame) -> np.ndarray:
        """uint8 frame: the photo itself on and outside of the outline."""
        k = self.still[..., None]
        return np.clip(np.asarray(frame, np.float32) * k + self.ref * (1.0 - k) + 0.5, 0, 255).astype(np.uint8)
