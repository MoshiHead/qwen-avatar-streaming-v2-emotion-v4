"""Identity lock: one person for all six emotions (training targets of the emotion renderers).

Why (2026-12-27). Live, an emotion change looked like another face being put over the avatar. The renderer drew exactly what it had
been taught: the emotion clips do NOT show one identity. With the smile removed (the clip's own face driven by a neutral motion) the
happy clips are a different man (ArcFace cosine to ref.jpeg 0.48; neutral clips 0.93). Stage A trains `ref.jpeg + motion -> that frame`,
so the motion latent became a switch for the face, and B1 / B2 copied it. With the SAME motion the untouched IMTalker renderer keeps
the person (happy 0.80, stage A 0.53) but draws sad / angry / disgust too weakly, so going back to it is no solution either.

What. Both frames below show the same motion, so they differ only in who the person is and how strongly the expression is drawn:

    base   untouched IMTalker renderer, ref.jpeg + motion      the right person, weak brows and creases
    expr   the emotional frame (dataset clip / stage A frame)  the full expression, possibly another face

    target = base, moved by the small dense flow base -> expr  (brows, cheeks, jaw go where the expression has them; the skin, the
             brow hairs and the light stay the reference's own)
           + the creases of expr (band-passed log luminance on skin only: furrows, nose wrinkles, smile lines)
           + inside of the mouth and the eye openings from expr, in the reference's colour tone
           + the reference's own background

`upper` (0..1) is how much of the UPPER face may be moved. It is 0 for happy: there the clip's brows and nose are the other man's, and
the base renderer already draws the upper half of a smile; only the mouth and the cheeks follow the clip.

These are TRAINING TARGETS. Nothing is composited while streaming: the live renderer is still one network with one base frame.
"""
from __future__ import annotations

import math
import os
import threading
import types
from pathlib import Path

import numpy as np

UPPER = {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 1.0, 5: 1.0}      # emotion id -> share of the upper-face geometry / creases taken from expr
FLOW_SMOOTH, CREASE_LOW, CREASE_HIGH, LID_SMOOTH = 5.0, 0.7, 16.0, 5.0         # px at 512
LUM = np.array([0.299, 0.587, 0.114], np.float32)


def _g(x, s):
    import cv2
    return cv2.GaussianBlur(x, (0, 0), s)


def _gt(x, s):
    """_g for a torch batch [N,C,H,W]: cv2.GaussianBlur's own float kernel and border, on the device of x."""
    import cv2
    import torch
    import torch.nn.functional as F
    k = cv2.getGaussianKernel(int(round(s * 8 + 1)) | 1, s, cv2.CV_32F)
    k, r, y = torch.from_numpy(k).to(x)[:, 0], len(k) // 2, x.reshape(-1, 1, *x.shape[-2:])
    y = F.conv2d(F.pad(y, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1)).reshape(x.shape)


def usable_cpus(root: str = "/sys/fs/cgroup") -> int:
    """CPU cores this process may really use. In a rented container os.cpu_count() counts the whole host; that many threads on a few
    allowed cores only slow each other down."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for files in (("cpu.max",), ("cpu/cpu.cfs_quota_us", "cpu/cpu.cfs_period_us")):              # cgroup v2, v1
        try:
            quota, period = " ".join((Path(root) / f).read_text() for f in files).split()[:2]
            if quota not in ("max", "-1"):
                n = min(n, math.ceil(int(quota) / int(period)))
        except (OSError, ValueError, ZeroDivisionError):
            pass
    return max(1, n)


def _ellipse(p, kx, ky, dy=0.0, size=512):
    import cv2
    c, w = (p.min(0) + p.max(0)) / 2, float(np.ptp(p[:, 0]))
    m = np.zeros((size, size), np.float32)
    cv2.ellipse(m, (int(c[0]), int(c[1] + dy * w)), (int(kx * w), int(ky * w)), 0, 0, 360, 1, -1)
    return m


def _local_norm(y, s=10.0):
    """Local contrast normalisation: the flow must follow features, not the different light of the two frames."""
    m = _g(y, s)
    d = np.sqrt(np.maximum(_g((y - m) ** 2, 1.5 * s), 1e-6))
    return np.clip((y - m) / (d + 6.0) * 40.0 + 128.0, 0, 255).astype(np.uint8)


def fit_share(m, happy, ridge: float = 1.0) -> dict:
    """Linear read-out motion -> share of `happy` (0..1). A fade between two emotions has no single label, but `upper` must follow it
    smoothly. Fitted on frames of one emotion only; on held-out live sessions: happy 0.996, the other emotions 0.000, inside fades
    correlation 0.99 with the engine's true weight."""
    m, y = np.asarray(m, np.float64), np.asarray(happy, np.float64)
    mu, sd = m.mean(0), m.std(0) + 1e-6
    A = np.concatenate([(m - mu) / sd, np.ones((len(m), 1))], 1)
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    return {"w": (w[:-1] / sd).tolist(), "b": float(w[-1] - (w[:-1] / sd) @ mu)}


def upper_of(m, share: dict) -> np.ndarray:
    """m [N,32] raw -> [N] the `upper` value of IdentityLock (1 = every emotion but happy)."""
    h = np.clip((np.asarray(m, np.float64) @ np.asarray(share["w"]) + share["b"] - 0.15) / 0.7, 0.0, 1.0)
    return UPPER[2] * (1.0 - h) + UPPER[1] * h


class IdentityLock:
    def __init__(self, ref_u8, lm):
        """ref_u8 [512,512,3] RGB = weights/ref.jpeg, lm [68,2] its normalized landmarks."""
        import cv2
        from qwen_avatar.renderer_regions import silhouette
        if ref_u8.shape[:2] != (512, 512):
            raise ValueError("IdentityLock works on 512 x 512 frames")
        p = np.asarray(lm, np.float32)[:, :2] * 512.0
        self.ref = np.asarray(ref_u8, np.float32)
        self.eyes = _g(np.maximum(_ellipse(p[36:42], 0.62, 0.36), _ellipse(p[42:48], 0.62, 0.36)), 4)
        self.mouth = _g(_ellipse(p[48:60], 0.66, 0.42, 0.08), 7)
        up = p[17:27].copy()
        up[:, 1] -= 95
        face = np.zeros((512, 512), np.float32)
        cv2.fillConvexPoly(face, cv2.convexHull(np.concatenate([p[:27], up]).astype(np.int32)), 1)
        self.face = _g(cv2.erode(face, np.ones((9, 9))), 6)
        head = silhouette(np.asarray(ref_u8, np.uint8), p, grow=16)
        self.head = _g(head.astype(np.float32), 4)[..., None]
        self.around = (cv2.dilate(head.astype(np.uint8), np.ones((25, 25), np.uint8)) > 0) & ~head      # plain background next to the head
        self.lids = _g(np.maximum(_ellipse(p[36:42], 1.05, 0.75), _ellipse(p[42:48], 1.05, 0.75)), 6)     # skin that a blink moves
        self.yy, self.xx = np.mgrid[0:512, 0:512].astype(np.float32)
        self.low = 1.0 / (1.0 + np.exp(-(self.yy - p[33, 1]) / 9.0))                        # 0 above the nose base, 1 below
        self.ring = {k: np.clip(_g(m, 14) - 0.6 * m, 0, 1) for k, m in (("eyes", self.eyes), ("mouth", self.mouth))}
        self.on = {}                                       # device -> the maps above as tensors (batch)
        self.tls = threading.local()                       # the flow object keeps buffers: one per thread (stage B2 locks frames in parallel)

    def _flow(self, a, b):
        import cv2
        d = getattr(self.tls, "dis", None)
        if d is None:
            d = self.tls.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            d.setFinestScale(1)
        return d.calc(a, b, None)

    def on_ref_background(self, frame) -> np.ndarray:
        """float32 frame with one constant colour offset, so that the plain background next to the head has the colour it has in ref.jpeg.
        The untouched renderer tints the whole picture by up to ~3 (0-255), differently for every frame."""
        b = np.asarray(frame, np.float32)
        return b + (self.ref - b)[self.around].mean(0)

    def _paste(self, out, src, like, name, tone=None):
        """The inside of the mouth / the eye opening of `src`, shifted to the colour tone around it in `like`. tone: the frame of the same
        photo that has the same pose as `like` (a shut lid is no other skin tone: a blink is measured with open eyes)."""
        m, r = getattr(self, name)[..., None], self.ring[name][..., None]
        return out * (1 - m) + (src + ((like - (src if tone is None else tone)) * r).sum((0, 1)) / r.sum()) * m

    def __call__(self, base, expr, upper: float = 1.0, eyes=None) -> np.ndarray:
        """base, expr [512,512,3] RGB uint8 of the SAME motion with open eyes; eyes: the frame whose eye openings are shown (a blink
        phase of expr; default expr itself, so the lids of a blink never disturb the flow) -> uint8 target."""
        import cv2
        b, x = self.on_ref_background(base), np.asarray(expr, np.float32)          # no halo against the reference background
        part = upper + (1.0 - upper) * self.low
        f = self._flow(_local_norm(x @ LUM), _local_norm(b @ LUM))
        w = cv2.remap(b, self.xx + _g(f[..., 0], FLOW_SMOOTH) * part, self.yy + _g(f[..., 1], FLOW_SMOOTH) * part, cv2.INTER_CUBIC,
                      borderMode=cv2.BORDER_REPLICATE)
        yw = w @ LUM
        r = np.log((x @ LUM + 8.0) / (np.maximum(yw, 0) + 8.0))
        hair = _g(np.clip((_g(yw, 18) - _g(yw, 1.5) - 14.0) / 14.0, 0, 1), 2)                   # brow hairs keep the reference's look
        k = self.face * (1 - np.maximum(self.eyes, self.mouth)) * (1 - hair) * part
        out = np.clip((w + 8.0) * np.exp(np.clip((_g(r, CREASE_LOW) - _g(r, CREASE_HIGH)) * k, -0.7, 0.5))[..., None] - 8.0, 0, 255)
        out = self._paste(out, x, w, "mouth")
        e = x if eyes is None else np.asarray(eyes, np.float32)
        out = self._paste(out, e, w, "eyes", tone=x)
        if eyes is not None:                                              # around the opening a blink adds only its soft shading: taken pixel by
            k = 1 - self.eyes                                             # pixel, the fold line of the open eye would leave a bright ghost
            out = out + _g((e - x) * k[..., None], LID_SMOOTH) / (_g(k, LID_SMOOTH) + 0.05)[..., None] * (self.lids * k)[..., None]
        out = out * self.head + self.ref * (1 - self.head)
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def _maps(self, device):
        import torch
        if str(device) not in self.on:
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(device)             # noqa: E731
            self.on[str(device)] = types.SimpleNamespace(
                ref=t(self.ref.transpose(2, 0, 1)), head=t(self.head[..., 0]), around=t(self.around), eyes=t(self.eyes), mouth=t(self.mouth),
                face=t(self.face), lids=t(self.lids), low=t(self.low), xx=t(self.xx), yy=t(self.yy), lum=t(LUM).view(1, 3, 1, 1),
                ring={k: t(v) for k, v in self.ring.items()})
        return self.on[str(device)]

    def begin(self, base, expr, upper, eyes, run=map):
        """__call__ for N frames at once, on the device of the tensors: base, expr, eyes [N,3,512,512] RGB 0..255, upper [N] -> a function
        that returns the targets, same format. Stage B2 makes 13 targets per training step; __call__ costs 0.17 s of CPU per frame and the
        GPU waited for it (2026-12-27). Only the optical flow still needs the CPU. `run` (a thread pool's map) starts it on several cores
        at once, so the GPU can train on something else until the targets are asked for."""
        import torch
        M = self._maps(base.device)
        base8, x8, e8 = (z.float().clamp(0, 255).round().byte() for z in (base, expr, eyes))            # the 8-bit frames __call__ gets
        y = lambda z: (z * M.lum).sum(1, keepdim=True)                                                  # noqa: E731
        base, x = base8.float(), x8.float()
        tint = (((M.ref - base) * M.around).sum((2, 3)) / M.around.sum())[..., None, None]

        def norm(z, s=10.0):
            m = _gt(z, s)
            d = _gt((z - m) ** 2, 1.5 * s).clamp_min(1e-6).sqrt()
            return ((z - m) / (d + 6.0) * 40.0 + 128.0).clamp(0, 255).byte()

        flows = run(lambda p: self._flow(p[0], p[1]), torch.cat([norm(y(x)), norm(y(base + tint))], 1).cpu().numpy())
        return lambda: self._finish(base8, tint, x8, e8, upper, flows)

    def batch(self, base, expr, upper, eyes, run=map):
        return self.begin(base, expr, upper, eyes, run)()

    def _finish(self, base8, tint, x8, e8, upper, flows):
        import torch
        import torch.nn.functional as F
        M = self._maps(base8.device)
        y = lambda z: (z * M.lum).sum(1, keepdim=True)                                                  # noqa: E731
        b, x, e = base8.float() + tint, x8.float(), e8.float()
        f = torch.from_numpy(np.stack(list(flows))).to(b.device).permute(0, 3, 1, 2)
        up = torch.as_tensor(np.asarray(upper, np.float32), device=b.device).view(-1, 1, 1, 1)
        part = up + (1.0 - up) * M.low
        f = _gt(f, FLOW_SMOOTH) * part
        grid = torch.stack([M.xx + f[:, 0], M.yy + f[:, 1]], -1) * (2.0 / 511.0) - 1.0
        w = F.grid_sample(b, grid, mode="bicubic", padding_mode="border", align_corners=True)
        yw = y(w)
        r = torch.log((y(x) + 8.0) / (yw.clamp_min(0) + 8.0))
        hair = _gt(((_gt(yw, 18) - _gt(yw, 1.5) - 14.0) / 14.0).clamp(0, 1), 2)
        k = M.face * (1 - torch.maximum(M.eyes, M.mouth)) * (1 - hair) * part
        out = ((w + 8.0) * torch.exp(((_gt(r, CREASE_LOW) - _gt(r, CREASE_HIGH)) * k).clamp(-0.7, 0.5)) - 8.0).clamp(0, 255)
        for name, src in (("mouth", x), ("eyes", e)):
            m, ring = getattr(M, name), M.ring[name]
            out = out * (1 - m) + (src + (((w - x) * ring).sum((2, 3)) / ring.sum())[..., None, None]) * m
        k = 1 - M.eyes
        out = out + _gt((e - x) * k, LID_SMOOTH) / (_gt(k[None, None], LID_SMOOTH) + 0.05) * (M.lids * k)
        return (out * M.head + M.ref * (1 - M.head) + 0.5).clamp(0, 255).floor()
