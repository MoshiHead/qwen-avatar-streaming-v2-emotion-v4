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
           + the eye openings from expr, in the reference's colour tone
           + the reference's own background

`upper` (0..1) is how much of this the emotion takes from the clip: 1 for neutral, sad, angry and disgust. Happy and surprise are 0: their clips
show another man or staring eyes, and the untouched renderer draws a real smile and raised brows itself, so they are drawn by it alone.

Own head (2026-12-28). The MOTION carries more than the expression. Clips without a speaker name are all retargeted with one common neutral
pose, but the people of the happy and surprise clips have no neutral clip, so "happy" also says: a longer head. On points that sit on bone (eye
corners, nose) both emotions are one stretched and shifted neutral face, 9 px up at the eyes, 5 px at the nose, chin down; an affine map explains it
within 1 px (happy). `bones_of` gives this map (own_head.json, times the emotion's share in a fade), and the lock takes exactly it out of the
picture: eyes, nose and brows return to their neutral place and size, while everything the smile itself does, corners, cheeks, folds, lids,
stays as the renderer drew it. (A first try corrected the motion instead, with one constant vector per emotion. The 32 values do not separate
head and expression: it took half of the smile away, pulled the lower lip off the teeth and made surprise pout.)

Outline (2026-12-28). No emotion may make the head larger or move it: every frame is brought to the photo's outline (head_outline.py) before
anything else is measured on it, and on and outside of the outline the target IS the photo. Two versions before this one never looked at the
edge of the head, and happy stood 5.8 px further left.

Skin (2026-12-28). A renderer redraws pores and brow hairs as a blur or a grid. The fine texture of the target is the photo's own, moved with
the face by the dense flow; folds of the expression stay. student/renderer.py (`skin_from`) can draw exactly that. The iris keeps the photo's
colour. The lips and teeth are not taught at all: student/mouth.py moves the photo's own.

These are TRAINING TARGETS. While streaming nothing of this runs: the live renderer (student/renderer.py) draws every frame from the 32 motion
values alone, with one base frame and the avatar's own mouth, skin texture and outline built in.
"""
from __future__ import annotations

import json
import math
import os
import threading
import types
from pathlib import Path

import numpy as np

VERSION = 3                                                  # 1 = 2026-12-27; 2 = own face shape, the photo's skin; 3 = own head, the photo's outline, brows and mouth
UPPER = {0: 1.0, 1: 0.0, 2: 1.0, 3: 1.0, 4: 0.0, 5: 1.0}      # emotion id -> share of the upper-face geometry / creases taken from expr
OWN = tuple(e for e, u in UPPER.items() if u == 0.0)
HEAD, MOUTH = Path(__file__).with_name("own_head.json"), Path(__file__).with_name("own_mouth.pt")
SKIN_FINE, SKIN_MAX, HAIR_MAX, FOLD = 1.6, 14.0, 48.0, 3.0    # px; grey levels: cap of the texture on skin, of the brow hairs; own fine detail above this is a fold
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


def fit_share(m, on, ridge: float = 1.0) -> dict:
    """Linear read-out motion -> share of one emotion (0..1), given as `on`. A fade between two emotions has no label, but the corrections
    and `upper` must follow it smoothly. Fitted on frames of one emotion only; on held-out live sessions: exactly 1 for the emotion, 0 for the
    others, inside fades correlation 0.99 with the engine's true weight."""
    m, y = np.asarray(m, np.float64), np.asarray(on, np.float64)
    mu, sd = m.mean(0), m.std(0) + 1e-6
    A = np.concatenate([(m - mu) / sd, np.ones((len(m), 1))], 1)
    w = np.linalg.solve(A.T @ A + ridge * np.eye(A.shape[1]), A.T @ y)
    return {"w": (w[:-1] / sd).tolist(), "b": float(w[-1] - (w[:-1] / sd) @ mu)}


def fit_shares(m, emo) -> dict:
    """{emotion id in OWN as a string: fit_share} from labelled motions (N,32 / emotion ids)."""
    return {str(e): fit_share(m, np.asarray(emo) == e) for e in OWN}


def shares_of(m, shares: dict) -> dict:
    """m [N,32] raw -> {emotion id: its share [N]}: flat at 0 and 1, only a fade passes through the slope (a bone does not move with speech)."""
    m = np.asarray(m, np.float64)
    return {int(e): np.clip((m @ np.asarray(r["w"]) + r["b"] - 0.15) / 0.7, 0.0, 1.0) for e, r in shares.items()}


def upper_of(m, shares: dict) -> np.ndarray:
    """m [N,32] raw -> [N] the `upper` value of IdentityLock (1 = every emotion but those in OWN)."""
    return 1.0 - np.clip(sum(shares_of(m, shares).values()), 0.0, 1.0)


def bones_of(m, shares: dict, spec: dict | None) -> np.ndarray | None:
    """m [N,32] raw -> [N,3,2]: where the head stands in the untouched renderer's picture of m, as an affine map (IdentityLock.inside); 0 for the
    emotions that are not in OWN. None without spec."""
    if not spec:
        return None
    return sum(s[:, None, None] * np.asarray(spec["emotions"][str(e)]["bone"]) for e, s in shares_of(m, shares).items()).astype(np.float32)


def own_head_spec(m, emo, path=HEAD) -> dict | None:
    """The stored head maps, or None if these labelled motions (N,32 / emotion ids) are not the clips they were measured on."""
    if not Path(path).is_file():
        return None
    spec, m, emo = json.loads(Path(path).read_text(encoding="utf-8")), np.asarray(m, np.float64), np.asarray(emo)
    if not all((emo == e).any() for e in (0, *OWN)):
        return None
    sd = np.asarray(spec["motion_std"])
    for e in OWN:
        a, b = (m[emo == e].mean(0) - m[emo == 0].mean(0)) / sd, np.asarray(spec["emotions"][str(e)]["offset"]) / sd
        if not (a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9) > 0.9 and 0.6 < a @ b / (b @ b) < 1.6):
            return None
    return spec


def own_mouth(ref_u8, path=MOUTH):
    """The photo's lips and teeth for student/renderer.py -> (student.mouth.Mouth with 512 and 1024 px textures, the photo itself at 1024 px
    [1024,1024,3] uint8), or None if there is no such file for this photo. tools/dev/mouth/README.md tells how the file was made."""
    import torch
    from student.mouth import Mouth
    if not Path(path).is_file():
        return None
    z = torch.load(path, map_location="cpu", weights_only=True)
    m = Mouth(box=z["box"], hd=True)
    m.load_state_dict({k: v.float() for k, v in z["mouth"].items()})
    x0, y0, w, h = m.box
    if float((m.lips.permute(1, 2, 0).numpy() * 255 - np.asarray(ref_u8, np.float32)[y0:y0 + h, x0:x0 + w]).__abs__().mean()) > 1.5:
        return None
    return m.eval().requires_grad_(False), z["photo2"].numpy()


class IdentityLock:
    def __init__(self, ref_u8, lm):
        """ref_u8 [512,512,3] RGB = weights/ref.jpeg, lm [68,2] its normalized landmarks."""
        import cv2
        from qwen_avatar.head_outline import HeadOutline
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
        self.outline = HeadOutline(ref_u8)
        self.still, self.around = self.outline.still[..., None], self.outline.around                    # around: plain background next to the head
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)                                              # above the brows the skull moves as one piece
        self.affine = np.stack([np.ones_like(xx), (xx - 256) / 100, (np.maximum(yy, p[17:27, 1].min()) - 256) / 100])
        self.lids = _g(np.maximum(_ellipse(p[36:42], 1.05, 0.75), _ellipse(p[42:48], 1.05, 0.75)), 6)     # skin that a blink moves
        self.yy, self.xx = np.mgrid[0:512, 0:512].astype(np.float32)
        lum = self.ref @ LUM
        brow = _g(np.maximum(_ellipse(p[17:22], 0.62, 0.30), _ellipse(p[22:27], 0.62, 0.30)), 3)              # skin: all of the head but eyes, brows, lips
        self.skin_mask = np.clip(self.still[..., 0] * (1 - np.maximum(np.maximum(self.eyes, brow), _g(_ellipse(p[48:60], 0.60, 0.36, 0.02), 4))), 0, 1)
        hair, area = np.clip((_g(lum, 18) - _g(lum, 1.5) - 8.0) / 12.0, 0, 1), np.zeros((512, 512), np.float32)
        for q in (p[17:22], p[22:27]):
            cv2.polylines(area, [q.round().astype(np.int32).reshape(-1, 1, 2)], False, 1.0, 22)
        self.brow = np.clip(_g(cv2.dilate(hair * area, np.ones((5, 5))), 1.5), 0, 1) * (1 - np.clip(self.eyes * 1.6, 0, 1))
        self.skin_mask = self.skin_mask * (1 - self.brow)
        self.moves = np.clip(self.skin_mask + self.brow, 0, 1).astype(np.float32)                          # where the texture moves with the face
        f = self.ref - _g(self.ref, SKIN_FINE)                                                              # pores, stubble and brow hairs of the photo
        self.skin = np.clip(f, -SKIN_MAX, SKIN_MAX) * self.skin_mask[..., None] + np.clip(f, -HAIR_MAX, HAIR_MAX) * self.brow[..., None]
        self.ref_norm = _local_norm(lum)
        b = self._blue(self.ref)
        self.iris = (self.ref * b[..., None]).sum((0, 1)) / max(float((lum * b).sum()), 1e-3)                # its colour per brightness
        self.ring = {k: np.clip(_g(m, 14) - 0.6 * m, 0, 1) for k, m in (("eyes", self.eyes), ("mouth", self.mouth))}
        self.on = {}                                       # device -> the maps above as tensors (batch)
        self.tls = threading.local()                       # the flow object keeps buffers: one per thread (stage B2 locks frames in parallel)

    def onto(self, D, mouth):
        """The renderer D with the photo's own parts built in: mouth, head outline, skin texture. What its network draws stays as it is."""
        from student.renderer import add_mouth
        N = add_mouth(D, mouth, self._t(self.still * 255), self._t(self.ref))
        if N.flow is not None:
            N.skin.copy_(self._t(self.skin))
        N.mouth.requires_grad_(False)
        return N

    def with_hd(self, D, mouth, photo2):
        """onto(D) that draws 1024 px frames as well. photo2: the photo at that size [1024,1024,3], see own_mouth."""
        import cv2
        from student.renderer import add_hd
        up = lambda a: cv2.resize(a.astype(np.float32), (1024, 1024), interpolation=cv2.INTER_CUBIC)      # noqa: E731
        p2, a, eyes = photo2.astype(np.float32), up(self.moves)[..., None].clip(0, 1), up(np.clip(self.eyes * 1.8, 0, 1))[..., None].clip(0, 1)
        # on skin and brows the whole fine texture moves; elsewhere only what 512 px can not hold; the network draws the eyes
        skin2 = (p2 - up(self.ref - self.skin)) * a + (p2 - up(self.ref)) * (1 - a) * (1 - eyes)
        return add_hd(D, mouth, self._t(p2), self._t(skin2))

    @staticmethod
    def _t(a):
        import torch
        return torch.from_numpy(np.ascontiguousarray(a, np.float32) / 255.0).permute(2, 0, 1)

    def _flow(self, a, b):
        import cv2
        d = getattr(self.tls, "dis", None)
        if d is None:
            d = self.tls.dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            d.setFinestScale(1)
        return d.calc(a, b, None)

    def _paste(self, out, src, like, name, tone=None):
        """The inside of the mouth / the eye opening of `src`, shifted to the colour tone around it in `like`. tone: the frame of the same
        photo that has the same pose as `like` (a shut lid is no other skin tone: a blink is measured with open eyes)."""
        m, r = getattr(self, name)[..., None], self.ring[name][..., None]
        return out * (1 - m) + (src + ((like - (src if tone is None else tone)) * r).sum((0, 1)) / r.sum()) * m

    def _blue(self, z):
        """[H,W] 0..1: iris pixels (blue against skin, lashes and the white of the eye)."""
        return np.clip((z[..., 2] - z[..., 0] - 12.0) / 28.0, 0, 1) * np.clip(2.0 * self.eyes, 0, 1)

    def on_ref_iris(self, frame) -> np.ndarray:
        """float32 frame whose iris has the colour of ref.jpeg (one gain per colour; brightness, highlight and gaze stay)."""
        z = np.asarray(frame, np.float32)
        b = self._blue(z)
        n = float((z @ LUM * b).sum())
        gain = np.clip(self.iris / ((z * b[..., None]).sum((0, 1)) / max(n, 1e-3) + 1e-6), 0.8, 1.25) if n > 1500.0 else np.ones(3, np.float32)
        return z * (1.0 + b[..., None] * (gain - 1.0)).astype(np.float32)

    def _on_skin(self, out, f):
        """The photo's fine skin texture at its place on this face instead of the renderer's own; f [H,W,2]: out(x) shows ref(x + f(x))."""
        import cv2
        at = lambda z: cv2.remap(z, self.xx + f[..., 0], self.yy + f[..., 1], cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)      # noqa: E731
        own = out - _g(out, SKIN_FINE)
        skin, brow = (np.clip(at(m), 0, 1)[..., None] for m in (self.skin_mask, self.brow))
        return np.clip(out - np.clip(own, -FOLD, FOLD) * skin - own * brow + at(self.skin), 0, 255)

    def closed(self, frame) -> np.ndarray:
        """uint8 frame: the photo itself on and outside of the head's outline."""
        return np.clip(frame * self.still + self.ref * (1 - self.still) + 0.5, 0, 255).astype(np.uint8)

    def inside(self, bone):
        """bone [3,2], one map of bones_of -> [2,512,512] px: how far the head stands from its place at every pixel; None if it does not."""
        return None if bone is None or np.abs(bone).max() < 1e-4 else np.tensordot(np.asarray(bone, np.float32).T, self.affine, 1)

    def in_place(self, frame, bone=None) -> np.ndarray:
        """uint8 frame of the untouched renderer with the photo's background colour (it tints whole pictures by up to ~3, differently for every
        frame) and the head in the photo's place and outline, nothing else changed."""
        return np.clip(self.outline.lock(frame, self.inside(bone)) + 0.5, 0, 255).astype(np.uint8)

    def on_photo_skin(self, frame, bone=None):
        """A frame of the avatar's own face (uint8) -> (uint8 frame with the photo's outline, skin, brow hairs and iris colour, its flow to
        the photo). bone: bones_of its motion."""
        z = self.on_ref_iris(self.outline.lock(frame, self.inside(bone)))
        f = self._flow(_local_norm(z @ LUM), self.ref_norm)
        f = np.stack([_g(f[..., 0], FLOW_SMOOTH), _g(f[..., 1], FLOW_SMOOTH)], -1)
        return self.closed(self._on_skin(z, f)), f

    def __call__(self, base, expr, upper: float = 1.0, eyes=None, flow: bool = False, own=None, bone=None, bone_x=None):
        """base, expr [512,512,3] RGB uint8 of the SAME motion with open eyes; eyes: the frame whose eye openings are shown (a blink
        phase of expr; default expr itself, so the lids of a blink never disturb the flow); own: the same phase drawn by the base renderer
        (default base), for upper < 1; bone, bone_x: where the head stands in base and own / in expr and eyes (bones_of, None = in its place)
        -> uint8 target (flow=True: and its flow to the photo, [512,512,2] px)."""
        import cv2
        O = self.outline
        move = lambda z, u: O.moved(O.tinted(z), u)                                                      # noqa: E731

        def to_photo(z, i):                                                                              # the photo's outline
            rest, drop = O.measure(O.tinted(z), i)
            return O.field(rest, i, drop)
        ub, ux = to_photo(base, self.inside(bone)), to_photo(expr, self.inside(bone_x))
        own, eyes = None if own is None else move(own, ub), None if eyes is None else move(eyes, ux)
        b, x = move(base, ub), move(expr, ux)
        f = self._flow(_local_norm(x @ LUM), _local_norm(b @ LUM))
        to_ref = self._flow(_local_norm(b @ LUM), self.ref_norm)
        gx, gy = _g(f[..., 0], FLOW_SMOOTH) * upper, _g(f[..., 1], FLOW_SMOOTH) * upper
        at = lambda z: cv2.remap(z, self.xx + gx, self.yy + gy, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)        # noqa: E731
        w = at(b)
        o = w if own is None else at(own)
        g = [cv2.remap(_g(to_ref[..., i], FLOW_SMOOTH), self.xx + gx, self.yy + gy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for i in (0, 1)]
        yw = w @ LUM
        r = np.log((x @ LUM + 8.0).clip(1.0) / (np.maximum(yw, 0) + 8.0))
        hair = _g(np.clip((_g(yw, 18) - _g(yw, 1.5) - 14.0) / 14.0, 0, 1), 2)                   # brow hairs keep the reference's look
        k = self.face * (1 - np.maximum(self.eyes, self.mouth)) * (1 - hair) * upper
        out = np.clip((w + 8.0) * np.exp(np.clip((_g(r, CREASE_LOW) - _g(r, CREASE_HIGH)) * k, -0.7, 0.5))[..., None] - 8.0, 0, 255)
        out = self._paste(out, x, w, "mouth") * upper + out * (1.0 - upper)
        e, k = x if eyes is None else eyes, 1 - self.eyes
        out = self._paste(out, e, w, "eyes", tone=x) * upper + (out * k[..., None] + o * self.eyes[..., None]) * (1.0 - upper)
        if eyes is not None and upper > 0:                                # around the opening a blink adds only its soft shading: taken pixel by
            out = out + upper * _g((e - x) * k[..., None], LID_SMOOTH) / (_g(k, LID_SMOOTH) + 0.05)[..., None] * (self.lids * k)[..., None]
        if own is not None and upper < 1:                                 # pixel, the fold line of the open eye would leave a bright ghost;
            out = out + (1.0 - upper) * (o - w) * k[..., None]            # the base renderer's own lids have none
        g = np.stack(g, -1) + np.stack([gx, gy], -1)
        out = self.closed(self._on_skin(self.on_ref_iris(np.clip(out, 0, 255)), g))
        return (out, g) if flow else out

    def _maps(self, device):
        import torch
        if str(device) not in self.on:
            t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(device)             # noqa: E731
            self.on[str(device)] = types.SimpleNamespace(
                ref=t(self.ref.transpose(2, 0, 1)), still=t(self.still[..., 0]), around=t(self.around), eyes=t(self.eyes), mouth=t(self.mouth),
                face=t(self.face), lids=t(self.lids), xx=t(self.xx), yy=t(self.yy), lum=t(LUM).view(1, 3, 1, 1),
                ring={k: t(v) for k, v in self.ring.items()}, skin=t(self.skin.transpose(2, 0, 1)), skin_mask=t(self.skin_mask), brow=t(self.brow),
                iris=t(self.iris), near=torch.from_numpy(self.outline.near.astype(np.int64)).to(device), t=t(self.outline.t),
                nx=t(self.outline.nx), ny=t(self.outline.ny), affine=t(self.affine), lower=t(self.outline.lower))
        return self.on[str(device)]

    @staticmethod
    def _at(M, z, f, mode="bicubic"):
        import torch
        import torch.nn.functional as F
        grid = torch.stack([M.xx + f[:, 0], M.yy + f[:, 1]], -1) * (2.0 / 511.0) - 1.0
        return F.grid_sample(z, grid, mode=mode, padding_mode="border", align_corners=True)

    def _fields(self, M, z8, run, bones):
        """HeadOutline.field for a batch [N,3,512,512] 0..255 and its bones [N,3,2]: measured on the CPU, drawn on the device -> [N,2,512,512] px."""
        import torch
        O = self.outline

        def measure(f, bone):
            rest, drop = O.measure(O.tinted(f), self.inside(bone))
            return *O.edge_shift(rest), drop
        d, depth, drop = (torch.from_numpy(np.stack(v).astype(np.float32)).to(z8.device)
                           for v in zip(*run(measure, z8.permute(0, 2, 3, 1).cpu().numpy(), bones)))
        q = (M.t / depth[:, M.near]).clamp(0, 1)
        k = 1.0 - q * q * (3.0 - 2.0 * q)
        g = torch.einsum("nkc,khw->nchw", torch.from_numpy(np.asarray(bones, np.float32)).to(z8.device), M.affine)
        g[:, 1] += drop[:, None, None] * M.lower
        return _gt(torch.stack([(d * M.nx)[:, M.near] * k, (d * M.ny)[:, M.near] * k], 1) + g, 3)

    def begin(self, base, expr, upper, eyes, run=map, flow: bool = False, own=None, bone=None, bone_x=None):
        """__call__ for N frames at once, on the device of the tensors: base, expr, eyes, own [N,3,512,512] RGB 0..255, upper [N], bone, bone_x
        [N,3,2] -> a function that returns the targets, same format (flow=True: and their flows to the photo [N,2,512,512] px). Stage B2 makes
        13 targets per training step; __call__ costs 0.3 s of CPU per frame and the GPU waited for it (2026-12-27). Only the outline and the
        optical flow still need the CPU. `run` (a thread pool's map) starts them on several cores at once, so the GPU can train on something
        else until the targets are asked for."""
        import torch
        M = self._maps(base.device)
        base8, x8, e8, o8 = (z.float().clamp(0, 255).round().byte() for z in (base, expr, eyes, base if own is None else own))   # as __call__ gets
        y = lambda z: (z * M.lum).sum(1, keepdim=True)                                                  # noqa: E731
        tinted = lambda z: z + (((M.ref - z) * M.around).sum((2, 3)) / M.around.sum())[..., None, None]     # noqa: E731
        bones = np.concatenate([np.zeros((len(base8), 3, 2), np.float32) if v is None else np.asarray(v, np.float32) for v in (bone, bone_x)])
        ub, ux = self._fields(M, torch.cat([base8, x8]), run, bones).chunk(2)
        b, x, e, o = (self._at(M, tinted(z.float()), u) for z, u in ((base8, ub), (x8, ux), (e8, ux), (o8, ub)))

        def norm(z, s=10.0):
            m = _gt(z, s)
            d = _gt((z - m) ** 2, 1.5 * s).clamp_min(1e-6).sqrt()
            return ((z - m) / (d + 6.0) * 40.0 + 128.0).clamp(0, 255).byte()

        nx, nb = torch.cat([norm(y(x)), norm(y(b))], 1).cpu().numpy().transpose(1, 0, 2, 3)
        flows = run(lambda p: self._flow(*p), [*zip(nx, nb), *((n, self.ref_norm) for n in nb)])
        return lambda: self._finish(b, x, e, o, upper, flows, flow)

    def batch(self, base, expr, upper, eyes, run=map, flow: bool = False, own=None, bone=None, bone_x=None):
        return self.begin(base, expr, upper, eyes, run, flow, own, bone, bone_x)()

    def _finish(self, b, x, e, o, upper, flows, flow):
        import torch
        M = self._maps(b.device)
        y = lambda z: (z * M.lum).sum(1, keepdim=True)                                                  # noqa: E731
        f, to_ref = _gt(torch.from_numpy(np.stack(list(flows))).to(b.device).permute(0, 3, 1, 2), FLOW_SMOOTH).chunk(2)
        up = torch.as_tensor(np.asarray(upper, np.float32), device=b.device).view(-1, 1, 1, 1)
        f = f * up
        at = lambda z, f, mode="bicubic": self._at(M, z, f, mode)                                       # noqa: E731
        w, o = at(b, f), at(o, f)
        f = f + at(to_ref, f, "bilinear")                                      # from here on: the flow to the photo
        yw = y(w)
        r = torch.log((y(x) + 8.0).clamp_min(1.0) / (yw.clamp_min(0) + 8.0))
        hair = _gt(((_gt(yw, 18) - _gt(yw, 1.5) - 14.0) / 14.0).clamp(0, 1), 2)
        k = M.face * (1 - torch.maximum(M.eyes, M.mouth)) * (1 - hair) * up
        out = ((w + 8.0) * torch.exp(((_gt(r, CREASE_LOW) - _gt(r, CREASE_HIGH)) * k).clamp(-0.7, 0.5)) - 8.0).clamp(0, 255)
        tone = {n: (((w - x) * r).sum((2, 3)) / r.sum())[..., None, None] for n, r in M.ring.items()}
        out = out * (1 - M.mouth * up) + (x + tone["mouth"]) * M.mouth * up
        k = 1 - M.eyes
        out = out * k + ((e + tone["eyes"]) * up + o * (1.0 - up)) * M.eyes
        out = out + up * _gt((e - x) * k, LID_SMOOTH) / (_gt(k[None, None], LID_SMOOTH) + 0.05) * (M.lids * k)
        out = (out + (1.0 - up) * (o - w) * k).clamp(0, 255)
        blue = ((out[:, 2:3] - out[:, :1] - 12.0) / 28.0).clamp(0, 1) * (2.0 * M.eyes).clamp(0, 1)      # on_ref_iris
        n = (y(out) * blue).sum((2, 3))
        gain = (M.iris / ((out * blue).sum((2, 3)) / n.clamp_min(1e-3) + 1e-6)).clamp(0.8, 1.25)
        out = out * (1.0 + blue * (torch.where(n > 1500.0, gain, torch.ones_like(gain))[..., None, None] - 1.0))
        fine = out - _gt(out, SKIN_FINE)                                                                 # _on_skin
        many = lambda z: z.expand(len(f), -1, -1, -1)                                                   # noqa: E731
        skin, brow = (at(many(m[None, None]), f).clamp(0, 1) for m in (M.skin_mask, M.brow))
        out = (out - fine.clamp(-FOLD, FOLD) * skin - fine * brow + at(many(M.skin[None]), f)).clamp(0, 255)
        out = (out * M.still + M.ref * (1 - M.still) + 0.5).clamp(0, 255).floor()                        # closed
        return (out, f) if flow else out
